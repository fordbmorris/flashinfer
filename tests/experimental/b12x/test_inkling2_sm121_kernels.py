# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SM120/SM121 unit tests for Inkling 2 Small TP4 b12x kernels.

Covers exact Inkling 2 Small TP4 rank geometry (12Q/2KV GQA=6, head_dim=128,
d_rel=16, rel_extent=1024, window=1024, ring=1152, page_size=128), 64-bit Int64
pool addressing (> 2^31 byte offsets on both global pages and strided local
continuation rings), CUDA graph replay with changed runtime metadata, and
SmallK16GemmKernel / TC-GEMV bias bounds.
"""

from __future__ import annotations

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("requires CUDA", allow_module_level=True)

CAPABILITY = torch.cuda.get_device_capability()
if CAPABILITY not in ((12, 0), (12, 1)):
    pytest.skip(f"requires SM120/SM121, found SM{CAPABILITY[0]}{CAPABILITY[1]}", allow_module_level=True)


def _reference_relative_attention(q, k_fp8, v_fp8, bias, gate, sink, *, window_left: int, start: int = 0):
    """Exact FP32 reference for causal (+ optional sliding window) relative attention with gate & sink."""
    seq_q, heads, dim = q.shape
    seq_kv, kv_heads, _ = k_fp8.shape
    scale = dim ** -0.5
    kf = k_fp8.float().repeat_interleave(heads // kv_heads, dim=1)
    vf = v_fp8.float().repeat_interleave(heads // kv_heads, dim=1)
    scores = torch.einsum("ihd,jhd->hij", q.float(), kf) * scale
    q_pos = torch.arange(start, start + seq_q, device=q.device)
    k_pos = torch.arange(seq_kv, device=q.device)
    dist = q_pos[:, None] - k_pos[None, :]
    valid = dist >= 0
    if window_left >= 0:
        valid = valid & (dist <= window_left)
    rel_extent = bias.shape[-1]
    in_rel = valid & (dist < rel_extent)
    b_g = bias.float().permute(1, 0, 2).gather(
        2, dist.clamp(0, rel_extent - 1).expand(heads, seq_q, seq_kv)
    )
    scores = (scores + torch.where(in_rel, b_g, 0.0)).masked_fill(~valid, float("-inf"))
    logits = torch.cat([scores, sink.float().t().unsqueeze(-1)], dim=-1)
    probs = torch.softmax(logits, dim=-1)[..., :-1]
    return (torch.einsum("hij,jhd->ihd", probs, vf) * torch.sigmoid(gate.float())).to(torch.bfloat16)


def test_small_k16_gemm_and_tc_gemv_bias_and_cutoff():
    from b12x.gemm import bf16_gemv
    from b12x.gemm.bf16_gemv._tuning import _tc_eligible
    from b12x.preparation import PreparationSession, PreparedCall

    torch.manual_seed(1)
    w = torch.randn((1024, 16), dtype=torch.bfloat16, device="cuda") * 0.5
    # Eligible up through 96 rows (tokens=1..8 x 12 Q heads), excluded above 96.
    x_ok = torch.randn((96, 16), dtype=torch.bfloat16, device="cuda") * 0.5
    out_ok = torch.empty((96, 1024), dtype=torch.bfloat16, device="cuda")
    x_over = torch.randn((192, 16), dtype=torch.bfloat16, device="cuda") * 0.5
    out_over = torch.empty((192, 1024), dtype=torch.bfloat16, device="cuda")
    assert _tc_eligible(bf16_gemv.query_from_call(x_ok, w, out=out_ok))
    assert not _tc_eligible(bf16_gemv.query_from_call(x_over, w, out=out_over))

    # Biased split-K TC GEMV
    x2 = torch.randn((4, 1024), dtype=torch.bfloat16, device="cuda") * 0.2
    w2 = torch.randn((256, 1024), dtype=torch.bfloat16, device="cuda") * 0.2
    b2 = torch.randn((256,), dtype=torch.bfloat16, device="cuda") * 0.1
    out2 = torch.empty((4, 256), dtype=torch.bfloat16, device="cuda")

    with PreparationSession(device="cuda", autotune=False, compile_workers=2) as session:
        p1 = bf16_gemv.plan(
            bf16_gemv.query_from_call(x_ok, w, out=out_ok),
            override=bf16_gemv.GemvConfig(backend="tc", split_k=1),
        )
        p2 = bf16_gemv.plan(
            bf16_gemv.query_from_call(x2, w2, bias=b2, out=out2),
            override=bf16_gemv.GemvConfig(backend="tc", split_k=2),
        )
        session.prepare((
            p1.request(name="small_k16", prepare_call=lambda st: PreparedCall(run=lambda: st.run(x_ok, w, out=out_ok))),
            p2.request(name="tc_bias", prepare_call=lambda st: PreparedCall(run=lambda: st.run(x2, w2, out=out2, bias=b2))),
        ))
        bf16_gemv.mm(x_ok, w, plan=p1, out=out_ok)
        bf16_gemv.mm(x2, w2, plan=p2, bias=b2, out=out2)

    ref1 = (x_ok.float() @ w.float().T).to(torch.bfloat16)
    ref2 = (x2.float() @ w2.float().T + b2.float()).to(torch.bfloat16)
    assert (out_ok.float() - ref1.float()).abs().max().item() < 5e-2
    assert (out2.float() - ref2.float()).abs().max().item() < 5e-2


def test_relative_prefill_gqa6_small_tp4_and_packed_batch():
    from b12x.attention import relative_prefill
    from b12x.attention.relative_prefill._preparation import scratch_specs
    from b12x.preparation import PreparationSession, PreparedCall

    torch.manual_seed(11)
    heads, kv_heads, dim, page_size, rel_extent = 12, 2, 128, 128, 1024
    scale = dim ** -0.5
    seq = 512
    q = torch.randn((seq, heads, dim), dtype=torch.bfloat16, device="cuda") * 0.25
    k_fp8 = (torch.randn((seq, kv_heads, dim), dtype=torch.bfloat16, device="cuda") * 0.25).to(torch.float8_e4m3fn)
    v_fp8 = (torch.randn((seq, kv_heads, dim), dtype=torch.bfloat16, device="cuda") * 0.25).to(torch.float8_e4m3fn)
    k_pages = k_fp8.view(seq // page_size, page_size, kv_heads, dim).contiguous()
    v_pages = v_fp8.view(seq // page_size, page_size, kv_heads, dim).contiguous()
    bias = torch.randn((seq, heads, rel_extent), dtype=torch.bfloat16, device="cuda") * 0.05
    gate = torch.randn((seq, heads, dim), dtype=torch.bfloat16, device="cuda") * 0.25
    sink = torch.randn((seq, heads), dtype=torch.bfloat16, device="cuda") * 0.1

    batch = 32
    cu = torch.full((batch + 1,), seq, dtype=torch.int32, device="cuda")
    cu[0] = 0
    lengths = torch.zeros((batch,), dtype=torch.int32, device="cuda")
    lengths[0] = seq
    pt = torch.arange(seq // page_size, dtype=torch.int32, device="cuda").view(1, -1).expand(batch, -1).contiguous()
    out = torch.full_like(q, 7.0)

    with PreparationSession(device="cuda", autotune=False, compile_workers=2) as session:
        plan = relative_prefill.plan(
            relative_prefill.Caps(
                device="cuda", num_q_heads=heads, num_kv_heads=kv_heads, head_dim=dim,
                page_size=page_size, rel_extent=rel_extent, max_batch=batch, max_total_q=seq, window_left=-1,
            )
        )

        def _prep(state):
            sc = [torch.empty(s.shape, dtype=s.dtype, device=s.device) for s in scratch_specs(state.query, state.config, q.device)]
            b = state.bind(plan=plan, scratch=sc, q=q, k_cache=k_pages, v_cache=v_pages, page_table=pt,
                           lengths=lengths, cu_seqlens_q=cu, bias=bias, gate=gate, sink=sink, gated=out, softmax_scale=scale)
            return PreparedCall(run=lambda: state.run(b), output=out, owners=(*sc, b))

        session.prepare((plan.request(name="gqa6_prefill", prepare_call=_prep),))
        sc = [torch.empty(s.shape, dtype=s.dtype, device=s.device) for s in plan.scratch_specs()]
        b = relative_prefill.bind(plan, scratch=sc, q=q, k_cache=k_pages, v_cache=v_pages, page_table=pt,
                                  lengths=lengths, cu_seqlens_q=cu, bias=bias, gate=gate, sink=sink, gated=out, softmax_scale=scale)
        relative_prefill.run(b)
        torch.cuda.synchronize()

    ref = _reference_relative_attention(q, k_fp8, v_fp8, bias, gate, sink, window_left=-1)
    assert (out.float() - ref.float()).abs().max().item() < 2e-2


def test_relative_prefill_gqa6_causal_invariance():
    from b12x.attention import relative_prefill
    from b12x.attention.relative_prefill._preparation import scratch_specs
    from b12x.preparation import PreparationSession, PreparedCall

    torch.manual_seed(17)
    heads, kv_heads, dim, page_size, rel_extent, max_len = 12, 2, 128, 128, 1024, 128
    scale = dim ** -0.5
    q_full = torch.randn((max_len, heads, dim), dtype=torch.bfloat16, device="cuda") * 0.25
    k_full = (torch.randn((max_len, kv_heads, dim), dtype=torch.bfloat16, device="cuda") * 0.25).to(torch.float8_e4m3fn)
    v_full = (torch.randn((max_len, kv_heads, dim), dtype=torch.bfloat16, device="cuda") * 0.25).to(torch.float8_e4m3fn)
    bias_full = torch.randn((max_len, heads, rel_extent), dtype=torch.bfloat16, device="cuda") * 1.5
    gate_full = torch.randn((max_len, heads, dim), dtype=torch.bfloat16, device="cuda") * 0.25
    sink_full = torch.randn((max_len, heads), dtype=torch.bfloat16, device="cuda") * 0.1

    k_cache = torch.zeros((2, page_size, kv_heads, dim), dtype=torch.float8_e4m3fn, device="cuda")
    v_cache = torch.zeros((2, page_size, kv_heads, dim), dtype=torch.float8_e4m3fn, device="cuda")
    pt = torch.tensor([[0, 1]], dtype=torch.int32, device="cuda")
    q_buf, b_buf, g_buf, s_buf, o_buf = (
        torch.zeros_like(q_full), torch.zeros_like(bias_full), torch.zeros_like(gate_full),
        torch.zeros_like(sink_full), torch.zeros_like(q_full),
    )
    cu = torch.tensor([0, max_len], dtype=torch.int32, device="cuda")
    ln = torch.tensor([max_len], dtype=torch.int32, device="cuda")

    with PreparationSession(device="cuda", autotune=False, compile_workers=2) as session:
        plan = relative_prefill.plan(
            relative_prefill.Caps(
                device="cuda", num_q_heads=heads, num_kv_heads=kv_heads, head_dim=dim,
                page_size=page_size, rel_extent=rel_extent, max_batch=1, max_total_q=max_len, window_left=-1,
            )
        )

        def _prep(st):
            sc = [torch.empty(s.shape, dtype=s.dtype, device=s.device) for s in scratch_specs(st.query, st.config, q_buf.device)]
            bd = st.bind(plan=plan, scratch=sc, q=q_buf, k_cache=k_cache, v_cache=v_cache, page_table=pt,
                         lengths=ln, cu_seqlens_q=cu, bias=b_buf, gate=g_buf, sink=s_buf, gated=o_buf, softmax_scale=scale)
            return PreparedCall(run=lambda: st.run(bd), output=o_buf, owners=(*sc, bd))

        session.prepare((plan.request(name="causal_gqa6", prepare_call=_prep),))
        sc = [torch.empty(s.shape, dtype=s.dtype, device=s.device) for s in plan.scratch_specs()]
        bd = relative_prefill.bind(plan, scratch=sc, q=q_buf, k_cache=k_cache, v_cache=v_cache, page_table=pt,
                                   lengths=ln, cu_seqlens_q=cu, bias=b_buf, gate=g_buf, sink=s_buf, gated=o_buf, softmax_scale=scale)
        outputs = {}
        for seq_len in (63, 64, 79, 80, 111, 112, 127, 128):
            q_buf.zero_(); q_buf[:seq_len] = q_full[:seq_len]
            b_buf.zero_(); b_buf[:seq_len] = bias_full[:seq_len]
            g_buf.zero_(); g_buf[:seq_len] = gate_full[:seq_len]
            s_buf.zero_(); s_buf[:seq_len] = sink_full[:seq_len]
            k_cache.zero_(); k_cache[0, :seq_len] = k_full[:seq_len]
            v_cache.zero_(); v_cache[0, :seq_len] = v_full[:seq_len]
            cu[1] = seq_len; ln[0] = seq_len; o_buf.zero_()
            relative_prefill.run(bd)
            outputs[seq_len] = o_buf[:seq_len].clone()

    for s_len, l_len in ((63, 64), (79, 80), (111, 112), (127, 128)):
        assert torch.equal(outputs[s_len], outputs[l_len][:s_len])


def test_relative_decode_verify_gqa6_write_staged_false_and_graph_replay():
    """Verify local ring=1152 verify with write_staged=False (zero staged allocation) + CUDA graph replay."""
    from b12x.attention import relative_decode
    from b12x.attention.relative_decode._preparation import scratch_specs
    from b12x.preparation import PreparationSession, PreparedCall

    torch.manual_seed(23)
    heads, kv_heads, dim, ring, window, rel_extent = 12, 2, 128, 1152, 1024, 1024
    B, W = 2, 8
    T = B * W
    scale = dim ** -0.5

    k_ring = (torch.randn((4, ring, kv_heads, dim), dtype=torch.bfloat16, device="cuda") * 0.25).to(torch.float8_e4m3fn)
    v_ring = (torch.randn((4, ring, kv_heads, dim), dtype=torch.bfloat16, device="cuda") * 0.25).to(torch.float8_e4m3fn)
    k_ring_orig = k_ring.clone()
    v_ring_orig = v_ring.clone()

    q = torch.randn((T, heads, dim), dtype=torch.bfloat16, device="cuda") * 0.25
    nk = torch.randn((T, kv_heads, dim), dtype=torch.bfloat16, device="cuda") * 0.25
    nv = torch.randn((T, kv_heads, dim), dtype=torch.bfloat16, device="cuda") * 0.25
    bias = torch.randn((T, heads, rel_extent), dtype=torch.bfloat16, device="cuda") * 0.05
    gate = torch.randn((T, heads, dim), dtype=torch.bfloat16, device="cuda") * 0.25
    sink = torch.randn((T, heads), dtype=torch.bfloat16, device="cuda") * 0.1
    out = torch.full_like(q, 9.0)
    state_rows = torch.tensor([1, 2], dtype=torch.int64, device="cuda")
    starts = torch.tensor([1300, 1500], dtype=torch.int64, device="cuda")
    cu = torch.tensor([0, 8, 8], dtype=torch.int32, device="cuda")  # req 1 inactive -> padded suffix must be 0

    with PreparationSession(device="cuda", autotune=False, compile_workers=2) as session:
        plan = relative_decode.plan(
            relative_decode.Caps(
                device="cuda", num_q_heads=heads, num_kv_heads=kv_heads, head_dim=dim,
                is_window=True, commit_ring=False, write_staged=False,
                page_or_window=ring, window_left=window - 1, rel_extent=rel_extent,
                max_batch=B, max_q_per_req=W, max_total_q=T,
            )
        )

        def _prep(st):
            sc = [torch.empty(s.shape, dtype=s.dtype, device=s.device) for s in scratch_specs(st.query, st.config, q.device)]
            bd = st.bind(
                plan=plan, scratch=sc, q=q, new_k=nk, new_v=nv, k_cache=k_ring, v_cache=v_ring,
                state_rows=state_rows, starts=starts, cu_seqlens_q=cu, bias=bias, gate=gate,
                sink=sink, gated=out, softmax_scale=scale,
            )
            return PreparedCall(run=lambda: st.run(bd), output=out, owners=(*sc, bd))

        session.prepare((plan.request(name="verify_nowrite", prepare_call=_prep),))
        sc = [torch.empty(s.shape, dtype=s.dtype, device=s.device) for s in plan.scratch_specs()]
        bd = relative_decode.bind(
            plan, scratch=sc, q=q, new_k=nk, new_v=nv, k_cache=k_ring, v_cache=v_ring,
            state_rows=state_rows, starts=starts, cu_seqlens_q=cu, bias=bias, gate=gate,
            sink=sink, gated=out, softmax_scale=scale,
        )
        # Warm & capture CUDA graph, then replay with modified runtime metadata
        relative_decode.run(bd)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            relative_decode.run(bd)
        out.fill_(9.0)
        graph.replay()
        torch.cuda.synchronize()

        # Verify committed ring untouched, padded rows zeroed, active req 0 matches FP32 reference
        assert torch.equal(k_ring, k_ring_orig)
        assert torch.equal(v_ring, v_ring_orig)
        assert (out[8:] == 0).all()

        start0 = int(starts[0].item())
        hist_pos = list(range(start0 - (window - 1), start0))
        k_hist = k_ring[1, [p % ring for p in hist_pos]]
        v_hist = v_ring[1, [p % ring for p in hist_pos]]
        k_all = torch.cat([k_hist, nk[:8].to(torch.float8_e4m3fn)], dim=0)
        v_all = torch.cat([v_hist, nv[:8].to(torch.float8_e4m3fn)], dim=0)
        ref0 = _reference_relative_attention(
            q[:8], k_all, v_all, bias[:8], gate[:8], sink[:8], window_left=window - 1, start=len(hist_pos)
        )
        assert (out[:8].float() - ref0.float()).abs().max().item() < 2e-2

        # Mutate state_rows, starts, cu_seqlens_q and replay SAME captured graph (no recompile)
        state_rows.copy_(torch.tensor([3, 1], dtype=torch.int64, device="cuda"))
        starts.copy_(torch.tensor([1150, 200], dtype=torch.int64, device="cuda"))
        cu.copy_(torch.tensor([0, 5, 8], dtype=torch.int32, device="cuda"))
        graph.replay()
        torch.cuda.synchronize()
        assert (out[8:] == 0).all()
        s_new = 1150
        hp2 = list(range(s_new - (window - 1), s_new))
        k_all2 = torch.cat([k_ring[3, [p % ring for p in hp2]], nk[:5].to(torch.float8_e4m3fn)], dim=0)
        v_all2 = torch.cat([v_ring[3, [p % ring for p in hp2]], nv[:5].to(torch.float8_e4m3fn)], dim=0)
        ref2 = _reference_relative_attention(
            q[:5], k_all2, v_all2, bias[:5], gate[:5], sink[:5], window_left=window - 1, start=len(hp2)
        )
        assert (out[:5].float() - ref2.float()).abs().max().item() < 2e-2


def test_int64_large_page_pool_and_strided_ring_over_2gib():
    """64-bit Int64 addressing safety: verify > 2^31 byte offsets on both paged global and strided local rings."""
    from b12x.attention import relative_decode, relative_prefill
    from b12x.attention.relative_decode._preparation import scratch_specs as dec_sc
    from b12x.attention.relative_prefill._preparation import scratch_specs as pre_sc
    from b12x.preparation import PreparationSession, PreparedCall

    heads, kv_heads, dim, page_size, rel_extent, ring, window = 12, 2, 128, 128, 1024, 1152, 1024
    scale = dim ** -0.5

    # Part A: Global paged pool > 2^31 bytes (page 68000 -> 2,228,224,000 B)
    num_pages, p_read, p_write = 70000, 68000, 68001
    k_pool = torch.zeros((num_pages, page_size, kv_heads, dim), dtype=torch.float8_e4m3fn, device="cuda")
    v_pool = torch.zeros((num_pages, page_size, kv_heads, dim), dtype=torch.float8_e4m3fn, device="cuda")
    torch.manual_seed(42)
    k_data = (torch.randn((page_size, kv_heads, dim), dtype=torch.bfloat16, device="cuda") * 0.25).to(torch.float8_e4m3fn)
    v_data = (torch.randn((page_size, kv_heads, dim), dtype=torch.bfloat16, device="cuda") * 0.25).to(torch.float8_e4m3fn)
    k_pool[p_read].copy_(k_data)
    v_pool[p_read].copy_(v_data)

    q = torch.randn((page_size, heads, dim), dtype=torch.bfloat16, device="cuda") * 0.25
    bias = torch.randn((page_size, heads, rel_extent), dtype=torch.bfloat16, device="cuda") * 0.05
    gate = torch.randn((page_size, heads, dim), dtype=torch.bfloat16, device="cuda") * 0.25
    sink = torch.randn((page_size, heads), dtype=torch.bfloat16, device="cuda") * 0.1
    out = torch.zeros_like(q)
    pt_pre = torch.tensor([[p_read]], dtype=torch.int32, device="cuda")
    cu_pre = torch.tensor([0, page_size], dtype=torch.int32, device="cuda")
    len_pre = torch.tensor([page_size], dtype=torch.int32, device="cuda")

    qd = torch.randn((1, heads, dim), dtype=torch.bfloat16, device="cuda") * 0.25
    nk = torch.randn((1, kv_heads, dim), dtype=torch.bfloat16, device="cuda") * 0.25
    nv = torch.randn((1, kv_heads, dim), dtype=torch.bfloat16, device="cuda") * 0.25
    bias_d = torch.randn((1, heads, rel_extent), dtype=torch.bfloat16, device="cuda") * 0.05
    gate_d = torch.randn((1, heads, dim), dtype=torch.bfloat16, device="cuda") * 0.25
    sink_d = torch.randn((1, heads), dtype=torch.bfloat16, device="cuda") * 0.1
    out_d = torch.zeros_like(qd)
    pt_dec = torch.tensor([[p_read, p_write]], dtype=torch.int32, device="cuda")
    starts_d = torch.tensor([page_size], dtype=torch.int64, device="cuda")
    cu_d = torch.tensor([0, 1], dtype=torch.int32, device="cuda")

    with PreparationSession(device="cuda", autotune=False, compile_workers=2) as session:
        pp = relative_prefill.plan(relative_prefill.Caps(
            device="cuda", num_q_heads=heads, num_kv_heads=kv_heads, head_dim=dim,
            page_size=page_size, rel_extent=rel_extent, max_batch=1, max_total_q=page_size, window_left=-1,
        ))
        dp = relative_decode.plan(relative_decode.Caps(
            device="cuda", num_q_heads=heads, num_kv_heads=kv_heads, head_dim=dim,
            is_window=False, commit_ring=False, page_or_window=page_size, window_left=-1,
            rel_extent=rel_extent, max_batch=1, max_q_per_req=1, max_total_q=1,
        ))

        def _pp(st):
            sc = [torch.empty(s.shape, dtype=s.dtype, device=s.device) for s in pre_sc(st.query, st.config, q.device)]
            bd = st.bind(plan=pp, scratch=sc, q=q, k_cache=k_pool, v_cache=v_pool, page_table=pt_pre,
                         lengths=len_pre, cu_seqlens_q=cu_pre, bias=bias, gate=gate, sink=sink, gated=out, softmax_scale=scale)
            return PreparedCall(run=lambda: st.run(bd), output=out, owners=(*sc, bd))

        def _dp(st):
            sc = [torch.empty(s.shape, dtype=s.dtype, device=s.device) for s in dec_sc(st.query, st.config, qd.device)]
            bd = st.bind(plan=dp, scratch=sc, q=qd, new_k=nk, new_v=nv, k_cache=k_pool, v_cache=v_pool,
                         page_table=pt_dec, starts=starts_d, cu_seqlens_q=cu_d, bias=bias_d, gate=gate_d,
                         sink=sink_d, gated=out_d, softmax_scale=scale)
            return PreparedCall(run=lambda: st.run(bd), output=out_d, owners=(*sc, bd))

        session.prepare((pp.request(name="pp64", prepare_call=_pp), dp.request(name="dp64", prepare_call=_dp)))
        p_sc = [torch.empty(s.shape, dtype=s.dtype, device=s.device) for s in pp.scratch_specs()]
        d_sc = [torch.empty(s.shape, dtype=s.dtype, device=s.device) for s in dp.scratch_specs()]
        relative_prefill.run(relative_prefill.bind(
            pp, scratch=p_sc, q=q, k_cache=k_pool, v_cache=v_pool, page_table=pt_pre,
            lengths=len_pre, cu_seqlens_q=cu_pre, bias=bias, gate=gate, sink=sink, gated=out, softmax_scale=scale,
        ))
        relative_decode.run(relative_decode.bind(
            dp, scratch=d_sc, q=qd, new_k=nk, new_v=nv, k_cache=k_pool, v_cache=v_pool,
            page_table=pt_dec, starts=starts_d, cu_seqlens_q=cu_d, bias=bias_d, gate=gate_d,
            sink=sink_d, gated=out_d, softmax_scale=scale,
        ))
        torch.cuda.synchronize()

    ref_pre = _reference_relative_attention(q, k_data, v_data, bias, gate, sink, window_left=-1)
    assert (out.float() - ref_pre.float()).abs().max().item() < 2e-2
    k_all_d = torch.cat([k_data, nk.to(torch.float8_e4m3fn)], dim=0)
    v_all_d = torch.cat([v_data, nv.to(torch.float8_e4m3fn)], dim=0)
    ref_dec = _reference_relative_attention(qd, k_all_d, v_all_d, bias_d, gate_d, sink_d, window_left=-1, start=page_size)
    assert (out_d.float() - ref_dec.float()).abs().max().item() < 2e-2
    assert torch.equal(k_pool[p_write, 0].view(torch.uint8), nk[0].to(torch.float8_e4m3fn).view(torch.uint8))
    assert torch.equal(v_pool[p_write, 0].view(torch.uint8), nv[0].to(torch.float8_e4m3fn).view(torch.uint8))
    del k_pool, v_pool
    torch.cuda.empty_cache()

    # Part B: Strided local continuation ring > 2^31 bytes (state_row 125 * 26 MiB = 3.41 GB > 2^31)
    row_bytes, nrows, sr, start_r = 26 * 1024 * 1024, 130, 125, 1500
    backing = torch.zeros((nrows, row_bytes), dtype=torch.uint8, device="cuda")
    k_off, v_off = 4096, 4096 + ring * kv_heads * dim
    k_ring = backing[:, k_off : k_off + ring * kv_heads * dim].view(torch.float8_e4m3fn).as_strided(
        (nrows, ring, kv_heads, dim), (row_bytes, kv_heads * dim, dim, 1)
    )
    v_ring = backing[:, v_off : v_off + ring * kv_heads * dim].view(torch.float8_e4m3fn).as_strided(
        (nrows, ring, kv_heads, dim), (row_bytes, kv_heads * dim, dim, 1)
    )
    k_ring[sr].copy_((torch.randn((ring, kv_heads, dim), dtype=torch.bfloat16, device="cuda") * 0.25).to(torch.float8_e4m3fn))
    v_ring[sr].copy_((torch.randn((ring, kv_heads, dim), dtype=torch.bfloat16, device="cuda") * 0.25).to(torch.float8_e4m3fn))
    out_r = torch.zeros_like(qd)
    sr_t = torch.tensor([sr], dtype=torch.int64, device="cuda")
    st_t = torch.tensor([start_r], dtype=torch.int64, device="cuda")

    with PreparationSession(device="cuda", autotune=False, compile_workers=2) as session:
        rp = relative_decode.plan(relative_decode.Caps(
            device="cuda", num_q_heads=heads, num_kv_heads=kv_heads, head_dim=dim,
            is_window=True, commit_ring=True, page_or_window=ring, window_left=window - 1,
            rel_extent=rel_extent, max_batch=1, max_q_per_req=1, max_total_q=1,
        ))

        def _rp(st):
            sc = [torch.empty(s.shape, dtype=s.dtype, device=s.device) for s in dec_sc(st.query, st.config, qd.device)]
            bd = st.bind(plan=rp, scratch=sc, q=qd, new_k=nk, new_v=nv, k_cache=k_ring, v_cache=v_ring,
                         state_rows=sr_t, starts=st_t, cu_seqlens_q=cu_d, bias=bias_d, gate=gate_d,
                         sink=sink_d, gated=out_r, softmax_scale=scale)
            return PreparedCall(run=lambda: st.run(bd), output=out_r, owners=(*sc, bd))

        session.prepare((rp.request(name="ring64", prepare_call=_rp),))
        r_sc = [torch.empty(s.shape, dtype=s.dtype, device=s.device) for s in rp.scratch_specs()]
        relative_decode.run(relative_decode.bind(
            rp, scratch=r_sc, q=qd, new_k=nk, new_v=nv, k_cache=k_ring, v_cache=v_ring,
            state_rows=sr_t, starts=st_t, cu_seqlens_q=cu_d, bias=bias_d, gate=gate_d,
            sink=sink_d, gated=out_r, softmax_scale=scale,
        ))
        torch.cuda.synchronize()

    assert torch.equal(k_ring[sr, start_r % ring].view(torch.uint8), nk[0].to(torch.float8_e4m3fn).view(torch.uint8))
    assert torch.equal(v_ring[sr, start_r % ring].view(torch.uint8), nv[0].to(torch.float8_e4m3fn).view(torch.uint8))
    pos_list = list(range(start_r - (window - 1), start_r + 1))
    k_win = k_ring[sr, [p % ring for p in pos_list]]
    v_win = v_ring[sr, [p % ring for p in pos_list]]
    ref_r = _reference_relative_attention(
        qd, k_win, v_win, bias_d, gate_d, sink_d, window_left=window - 1, start=len(pos_list) - 1
    )
    assert (out_r.float() - ref_r.float()).abs().max().item() < 2e-2
