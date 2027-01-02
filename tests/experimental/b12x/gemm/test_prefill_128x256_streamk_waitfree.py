# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Wait-free non-cooperative Prefill128x256 Stream-K contract and SM-starvation tests."""

import ast
import time
from pathlib import Path

import pytest
import torch

from b12x._lib.dense_gemm._prefill_128x256 import (
    STREAMK_LOCKS_BYTES,
    STREAMK_MAX_PARTIAL_SLOTS,
    STREAMK_SLOT_BYTES,
    split_streamk_workspace,
    streamk_bytes_for_slots,
    streamk_partial_slots,
    streamk_rem_tiles,
    streamk_required_bytes,
)

REPO = Path(__file__).resolve().parents[4]
PREFILL_128X256_PATH = (
    REPO / "flashinfer/experimental/b12x/_lib/dense_gemm/_prefill_128x256.py"
)


def _simulate_slot_assignment(
    sk_tiles: int,
    grid_x: int,
    k_tiles: int,
) -> tuple[int, dict[int, list[tuple[int, int]]]]:
    """Mirror the device work partition and partial-slot index arithmetic."""
    k_pair_cnt = k_tiles // 2
    total_sk_units = sk_tiles * k_pair_cnt
    active_sk_ctas = min(grid_x, total_sk_units)
    sk_base = total_sk_units // grid_x
    sk_extra = total_sk_units - sk_base * grid_x
    sk_big_units = sk_extra * (sk_base + 1)
    safe_sk_base = max(sk_base, 1)

    aligned_c = (
        grid_x // sk_tiles
        if grid_x >= 2 * sk_tiles
        and grid_x % sk_tiles == 0
        and k_pair_cnt >= (grid_x // sk_tiles)
        else 0
    )

    def _owner_bid(u: int) -> int:
        if u < sk_big_units:
            return u // (sk_base + 1)
        return sk_extra + (u - sk_big_units) // safe_sk_base

    slot_to_writers: dict[int, list[tuple[int, int]]] = {}
    max_slot = -1
    for bid in range(grid_x):
        if aligned_c > 0:
            a_slot, a_peer = divmod(bid, aligned_c)
            p_base, p_extra = divmod(k_pair_cnt, aligned_c)
            if a_peer < p_extra:
                off = a_peer * (p_base + 1)
                cnt = p_base + 1
            else:
                off = p_extra * (p_base + 1) + (a_peer - p_extra) * p_base
                cnt = p_base
            u_start = a_slot * k_pair_cnt + off
            u_end = u_start + cnt
        elif bid < sk_extra:
            u_start = bid * (sk_base + 1)
            u_end = u_start + (sk_base + 1)
        else:
            u_start = sk_big_units + (bid - sk_extra) * sk_base
            u_end = u_start + sk_base
        work_end = u_end
        while work_end > u_start:
            sk_slot = (work_end - 1) // k_pair_cnt
            tile_u_start = sk_slot * k_pair_cnt
            tile_u_end = tile_u_start + k_pair_cnt
            seg_u_start = max(u_start, tile_u_start)
            is_first = seg_u_start == tile_u_start
            is_last = work_end == tile_u_end
            work_end = seg_u_start
            if is_first and is_last:
                continue
            if aligned_c > 0:
                first_bid = sk_slot * aligned_c
                last_bid = first_bid + aligned_c - 1
            else:
                first_bid = _owner_bid(tile_u_start)
                last_bid = _owner_bid(tile_u_end - 1)
            assert first_bid < last_bid < active_sk_ctas
            assert first_bid <= bid <= last_bid
            last_slot_offset = sk_slot if sk_tiles < active_sk_ctas else first_bid
            last_slot = (active_sk_ctas - 1) + last_slot_offset
            my_slot = last_slot if bid == last_bid else bid
            slot_to_writers.setdefault(my_slot, []).append((sk_slot, bid))
            max_slot = max(max_slot, my_slot)
    return max_slot, slot_to_writers


@pytest.mark.cpu_only
def test_streamk_partial_slots_disjoint_and_monotone_under_grid_clamping() -> None:
    """Every (sk_slot, bid) partial segment maps to a unique disjoint slot <= budget across clamped grids."""
    for sm_count in (2, 16, 48, 110, 170, 188):
        candidate_sk_tiles = sorted(
            {
                t
                for t in (
                    1,
                    2,
                    3,
                    7,
                    16,
                    sm_count // 2,
                    sm_count - 1,
                    sm_count + 1,
                    sm_count + 16,
                    min(sm_count + 64, 252),
                )
                if 1 <= t <= 252
            }
        )
        for sk_tiles in candidate_sk_tiles:
            for k_tiles in (8, 10, 16, 80):
                budget = streamk_partial_slots(sk_tiles, sm_count, k_tiles)
                assert budget > 0
                assert budget <= 2 * (sm_count - 1)
                for grid_x in sorted(
                    {g for g in (1, 2, 7, 16, 40, 48, 110, sm_count) if g <= sm_count}
                ):
                    clamped_budget = streamk_partial_slots(sk_tiles, grid_x, k_tiles)
                    assert clamped_budget <= budget
                    max_slot, writers = _simulate_slot_assignment(
                        sk_tiles, grid_x, k_tiles
                    )
                    if grid_x == 1:
                        assert writers == {}
                        continue
                    assert max_slot < clamped_budget <= budget
                    for slot, pairs in writers.items():
                        assert len(pairs) == 1, (
                            f"slot collision at sm={sm_count} grid={grid_x} "
                            f"sk_tiles={sk_tiles} k_tiles={k_tiles}: slot={slot} pairs={pairs}"
                        )

    # Verify workspace carving and bounds for representative SM121 (48) and SM120 (188) shapes.
    for sm_count, m, n, k, max_mib in (
        (48, 4096, 6656, 4096, 12.0),
        (188, 3072, 1792, 5120, 48.0),
        (188, 128, 512, 512, 2.0),
    ):
        rem = streamk_rem_tiles(m, n, 1, k, sm_count)
        assert rem > 0
        slots = streamk_partial_slots(rem, sm_count, k // 64)
        req = streamk_required_bytes(m, n, 1, k, sm_count)
        assert req == slots * STREAMK_SLOT_BYTES + STREAMK_LOCKS_BYTES
        assert req <= max_mib * 1024 * 1024
        ws = torch.empty(req, dtype=torch.uint8)
        sk_p, sk_l, carved = split_streamk_workspace(ws, slots)
        assert sk_p is not None and sk_l is not None and carved == slots
        assert sk_l.data_ptr() == sk_p.data_ptr() + slots * STREAMK_SLOT_BYTES


@pytest.mark.cpu_only
def test_prefill_128x256_has_no_cooperative_launch_or_spin_wait() -> None:
    """_prefill_128x256.py must not launch cooperative=True or call spin_wait_global_*."""
    tree = ast.parse(
        PREFILL_128X256_PATH.read_text(encoding="utf-8"),
        filename=str(PREFILL_128X256_PATH),
    )
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if (
                    kw.arg == "cooperative"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is True
                ):
                    pytest.fail(
                        f"unexpected cooperative=True launch at line {node.lineno}"
                    )
            fn = node.func
            name = (
                fn.id
                if isinstance(fn, ast.Name)
                else fn.attr
                if isinstance(fn, ast.Attribute)
                else None
            )
            if name is not None and (
                name.startswith("spin_wait_global_")
                or name.startswith("_spin_wait_global_")
            ):
                pytest.fail(f"unexpected {name} call at line {node.lineno}")


def _compile_side_stream_sync_probes(device: torch.device):
    """Compile minimal 1-block waiter/signaler and multi-SM holder kernels with bounded safety timeout."""
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32, Int64
    from cutlass._mlir.dialects import llvm
    from cutlass.cutlass_dsl import T, dsl_user_op

    @dsl_user_op
    def _globaltimer(*, loc=None, ip=None) -> Int64:
        return Int64(
            llvm.inline_asm(
                T.i64(),
                [],
                "mov.u64 $0, %globaltimer;",
                "=l",
                has_side_effects=True,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _nanosleep_1us(*, loc=None, ip=None) -> None:
        llvm.inline_asm(
            None,
            [],
            "nanosleep.u32 1000;",
            "",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _ld_relaxed_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
        return Int32(
            llvm.inline_asm(
                T.i32(),
                [Int64(addr).ir_value(loc=loc, ip=ip)],
                "ld.relaxed.gpu.global.s32 $0, [$1];",
                "=r,l",
                has_side_effects=True,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def _st_release_i32(addr: Int64, val: Int32, *, loc=None, ip=None) -> None:
        llvm.inline_asm(
            None,
            [Int64(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
            "st.release.gpu.global.s32 [$0], $1;",
            "l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def _atom_add_i32(addr: Int64, val: Int32, *, loc=None, ip=None) -> Int32:
        return Int32(
            llvm.inline_asm(
                T.i32(),
                [
                    Int64(addr).ir_value(loc=loc, ip=ip),
                    Int32(val).ir_value(loc=loc, ip=ip),
                ],
                "atom.acq_rel.gpu.global.add.s32 $0, [$1], $2;",
                "=r,l,r",
                has_side_effects=True,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @cute.struct
    class _HoldSmem:
        pad: cute.struct.MemRange[cutlass.Int32, 16384]  # 64 KiB -> 1 CTA/SM max

    @cute.kernel
    def _wait_kernel(
        ready_addr: Int64,
        flag_addr: Int64,
        timeout_addr: Int64,
        max_ns: Int64,
    ):
        smem = cutlass.utils.SmemAllocator()
        _hold = smem.allocate(_HoldSmem)
        tidx, _, _ = cute.arch.thread_idx()
        if tidx == Int32(0):
            _atom_add_i32(ready_addr, Int32(1))
            t0 = _globaltimer()
            done = Int32(0)
            while done == Int32(0):
                if _ld_relaxed_i32(flag_addr) != Int32(0):
                    done = Int32(1)
                elif (_globaltimer() - t0) > max_ns:
                    _atom_add_i32(timeout_addr, Int32(1))
                    done = Int32(1)
                else:
                    _nanosleep_1us()

    @cute.kernel
    def _signal_kernel(flag_addr: Int64):
        tidx, _, _ = cute.arch.thread_idx()
        if tidx == Int32(0):
            _st_release_i32(flag_addr, Int32(1))

    @cute.jit
    def _launch_wait(
        grid_x: Int32,
        ready_addr: Int64,
        flag_addr: Int64,
        timeout_addr: Int64,
        max_ns: Int64,
        stream: cuda.CUstream,
    ):
        _wait_kernel(ready_addr, flag_addr, timeout_addr, max_ns).launch(
            grid=[grid_x, 1, 1],
            block=[32, 1, 1],
            cluster=[1, 1, 1],
            smem=_HoldSmem.size_in_bytes(),
            stream=stream,
        )

    @cute.jit
    def _launch_signal(flag_addr: Int64, stream: cuda.CUstream):
        _signal_kernel(flag_addr).launch(
            grid=[1, 1, 1],
            block=[32, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
        )

    cu_s = cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)
    compiled_wait = cute.compile(
        _launch_wait, Int32(1), Int64(0), Int64(0), Int64(0), Int64(1), cu_s
    )
    compiled_signal = cute.compile(_launch_signal, Int64(0), cu_s)
    return compiled_wait, compiled_signal


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_prefill_128x256_streamk_no_side_stream_starvation() -> None:
    """Reproduces #1004 single-GPU starvation probe: Stream-K must never starve a concurrent peer signal kernel."""
    major, minor = torch.cuda.get_device_capability(0)
    if (major, minor) not in {(12, 0), (12, 1)}:
        pytest.skip(f"requires SM120/SM121, got SM{major}{minor}")

    import cuda.bindings.driver as cuda
    import cutlass
    from cutlass import Int32, Int64
    from b12x._lib.dense_gemm.compile import (
        _get_compiled_dense_gemm,
        _get_compiled_prefill_128x256_swiglu_quant,
    )
    from b12x._lib.dense_gemm.config import _DenseGemmPolicy
    from b12x._lib.utils.device import get_active_sm_count

    device = torch.device("cuda", torch.cuda.current_device())
    sm_count = get_active_sm_count(device)
    if sm_count < 4:
        pytest.skip(f"requires >= 4 SMs, got {sm_count}")

    compiled_wait, compiled_signal = _compile_side_stream_sync_probes(device)

    # Shape exercising Stream-K on both SM121 (48 SMs: 16 tiles, 1-wave, P=3) and SM120 (188 SMs: 16 tiles).
    m, n, k = 1024, 512, 1024
    n_half = 512
    torch.manual_seed(1004)
    a = torch.randint(0, 64, (m, k), dtype=torch.uint8, device=device)
    b_dense = torch.randint(0, 64, (n, k), dtype=torch.uint8, device=device)
    b_swiglu = torch.randint(0, 64, (2 * n_half, k), dtype=torch.uint8, device=device)
    sfa = torch.full((m * (k // 32),), 127, dtype=torch.uint8, device=device)
    sfb_dense = torch.full((n * (k // 32),), 127, dtype=torch.uint8, device=device)
    sfb_swiglu = torch.full(
        (2 * n_half * (k // 32),), 127, dtype=torch.uint8, device=device
    )
    c_dense = torch.empty((m, n, 1), dtype=torch.bfloat16, device=device)
    qv = torch.empty((m, n_half), dtype=torch.uint8, device=device)
    qsm = torch.empty((m * (n_half // 32),), dtype=torch.uint8, device=device)

    ws_dense = torch.empty(
        streamk_required_bytes(m, n, 1, k, sm_count, tile_m=128, tile_n=256),
        dtype=torch.uint8,
        device=device,
    )
    ws_swiglu = torch.empty(
        streamk_required_bytes(m, n_half, 1, k, sm_count, tile_n=128),
        dtype=torch.uint8,
        device=device,
    )

    policy = _DenseGemmPolicy(False, False, False, 1, False, False)
    api_dense = _get_compiled_dense_gemm(
        n=n,
        k=k,
        l=1,
        c_l=1,
        a_major="k",
        b_major="k",
        c_major="n",
        ab_dtype=cutlass.Float8E4M3FN,
        sf_dtype=cutlass.Float8E8M0FNU,
        c_dtype=cutlass.BFloat16,
        alpha_dtype=cutlass.Float32,
        sf_vec_size=32,
        mma_k=32,
        tile_k=64,
        mma_tiler_mn=(128, 256),
        cluster_shape_mn=(1, 1),
        sm_version=f"sm_{major}{minor}" if minor == 0 else "sm_120",
        policy=policy,
        sm_count=sm_count,
        load_path="tma",
        swap_ab=False,
        sfb_k_reuse=False,
        b_tile_major=False,
        prefill_streamk=True,
    )
    api_swiglu = _get_compiled_prefill_128x256_swiglu_quant(
        n_half=n_half, k=k, sm_count=sm_count, use_streamk=True
    )

    # Warmup & uncontended bit-exact baselines.
    api_dense(a, b_dense, sfa, sfb_dense, c_dense, streamk_workspace_gpu=ws_dense)
    api_swiglu(a, b_swiglu, sfa, sfb_swiglu, qv, qsm, streamk_workspace_gpu=ws_swiglu)
    torch.cuda.synchronize(device)
    dense_ref = c_dense.clone()
    qv_ref = qv.clone()
    qsm_ref = qsm.clone()

    s_wait = torch.cuda.Stream(device=device)
    s_comp = torch.cuda.Stream(device=device)
    s_sig = torch.cuda.Stream(device=device)
    ready = torch.zeros((1,), dtype=torch.int32, device=device)
    flag = torch.zeros((1,), dtype=torch.int32, device=device)
    timeouts = torch.zeros((1,), dtype=torch.int32, device=device)
    # 2.0 s wall-clock (%globaltimer nanoseconds) — instant on healthy
    # non-cooperative scheduling, trips cleanly instead of hanging forever if a
    # cooperative launch starves s_sig.
    max_ns = Int64(2_000_000_000)

    # Pre-warm both compiled probe modules so lazy cuModuleLoadData (which
    # synchronizes the CUDA context on first invocation) never runs while
    # compiled_wait is actively spinning on s_wait.
    compiled_signal(Int64(flag.data_ptr()), cuda.CUstream(s_sig.cuda_stream))
    torch.cuda.synchronize(device)
    compiled_wait(
        Int32(1),
        Int64(ready.data_ptr()),
        Int64(flag.data_ptr()),
        Int64(timeouts.data_ptr()),
        max_ns,
        cuda.CUstream(s_wait.cuda_stream),
    )
    torch.cuda.synchronize(device)
    assert int(ready.item()) == 1
    assert int(flag.item()) == 1
    assert int(timeouts.item()) == 0

    # Sanity check: s_wait and s_sig run concurrently without Stream-K in flight.
    ready.zero_()
    flag.zero_()
    timeouts.zero_()
    torch.cuda.synchronize(device)
    compiled_wait(
        Int32(1),
        Int64(ready.data_ptr()),
        Int64(flag.data_ptr()),
        Int64(timeouts.data_ptr()),
        max_ns,
        cuda.CUstream(s_wait.cuda_stream),
    )
    time.sleep(0.002)
    compiled_signal(Int64(flag.data_ptr()), cuda.CUstream(s_sig.cuda_stream))
    torch.cuda.synchronize(device)
    assert int(ready.item()) == 1
    assert int(flag.item()) == 1
    assert int(timeouts.item()) == 0

    # 1. Side-stream starvation probe (8/8 rounds for both dense & SwiGLU Stream-K):
    #    1-SM spinning waiter on s_wait + full-grid Stream-K on s_comp + peer signal on s_sig.
    for _round in range(8):
        for kind in ("dense", "swiglu"):
            ready.zero_()
            flag.zero_()
            timeouts.zero_()
            if kind == "dense":
                c_dense.fill_(float("nan"))
            else:
                qv.fill_(0xFF)
                qsm.fill_(0xFF)
            # Complete all default-stream setup before launching the spinning waiter
            # so no legacy default-stream ops serialize against non-default streams.
            torch.cuda.synchronize(device)

            t_start = time.perf_counter()
            compiled_wait(
                Int32(1),
                Int64(ready.data_ptr()),
                Int64(flag.data_ptr()),
                Int64(timeouts.data_ptr()),
                max_ns,
                cuda.CUstream(s_wait.cuda_stream),
            )
            time.sleep(0.002)
            # Launch Stream-K while s_wait holds 1 SM (64 KiB SMEM), then signal on s_sig.
            if kind == "dense":
                api_dense(
                    a,
                    b_dense,
                    sfa,
                    sfb_dense,
                    c_dense,
                    streamk_workspace_gpu=ws_dense,
                    stream_int=s_comp.cuda_stream,
                )
            else:
                api_swiglu(
                    a,
                    b_swiglu,
                    sfa,
                    sfb_swiglu,
                    qv,
                    qsm,
                    streamk_workspace_gpu=ws_swiglu,
                    stream_int=s_comp.cuda_stream,
                )
            time.sleep(0.002)
            compiled_signal(Int64(flag.data_ptr()), cuda.CUstream(s_sig.cuda_stream))
            torch.cuda.synchronize(device)
            elapsed_ms = (time.perf_counter() - t_start) * 1e3

            assert int(ready.item()) == 1
            assert int(timeouts.item()) == 0, (
                f"{kind} Stream-K starved concurrent side-stream signal kernel "
                f"(round={_round}, flag={int(flag.item())}, timeouts={int(timeouts.item())}, "
                f"elapsed_ms={elapsed_ms:.1f})"
            )
            if kind == "dense":
                assert torch.equal(c_dense, dense_ref)
            else:
                assert torch.equal(qv, qv_ref) and torch.equal(qsm, qsm_ref)

    # 2. Extreme (sm_count - 1)-SM hold probe: leave only 1 SM free while full-grid
    #    Stream-K completes bit-exact without self-deadlocking.
    for kind in ("dense", "swiglu"):
        ready.zero_()
        flag.zero_()
        timeouts.zero_()
        if kind == "dense":
            c_dense.fill_(float("nan"))
        else:
            qv.fill_(0xFF)
            qsm.fill_(0xFF)
        torch.cuda.synchronize(device)

        t_start = time.perf_counter()
        compiled_wait(
            Int32(sm_count - 1),
            Int64(ready.data_ptr()),
            Int64(flag.data_ptr()),
            Int64(timeouts.data_ptr()),
            max_ns,
            cuda.CUstream(s_wait.cuda_stream),
        )
        time.sleep(0.002)
        if kind == "dense":
            api_dense(
                a,
                b_dense,
                sfa,
                sfb_dense,
                c_dense,
                streamk_workspace_gpu=ws_dense,
                stream_int=s_comp.cuda_stream,
            )
        else:
            api_swiglu(
                a,
                b_swiglu,
                sfa,
                sfb_swiglu,
                qv,
                qsm,
                streamk_workspace_gpu=ws_swiglu,
                stream_int=s_comp.cuda_stream,
            )
        # Wait for Stream-K on s_comp to FINISH BEFORE releasing the (sm_count - 1) holder CTAs!
        s_comp.synchronize()
        compiled_signal(Int64(flag.data_ptr()), cuda.CUstream(s_sig.cuda_stream))
        torch.cuda.synchronize(device)
        elapsed_ms = (time.perf_counter() - t_start) * 1e3

        assert int(ready.item()) == sm_count - 1
        assert int(timeouts.item()) == 0, (
            f"{kind} Stream-K deadlocked when only 1 SM was free "
            f"(flag={int(flag.item())}, timeouts={int(timeouts.item())}, "
            f"elapsed_ms={elapsed_ms:.1f})"
        )
        if kind == "dense":
            assert torch.equal(c_dense, dense_ref)
        else:
            assert torch.equal(qv, qv_ref) and torch.equal(qsm, qsm_ref)


def _pick_short_2peer_war_shape(sm_count: int) -> tuple[int, int, int, int]:
    """Return ``(m, n_dense, n_half_swiglu, k)`` with a 2-peer ``k_len == 2`` trailing split segment.

    A trailing 1-pair (``k_len == 2 < AB_STAGE == 3``) 2-peer split segment after
    a slow-path non-winner exercises the cross-iteration shared-memory WAR window
    between ``sk_winner_s[0]`` (fast-skip) and ``sk_winner_s[1]`` (slow-path).
    """
    k = 1024  # k_tiles = 16, k_pair_cnt = 8
    k_pair_cnt = 8
    if sm_count == 48:
        return 2432, 512, 256, k  # tiles_m=19, tiles_n=2 -> 38 tiles
    if sm_count == 188:
        return 1920, 2816, 1408, k  # tiles_m=15, tiles_n=11 -> 165 tiles
    for tiles_n in range(2, 16):
        for tiles_m in range(1, 32):
            sk_tiles = tiles_m * tiles_n
            if not (sm_count // 2 < sk_tiles < sm_count):
                continue
            total_units = sk_tiles * k_pair_cnt
            base = total_units // sm_count
            extra = total_units % sm_count
            if base < 2:
                continue
            for bid in range(sm_count):
                u_start = (
                    bid * (base + 1)
                    if bid < extra
                    else extra * (base + 1) + (bid - extra) * base
                )
                u_end = u_start + (base + 1 if bid < extra else base)
                first_slot = u_start // k_pair_cnt
                last_slot = (u_end - 1) // k_pair_cnt
                if first_slot == last_slot:
                    continue
                tail_pairs = min(u_end, (first_slot + 1) * k_pair_cnt) - u_start
                if tail_pairs == 1:
                    return tiles_m * 128, tiles_n * 256, tiles_n * 128, k
    raise AssertionError(f"no 2-peer k_len=2 shape found for sm_count={sm_count}")


def test_streamk_bytes_for_slots_and_short_2peer_war_shapes_cpu() -> None:
    """Verify slot-cap bounds in streamk_bytes_for_slots and 2-peer k_len=2 test shapes."""
    assert streamk_bytes_for_slots(0) == 0
    assert streamk_bytes_for_slots(-1) == 0
    assert streamk_bytes_for_slots(STREAMK_MAX_PARTIAL_SLOTS + 1) == 0
    assert (
        streamk_bytes_for_slots(STREAMK_MAX_PARTIAL_SLOTS)
        == STREAMK_MAX_PARTIAL_SLOTS * STREAMK_SLOT_BYTES + STREAMK_LOCKS_BYTES
    )
    # Oversized SM count exceeding STREAMK_MAX_PARTIAL_SLOTS returns 0 bytes.
    assert streamk_required_bytes(4096, 4096, 1, 2048, sm_count=300) == 0
    for sms in (40, 44, 48, 128, 170, 188):
        m, n, n_half, k = _pick_short_2peer_war_shape(sms)
        assert streamk_rem_tiles(m, n, 1, k, sms) > 0
        assert streamk_rem_tiles(m, n_half, 1, k, sms, tile_n=128) > 0
        assert streamk_required_bytes(m, n, 1, k, sms) > 0
        assert streamk_required_bytes(m, n_half, 1, k, sms, tile_n=128) > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_prefill_128x256_streamk_short_2peer_segment_war_safety() -> None:
    """Exercise 2-peer k_len=2 trailing split segments to catch sk_winner_s WAR races."""
    major, minor = torch.cuda.get_device_capability(0)
    if (major, minor) not in {(12, 0), (12, 1)}:
        pytest.skip(f"requires SM120/SM121, got SM{major}{minor}")

    import cutlass
    from b12x._lib.dense_gemm.compile import (
        _get_compiled_dense_gemm,
        _get_compiled_prefill_128x256_swiglu_quant,
    )
    from b12x._lib.dense_gemm.config import _DenseGemmPolicy
    from b12x._lib.utils.device import get_active_sm_count

    device = torch.device("cuda", torch.cuda.current_device())
    sm_count = get_active_sm_count(device)
    if sm_count < 4:
        pytest.skip(f"requires >= 4 SMs, got {sm_count}")

    m, n, n_half, k = _pick_short_2peer_war_shape(sm_count)
    torch.manual_seed(1032)
    a = torch.randint(0, 64, (m, k), dtype=torch.uint8, device=device)
    b_dense = torch.randint(0, 64, (n, k), dtype=torch.uint8, device=device)
    b_swiglu = torch.randint(0, 64, (2 * n_half, k), dtype=torch.uint8, device=device)
    sfa = torch.full((m * (k // 32),), 127, dtype=torch.uint8, device=device)
    sfb_dense = torch.full((n * (k // 32),), 127, dtype=torch.uint8, device=device)
    sfb_swiglu = torch.full(
        (2 * n_half * (k // 32),), 127, dtype=torch.uint8, device=device
    )

    c_dp = torch.empty((m, n, 1), dtype=torch.bfloat16, device=device)
    c_sk = torch.empty((m, n, 1), dtype=torch.bfloat16, device=device)
    qv_dp = torch.empty((m, n_half), dtype=torch.uint8, device=device)
    qsm_dp = torch.empty((m * (n_half // 32),), dtype=torch.uint8, device=device)
    qv_sk = torch.empty((m, n_half), dtype=torch.uint8, device=device)
    qsm_sk = torch.empty((m * (n_half // 32),), dtype=torch.uint8, device=device)

    ws_dense = torch.empty(
        streamk_required_bytes(m, n, 1, k, sm_count, tile_m=128, tile_n=256),
        dtype=torch.uint8,
        device=device,
    )
    ws_swiglu = torch.empty(
        streamk_required_bytes(m, n_half, 1, k, sm_count, tile_n=128),
        dtype=torch.uint8,
        device=device,
    )
    assert ws_dense.numel() > 0 and ws_swiglu.numel() > 0

    policy = _DenseGemmPolicy(False, True, False, 1, True, False)
    api_dense = _get_compiled_dense_gemm(
        n=n,
        k=k,
        l=1,
        c_l=1,
        a_major="k",
        b_major="k",
        c_major="n",
        ab_dtype=cutlass.Float8E4M3FN,
        sf_dtype=cutlass.Float8E8M0FNU,
        c_dtype=cutlass.BFloat16,
        alpha_dtype=cutlass.Float32,
        sf_vec_size=32,
        mma_k=32,
        tile_k=64,
        mma_tiler_mn=(128, 256),
        cluster_shape_mn=(1, 1),
        sm_version=f"sm_{major}{minor}" if minor == 0 else "sm_120",
        policy=policy,
        sm_count=sm_count,
        load_path="tma",
        swap_ab=False,
        sfb_k_reuse=False,
        b_tile_major=False,
        prefill_atom_241=True,
        prefill_streamk=True,
    )
    api_swiglu = _get_compiled_prefill_128x256_swiglu_quant(
        n_half=n_half, k=k, sm_count=sm_count, use_streamk=True
    )

    api_dense(a, b_dense, sfa, sfb_dense, c_dp, streamk_workspace_gpu=None)
    api_swiglu(a, b_swiglu, sfa, sfb_swiglu, qv_dp, qsm_dp, streamk_workspace_gpu=None)
    torch.cuda.synchronize(device)

    dense_ref = None
    qv_ref = None
    qsm_ref = None
    for _ in range(16):
        c_sk.fill_(float("nan"))
        qv_sk.fill_(0xFF)
        qsm_sk.fill_(0xFF)
        api_dense(a, b_dense, sfa, sfb_dense, c_sk, streamk_workspace_gpu=ws_dense)
        api_swiglu(
            a, b_swiglu, sfa, sfb_swiglu, qv_sk, qsm_sk, streamk_workspace_gpu=ws_swiglu
        )
        torch.cuda.synchronize(device)

        assert torch.isfinite(c_sk).all()
        cos = torch.nn.functional.cosine_similarity(
            c_dp.float().flatten(), c_sk.float().flatten(), dim=0
        ).item()
        assert cos > 0.9999, (
            f"dense Stream-K parity drift on short 2-peer shape: cos={cos}"
        )
        assert (
            int((qv_dp.to(torch.int16) - qv_sk.to(torch.int16)).abs().max().item()) <= 1
        )
        assert torch.equal(qsm_dp, qsm_sk)
        if dense_ref is None:
            dense_ref = c_sk.clone()
            qv_ref = qv_sk.clone()
            qsm_ref = qsm_sk.clone()
        else:
            assert torch.equal(c_sk, dense_ref)
            assert torch.equal(qv_sk, qv_ref) and torch.equal(qsm_sk, qsm_ref)


@pytest.mark.cpu_only
def test_streamk_tile_aligned_partition_eliminates_cross_tile_splits() -> None:
    """Exact-divisor 1-wave shapes (e.g. 16 tiles on 48 SMs, K=4096) assign c dedicated CTAs/tile."""
    for sk_tiles, grid_x, k_tiles in (
        (16, 48, 64),  # smallm_256_n2048_k4096 on SM121 (3 CTAs/tile, 0 cross-tile)
        (8, 48, 64),  # smallm_128_n2048_k4096 on SM121 (6 CTAs/tile)
        (47, 188, 64),  # exact-divisor 1-wave on SM120 (4 CTAs/tile, k_pairs=32 >= 4)
        (4, 188, 96),  # exact-divisor 1-wave on SM120 (47 CTAs/tile, k_pairs=48 >= 47)
    ):
        max_slot, writers = _simulate_slot_assignment(sk_tiles, grid_x, k_tiles)
        budget = streamk_partial_slots(sk_tiles, grid_x, k_tiles)
        assert max_slot < budget
        # Every CTA contributes to exactly one tile -> total partial segments == grid_x.
        assert sum(len(v) for v in writers.values()) == grid_x
        c = grid_x // sk_tiles
        tile_peers: dict[int, set[int]] = {}
        for pairs in writers.values():
            assert len(pairs) == 1
            sk_slot, bid = pairs[0]
            tile_peers.setdefault(sk_slot, set()).add(bid)
        assert len(tile_peers) == sk_tiles
        for sk_slot, bids in tile_peers.items():
            assert bids == set(range(sk_slot * c, (sk_slot + 1) * c))
