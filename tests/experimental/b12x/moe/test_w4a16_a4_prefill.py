"""Opt-in A4 prefill over W4A16 packed weights.

Gates the NVFP4-activation prefill pipeline (route pack 128 -> quantize ->
A4 FC1 -> A4 FC2 -> FP32-weighted top-k sum) against a float64 torch emulation
of the same quantization contract, for one activation plane (NVFP4) and two
planes (NVFP4 value + NVFP4 residual). Checks explicit per-call precision
selection, calibrated-scale requirements, and graph replay across live token
counts with the same compiled callables.
"""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from ..conftest import require_b12x

E, H, I, TOPK = 8, 512, 256, 2

_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _e2m1_table(device):
    mags = torch.tensor(_E2M1, device=device)
    return torch.cat((mags, -mags))


def _dequant_weight(codes_u8, scale_e4m3, gscale):
    table = _e2m1_table(codes_u8.device)
    lo = table[(codes_u8 & 0xF).long()]
    hi = table[(codes_u8 >> 4).long()]
    w = torch.stack((lo, hi), dim=-1).reshape(codes_u8.shape[0], -1).double()
    return w * scale_e4m3.double().repeat_interleave(16, dim=1) * float(gscale)


def _e2m1_round(v):
    grid = torch.tensor(_E2M1, device=v.device, dtype=v.dtype)
    mids = torch.tensor(
        (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0), device=v.device, dtype=v.dtype
    )
    mag = v.abs()
    idx = torch.bucketize(mag, mids)
    tie = (idx < 7) & (mag == mids[idx.clamp(max=6)])
    idx = torch.where(tie & (idx % 2 == 1), idx + 1, idx)
    return torch.sign(v) * grid[idx]


def _nvfp4_qdq(x, gs):
    """quantize_block_fp4 semantics per 16 values along the last dim."""
    xb = x.float().reshape(-1, 16)
    gsb = gs.float().reshape(-1, 1)
    if gsb.shape[0] != 1:
        gsb = gsb.repeat_interleave(xb.shape[0] // gsb.shape[0], dim=0)
    amax = xb.abs().amax(dim=1, keepdim=True)
    sf = (amax * gsb / 6.0).clamp(max=448.0).to(torch.float8_e4m3fn).float()
    vs = sf / gsb
    q = torch.where(
        vs > 0,
        _e2m1_round(xb / torch.where(vs > 0, vs, torch.ones_like(vs))),
        torch.zeros_like(xb),
    )
    return (q * vs).reshape(x.shape)


def _qdq(x, gs, terms):
    q1 = _nvfp4_qdq(x, gs)
    if terms == 1:
        return q1
    return q1 + _nvfp4_qdq(x.float() - q1, gs)


def _make_case(seed, intermediate_size=I, hidden_size=H, num_experts=E, top_k=TOPK):
    import numpy as np

    from b12x.moe import fused_moe as moe
    from b12x.moe._shared.kernels.w4a16.host import unswizzle_expert_scales

    E, H, I = num_experts, hidden_size, intermediate_size
    dev = torch.device("cuda")
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=dev).manual_seed(seed)
    w13 = torch.randint(
        0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, device=dev, generator=gen
    )
    w2 = torch.randint(
        0, 256, (E, H, I // 2), dtype=torch.uint8, device=dev, generator=gen
    )

    def scales(rows, cols):
        base = rng.integers(0x28, 0x48, size=(E, rows, 1))
        raw = (base + rng.integers(0, 14, size=(E, rows, cols))).astype(np.uint8)
        return torch.from_numpy(raw).to(dev).view(torch.float8_e4m3fn)

    s13, s2 = scales(2 * I, H // 16), scales(H, I // 16)
    g13 = (torch.rand(E, device=dev, generator=gen) * 0.5 + 0.75) * 0.02
    g2 = (torch.rand(E, device=dev, generator=gen) * 0.5 + 0.75) * 0.02
    return dict(
        top_k=top_k,
        w13=w13,
        w2=w2,
        s13=s13,
        s2=s2,
        g13=g13,
        g2=g2,
        s13_log=unswizzle_expert_scales(s13, rows=2 * I, cols=H),
        s2_log=unswizzle_expert_scales(s2, rows=H, cols=I),
        plan=moe.plan_weights(
            source=moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
            activation=moe.ActivationSpec(
                mode="a16", nonlinearity="silu", io_dtype=torch.bfloat16
            ),
            geometry=moe.MoEGeometry(num_experts=E, hidden_size=H, intermediate_size=I),
        ),
    )


def _env(monkeypatch, enabled, terms):
    # Plan-time options: preparation may run lazily at the first bind, so they
    # stay set for the whole test.
    monkeypatch.setenv("B12X_W4A16_A4_PREFILL", str(int(enabled)))
    monkeypatch.setenv("B12X_W4A16_A4_PREFILL_TERMS", str(terms))


def _prepare(case, a1g, a2g, *, csf=False):
    from b12x.moe import fused_moe as moe

    H = case["plan"].geometry.hidden_size
    I = case["plan"].geometry.intermediate_size

    weights = moe.PackedWeights(
        w13=case["w13"].clone(),
        w2=case["w2"].clone(),
        w13_block_scales=case["s13"].clone(),
        w2_block_scales=case["s2"].clone(),
        w13_global_scales=case["g13"],
        w2_global_scales=case["g2"],
        input_scale=a1g,
        intermediate_scale=a2g,
        immutable_input_scales=True,
    )
    if csf:
        from .test_nvfp4_csf import compress_fixture

        weights = moe.Nvfp4CsfWeights(
            packed=replace(
                weights,
                w13_block_scales=torch.empty_like(case["s13"]),
                w2_block_scales=torch.empty_like(case["s2"]),
            ),
            w13_scales=compress_fixture(case["s13"], 2 * I, H // 16),
            w2_scales=compress_fixture(case["s2"], H, I // 16),
        )
    return moe.prepare_weights(plan=case["plan"], weights=weights)


def _plan(experts, tokens, top_k=TOPK):
    from b12x.moe import fused_moe as moe

    return moe.plan_execution(
        experts=experts,
        capacity=moe.ExecutionCapacity(max_tokens=tokens, top_k=top_k),
        invocation={"fast_math": True},
    )


def _bind(xp, x, ids, wts, out, scratch, **kwargs):
    from b12x.moe import fused_moe as moe

    return moe.bind(
        xp,
        a=x,
        topk_ids=ids,
        topk_weights=wts,
        output=out,
        scratch=scratch,
        input_scales_static=True,
        **kwargs,
    )


@pytest.mark.parametrize("tokens", (128, 4096))
@pytest.mark.parametrize("explicit", (False, True))
@pytest.mark.parametrize("ids_dtype", (torch.int32, torch.int64))
def test_declared_csf_precision_replays_after_scale_scratch_poisoning(
    tokens, explicit, ids_dtype, monkeypatch, tmp_path
):
    device = require_b12x()
    from b12x.moe import fused_moe as moe
    from b12x.moe.fused_moe._tuning import MoeDecodeConfig
    from b12x.preparation import PreparationSession, PreparedCall

    _env(monkeypatch, True, 1)
    case = _make_case(16)
    if explicit:
        case["plan"] = moe.plan_weights(
            source=case["plan"].source,
            activation=replace(case["plan"].activation, a4_prefill=True),
            geometry=case["plan"].geometry,
        )
        for name in (
            "B12X_W4A16_A4_PREFILL",
            "B12X_W4A16_A4_PREFILL_TERMS",
            "B12X_W4A16_A4_PREFILL_WARPS",
        ):
            monkeypatch.setenv(name, "invalid")
    a1g, a2g = _scales(case)
    experts = _prepare(case, a1g, a2g, csf=True)
    x, ids, wts = _inputs(tokens, 24)
    ids = ids.to(ids_dtype)
    graphs, outputs, plans, bindings = {}, {}, {}, {}

    def prepare(state):
        scratch = tuple(
            torch.empty(s.shape, dtype=s.dtype, device=device)
            for s in state.scratch.scratch_specs()
        )
        output = torch.empty_like(x)
        binding = state.bind(
            a=x,
            topk_ids=ids,
            topk_weights=wts,
            output=output,
            scratch=scratch,
            input_scales_static=True,
        )
        return PreparedCall(
            run=lambda: state.run(binding),
            output=output,
            owners=(scratch, binding),
        )

    for name, a4, inline in (
        ("a16_inline", False, True),
        ("a16_expansion", False, False),
        ("a4", True, False),
    ):
        plan = moe.plan_execution(
            experts=experts,
            capacity=moe.ExecutionCapacity(max_tokens=tokens, top_k=TOPK),
            invocation={"a4_prefill": a4, "fast_math": False},
            routing=moe.RoutingSpec(deterministic_output=True),
            override=MoeDecodeConfig(
                backend="w4a16",
                route_planner="internal",
                max_active_clusters=None,
                w4a16_route_mode="packed",
                csf_inline_scales=inline,
            ),
        )
        with PreparationSession(
            device=device, autotune=False, compile_workers=1, cache_dir=tmp_path
        ) as session:
            session.prepare((plan.request(name=name, prepare_call=prepare),))
            call = prepare(plan.prepared.state)
            binding = call.owners[1]
            assert (binding.a4_prefill_launches is not None) == a4
            assert moe.uses_expanded_nvfp4_scales(
                plan, num_tokens=tokens, a4_prefill=a4
            ) == (not inline)
            with pytest.raises(ValueError, match="prepared numerical contract"):
                plan.prepared.state.bind(a4_prefill=not a4)
        call.run()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            call.run()
        graphs[name], outputs[name] = graph, call.output
        plans[name], bindings[name] = plan, call

    expected_a4 = _emulate(case, x, ids, wts, a1g, a2g, 1)
    for _ in range(3):
        for name in ("a4", "a16_inline", "a16_expansion", "a16_inline"):
            experts._impl.w1_blockscale.zero_()
            experts._impl.w2_blockscale.zero_()
            graphs[name].replay()
        torch.cuda.synchronize()
        if tokens == 128:
            torch.testing.assert_close(
                outputs["a16_inline"], outputs["a16_expansion"], rtol=0, atol=0
            )
        else:
            # At 4096 rows, repeated runs of either W4A16 graph on this
            # fixture vary by up to 0.0625 max-abs and 5.5e-5 RMSE. Bound
            # cross-mode error at the same BF16 step and twice that RMSE.
            delta = outputs["a16_inline"].float() - outputs["a16_expansion"].float()
            assert delta.abs().max().item() <= 0.0625
            assert delta.square().mean().sqrt().item() <= 1.1e-4
        relative = (
            (outputs["a4"].double() - expected_a4).norm() / expected_a4.norm()
        ).item()
        assert relative < 4e-3, relative
    for graph in graphs.values():
        graph.reset()


def _emulate(case, x, ids, wts, a1g, a2g, terms):
    H = x.shape[-1]
    TOPK = ids.shape[-1]
    I = case["plan"].geometry.intermediate_size
    tokens = x.shape[0]
    flat = ids.flatten().long()
    xq = _qdq(x.float(), a1g.amin().reshape(1), terms).double()
    y = torch.zeros(tokens * TOPK, H, device=x.device, dtype=torch.float64)
    for e in torch.unique(flat).tolist():
        r = (flat == e).nonzero().flatten()
        w13 = _dequant_weight(case["w13"][e], case["s13_log"][e], case["g13"][e])
        gate = (xq[r // TOPK] @ w13[I:].T).float().to(torch.bfloat16).float()
        up = (xq[r // TOPK] @ w13[:I].T).float().to(torch.bfloat16).float()
        limit = case["plan"].activation.swiglu_limit
        after_silu = case["plan"].activation.swiglu_clamp_after_silu
        if limit is not None:
            if not after_silu:
                gate = gate.clamp(max=limit)
            up = up.clamp(min=-limit, max=limit)
        silu = gate * torch.sigmoid(gate)
        if limit is not None and after_silu:
            silu = silu.clamp(max=limit)
        silu = silu.to(torch.bfloat16).float()
        act = (silu * up.to(torch.bfloat16).float()).to(torch.bfloat16).float()
        act = _qdq(act, a2g[e].reshape(1), terms).double()
        w2 = _dequant_weight(case["w2"][e], case["s2_log"][e], case["g2"][e])
        y[r] = (act @ w2.T).float().to(torch.bfloat16).double()
    return (y.view(tokens, TOPK, H) * wts.double().view(tokens, TOPK, 1)).sum(dim=1)


def _inputs(tokens, seed, hidden_size=H, num_experts=E, top_k=TOPK):
    E, H, TOPK = num_experts, hidden_size, top_k
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(seed)
    x = (torch.randn(tokens, H, device=dev, generator=gen) * 0.5).to(torch.bfloat16)
    ids = torch.argsort(torch.rand(tokens, E, device=dev, generator=gen), dim=1)[
        :, :TOPK
    ]
    ids = ids.to(torch.int32).contiguous()
    wts = torch.softmax(
        torch.randn(tokens, TOPK, device=dev, generator=gen), dim=-1
    ).float()
    return x, ids, wts.contiguous()


def _scales(case):
    """Calibration-like global scales: 448 * 6 / amax with headroom. Odd factors
    keep the synthetic data off exact E2M1 midpoints."""
    H = case["plan"].geometry.hidden_size
    E = case["plan"].geometry.num_experts
    TOPK = case["top_k"]
    I = case["plan"].geometry.intermediate_size
    dev = torch.device("cuda")
    x, ids, _ = _inputs(64, 999, H, E, TOPK)
    flat = ids.flatten().long()
    amax = 0.0
    for e in torch.unique(flat).tolist():
        r = (flat == e).nonzero().flatten()
        w13 = _dequant_weight(case["w13"][e], case["s13_log"][e], case["g13"][e])
        gate = x[r // TOPK].double() @ w13[I:].T
        up = x[r // TOPK].double() @ w13[:I].T
        amax = max(amax, float((gate * torch.sigmoid(gate) * up).abs().max()))
    a1g = torch.full((E,), 448.0 * 6.0 / 2.75 * 1.0123457, device=dev)
    a2g = torch.full((E,), 448.0 * 6.0 / (1.5 * amax) * 0.9876543, device=dev)
    return a1g, a2g


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("terms,explicit", [(1, False), (2, False), (1, True)])
@pytest.mark.parametrize(
    "hidden_size,intermediate_size,num_experts,top_k,swiglu_limit,after_silu",
    [
        (512, 256, 8, 2, None, False),
        (512, 256, 8, 2, 2.03, False),
        (512, 256, 8, 2, 10.0, False),
        (512, 320, 8, 2, None, False),
        (2560, 320, 16, 10, None, False),
        (2560, 640, 512, 10, None, False),
        (512, 256, 8, 2, 0.5, True),
    ],
)
def test_a4_prefill_matches_float64_emulation(
    terms,
    explicit,
    hidden_size,
    intermediate_size,
    num_experts,
    top_k,
    swiglu_limit,
    after_silu,
    monkeypatch,
):
    require_b12x()
    _env(monkeypatch, True, terms)
    case = _make_case(11, intermediate_size, hidden_size, num_experts, top_k)
    from b12x.moe import fused_moe as moe

    case["plan"] = moe.plan_weights(
        source=case["plan"].source,
        activation=replace(
            case["plan"].activation,
            swiglu_limit=swiglu_limit,
            swiglu_clamp_after_silu=after_silu,
            a4_prefill=True if explicit else None,
        ),
        geometry=case["plan"].geometry,
    )
    if explicit:
        for name in (
            "B12X_W4A16_A4_PREFILL",
            "B12X_W4A16_A4_PREFILL_TERMS",
            "B12X_W4A16_A4_PREFILL_WARPS",
        ):
            monkeypatch.setenv(name, "invalid")
    a1g, a2g = _scales(case)
    a1g = a1g * torch.linspace(0.9, 1.1, num_experts, device=a1g.device)
    a2g = a2g * torch.linspace(1.1, 0.9, num_experts, device=a2g.device)
    experts = _prepare(case, a1g, a2g)
    assert experts._impl.a4_prefill_scales
    tokens = 16 if top_k == 10 else 192
    xp = _plan(experts, 192, top_k)
    x, ids, wts = _inputs(tokens, 5, hidden_size, num_experts, top_k)
    scratch = tuple(
        torch.empty(s.shape, dtype=s.dtype, device=x.device) for s in xp.scratch_specs()
    )
    out = torch.empty_like(x)
    binding = _bind(xp, x, ids, wts, out, scratch, a4_prefill=True)
    launches = getattr(binding, "_impl", binding).a4_prefill_launches
    assert launches is not None and launches.terms == terms
    from b12x.moe import fused_moe as moe

    moe.run(binding=binding)
    torch.cuda.synchronize()
    ref = _emulate(case, x, ids, wts, a1g, a2g, terms)
    if swiglu_limit is not None:
        unclamped = dict(case)
        unclamped["plan"] = replace(
            case["plan"], activation=replace(case["plan"].activation, swiglu_limit=None)
        )
        assert not torch.equal(ref, _emulate(unclamped, x, ids, wts, a1g, a2g, terms))
    assert torch.isfinite(out.float()).all() and out.float().abs().max() > 0
    rel = ((out.double() - ref).norm() / ref.norm()).item()
    # Fused BF16x2 scatter-add rounds each route accumulation to BF16
    # (matching A4_dynamic's scatter-add contract); deterministic mode keeps
    # the separate FP32 top-k sum under 4e-3.
    bound = 6e-3 if top_k > 4 else 4e-3
    assert rel < bound, rel


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_a4_prefill_deterministic_uses_fp32_topk_sum(monkeypatch):
    require_b12x()
    _env(monkeypatch, True, 1)
    case = _make_case(11, 320, 2560, 16, 10)
    a1g, a2g = _scales(case)
    experts = _prepare(case, a1g, a2g)
    from b12x.moe import fused_moe as moe

    xp = moe.plan_execution(
        experts=experts,
        capacity=moe.ExecutionCapacity(max_tokens=192, top_k=10),
        routing=moe.RoutingSpec(deterministic_output=True),
        invocation={"fast_math": True},
    )
    x, ids, wts = _inputs(16, 5, 2560, 16, 10)
    scratch = tuple(
        torch.empty(s.shape, dtype=s.dtype, device=x.device) for s in xp.scratch_specs()
    )
    out = torch.empty_like(x)
    binding = _bind(xp, x, ids, wts, out, scratch, a4_prefill=True)
    launches = getattr(binding, "_impl", binding).a4_prefill_launches
    assert launches is not None and not launches.fused_topk_sum
    moe.run(binding=binding)
    torch.cuda.synchronize()
    ref = _emulate(case, x, ids, wts, a1g, a2g, 1)
    rel = ((out.double() - ref).norm() / ref.norm()).item()
    assert rel < 4e-3, rel


def test_gb10_dynamic_nvfp4_caps_tile_m_at_64(monkeypatch):
    impl = pytest.importorskip("b12x.moe.fused_moe._impl")
    monkeypatch.setattr(impl, "_dynamic_tile_mn_override", lambda: None)
    _select_dynamic_tile_mn = impl._select_dynamic_tile_mn

    assert _select_dynamic_tile_mn(
        8192 * 10,
        640,
        "nvfp4",
        num_experts=512,
        activation="silu",
        compute_capability=(12, 1),
    ) == (64, 128)
    assert _select_dynamic_tile_mn(
        8192 * 10,
        640,
        "nvfp4",
        num_experts=512,
        activation="silu",
        compute_capability=(12, 0),
    ) == (128, 128)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_a4_prefill_requires_explicit_choice_and_calibrated_scales(monkeypatch):
    require_b12x()
    _env(monkeypatch, True, 1)
    case = _make_case(12)
    a1g, a2g = _scales(case)
    experts = _prepare(case, a1g, a2g)
    xp = _plan(experts, 256)
    dev = torch.device("cuda")
    scratch = tuple(
        torch.empty(s.shape, dtype=s.dtype, device=dev) for s in xp.scratch_specs()
    )
    for tokens in (4, 64, 128, 256):
        x, ids, wts = _inputs(tokens, tokens)
        binding = _bind(xp, x, ids, wts, torch.empty_like(x), scratch)
        assert getattr(binding, "_impl", binding).a4_prefill_launches is None, tokens
    # Without calibrated scales (or with invalid ones) the weights stay W4A16 only.
    bad = a1g.clone()
    bad[3] = float("nan")
    ones = torch.ones_like(a1g)
    for scales in ((None, None), (bad, a2g), (ones, ones)):
        plain = _prepare(case, scales[0], scales[1])
        assert not plain._impl.a4_prefill_scales
        xp_plain = _plan(plain, 256)
        x, ids, wts = _inputs(256, 3)
        scratch_plain = tuple(
            torch.empty(s.shape, dtype=s.dtype, device=dev)
            for s in xp_plain.scratch_specs()
        )
        binding = _bind(
            xp_plain, x, ids, wts, torch.empty_like(x), scratch_plain, a4_prefill=True
        )
        assert getattr(binding, "_impl", binding).a4_prefill_launches is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_explicit_a4_preparation_disable_rejects_a4_binding(monkeypatch):
    require_b12x()
    from b12x.moe import fused_moe as moe

    _env(monkeypatch, True, 1)
    case = _make_case(19)
    case["plan"] = moe.plan_weights(
        source=case["plan"].source,
        activation=replace(case["plan"].activation, a4_prefill=False),
        geometry=case["plan"].geometry,
    )
    experts = _prepare(case, *_scales(case))
    assert not experts._impl.a4_prefill_scales
    xp = _plan(experts, 128)
    x, ids, wts = _inputs(128, 20)
    scratch = tuple(
        torch.empty(s.shape, dtype=s.dtype, device="cuda") for s in xp.scratch_specs()
    )
    out = torch.empty_like(x)
    binding = _bind(xp, x, ids, wts, out, scratch, a4_prefill=False)
    assert getattr(binding, "_impl", binding).a4_prefill_launches is None
    with pytest.raises(ValueError, match="no compatible prepared launch"):
        _bind(xp, x, ids, wts, out, scratch, a4_prefill=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("enabled", [False, True])
def test_a4_prefill_per_call_choice_is_independent_of_token_count(enabled, monkeypatch):
    """A caller that knows which rows are prefill picks the path per call."""
    require_b12x()
    _env(monkeypatch, enabled, 1)
    case = _make_case(13)
    a1g, a2g = _scales(case)
    experts = _prepare(case, a1g, a2g)
    xp = _plan(experts, 256)
    dev = torch.device("cuda")
    scratch = tuple(
        torch.empty(s.shape, dtype=s.dtype, device=dev) for s in xp.scratch_specs()
    )
    for tokens in (4, 256):
        for choice in (None, False, True):
            x, ids, wts = _inputs(tokens, tokens)
            binding = _bind(
                xp, x, ids, wts, torch.empty_like(x), scratch, a4_prefill=choice
            )
            launches = getattr(binding, "_impl", binding).a4_prefill_launches
            assert (launches is not None) == (enabled and choice is True)
    if not enabled:
        return
    # An explicitly selected small prefill computes the same A4 math.
    from b12x.moe import fused_moe as moe

    x, ids, wts = _inputs(48, 21)
    out = torch.empty_like(x)
    moe.run(binding=_bind(xp, x, ids, wts, out, scratch, a4_prefill=True))
    torch.cuda.synchronize()
    ref = _emulate(case, x, ids, wts, a1g, a2g, 1)
    rel = ((out.double() - ref).norm() / ref.norm()).item()
    assert rel < 4e-3, rel
    # Weights without calibrated scales stay W4A16 even when A4 is asked for.
    plain = _prepare(case, None, None)
    xp_plain = _plan(plain, 256)
    scratch_plain = tuple(
        torch.empty(s.shape, dtype=s.dtype, device=dev)
        for s in xp_plain.scratch_specs()
    )
    x, ids, wts = _inputs(256, 4)
    binding = _bind(
        xp_plain, x, ids, wts, torch.empty_like(x), scratch_plain, a4_prefill=True
    )
    assert getattr(binding, "_impl", binding).a4_prefill_launches is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_a4_prefill_option_leaves_fp4_activation_plans_alone(monkeypatch):
    """The option keeps calibrated scales for W4A16 weights only: an FP4-activation
    plan prepares the same per-expert input scales with or without it."""
    require_b12x()
    from b12x.moe import fused_moe as moe

    case = _make_case(13)
    a1g, a2g = _scales(case)
    a1g = a1g * torch.linspace(0.9, 1.1, E, device=a1g.device)
    case["plan"] = moe.plan_weights(
        source=moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
        activation=moe.ActivationSpec(
            mode="a4", nonlinearity="silu", io_dtype=torch.bfloat16
        ),
        geometry=moe.MoEGeometry(num_experts=E, hidden_size=H, intermediate_size=I),
    )
    _env(monkeypatch, False, 1)
    without = _prepare(case, a1g, a2g)._impl
    _env(monkeypatch, True, 1)
    with_option = _prepare(case, a1g, a2g)._impl
    assert not with_option.a4_prefill_scales
    assert torch.equal(without.a1_gscale, with_option.a1_gscale)
    assert torch.equal(without.a2_gscale, with_option.a2_gscale)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("csf", [False, True])
def test_a4_prefill_explicit_choice_ignores_auto_a16_cutoff(csf, monkeypatch):
    require_b12x()
    from b12x.moe import fused_moe as moe

    _env(monkeypatch, True, 1)
    case = _make_case(16)
    case["plan"] = moe.plan_weights(
        source=case["plan"].source,
        activation=replace(
            case["plan"].activation, a16_max_tokens=128, swiglu_limit=10.0
        ),
        geometry=case["plan"].geometry,
    )
    a1g, a2g = _scales(case)
    experts = _prepare(case, a1g, a2g, csf=csf)
    assert experts._impl.a4_prefill_scales
    xp = _plan(experts, 192)
    scratch = tuple(
        torch.empty(s.shape, dtype=s.dtype, device="cuda") for s in xp.scratch_specs()
    )
    for tokens in (96, 128, 192):
        x, ids, wts = _inputs(tokens, 24)
        out = torch.empty_like(x)
        binding = _bind(xp, x, ids, wts, out, scratch, a4_prefill=True)
        launches = getattr(binding, "_impl", binding).a4_prefill_launches
        assert launches is not None
        moe.run(binding=binding)
        ref = _emulate(case, x, ids, wts, a1g, a2g, 1)
        rel = ((out.double() - ref).norm() / ref.norm()).item()
        assert rel < 4e-3, (csf, rel)
        for choice in (None, False):
            a16 = _bind(xp, x, ids, wts, out, scratch, a4_prefill=choice)
            assert getattr(a16, "_impl", a16).a4_prefill_launches is None


@pytest.mark.parametrize("calibrated", [False, True])
def test_csf_prefetch_query_matches_exact_variant_and_precision(
    calibrated, monkeypatch
):
    """Prefetch follows the selected reader, including uncalibrated A16 fallback."""
    from types import MappingProxyType

    from b12x._lib.quant.nvfp4_csf import Nvfp4CsfDecoder
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.moe import fused_moe as moe

    device = require_b12x()
    _env(monkeypatch, True, 1)
    case = _make_case(18)
    a1g, a2g = _scales(case) if calibrated else (None, None)
    owner = _prepare(case, a1g, a2g, csf=True)
    plan = moe.plan_execution(
        experts=owner,
        capacity=moe.ExecutionCapacity(
            max_tokens=3072, top_k=TOPK, warmup_token_counts=(4,)
        ),
        invocation={"fast_math": True},
    )
    with pytest.raises(RuntimeError, match="require a prepared MoE plan"):
        moe.uses_expanded_nvfp4_scales(plan, num_tokens=4)
    scratch = tuple(
        torch.empty(s.shape, dtype=s.dtype, device=device) for s in plan.scratch_specs()
    )
    x, ids, wts = _inputs(128, 52)
    output = torch.empty_like(x)
    _bind(plan, x, ids, wts, output, scratch)
    decoded = []
    decode = Nvfp4CsfDecoder.decode

    def record_decode(self, *args, **kwargs):
        decoded.append(self)
        return decode(self, *args, **kwargs)

    monkeypatch.setattr(Nvfp4CsfDecoder, "decode", record_decode)
    for tokens in (4, 6, 128):
        for choice in (None, True):
            expected = True
            with kernel_resolution_guard("prepared scale-consumer metadata"):
                before = torch.cuda.memory_allocated()
                assert (
                    moe.uses_expanded_nvfp4_scales(
                        plan, num_tokens=tokens, a4_prefill=choice
                    )
                    is expected
                )
                assert torch.cuda.memory_allocated() == before
            assert not decoded
            binding = _bind(
                plan,
                x[:tokens],
                ids[:tokens],
                wts[:tokens],
                output[:tokens],
                scratch,
                a4_prefill=choice,
            )
            assert (binding.a4_prefill_launches is not None) == (
                calibrated and choice is True
            ), (tokens, choice)
            if calibrated and choice is True and tokens == 4:
                assert binding.a4_prefill_launches is (
                    plan._prepared.state.variants[3072].w4a16_launches.a4_prefill
                )
            moe.run(binding=binding)
            torch.cuda.synchronize()
            assert bool(decoded) is expected
            decoded.clear()
    for tokens in (0, 3073):
        with pytest.raises(ValueError, match="capacity"):
            moe.uses_expanded_nvfp4_scales(plan, num_tokens=tokens)
    if calibrated:
        # Without a larger prepared variant, the exact four-row plan retains
        # A16 when its intermediate buffers cannot hold padded A4 routes.
        small = _plan(owner, 4)
        small_scratch = tuple(
            torch.empty(s.shape, dtype=s.dtype, device=device)
            for s in small.scratch_specs()
        )
        binding = _bind(
            small,
            x[:4],
            ids[:4],
            wts[:4],
            output[:4],
            small_scratch,
            a4_prefill=True,
        )
        assert binding.a4_prefill_launches is None
        assert moe.uses_expanded_nvfp4_scales(small, num_tokens=4, a4_prefill=True)
        # A4 cannot use a plan whose intermediate buffers do not fit its planes.
        root = plan._prepared.state
        state = root.variants[3072]
        core = state.scratch._core_workspace_plan
        undersized = replace(
            core,
            tensor_specs=tuple(
                replace(spec, shape=(1,))
                if spec.name == "intermediate_cache13"
                else spec
                for spec in core.tensor_specs
            ),
        )
        variants = dict(root.variants)
        variants[3072] = replace(
            state, scratch=replace(state.scratch, _core_workspace_plan=undersized)
        )
        monkeypatch.setattr(
            plan._prepared, "state", replace(root, variants=MappingProxyType(variants))
        )
        assert moe.uses_expanded_nvfp4_scales(plan, num_tokens=128, a4_prefill=True)


def test_a4_prefetch_reader_requires_live_size_and_ready_scales(monkeypatch):
    """Prospective prefetch and binding agree without changing A4 precision."""
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.moe import fused_moe as moe

    device = require_b12x()
    _env(monkeypatch, True, 1)
    case = _make_case(19)
    owner = _prepare(case, *_scales(case), csf=True)
    plan = moe.plan_execution(
        experts=owner,
        capacity=moe.ExecutionCapacity(
            max_tokens=3072, top_k=TOPK, warmup_token_counts=(4,)
        ),
        invocation={"fast_math": True},
    )
    scratch = tuple(
        torch.empty(s.shape, dtype=s.dtype, device=device) for s in plan.scratch_specs()
    )
    x, ids, wts = _inputs(1537, 53)
    output = torch.empty_like(x)
    _bind(plan, x, ids, wts, output, scratch, a4_prefill=True)
    with kernel_resolution_guard("prepared A4 scale-readiness selection"):
        before = torch.cuda.memory_allocated()
        for tokens in (4, 128, 1536, 1537):
            for ready in (False, True):
                for choice in (None, False, True):
                    binding = _bind(
                        plan,
                        x[:tokens],
                        ids[:tokens],
                        wts[:tokens],
                        output[:tokens],
                        scratch,
                        a4_prefill=choice,
                        scales_expanded=ready,
                    )
                    uses_expanded = moe.uses_expanded_nvfp4_scales(
                        plan,
                        num_tokens=tokens,
                        a4_prefill=choice,
                        scales_expanded=ready,
                    )
                    launch = binding.a4_prefill_launches
                    if choice is True:
                        assert launch is not None
                        expected = True
                    else:
                        assert launch is None
                        expected = True
                    assert uses_expanded is expected, (tokens, ready, choice)
        assert torch.cuda.memory_allocated() == before


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
def test_a4_prefill_launchers_are_owned_by_each_device(monkeypatch):
    from b12x.moe import fused_moe as moe

    _env(monkeypatch, True, 1)
    owners = []
    for ordinal in (0, 1):
        with torch.cuda.device(ordinal):
            require_b12x()
            case = _make_case(15)
            a1g, a2g = _scales(case)
            experts = _prepare(case, a1g, a2g)
            xp = _plan(experts, 192)
            x, ids, wts = _inputs(192, 23)
            out = torch.empty_like(x)
            scratch = tuple(
                torch.empty(s.shape, dtype=s.dtype, device=x.device)
                for s in xp.scratch_specs()
            )
            binding = _bind(xp, x, ids, wts, out, scratch, a4_prefill=True)
            launches = getattr(binding, "_impl", binding).a4_prefill_launches
            assert launches is not None
            owners.append((launches.quant, launches.fc1, launches.fc2))
            moe.run(binding=binding)
            ref = _emulate(case, x, ids, wts, a1g, a2g, 1)
            rel = ((out.double() - ref).norm() / ref.norm()).item()
            assert rel < 4e-3, (ordinal, rel)
    assert all(first is not second for first, second in zip(*owners, strict=True))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("terms", [1, 2])
def test_a4_prefill_graph_replay_reuses_launches(terms, monkeypatch):
    require_b12x()
    from b12x.moe import fused_moe as moe
    from b12x._lib.runtime_control import kernel_resolution_guard

    _env(monkeypatch, True, terms)
    case = _make_case(13)
    a1g, a2g = _scales(case)
    experts = _prepare(case, a1g, a2g)
    xp = _plan(experts, 320)
    dev = torch.device("cuda")
    scratch = tuple(
        torch.empty(s.shape, dtype=s.dtype, device=dev) for s in xp.scratch_specs()
    )
    seen = set()
    for tokens in (96, 320, 200):
        x, ids, wts = _inputs(tokens, 100 + tokens)
        eager_out = torch.empty_like(x)
        binding = _bind(xp, x, ids, wts, eager_out, scratch, a4_prefill=True)
        launches = getattr(binding, "_impl", binding).a4_prefill_launches
        assert launches is not None
        seen.add((id(launches.quant), id(launches.fc1), id(launches.fc2)))
        moe.run(binding=binding)
        torch.cuda.synchronize()
        expected = eager_out.clone()
        eager_out.zero_()
        changed_x, changed_ids, changed_wts = _inputs(tokens, 500 + tokens)
        graph = torch.cuda.CUDAGraph()
        pointers = tuple(t.data_ptr() for t in (*scratch, eager_out))
        try:
            with kernel_resolution_guard("A4 prepared launches"):
                with torch.cuda.graph(graph):
                    moe.run(binding=binding)
                graph.replay()
                torch.cuda.synchronize()
                assert torch.equal(eager_out, expected), tokens
                x.copy_(changed_x)
                ids.copy_(changed_ids)
                wts.copy_(changed_wts)
                moe.run(binding=binding)
                changed_expected = eager_out.clone()
                assert not torch.equal(expected, changed_expected)
                for buffer in scratch:
                    buffer.fill_(77)
                eager_out.fill_(float("nan"))
                torch.cuda.synchronize()
                allocated = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                graph.replay()
                torch.cuda.synchronize()
                assert torch.cuda.memory_allocated() == allocated
                assert torch.cuda.max_memory_allocated() == allocated
                assert pointers == tuple(t.data_ptr() for t in (*scratch, eager_out))
                assert torch.equal(eager_out, changed_expected), tokens
        finally:
            graph.reset()
    # One compiled pipeline serves every live token count of the capacity.
    assert len(seen) == 1


@pytest.mark.parametrize(
    "intermediate_size,terms,capacity,warps,tokens,ready",
    [
        (128, 2, 320, 16, 131, False),
        (256, 1, 320, 8, 131, False),
        (256, 1, 3072, 8, 131, False),
        (256, 2, 3072, 8, 131, False),
        (256, 1, 3072, 16, 131, False),
        (256, 1, 3072, 8, 131, True),
        (256, 1, 3072, 8, 1537, False),
        (256, 1, 3072, 8, 1537, True),
        (320, 1, 320, 8, 131, False),
        (320, 2, 3072, 16, 131, False),
        (320, 1, 3072, 8, 1537, False),
        (320, 2, 3072, 8, 1537, True),
        (576, 1, 320, 8, 131, False),
    ],
)
def test_a4_csf_scale_readers_preserve_dense_graph_output(
    intermediate_size, terms, capacity, warps, tokens, ready, monkeypatch
):
    """Expanded and inline scales preserve every pipeline byte under replay."""
    import numpy as np

    from b12x._lib.quant.nvfp4_csf import Nvfp4CsfDecoder
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.moe import fused_moe as moe
    from b12x.moe.fused_moe._binding_ops import scale_buffers
    from b12x.moe.fused_moe._tuning import MoeDecodeConfig
    from b12x.moe._shared.kernels.w4a16.prefill_a4 import _carve_layout
    from .test_w4a16_csf_tp6 import _swizzled

    device = require_b12x()
    _env(monkeypatch, True, terms)
    monkeypatch.setenv("B12X_W4A16_A4_PREFILL_WARPS", str(warps))
    I = intermediate_size
    case = _make_case(17, I)
    case["plan"] = moe.plan_weights(
        source=case["plan"].source,
        activation=replace(case["plan"].activation, swiglu_limit=10.0),
        geometry=case["plan"].geometry,
    )
    for name, rows, columns in (("s13", 2 * I, H // 16), ("s2", H, I // 16)):
        expert = np.arange(E)[:, None, None]
        row = np.arange(rows)[None, :, None]
        group = np.arange(columns)[None, None, :]
        logical = 0x28 + (row // 64 + expert * 3) % 16 + (group + row) % 14
        # Two groups per atom force global replacement-word reads; other groups
        # retain base/code words.
        logical[:, :, 1::2] = 0x68 + (row + expert) % 8
        logical[:, 5, ::8] = 0
        logical[:, 6, ::8] = 1  # Flushed scales after native lifting.
        logical = logical.astype(np.uint8)
        case[name] = _swizzled(logical, device)
        case[name + "_log"] = (
            torch.from_numpy(logical).to(device).view(torch.float8_e4m3fn)
        )
    a1g = torch.linspace(800, 1100, E, device=device)
    a2g = torch.linspace(24, 56, E, device=device)
    inline = True
    owners = [_prepare(case, a1g, a2g, csf=True) for _ in range(2)]
    x, ids, wts = _inputs(tokens, 51)
    ids = ids.to(torch.int64 if warps == 16 else torch.int32)

    def routes():
        ids.remainder_(E - 2)  # Leave two experts empty as routing changes.
        ids[::17, 0] = -1
        ids[::19, 1] = E

    routes()
    bindings, outputs, scratches = [], [], []
    for index, owner in enumerate(owners):
        plan = moe.plan_execution(
            experts=owner,
            capacity=moe.ExecutionCapacity(max_tokens=capacity, top_k=TOPK),
            routing=moe.RoutingSpec(deterministic_output=True),
            invocation={"fast_math": True, "a4_prefill": True},
            override=MoeDecodeConfig(
                backend="w4a16",
                route_planner="internal",
                max_active_clusters=None,
                w4a16_route_mode="packed",
                csf_inline_scales=bool(index and inline),
            ),
        )
        scratch = tuple(
            torch.empty(s.shape, dtype=s.dtype, device=device)
            for s in plan.scratch_specs()
        )
        output = torch.empty_like(x)
        binding = _bind(
            plan,
            x,
            ids,
            wts,
            output,
            scratch,
            a4_prefill=True,
            scales_expanded=ready,
        )
        assert moe.uses_expanded_nvfp4_scales(
            plan, num_tokens=tokens, a4_prefill=True
        ) == (owner._impl.nvfp4_csf is not None and not (index and inline))
        if index and inline:
            assert scale_buffers(binding) == ([], [])
        bindings.append(binding)
        outputs.append(output)
        scratches.append(scratch)
    launches = [binding.a4_prefill_launches for binding in bindings]
    assert launches[1].csf_inline_scales is inline
    assert (launches[0].fc1 is launches[1].fc1) == (not inline)
    assert (launches[0].fc2 is launches[1].fc2) == (not inline)
    packed = owners[1]._impl.representation.value
    scale_scratch = (packed.w13_scale, packed.w2_scale)

    def pipeline_bytes(index):
        binding = bindings[index]
        regions, _ = _carve_layout(launches[index], tokens)
        raw = binding.intermediate_cache2.view(-1).view(torch.uint8)
        return [
            outputs[index].view(torch.uint8),
            binding.intermediate_cache13.view(-1)[: tokens * TOPK * H].view(
                torch.uint8
            ),
            *(raw.narrow(0, off, size) for off, size in regions[2:4]),
        ]

    def clear_pipeline(index):
        for tensor in (bindings[index].intermediate_cache13, *scratches[index]):
            tensor.view(torch.uint8).fill_(0x7F)

    def check_bytes():
        assert all(
            torch.equal(a, b)
            for a, b in zip(pipeline_bytes(0), pipeline_bytes(1), strict=True)
        )
        if inline:
            assert all(
                torch.all(buffer.view(torch.uint8) == 0x7F) for buffer in scale_scratch
            )

    def reject_expansion(method):
        def guarded(decoder, *args, **kwargs):
            if decoder.first is owners[1]._impl.nvfp4_csf.first:
                raise AssertionError(
                    "Prepared inline/caller-expanded scales must skip expansion"
                )
            return method(decoder, *args, **kwargs)

        return guarded

    if ready or inline:
        monkeypatch.setattr(
            Nvfp4CsfDecoder, "decode", reject_expansion(Nvfp4CsfDecoder.decode)
        )
    if inline:
        monkeypatch.setattr(
            Nvfp4CsfDecoder, "decode_all", reject_expansion(Nvfp4CsfDecoder.decode_all)
        )
    for buffer in scale_scratch:
        buffer.view(torch.uint8).fill_(0x7F)
    if ready and not inline:
        assert moe.expand_scales(owners[1])
    for index, binding in enumerate(bindings):
        clear_pipeline(index)
        moe.run(binding=binding)
    torch.cuda.synchronize()
    check_bytes()
    assert torch.isfinite(outputs[1]).all() and torch.count_nonzero(outputs[1])
    graph = torch.cuda.CUDAGraph()
    stable = (*scratches[1], *scale_scratch, outputs[1])
    pointers = tuple(t.data_ptr() for t in stable)
    try:
        with kernel_resolution_guard("A4 CSF prepared readers"):
            with torch.cuda.graph(graph):
                moe.run(binding=bindings[1])
            for seed in (61, 62):
                changed = _inputs(x.shape[0], seed)
                for target, source in zip((x, ids, wts), changed, strict=True):
                    target.copy_(source)
                routes()
                clear_pipeline(0)
                moe.run(binding=bindings[0])
                clear_pipeline(1)
                for buffer in scale_scratch:
                    buffer.view(torch.uint8).fill_(0x7F)
                if ready and not inline:
                    assert moe.expand_scales(owners[1])
                outputs[1].fill_(float("nan"))
                torch.cuda.synchronize()
                allocated = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                graph.replay()
                torch.cuda.synchronize()
                assert torch.cuda.memory_allocated() == allocated
                assert torch.cuda.max_memory_allocated() == allocated
                assert pointers == tuple(t.data_ptr() for t in stable)
                check_bytes()
                if not inline and not ready:
                    assert all(
                        not torch.all(buffer.view(torch.uint8) == 0x7F)
                        for buffer in scale_scratch
                    )
    finally:
        graph.reset()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("explicit", [False, True])
def test_a4_prefill_terms2_sizes_cache2_for_high_hidden_to_intermediate_ratio(
    explicit, monkeypatch
):
    """terms=2 sizes intermediate_cache2 for 2x activation planes when H / (top_k * I) >= 1.

    Previously, intermediate_cache2 was sized only as routed_rows * I * 2 bytes,
    which is smaller than terms=2 scratch bytes at H / (top_k * I) = 1.0 (e.g.
    GLM-5.3 TP4: H=4096, I=512, top_k=8), causing fits_buffers() to silently
    fall back to W4A16.
    """
    require_b12x()
    from b12x.moe import fused_moe as moe

    hidden_size, intermediate_size, num_experts, top_k, tokens = 2048, 256, 16, 8, 128
    _env(monkeypatch, True, 2)
    case = _make_case(31, intermediate_size, hidden_size, num_experts, top_k)
    invocation = {"fast_math": True}
    if explicit:
        case["plan"] = moe.plan_weights(
            source=case["plan"].source,
            activation=replace(case["plan"].activation, a4_prefill=True),
            geometry=case["plan"].geometry,
        )
        for name in (
            "B12X_W4A16_A4_PREFILL",
            "B12X_W4A16_A4_PREFILL_TERMS",
            "B12X_W4A16_A4_PREFILL_WARPS",
        ):
            monkeypatch.setenv(name, "invalid")
        invocation["a4_prefill"] = True
        invocation["a4_prefill_terms"] = 2

    a1g, a2g = _scales(case)
    experts = _prepare(case, a1g, a2g)
    xp = moe.plan_execution(
        experts=experts,
        capacity=moe.ExecutionCapacity(max_tokens=tokens, top_k=top_k),
        invocation=invocation,
    )
    x, ids, wts = _inputs(tokens, 32, hidden_size, num_experts, top_k)
    scratch = tuple(
        torch.empty(s.shape, dtype=s.dtype, device=x.device) for s in xp.scratch_specs()
    )
    out = torch.empty_like(x)
    binding = _bind(xp, x, ids, wts, out, scratch, a4_prefill=True)
    launches = getattr(binding, "_impl", binding).a4_prefill_launches
    assert launches is not None and launches.terms == 2
    moe.run(binding=binding)
    torch.cuda.synchronize()
    ref = _emulate(case, x, ids, wts, a1g, a2g, 2)
    rel = ((out.double() - ref).norm() / ref.norm()).item()
    assert rel < 4e-3, rel

    for bad in (True, "2"):
        with pytest.raises(TypeError, match="a4_prefill_terms"):
            moe.plan_execution(
                experts=experts,
                capacity=moe.ExecutionCapacity(max_tokens=tokens, top_k=top_k),
                invocation={"a4_prefill": True, "a4_prefill_terms": bad},
            )
    for bad in (0, 3):
        with pytest.raises(ValueError, match="a4_prefill_terms"):
            moe.plan_execution(
                experts=experts,
                capacity=moe.ExecutionCapacity(max_tokens=tokens, top_k=top_k),
                invocation={"a4_prefill": True, "a4_prefill_terms": bad},
            )
    with pytest.raises(ValueError, match="a4_prefill_terms"):
        moe.plan_execution(
            experts=experts,
            capacity=moe.ExecutionCapacity(max_tokens=tokens, top_k=top_k),
            invocation={"a4_prefill": False, "a4_prefill_terms": 2},
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_a4_prefill_shared_workspace_pool_rebuilds_for_terms2(monkeypatch):
    """A shared workspace pool materialized for terms=1 must rebuild for terms=2,
    and reuse the larger terms=2 storage when subsequently materialized for terms=1.
    """
    require_b12x()
    from b12x.moe import fused_moe as moe
    from b12x.moe.fused_moe import _impl as moe_impl

    hidden_size, intermediate_size, num_experts, top_k, tokens = 2048, 256, 16, 8, 128
    for name in (
        "B12X_W4A16_A4_PREFILL",
        "B12X_W4A16_A4_PREFILL_TERMS",
        "B12X_W4A16_A4_PREFILL_WARPS",
    ):
        monkeypatch.setenv(name, "invalid")
    case = _make_case(37, intermediate_size, hidden_size, num_experts, top_k)
    case["plan"] = moe.plan_weights(
        source=case["plan"].source,
        activation=replace(case["plan"].activation, a4_prefill=True),
        geometry=case["plan"].geometry,
    )
    a1g, a2g = _scales(case)
    experts = _prepare(case, a1g, a2g)

    plan_t1 = moe.plan_execution(
        experts=experts,
        capacity=moe.ExecutionCapacity(max_tokens=tokens, top_k=top_k),
        invocation={"fast_math": True, "a4_prefill": True, "a4_prefill_terms": 1},
    )
    # Also verify a4_prefill_terms=2 works when a4_prefill is omitted (inherited from ActivationSpec).
    plan_t2 = moe.plan_execution(
        experts=experts,
        capacity=moe.ExecutionCapacity(max_tokens=tokens, top_k=top_k),
        invocation={"fast_math": True, "a4_prefill_terms": 2},
    )

    x, ids, wts = _inputs(tokens, 32, hidden_size, num_experts, top_k)
    out = torch.empty_like(x)
    scratch_t1 = tuple(
        torch.empty(s.shape, dtype=s.dtype, device=x.device)
        for s in plan_t1.scratch_specs()
    )
    scratch_t2 = tuple(
        torch.empty(s.shape, dtype=s.dtype, device=x.device)
        for s in plan_t2.scratch_specs()
    )
    _bind(plan_t1, x, ids, wts, out, scratch_t1, a4_prefill=True)
    binding_t2 = _bind(plan_t2, x, ids, wts, out, scratch_t2, a4_prefill=True)
    launches = getattr(binding_t2, "_impl", binding_t2).a4_prefill_launches
    assert launches is not None and launches.terms == 2
    moe.run(binding=binding_t2)
    torch.cuda.synchronize()
    ref = _emulate(case, x, ids, wts, a1g, a2g, 2)
    rel = ((out.double() - ref).norm() / ref.norm()).item()
    assert rel < 4e-3, rel

    caps_t1 = plan_t1._prepared.state.scratch.caps
    caps_t2 = plan_t2._prepared.state.scratch.caps
    pool = moe_impl.allocate_tp_moe_workspace_pool()
    moe_impl.materialize_tp_moe_arena_workspaces(pool, caps=caps_t1)
    ws_t1 = next(iter(pool.workspaces.values()))
    cache2_t1_bytes = (
        ws_t1.intermediate_cache2.numel() * ws_t1.intermediate_cache2.element_size()
    )

    moe_impl.materialize_tp_moe_arena_workspaces(pool, caps=caps_t2)
    ws_t2 = next(iter(pool.workspaces.values()))
    cache2_t2_bytes = (
        ws_t2.intermediate_cache2.numel() * ws_t2.intermediate_cache2.element_size()
    )
    assert ws_t2 is not ws_t1
    assert cache2_t2_bytes > cache2_t1_bytes

    # Subsequent terms=1 materialization reuses the larger terms=2 workspace in place.
    moe_impl.materialize_tp_moe_arena_workspaces(pool, caps=caps_t1)
    assert next(iter(pool.workspaces.values())) is ws_t2

def _emulate_situ(case, x, ids, wts, a1g, a2g, terms=1):
    from b12x.moe._shared.kernels.activations import (
        SITU_DEFAULT_BETA,
        SITU_DEFAULT_LINEAR_BETA,
    )

    H = x.shape[-1]
    TOPK = ids.shape[-1]
    I = case["plan"].geometry.intermediate_size
    tokens = x.shape[0]
    flat = ids.flatten().long()
    xq = _qdq(x.float(), a1g.amin().reshape(1), terms).double()
    y = torch.zeros(tokens * TOPK, H, device=x.device, dtype=torch.float64)
    for e in torch.unique(flat).tolist():
        r = (flat == e).nonzero().flatten()
        w13 = _dequant_weight(case["w13"][e], case["s13_log"][e], case["g13"][e])
        gate = (xq[r // TOPK] @ w13[I:].T).float().to(torch.bfloat16).float()
        up = (xq[r // TOPK] @ w13[:I].T).float().to(torch.bfloat16).float()
        situ_gate = (
            SITU_DEFAULT_BETA
            * torch.tanh(gate / SITU_DEFAULT_BETA)
            * torch.sigmoid(gate)
        )
        situ_up = SITU_DEFAULT_LINEAR_BETA * torch.tanh(up / SITU_DEFAULT_LINEAR_BETA)
        act = (situ_gate * situ_up).to(torch.bfloat16).float()
        act = _qdq(act, a2g[e].reshape(1), terms).double()
        w2 = _dequant_weight(case["w2"][e], case["s2_log"][e], case["g2"][e])
        y[r] = (act @ w2.T).float().to(torch.bfloat16).double()
    return (y.view(tokens, TOPK, H) * wts.double().view(tokens, TOPK, 1)).sum(dim=1)


@pytest.mark.parametrize("intermediate_size", (256, 576))
@pytest.mark.parametrize("csf", (False, True))
def test_situ_a4_prefill_matches_emulation_and_replays(intermediate_size, csf):
    device = require_b12x()
    from b12x.moe import fused_moe as moe

    case = _make_case(
        73 + intermediate_size,
        hidden_size=512,
        intermediate_size=intermediate_size,
        num_experts=8,
        top_k=2,
    )
    case["plan"] = moe.plan_weights(
        source=case["plan"].source,
        activation=moe.ActivationSpec(
            mode="a16",
            nonlinearity="situ",
            io_dtype=torch.bfloat16,
            a4_prefill=True,
        ),
        geometry=case["plan"].geometry,
    )
    a1g, a2g = _scales(case)
    experts = _prepare(case, a1g, a2g, csf=csf)
    tokens = 256
    x, ids, wts = _inputs(tokens, 81, hidden_size=512, num_experts=8, top_k=2)

    plan_a4 = moe.plan_execution(
        experts=experts,
        capacity=moe.ExecutionCapacity(max_tokens=tokens, top_k=2),
        invocation={"a4_prefill": True, "fast_math": False},
    )
    plan_a16 = moe.plan_execution(
        experts=experts,
        capacity=moe.ExecutionCapacity(max_tokens=tokens, top_k=2),
        invocation={"a4_prefill": False, "fast_math": False},
    )
    sc_a4 = tuple(
        torch.empty(s.shape, dtype=s.dtype, device=device)
        for s in plan_a4.scratch_specs()
    )
    sc_a16 = tuple(
        torch.empty(s.shape, dtype=s.dtype, device=device)
        for s in plan_a16.scratch_specs()
    )
    out_a4 = torch.empty_like(x)
    out_a16 = torch.empty_like(x)
    b_a4 = _bind(plan_a4, x, ids, wts, out_a4, sc_a4, a4_prefill=True)
    b_a16 = _bind(plan_a16, x, ids, wts, out_a16, sc_a16, a4_prefill=False)
    assert b_a4.a4_prefill_launches is not None
    assert b_a16.a4_prefill_launches is None

    moe.run(binding=b_a4)
    moe.run(binding=b_a16)
    torch.cuda.synchronize()
    expected = _emulate_situ(case, x, ids, wts, a1g, a2g, 1)
    rel_l2 = ((out_a4.double() - expected).norm() / expected.norm()).item()
    assert rel_l2 < 5e-3, f"situ A4 prefill rel_l2={rel_l2}"
    assert torch.isfinite(out_a16).all() and torch.count_nonzero(out_a16)

    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            moe.run(binding=b_a4)
        out_a4.zero_()
        graph.replay()
        torch.cuda.synchronize()
        rel_l2_g = ((out_a4.double() - expected).norm() / expected.norm()).item()
        assert rel_l2_g < 5e-3, f"situ A4 graph replay rel_l2={rel_l2_g}"
    finally:
        graph.reset()


@pytest.mark.parametrize("intermediate_size", (256, 576))
@pytest.mark.parametrize("fused_topk_sum", (False, True))
def test_situ_a4_prefill_inline_csf_and_fused_topk_sum(
    intermediate_size, fused_topk_sum
):
    device = require_b12x()
    from b12x.moe import fused_moe as moe
    from b12x.moe.fused_moe._binding_ops import scale_buffers
    from b12x.moe.fused_moe._tuning import MoeDecodeConfig

    case = _make_case(
        97 + intermediate_size,
        hidden_size=512,
        intermediate_size=intermediate_size,
        num_experts=8,
        top_k=4,
    )
    case["plan"] = moe.plan_weights(
        source=case["plan"].source,
        activation=moe.ActivationSpec(
            mode="a16",
            nonlinearity="situ",
            io_dtype=torch.bfloat16,
            a4_prefill=True,
        ),
        geometry=case["plan"].geometry,
    )
    a1g, a2g = _scales(case)
    experts = _prepare(case, a1g, a2g, csf=True)
    tokens = 256
    x, ids, wts = _inputs(tokens, 103, hidden_size=512, num_experts=8, top_k=4)

    plan_inline = moe.plan_execution(
        experts=experts,
        capacity=moe.ExecutionCapacity(max_tokens=tokens, top_k=4),
        routing=moe.RoutingSpec(deterministic_output=not fused_topk_sum),
        invocation={"a4_prefill": True, "fast_math": False},
        override=MoeDecodeConfig(
            backend="w4a16",
            route_planner="internal",
            max_active_clusters=None,
            w4a16_route_mode="packed",
            csf_inline_scales=True,
        ),
    )
    plan_expanded = moe.plan_execution(
        experts=experts,
        capacity=moe.ExecutionCapacity(max_tokens=tokens, top_k=4),
        routing=moe.RoutingSpec(deterministic_output=True),
        invocation={"a4_prefill": True, "fast_math": False},
        override=MoeDecodeConfig(
            backend="w4a16",
            route_planner="internal",
            max_active_clusters=None,
            w4a16_route_mode="packed",
            csf_inline_scales=False,
        ),
    )
    sc_in = tuple(
        torch.empty(s.shape, dtype=s.dtype, device=device)
        for s in plan_inline.scratch_specs()
    )
    sc_ex = tuple(
        torch.empty(s.shape, dtype=s.dtype, device=device)
        for s in plan_expanded.scratch_specs()
    )
    out_in = torch.empty_like(x)
    out_ex = torch.empty_like(x)
    b_in = _bind(plan_inline, x, ids, wts, out_in, sc_in, a4_prefill=True)
    b_ex = _bind(plan_expanded, x, ids, wts, out_ex, sc_ex, a4_prefill=True)
    assert b_in.a4_prefill_launches is not None
    assert b_in.a4_prefill_launches.csf_inline_scales is True
    assert b_in.a4_prefill_launches.fused_topk_sum is fused_topk_sum
    assert scale_buffers(b_in) == ([], [])

    packed = experts._impl.representation.value
    scale_scratch = (packed.w13_scale, packed.w2_scale)
    for buf in scale_scratch:
        buf.view(torch.uint8).fill_(0x7F)
    moe.run(binding=b_in)
    torch.cuda.synchronize()
    assert all(torch.all(buf.view(torch.uint8) == 0x7F) for buf in scale_scratch)

    moe.run(binding=b_ex)
    torch.cuda.synchronize()
    expected = _emulate_situ(case, x, ids, wts, a1g, a2g, 1)
    rel_l2 = ((out_in.double() - expected).norm() / expected.norm()).item()
    assert rel_l2 < 6e-3, f"situ inline CSF rel_l2={rel_l2}"
    if not fused_topk_sum:
        assert torch.equal(out_in, out_ex)
