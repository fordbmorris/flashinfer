from __future__ import annotations

import pytest
import torch

from benchmarks.experimental.b12x.common import require_sm120
from b12x.norm import mhc
from b12x.testing.mhc import make_inputs, post_reference, pre_reference
from ._mhc import bind, mhc_session, prepare
from .test_mhc_lagged import _lagged_reference


@pytest.mark.parametrize(
    "backend,unaligned_weights,tile_m",
    [
        ("native", False, 16),
        ("tf32_fused", False, 16),
        ("tf32_fused", True, 16),
        ("tf32_fused", False, 32),
    ],
)
@pytest.mark.parametrize("phase", ["pre", "post_pre"])
@pytest.mark.parametrize("rows", [1, 8, 17, 32, 128, 256])
def test_fused_tf32_graph(phase, rows, backend, unaligned_weights, tile_m, mhc_session):
    device = require_sm120()
    hidden = 5120
    residual, x, fn, scale, bias = make_inputs(
        tokens=rows, hidden_size=hidden, seed=9137, device=device
    )
    if unaligned_weights:
        storage = torch.empty(fn.numel() + 1, dtype=fn.dtype, device=device)
        fn = storage[1:].view_as(fn).copy_(fn)
        assert fn.data_ptr() % 16 == 4
    incoming = (
        torch.tensor([0.75, -0.5, 0.25, 0.125], device=device)
        .expand(rows, -1)
        .contiguous()
    )
    norm = torch.linspace(0.5, 1.5, hidden, device=device).bfloat16()
    options = dict(
        pre_mix=incoming,
        norm_weight=norm,
        norm_eps=1e-20,
        rms_eps=1e-20,
        hc_eps=1e-6,
        sinkhorn_iters=20,
    )
    _, prev_post, prev_comb = pre_reference(
        residual, fn, scale, bias, rms_eps=1e-20, hc_eps=1e-6, sinkhorn_iters=20
    )
    args = (
        (residual, fn, scale, bias)
        if phase == "pre"
        else (
            x,
            residual,
            prev_post.contiguous(),
            prev_comb.contiguous(),
            fn,
            scale,
            bias,
        )
    )
    plan = prepare(
        mhc_session,
        phase,
        args,
        options,
        backend=backend,
        fused_tile_m=tile_m,
        lagged_prepare=backend == "native",
    )
    predicted = torch.empty_like(incoming)
    binding = bind(plan, pre_out=predicted)
    run = getattr(mhc, "run_" + phase)
    actual = run(*args, binding=binding, **options)
    torch.cuda.synchronize()
    mhc_session.freeze()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = run(*args, binding=binding, **options)
    for factor in (1.0, 0.5):
        residual.mul_(factor)
        binding.partials.fill_(float("nan"))
        binding.y.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        expected_residual = (
            residual
            if phase == "pre"
            else post_reference(x, residual, prev_post, prev_comb)
        )
        torch.testing.assert_close(actual[0], expected_residual, rtol=0, atol=8e-3)
        post, comb, y, pre = _lagged_reference(
            actual[0], fn, scale, bias, incoming, norm
        )
        for got, expected in ((actual[1], post), (actual[2], comb), (predicted, pre)):
            torch.testing.assert_close(got, expected, rtol=2e-5, atol=4e-5)
        torch.testing.assert_close(actual[3], y, rtol=1e-2, atol=8e-3)


@pytest.mark.parametrize("tile_m,k_splits", [(32, 10), (64, 10), (64, 16), (64, 20)])
@pytest.mark.parametrize("phase", ["pre", "post_pre"])
@pytest.mark.parametrize("rows", [517, 1024])
def test_fused_tf32_multistage_prefill_graph(
    phase, rows, tile_m, k_splits, mhc_session
):
    from b12x.norm.mhc._tuning import _fused_config
    from b12x.preparation import FrozenMapping

    device = require_sm120()
    hidden = 5120
    residual, x, fn, scale, bias = make_inputs(
        tokens=rows, hidden_size=hidden, seed=9137, device=device
    )
    incoming = (
        torch.tensor([0.75, -0.5, 0.25, 0.125], device=device)
        .expand(rows, -1)
        .contiguous()
    )
    norm = torch.linspace(0.5, 1.5, hidden, device=device).bfloat16()
    options = dict(
        pre_mix=incoming,
        norm_weight=norm,
        norm_eps=1e-20,
        rms_eps=1e-20,
        hc_eps=1e-6,
        sinkhorn_iters=20,
    )
    _, prev_post, prev_comb = pre_reference(
        residual, fn, scale, bias, rms_eps=1e-20, hc_eps=1e-6, sinkhorn_iters=20
    )
    args = (
        (residual, fn, scale, bias)
        if phase == "pre"
        else (
            x,
            residual,
            prev_post.contiguous(),
            prev_comb.contiguous(),
            fn,
            scale,
            bias,
        )
    )
    invocation = FrozenMapping(
        dict(
            operation=phase,
            output_mode="provided",
            expanded_residual=(phase == "pre"),
            lagged_mix=True,
            has_norm_weight=True,
            norm_weight_dtype="bfloat16",
            has_fn_bf16=False,
            rms_eps=1e-20,
            hc_eps=1e-6,
            sinkhorn_iters=20,
            norm_eps=1e-20,
        )
    )
    caps = mhc.Caps(device=device, max_tokens=rows, hidden_size=hidden)
    base_plan = mhc.plan(caps, invocation=invocation)
    config = _fused_config(base_plan.query, tile_m, k_splits)
    plan = mhc.plan(caps, invocation=invocation, override=config)
    plan = prepare(mhc_session, phase, args, options, plan=plan)
    predicted = torch.empty_like(incoming)
    binding = bind(plan, pre_out=predicted)
    assert binding.partials.shape == (rows, k_splits, 26)
    run = getattr(mhc, "run_" + phase)
    actual = run(*args, binding=binding, **options)
    torch.cuda.synchronize()
    mhc_session.freeze()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = run(*args, binding=binding, **options)
    for factor in (1.0, 0.5):
        residual.mul_(factor)
        binding.partials.fill_(float("nan"))
        binding.y.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        expected_residual = (
            residual
            if phase == "pre"
            else post_reference(x, residual, prev_post, prev_comb)
        )
        torch.testing.assert_close(actual[0], expected_residual, rtol=0, atol=8e-3)
        post, comb, y, pre = _lagged_reference(
            actual[0], fn, scale, bias, incoming, norm
        )
        for got, expected in ((actual[1], post), (actual[2], comb), (predicted, pre)):
            torch.testing.assert_close(got, expected, rtol=2e-5, atol=4e-5)
        torch.testing.assert_close(actual[3], y, rtol=1e-2, atol=8e-3)


@pytest.mark.parametrize("phase", ["pre", "post_pre"])
@pytest.mark.parametrize("fuse_norm", [True, False])
@pytest.mark.parametrize("rows", [52, 517, 1024, 4096])
def test_fused_tf32_non_lagged_graph(phase, fuse_norm, rows, mhc_session):
    """Non-lagged 2-stage TF32 fused mHC (hidden=4096) with CUDA graph replay."""
    from b12x.norm.mhc._tuning import _fused_config
    from b12x.preparation import FrozenMapping

    device = require_sm120()
    hidden = 4096
    residual, x, fn, scale, bias = make_inputs(
        tokens=rows, hidden_size=hidden, seed=9141, device=device
    )
    norm = (
        torch.linspace(0.5, 1.5, hidden, device=device).bfloat16()
        if fuse_norm
        else None
    )
    options = dict(
        norm_weight=norm,
        norm_eps=1e-6 if fuse_norm else 0.0,
        rms_eps=1e-6,
        hc_eps=1e-6,
        sinkhorn_iters=20,
    )
    _, prev_post, prev_comb = pre_reference(
        residual, fn, scale, bias, rms_eps=1e-6, hc_eps=1e-6, sinkhorn_iters=20
    )
    args = (
        (residual, fn, scale, bias)
        if phase == "pre"
        else (
            x,
            residual,
            prev_post.contiguous(),
            prev_comb.contiguous(),
            fn,
            scale,
            bias,
        )
    )
    invocation = FrozenMapping(
        dict(
            operation=phase,
            output_mode="provided",
            expanded_residual=(phase == "pre"),
            lagged_mix=False,
            has_norm_weight=fuse_norm,
            norm_weight_dtype="bfloat16" if fuse_norm else None,
            has_fn_bf16=False,
            rms_eps=1e-6,
            hc_eps=1e-6,
            sinkhorn_iters=20,
            norm_eps=1e-6 if fuse_norm else 0.0,
        )
    )
    caps = mhc.Caps(device=device, max_tokens=rows, hidden_size=hidden)
    base_plan = mhc.plan(caps, invocation=invocation)
    config = _fused_config(base_plan.query, 64, 8)
    plan = mhc.plan(caps, invocation=invocation, override=config)
    plan = prepare(mhc_session, phase, args, options, plan=plan)
    binding = bind(plan)
    assert binding.partials.shape == (rows, 8, 26)
    run = getattr(mhc, "run_" + phase)
    actual = run(*args, binding=binding, **options)
    torch.cuda.synchronize()
    mhc_session.freeze()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = run(*args, binding=binding, **options)
    for factor in (1.0, 0.5):
        residual.mul_(factor)
        binding.partials.view(torch.uint8).fill_(0xFF)
        binding.y.view(torch.uint8).fill_(0xFF)
        graph.replay()
        torch.cuda.synchronize()
        expected_residual = (
            residual
            if phase == "pre"
            else post_reference(x, residual, prev_post, prev_comb)
        )
        torch.testing.assert_close(actual[0], expected_residual, rtol=0, atol=8e-3)
        collapsed_ref, post_ref, comb_ref = pre_reference(
            actual[0], fn, scale, bias, rms_eps=1e-6, hc_eps=1e-6, sinkhorn_iters=20
        )
        for got, expected in ((actual[1], post_ref), (actual[2], comb_ref)):
            torch.testing.assert_close(got, expected, rtol=2e-5, atol=4e-5)
        y_ref = collapsed_ref.float()
        if fuse_norm:
            y_ref = (
                y_ref
                * torch.rsqrt(y_ref.square().mean(-1, keepdim=True) + 1e-6)
                * norm.float()
            )
        torch.testing.assert_close(actual[3], y_ref.bfloat16(), rtol=1e-2, atol=8e-3)


def test_fused_tf32_preparation_carries_resolved_pdl_and_separates_cache(monkeypatch):
    """Opposite PDL toggles in one preparation scope produce distinct cached TF32 programs."""
    from types import SimpleNamespace
    from b12x.norm.mhc import _fused_tf32, _preparation
    from b12x.norm.mhc._tuning import _fused_config

    _preparation._compile_mhc.cache_clear()
    monkeypatch.setattr("b12x._lib.utils.pdl.get_sm_version", lambda _dev: 120)
    monkeypatch.setattr(
        _preparation.torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(shared_memory_per_block_optin=101376),
    )
    monkeypatch.delenv("B12X_MHC_FUSED_PDL", raising=False)
    monkeypatch.delenv("B12X_SM120_CONSUMER_PDL", raising=False)

    caps = mhc.Caps(device=torch.device("cuda", 0), max_tokens=16, hidden_size=4096)
    invocation = dict(
        operation="post_pre",
        rms_eps=1e-6,
        hc_eps=1e-6,
        sinkhorn_iters=20,
        norm_eps=1e-6,
        has_norm_weight=True,
        norm_weight_dtype="bfloat16",
        lagged_mix=False,
    )
    fake_device = SimpleNamespace(identity=None)

    # Check both op-specific override and global fallback flow into query.controls and _NativeLaunch.
    monkeypatch.setenv("B12X_MHC_FUSED_PDL", "0")
    plan_off = _preparation.plan_mhc(caps, invocation=invocation)
    cfg = _fused_config(plan_off.query, 16, 16)
    native_off = _preparation._lower_native(plan_off.query, cfg, fake_device)
    assert plan_off.query.controls["B12X_MHC_FUSED_PDL_RESOLVED"] == "0"
    assert native_off.fused_pdl is False

    monkeypatch.delenv("B12X_MHC_FUSED_PDL", raising=False)
    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "0")
    plan_global_off = _preparation.plan_mhc(caps, invocation=invocation)
    assert plan_global_off.query.controls["B12X_MHC_FUSED_PDL_RESOLVED"] == "0"

    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "1")
    plan_on = _preparation.plan_mhc(caps, invocation=invocation)
    native_on = _preparation._lower_native(plan_on.query, cfg, fake_device)
    assert plan_on.query.controls["B12X_MHC_FUSED_PDL_RESOLVED"] == "1"
    assert native_on.fused_pdl is True

    # Verify _compile_mhc produces distinct cached entries and binds native.fused_pdl into both launchers.
    from contextlib import nullcontext

    recorded_pdl: list[tuple[str, bool]] = []
    monkeypatch.setattr(
        _preparation,
        "_fake_operands",
        lambda _qp, _ord, _ks: SimpleNamespace(
            mode=nullcontext(),
            tensors={
                name: torch.empty((1,))
                for name in (
                    "x",
                    "residual",
                    "out",
                    "prev_post",
                    "prev_comb",
                    "partials",
                    "fn",
                    "norm",
                    "scale",
                    "bias",
                    "mix",
                    "y",
                )
            },
        ),
    )

    def _fake_partial(**kwargs):
        recorded_pdl.append(("partial", kwargs["use_pdl"]))
        return ("partial_prog", kwargs["use_pdl"])

    def _fake_finalize(**kwargs):
        recorded_pdl.append(("finalize", kwargs["use_pdl"]))
        return ("finalize_prog", kwargs["use_pdl"])

    monkeypatch.setattr(_fused_tf32, "partial", _fake_partial)
    monkeypatch.setattr(_fused_tf32, "finalize", _fake_finalize)

    cfg_payload = cfg.to_dict()
    prog_off = _preparation.compile_mhc(
        _preparation.TUNING.encode_query(plan_off.query),
        cfg_payload,
        _preparation._native_payload(native_off),
        0,
    )
    prog_on = _preparation.compile_mhc(
        _preparation.TUNING.encode_query(plan_on.query),
        cfg_payload,
        _preparation._native_payload(native_on),
        0,
    )
    assert prog_off["partial"] == ("partial_prog", False)
    assert prog_off["finalize"] == ("finalize_prog", False)
    assert prog_on["partial"] == ("partial_prog", True)
    assert prog_on["finalize"] == ("finalize_prog", True)
    assert recorded_pdl == [
        ("partial", False),
        ("finalize", False),
        ("partial", True),
        ("finalize", True),
    ]
    _preparation._compile_mhc.cache_clear()

    # Verify runtime wrapper with _prepared does not re-read _fused_pdl_enabled.
    monkeypatch.undo()
    monkeypatch.setattr(
        _fused_tf32,
        "_fused_pdl_enabled",
        lambda _dev: (_ for _ in ()).throw(AssertionError("should not reread PDL env")),
    )
    launched: list[object] = []
    monkeypatch.setattr(
        _fused_tf32,
        "_launch",
        lambda kernel, family, operands, *, _prepared, constants: launched.append(
            _prepared
        ),
    )
    t = torch.empty((2, 4, 64), dtype=torch.bfloat16)
    _fused_tf32.partial(
        x=t[:, 0],
        residual=t,
        prev_post=torch.empty((2, 4)),
        prev_comb=torch.empty((2, 4, 4)),
        fn=torch.empty((24, 256)),
        partials=torch.empty((2, 2, 26)),
        out=t,
        _prepared="P",
    )
    _fused_tf32.finalize(
        residual=t,
        partials=torch.empty((2, 2, 26)),
        scale=torch.empty((3,)),
        bias=torch.empty((24,)),
        y=t[:, 0],
        post=torch.empty((2, 4)),
        comb=torch.empty((2, 4, 4)),
        norm_weight=torch.empty((64,), dtype=torch.bfloat16),
        rms_eps=1e-6,
        hc_eps=1e-6,
        norm_eps=1e-6,
        sinkhorn_iters=20,
        _prepared="F",
    )
    assert launched == ["P", "F"]


@pytest.mark.parametrize(
    ("phase", "lagged_mix", "rows", "expected_tm", "expected_ks"),
    [
        ("post_pre", False, 8, 64, 40),
        ("post_pre", False, 16, 64, 40),
        ("post_pre", False, 64, 64, 40),
        ("post_pre", False, 128, 64, 20),
        ("post_pre", False, 256, 64, 10),
        ("post_pre", False, 512, 64, 5),
        ("post_pre", True, 1, 64, 40),
        ("post_pre", True, 64, 64, 40),
        ("post_pre", True, 256, 64, 10),
        ("post_pre", True, 512, 64, 5),
        ("pre", False, 64, 64, 40),
        ("pre", True, 256, 64, 10),
    ],
)
def test_default_config_fused_tf32_graph_parity(
    phase, lagged_mix, rows, expected_tm, expected_ks, mhc_session
):
    device = require_sm120()
    hidden = 5120
    residual, x, fn, scale, bias = make_inputs(
        tokens=rows, hidden_size=hidden, seed=9137, device=device
    )
    incoming = (
        torch.tensor([0.75, -0.5, 0.25, 0.125], device=device)
        .expand(rows, -1)
        .contiguous()
    )
    norm = torch.linspace(0.5, 1.5, hidden, device=device).bfloat16()
    options = dict(
        norm_weight=norm,
        norm_eps=1e-20,
        rms_eps=1e-20,
        hc_eps=1e-6,
        sinkhorn_iters=20,
    )
    if lagged_mix:
        options["pre_mix"] = incoming
    _, prev_post, prev_comb = pre_reference(
        residual, fn, scale, bias, rms_eps=1e-20, hc_eps=1e-6, sinkhorn_iters=20
    )
    args = (
        (residual, fn, scale, bias)
        if phase == "pre"
        else (
            x,
            residual,
            prev_post.contiguous(),
            prev_comb.contiguous(),
            fn,
            scale,
            bias,
        )
    )
    plan = prepare(mhc_session, phase, args, options)
    if torch.cuda.get_device_capability(device) == (12, 1):
        cfg = plan.prepared.selection.config
        assert cfg.backend == "tf32_fused"
        assert cfg.projection_tile_m == expected_tm
        assert cfg.projection_k_splits == expected_ks
    predicted = torch.empty_like(incoming) if lagged_mix else None
    binding = bind(plan, pre_out=predicted)
    run = getattr(mhc, "run_" + phase)
    actual = run(*args, binding=binding, **options)
    torch.cuda.synchronize()
    mhc_session.freeze()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = run(*args, binding=binding, **options)
    for factor in (1.0, 0.5):
        residual.mul_(factor)
        binding.partials.fill_(float("nan"))
        binding.y.fill_(float("nan"))
        if predicted is not None:
            predicted.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        expected_residual = (
            residual
            if phase == "pre"
            else post_reference(x, residual, prev_post, prev_comb)
        )
        torch.testing.assert_close(actual[0], expected_residual, rtol=0, atol=8e-3)
        if lagged_mix:
            post, comb, y, pre = _lagged_reference(
                actual[0], fn, scale, bias, incoming, norm
            )
            for got, expected in (
                (actual[1], post),
                (actual[2], comb),
                (predicted, pre),
            ):
                torch.testing.assert_close(got, expected, rtol=2e-5, atol=4e-5)
            torch.testing.assert_close(actual[3], y, rtol=1e-2, atol=8e-3)
        else:
            mixed, post_exp, comb_exp = pre_reference(
                actual[0],
                fn,
                scale,
                bias,
                rms_eps=1e-20,
                hc_eps=1e-6,
                sinkhorn_iters=20,
            )
            for got, expected in ((actual[1], post_exp), (actual[2], comb_exp)):
                torch.testing.assert_close(got, expected, rtol=2e-5, atol=4e-5)
            inv_rms = torch.rsqrt(
                mixed.float().square().mean(dim=-1, keepdim=True) + 1e-20
            )
            y_exp = (mixed.float() * inv_rms * norm.float()).to(torch.bfloat16)
            torch.testing.assert_close(actual[3], y_exp, rtol=1e-2, atol=8e-3)


def test_compile_mhc_declares_and_wires_fallback_mxfp8_quant(monkeypatch):
    """compile_mhc declares fallback MXFP8 quantizers for non-fused lagged candidates and omits them when fused."""
    from contextlib import nullcontext
    from types import SimpleNamespace
    from b12x._lib.quant import mxfp8_rows
    from b12x.norm.mhc import _fused_tf32, _kernels, _preparation
    from b12x.norm.mhc._tuning import MhcConfig, _fused_config, _gram_proj_config

    _preparation._compile_mhc.cache_clear()
    monkeypatch.setattr(torch.cuda, "device", lambda _dev: nullcontext())
    monkeypatch.setattr("b12x._lib.utils.pdl.get_sm_version", lambda _dev: 120)
    monkeypatch.setattr(
        _preparation.torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(shared_memory_per_block_optin=101376),
    )
    monkeypatch.setattr(
        _preparation,
        "_fake_operands",
        lambda _qp, _ord, _ks: SimpleNamespace(
            mode=nullcontext(),
            tensors={
                name: torch.empty((1024, 5120)) if name == "out" else torch.empty((1,))
                for name in (
                    "x",
                    "residual",
                    "out",
                    "prev_post",
                    "prev_comb",
                    "partials",
                    "fn",
                    "fn_bf16",
                    "norm",
                    "scale",
                    "bias",
                    "mix",
                    "y",
                )
            },
        ),
    )
    monkeypatch.setattr(
        _fused_tf32, "partial", lambda **kw: ("fused_partial", kw["k_splits"])
    )
    monkeypatch.setattr(
        _fused_tf32, "finalize", lambda **kw: ("fused_finalize", kw["k_splits"])
    )
    monkeypatch.setattr(
        _fused_tf32,
        "finalize_mxfp8",
        lambda **kw: ("fused_finalize_mxfp8", kw["write_bf16"], kw["min_amax"]),
    )
    monkeypatch.setattr(
        _kernels, "_run_mhc_pre_prefill_gram_proj_launch", lambda **kw: ("gram_proj",)
    )
    monkeypatch.setattr(
        _kernels, "_run_mhc_finalize_gram_launch", lambda **kw: ("finalize_gram",)
    )

    quant_calls: list[tuple] = []

    def _fake_quant(
        k, dtype, sg, threads, order, min_amax, *, write_scale_rows, device_ordinal
    ):
        rec = (k, dtype, sg, threads, order, min_amax, write_scale_rows, device_ordinal)
        quant_calls.append(rec)
        return ("fallback_quant", rec)

    monkeypatch.setattr(mxfp8_rows, "_get_compiled_mxfp8_rows_quant", _fake_quant)

    caps = mhc.Caps(device=torch.device("cuda", 0), max_tokens=1024, hidden_size=5120)
    fake_device = SimpleNamespace(identity=None)

    def _compile_case(
        *, lagged_mix: bool, has_norm_weight: bool, cfg: MhcConfig, ordinal: int = 3
    ):
        plan = _preparation.plan_mhc(
            caps,
            invocation=dict(
                operation="pre",
                output_mode="provided",
                expanded_residual=True,
                rms_eps=1e-6,
                hc_eps=1e-6,
                sinkhorn_iters=20,
                norm_eps=1e-6,
                has_norm_weight=has_norm_weight,
                norm_weight_dtype="bfloat16",
                lagged_mix=lagged_mix,
            ),
        )
        native = _preparation._lower_native(plan.query, cfg, fake_device)
        progs = _preparation.compile_mhc(
            _preparation.TUNING.encode_query(plan.query),
            cfg.to_dict(),
            _preparation._native_payload(native),
            ordinal,
        )
        launchers = _preparation._launchers(plan.query, cfg, native, progs)
        return progs, launchers

    # 1. Lagged non-tf32_fused (tf32_gram_proj): declares and wires both fallback quantizers.
    quant_calls.clear()
    progs, launchers = _compile_case(
        lagged_mix=True, has_norm_weight=True, cfg=_gram_proj_config(32, 2), ordinal=3
    )
    assert "fallback_mxfp8_quant_m0" in progs and "fallback_mxfp8_quant_m1" in progs
    assert launchers["fallback_mxfp8_quant_m0"] == progs["fallback_mxfp8_quant_m0"]
    assert launchers["fallback_mxfp8_quant_m1"] == progs["fallback_mxfp8_quant_m1"]
    assert quant_calls == [
        (5120, torch.bfloat16, 4, 256, "linear", 0.0, False, 3),
        (5120, torch.bfloat16, 4, 256, "linear", 1e-4, False, 3),
    ]

    # 2. Lagged tf32_fused with has_norm_weight=False: declares and wires fallback quantizers.
    quant_calls.clear()
    plan_no_norm = _preparation.plan_mhc(
        caps,
        invocation=dict(
            operation="pre",
            output_mode="provided",
            expanded_residual=True,
            rms_eps=1e-6,
            hc_eps=1e-6,
            sinkhorn_iters=20,
            norm_eps=1e-6,
            has_norm_weight=False,
            norm_weight_dtype="bfloat16",
            lagged_mix=True,
        ),
    )
    fused_cfg = _fused_config(plan_no_norm.query, 64, 10)
    progs, launchers = _compile_case(
        lagged_mix=True, has_norm_weight=False, cfg=fused_cfg, ordinal=2
    )
    assert "fallback_mxfp8_quant_m0" in progs and "fallback_mxfp8_quant_m1" in progs
    assert (
        "fallback_mxfp8_quant_m0" in launchers
        and "fallback_mxfp8_quant_m1" in launchers
    )
    assert not any(k.startswith("finalize_mxfp8_") for k in progs)

    # 3. Lagged tf32_fused with projection_k_splits >= hidden_size // 32: falls back to quantizers.
    from dataclasses import replace

    quant_calls.clear()
    high_ks_cfg = replace(fused_cfg, projection_k_splits=5120 // 32)
    progs, launchers = _compile_case(
        lagged_mix=True, has_norm_weight=True, cfg=high_ks_cfg, ordinal=1
    )
    assert "fallback_mxfp8_quant_m0" in progs and "fallback_mxfp8_quant_m1" in progs
    assert (
        "fallback_mxfp8_quant_m0" in launchers
        and "fallback_mxfp8_quant_m1" in launchers
    )
    assert not any(k.startswith("finalize_mxfp8_") for k in progs)

    # 4. Fused-eligible lagged tf32_fused: declares finalize_mxfp8_* and omits fallback quantizers.
    quant_calls.clear()
    progs, launchers = _compile_case(
        lagged_mix=True, has_norm_weight=True, cfg=fused_cfg, ordinal=0
    )
    assert "finalize_mxfp8_b1_m1" in progs and "finalize_mxfp8_b1_m1" in launchers
    assert "fallback_mxfp8_quant_m0" not in progs
    assert "fallback_mxfp8_quant_m1" not in progs
    assert quant_calls == []

    # 5. Non-lagged plan: omits fallback quantizers to avoid unused declarations.
    quant_calls.clear()
    progs, _ = _compile_case(
        lagged_mix=False, has_norm_weight=True, cfg=fused_cfg, ordinal=0
    )
    assert "fallback_mxfp8_quant_m0" not in progs
    assert quant_calls == []
    _preparation._compile_mhc.cache_clear()


def test_run_finalize_or_mxfp8_uses_prepared_fallback_and_rejects_non_lagged(
    monkeypatch,
):
    """_run_finalize_or_mxfp8 dispatches directly to prepared fallback quantizers and rejects non-lagged MXFP8."""
    from types import SimpleNamespace
    from b12x._lib.quant import mxfp8_rows
    from b12x.norm.mhc import _impl

    monkeypatch.setattr(
        mxfp8_rows,
        "quantize_mxfp8_rows_cute",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("should not invoke fallback lookup")
        ),
    )

    events: list[tuple] = []
    y = torch.empty((16, 128), dtype=torch.bfloat16)
    fp8_vals = torch.empty((16, 128), dtype=torch.uint8)
    fp8_smma = torch.empty((512,), dtype=torch.uint8)
    dummy = torch.empty((1,))

    for min_amax, expected_key in (
        (0.0, "fallback_mxfp8_quant_m0"),
        (1e-4, "fallback_mxfp8_quant_m1"),
    ):
        events.clear()
        state = SimpleNamespace(
            query=SimpleNamespace(
                lagged_mix=True, has_norm_weight=True, hidden_size=128, max_tokens=16
            ),
            config=SimpleNamespace(backend="tf32_gram_proj", projection_k_splits=2),
            launchers={
                "finalize": lambda **kw: events.append(("finalize", kw["y"] is y)),
                expected_key: lambda src, vals, sr, smma: events.append(
                    (
                        expected_key,
                        src is y,
                        vals is fp8_vals,
                        sr is None,
                        smma is fp8_smma,
                    )
                ),
            },
        )
        _impl._run_finalize_or_mxfp8(
            state,
            residual=dummy,
            partials=dummy,
            scale=dummy,
            bias=dummy,
            y=y,
            post=dummy,
            comb=dummy,
            norm_weight=dummy,
            pre_mix=dummy,
            pre_out=dummy,
            fp8_values=fp8_vals,
            fp8_scale_mma=fp8_smma,
            write_bf16=True,
            min_amax=min_amax,
        )
        assert events == [
            ("finalize", True),
            (expected_key, True, True, True, True),
        ]

    with pytest.raises(ValueError, match="lagged_mix=True"):
        _impl._validate_mxfp8_outputs(
            fp8_vals,
            fp8_smma,
            tokens=16,
            hidden_size=128,
            device=fp8_vals.device,
            min_amax=1e-4,
            forbidden_tensors=(),
            lagged_mix=False,
        )
