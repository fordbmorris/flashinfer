"""SM121 (GB10) blockscaled TC-GEMV default-path CUDA-graph GPU parity tests."""

from __future__ import annotations

import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.gemm import blockscaled
from b12x.testing.reference.helpers import require_b12x

from .test_blockscaled_a16 import (
    assert_close,
    make_weight,
    make_workspace,
    prepared_execution,
)


@pytest.mark.parametrize(
    "recipe,m,n,k,expected_sk",
    [
        ("mxfp8", 17, 512, 4096, 2),
        ("mxfp8", 24, 1024, 4096, 1),
        ("mxfp8", 28, 2560, 5120, 1),
        ("mxfp8", 4, 8192, 1536, 4),
        ("mxfp8", 8, 4096, 6144, 4),
        ("mxfp8", 32, 4096, 4096, 2),
        ("nvfp4", 1, 5120, 5120, 1),
        ("nvfp4", 4, 4096, 4096, 1),
        ("nvfp4", 8, 6144, 4096, 1),
    ],
)
def test_sm121_blockscaled_tc_gemv_default_cuda_graph_parity(
    recipe, m, n, k, expected_sk
):
    device = require_b12x()
    if torch.cuda.get_device_capability(device) != (12, 1):
        pytest.skip("SM121 default-path GPU parity test")
    torch.manual_seed(7100 + m * 17 + n + k)
    weight, decoded, _ = make_weight(recipe, n, k)
    source = torch.randn(m, k, device=device, dtype=torch.bfloat16) * 0.25
    out = torch.full((m, n), float("nan"), device=device, dtype=torch.bfloat16)
    activation_mode = "auto" if recipe == "mxfp8" else "a16"
    ws = make_workspace(source, weight, activation_mode=activation_mode, out=out)
    if ws.numel():
        ws.fill_(255)
    with prepared_execution(
        source,
        weight,
        activation_mode=activation_mode,
        out=out,
        workspace=ws,
    ) as (_, plan):
        cfg = plan.selection.config
        assert cfg.mode == "a16"
        assert cfg.a16_backend == "tc_gemv"
        assert cfg.tile_n == 16
        assert cfg.split_k == expected_sk

        graph = torch.cuda.CUDAGraph()
        with kernel_resolution_guard("sm121 blockscaled tc_gemv capture"):
            with torch.cuda.graph(graph):
                blockscaled.mm(source, weight, out=out, workspace=ws, plan=plan)
            try:
                for step in range(3):
                    source.normal_(std=0.25)
                    out.fill_(float("nan"))
                    if ws.numel():
                        ws.fill_(255)
                    graph.replay()
                    torch.cuda.synchronize()
                    assert torch.isfinite(out).all()
                    ref = source.float() @ decoded.T
                    assert_close(out, ref)
            finally:
                graph.reset()


def test_sm121_mxfp8_tc_gemv_paired_k_and_m32_defaults() -> None:
    from dataclasses import replace

    from b12x.gemm.blockscaled._tuning import (
        BlockscaledConfig,
        BlockscaledQuery,
        TUNING,
    )
    from b12x.preparation import DeviceIdentity

    sm120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
    sm121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")

    def _q(m: int, n: int, k: int) -> BlockscaledQuery:
        return BlockscaledQuery(
            recipe="mxfp8",
            num_tokens=m,
            in_features=k,
            padded_in_features=k,
            out_features=n,
            source_contiguous=True,
            autotune_effort="default",
        )

    def _check(m: int, n: int, k: int, exp_sk: int, exp_warps: int) -> None:
        q = _q(m, n, k)
        cfg = TUNING.default_config(q, sm121)
        TUNING.validate_config(q, cfg, sm121)
        assert cfg == BlockscaledConfig(
            mode="a16",
            tile_m=16,
            tile_n=16,
            tile_k=64,
            split_k=exp_sk,
            mma_warps=exp_warps,
            a16_backend="tc_gemv",
        )
        choices = {c for _, c in TUNING.choices(q, sm121)}
        assert cfg in choices
        off = {c for _, c in TUNING.choices(replace(q, autotune_effort="off"), sm121)}
        assert off == {cfg}

    # Even chunks_per_warp (pair_steps alignment) across K=512, 1536, 3072, 5120, 6144, 7168.
    _check(4, 16384, 512, 1, 4)
    _check(1, 1024, 1536, 1, 4)
    _check(1, 2048, 1536, 4, 4)
    _check(8, 8192, 1536, 4, 4)
    _check(24, 8192, 1536, 1, 4)
    _check(32, 8192, 1536, 1, 4)
    _check(4, 8192, 3072, 2, 4)
    _check(8, 8192, 5120, 2, 4)
    _check(1, 4096, 6144, 4, 4)
    _check(16, 4096, 6144, 4, 4)
    _check(8, 8192, 7168, 2, 4)
    # Power-of-two multiples with chunks_per_split % 16 == 0 retain warps=8.
    _check(1, 4096, 4096, 4, 8)
    _check(8, 4096, 8192, 4, 8)
    _check(32, 4096, 4096, 2, 8)
    _check(32, 12288, 4096, 2, 8)
    _check(32, 2048, 4096, 1, 8)

    # SM121 cold-L2 decode extends TC-GEMV up to M=48 for 2048 <= N < 16384, K >= 2048.
    for m, n, k in (
        (33, 4096, 4096),
        (48, 3792, 4608),
        (48, 3280, 4608),
        (48, 4096, 4096),
        (48, 9216, 4608),
    ):
        q = _q(m, n, k)
        cfg = TUNING.default_config(q, sm121)
        TUNING.validate_config(q, cfg, sm121)
        assert cfg.mode == "a16"
        assert cfg.a16_backend == "tc_gemv"
        choices = {c for _, c in TUNING.choices(q, sm121)}
        assert cfg in choices
        assert all(c.mode == "a16" and c.a16_backend == "tc_gemv" for c in choices)

    # Below N=2048 or K=1536 at M=32, narrow K<2048 at M>32, LMHead N>=16384 at M>32,
    # or above M=48, SM121 stays on quantized.
    for m, n, k in (
        (32, 1024, 4096),
        (32, 4096, 1024),
        (33, 4096, 1536),
        (48, 16384, 4096),
        (49, 4096, 4096),
        (64, 4096, 4096),
    ):
        q = _q(m, n, k)
        cfg = TUNING.default_config(q, sm121)
        assert cfg == BlockscaledConfig(mode="quantized")
        choices = {c for _, c in TUNING.choices(q, sm121)}
        assert cfg in choices

    # SM120 defaults remain unchanged.
    q_sm120 = _q(4, 8192, 1536)
    assert TUNING.default_config(q_sm120, sm120) == BlockscaledConfig(
        mode="a16",
        tile_m=16,
        tile_n=16,
        tile_k=64,
        split_k=1,
        mma_warps=8,
        a16_backend="tc_gemv",
    )
    assert TUNING.default_config(_q(32, 8192, 4096), sm120) == BlockscaledConfig(
        mode="quantized"
    )
    assert TUNING.default_config(_q(48, 9216, 4608), sm120) == BlockscaledConfig(
        mode="quantized"
    )


def test_sm121_nvfp4_tc_gemv_chunk_k_and_warp_defaults() -> None:
    """SM121 NVFP4 TC-GEMV selects tile_n=64 for non-1024 K / short K=1024 and warps=8 on chunk_k=64."""
    from dataclasses import replace

    from b12x.gemm.blockscaled._tuning import (
        BlockscaledConfig,
        BlockscaledQuery,
        TUNING,
    )
    from b12x.preparation import DeviceIdentity

    sm120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
    sm121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    sm103 = DeviceIdentity("nvidia", (10, 3), 148, "NVIDIA B300")

    def _q(
        m: int,
        n: int,
        k: int,
        *,
        activation_mode: str = "a16",
        activation_scale_available: bool = False,
        workspace_nbytes: int | None = None,
    ) -> BlockscaledQuery:
        return BlockscaledQuery(
            recipe="nvfp4",
            num_tokens=m,
            in_features=k,
            padded_in_features=k,
            out_features=n,
            activation_mode=activation_mode,
            activation_scale_available=activation_scale_available,
            workspace_nbytes=workspace_nbytes,
            autotune_effort="default",
        )

    def _assert_contract(
        q: BlockscaledQuery, dev: DeviceIdentity | None, expected: BlockscaledConfig
    ) -> None:
        cfg = TUNING.default_config(q, dev)
        assert cfg == expected, (q, dev, cfg, expected)
        if dev is not None and dev.compute_capability in ((12, 0), (12, 1)):
            TUNING.validate_config(q, cfg, dev)
            TUNING.parameter_space(q, dev).validate(TUNING.config_payload(cfg))
            choices = {c for _, c in TUNING.choices(q, dev)}
            assert cfg in choices
            off = {c for _, c in TUNING.choices(replace(q, autotune_effort="off"), dev)}
            assert off == {cfg}

    def _tc(tile_n: int, split_k: int, warps: int) -> BlockscaledConfig:
        return BlockscaledConfig(
            mode="a16",
            tile_m=16,
            tile_n=tile_n,
            tile_k=64,
            split_k=split_k,
            mma_warps=warps,
            a16_backend="tc_gemv",
        )

    # Rule 1A: non-1024-multiple K (512..7680) uses tile_n=64 to keep chunk_k=256.
    for m, n, k, exp_sk in (
        (1, 1024, 1536, 2),
        (8, 2048, 1536, 2),
        (1, 4096, 1536, 1),
        (1, 1024, 2560, 2),
        (8, 2560, 2560, 2),
        (1, 3072, 2560, 1),
        (8, 4096, 2560, 1),
        (8, 8256, 2560, 1),
        (1, 16384, 2560, 1),
        (1, 24576, 2560, 1),
        (16, 24576, 2560, 1),
        (16, 32768, 2560, 1),
        (16, 65536, 2560, 1),
        (1, 4096, 512, 1),
        (8, 4096, 768, 1),
        (4, 4096, 1280, 1),
        (8, 4096, 1792, 1),
        (8, 1024, 3584, 2),
        (8, 4096, 3584, 1),
        (4, 4096, 6656, 1),
        (8, 4096, 7680, 1),
        # Short K=1024 wide-N (3072 <= N <= 16384, M <= 8).
        (1, 3072, 1024, 1),
        (8, 4096, 1024, 1),
        (8, 8192, 1024, 1),
        (8, 16384, 1024, 1),
    ):
        _assert_contract(_q(m, n, k), sm121, _tc(64, exp_sk, 4))

    # Auto mode with activation scale at M <= 8 inherits the same SM121 TC-GEMV defaults.
    _assert_contract(
        _q(4, 4096, 2560, activation_mode="auto", activation_scale_available=True),
        sm121,
        _tc(64, 1, 4),
    )

    # Zero caller workspace falls back to split_k=1 and still selects tile_n=64 for K >= 1536.
    _assert_contract(_q(4, 1536, 2560, workspace_nbytes=0), sm121, _tc(64, 1, 4))
    _assert_contract(_q(8, 2560, 2560, workspace_nbytes=0), sm121, _tc(64, 1, 4))
    # Short K < 1536 with N < 3072 stays on tile_n=16 even under zero workspace.
    _assert_contract(_q(4, 1024, 512, workspace_nbytes=0), sm121, _tc(16, 1, 4))

    # Rule 1B: narrow-N / K=1280 chunk_k=64 fallback uses mma_warps=8 for M <= 16.
    for m, n, k, exp_sk in (
        (1, 256, 1280, 2),
        (8, 640, 1280, 2),
        (1, 256, 1536, 2),
        (16, 512, 1536, 2),
        (1, 128, 2560, 2),
        (8, 320, 2560, 2),
        (12, 512, 2560, 2),
        (16, 640, 2560, 2),
        (8, 640, 3584, 2),
        (1, 1024, 1280, 1),
        (8, 2048, 1280, 1),
    ):
        _assert_contract(_q(m, n, k), sm121, _tc(16, exp_sk, 8))

    # Negative boundaries on SM121 remain unchanged.
    _assert_contract(_q(1, 1024, 512), sm121, _tc(16, 1, 4))
    _assert_contract(_q(8, 2048, 512), sm121, _tc(16, 1, 4))
    _assert_contract(_q(8, 2048, 1024), sm121, _tc(16, 1, 4))
    _assert_contract(_q(8, 24576, 1024), sm121, _tc(32, 1, 4))
    _assert_contract(_q(1, 4096, 4096), sm121, _tc(16, 1, 4))
    _assert_contract(_q(8, 5120, 5120), sm121, _tc(16, 1, 4))
    _assert_contract(_q(8, 24576, 4096), sm121, _tc(32, 1, 8))
    _assert_contract(_q(1, 151936, 2560), sm121, _tc(32, 1, 4))
    _assert_contract(_q(17, 640, 2560), sm121, _tc(16, 2, 4))
    _assert_contract(_q(32, 640, 2560), sm121, _tc(16, 2, 4))
    _assert_contract(_q(8, 4096, 1408), sm121, _tc(16, 1, 4))

    # SM120, SM103, and device=None defaults remain unchanged.
    _assert_contract(_q(1, 4096, 2560), sm120, _tc(16, 1, 4))
    _assert_contract(_q(8, 8256, 2560), sm120, _tc(16, 1, 4))
    _assert_contract(_q(8, 4096, 1024), sm120, _tc(16, 1, 4))
    _assert_contract(_q(8, 640, 2560), sm120, _tc(16, 2, 4))
    _assert_contract(_q(1, 2048, 1280), sm120, _tc(16, 1, 4))
    _assert_contract(_q(1, 24576, 2560), sm120, _tc(64, 1, 4))
    assert TUNING.default_config(_q(4, 4096, 2560), sm103) == BlockscaledConfig(
        mode="a16", tile_m=16, tile_n=128, tile_k=64, split_k=4
    )
    assert TUNING.default_config(_q(4, 4096, 2560), None) == BlockscaledConfig(
        mode="a16", tile_n=64, tile_k=64, split_k=1
    )

    # Fast parameter-space validation across a wide SM121/SM120 grid.
    for dev in (sm121, sm120):
        for m in (1, 4, 8, 12, 16, 17, 24, 32, 48, 64):
            for n in (256, 512, 640, 1024, 1536, 2048, 3072, 4096, 8256, 24576, 65536):
                if m > 32 and n < 1024:
                    continue
                for k in (512, 1024, 1280, 1536, 2048, 2560, 3584, 4096, 5120, 7680):
                    for ws in (None, 0):
                        q = _q(m, n, k, workspace_nbytes=ws)
                        cfg = TUNING.default_config(q, dev)
                        TUNING.validate_config(q, cfg, dev)
                        TUNING.parameter_space(q, dev).validate(
                            TUNING.config_payload(cfg)
                        )


def test_sm121_mxfp8_tc_gemv_small_n_split_k1_defaults() -> None:
    """SM121 MXFP8 TC-GEMV keeps split_k=1 on small-N K=2048 and unpaired-v4 K in {2560, 3584}."""
    from dataclasses import replace

    from b12x.gemm.blockscaled._tuning import (
        BlockscaledConfig,
        BlockscaledQuery,
        TUNING,
    )
    from b12x.preparation import DeviceIdentity

    sm120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
    sm121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")

    def _q(m: int, n: int, k: int) -> BlockscaledQuery:
        return BlockscaledQuery(
            recipe="mxfp8",
            num_tokens=m,
            in_features=k,
            padded_in_features=k,
            out_features=n,
            source_contiguous=True,
            autotune_effort="default",
        )

    def _check(
        q: BlockscaledQuery, dev: DeviceIdentity, exp_sk: int, exp_warps: int
    ) -> None:
        cfg = TUNING.default_config(q, dev)
        TUNING.validate_config(q, cfg, dev)
        assert cfg == BlockscaledConfig(
            mode="a16",
            tile_m=16,
            tile_n=16,
            tile_k=64,
            split_k=exp_sk,
            mma_warps=exp_warps,
            a16_backend="tc_gemv",
        )
        choices = {c for _, c in TUNING.choices(q, dev)}
        assert cfg in choices
        off = {c for _, c in TUNING.choices(replace(q, autotune_effort="off"), dev)}
        assert off == {cfg}

    # K=2048, N <= 2048, M <= 16: split_k=1 retains warps=8 without split-K overhead.
    for m in (1, 8, 16):
        for n in (1024, 1536, 2048):
            _check(_q(m, n, 2048), sm121, 1, 8)

    # K in {2560, 3584}, N <= 3072, M <= 16: split_k=1 preserves even v8 pairs on 4 warps.
    for k in (2560, 3584):
        for m in (1, 8, 16):
            for n in (1024, 1536, 2048, 2560, 3072):
                _check(_q(m, n, k), sm121, 1, 4)

    # Negative boundaries on SM121 retain split_k=2 / split_k=4.
    _check(_q(8, 2560, 2048), sm121, 2, 4)
    _check(_q(8, 3072, 2048), sm121, 2, 4)
    _check(_q(8, 4096, 2560), sm121, 2, 4)
    _check(_q(24, 4096, 2560), sm121, 2, 4)
    _check(_q(32, 4096, 2560), sm121, 2, 4)
    _check(_q(8, 4096, 3584), sm121, 2, 4)
    _check(_q(8, 1024, 3072), sm121, 2, 4)
    _check(_q(8, 1024, 4096), sm121, 4, 8)
    _check(_q(8, 1024, 5120), sm121, 2, 4)

    # SM120 and device=None remain unchanged.
    _check(_q(8, 1024, 2048), sm120, 1, 8)
    _check(_q(8, 1024, 2560), sm120, 1, 8)
    assert TUNING.default_config(_q(8, 1024, 2560), None) == BlockscaledConfig(
        mode="quantized"
    )


@pytest.mark.parametrize(
    "recipe,m,n,k,ws_zero,exp_tn,exp_sk,exp_warps",
    [
        ("nvfp4", 4, 2048, 2560, False, 64, 2, 4),
        ("nvfp4", 8, 4096, 2560, False, 64, 1, 4),
        ("nvfp4", 16, 24576, 2560, False, 64, 1, 4),
        ("nvfp4", 4, 4096, 1024, False, 64, 1, 4),
        ("nvfp4", 4, 1536, 2560, True, 64, 1, 4),
        ("nvfp4", 8, 640, 2560, False, 16, 2, 8),
        ("nvfp4", 4, 2048, 1280, False, 16, 1, 8),
        ("mxfp8", 8, 1024, 2048, False, 16, 1, 8),
        ("mxfp8", 16, 2048, 2560, False, 16, 1, 4),
        ("mxfp8", 4, 1536, 3584, False, 16, 1, 4),
    ],
)
def test_sm121_blockscaled_tc_gemv_tuned_defaults_cuda_graph_parity(
    recipe, m, n, k, ws_zero, exp_tn, exp_sk, exp_warps
):
    device = require_b12x()
    if torch.cuda.get_device_capability(device) != (12, 1):
        pytest.skip("SM121 default-path GPU parity test")
    torch.manual_seed(8300 + m * 31 + n + k)
    weight, decoded, _ = make_weight(recipe, n, k)
    source = torch.randn(m, k, device=device, dtype=torch.bfloat16) * 0.25
    out = torch.full((m, n), float("nan"), device=device, dtype=torch.bfloat16)
    activation_mode = "auto" if recipe == "mxfp8" else "a16"
    ws = (
        torch.empty(0, device=device, dtype=torch.uint8)
        if ws_zero
        else make_workspace(source, weight, activation_mode=activation_mode, out=out)
    )
    if ws.numel():
        ws.fill_(255)
    with prepared_execution(
        source,
        weight,
        activation_mode=activation_mode,
        out=out,
        workspace=ws,
    ) as (_, plan):
        cfg = plan.selection.config
        assert cfg.mode == "a16"
        assert cfg.a16_backend == "tc_gemv"
        assert cfg.tile_n == exp_tn
        assert cfg.split_k == exp_sk
        assert cfg.mma_warps == exp_warps

        graph = torch.cuda.CUDAGraph()
        with kernel_resolution_guard("sm121 tuned blockscaled tc_gemv capture"):
            with torch.cuda.graph(graph):
                blockscaled.mm(source, weight, out=out, workspace=ws, plan=plan)
            try:
                for _ in range(3):
                    source.normal_(std=0.25)
                    out.fill_(float("nan"))
                    if ws.numel():
                        ws.fill_(255)
                    graph.replay()
                    torch.cuda.synchronize()
                    assert torch.isfinite(out).all()
                    ref = source.float() @ decoded.T
                    assert_close(out, ref)
            finally:
                graph.reset()


def test_mxfp8_tc_gemv_swiglu_workspace_accounting_deducts_activation_staging() -> None:
    from dataclasses import replace

    from b12x.gemm.blockscaled._mxfp8_tc_gemv import mxfp8_tc_gemv_workspace_bytes
    from b12x.gemm.blockscaled._tuning import (
        BlockscaledQuery,
        TUNING,
        mxfp8_a16_tc_gemv_splits,
    )
    from b12x.preparation import DeviceIdentity

    sm121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    sm120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")

    # Exact #348 geometry: split_k=4 needs 263,168 B plus 24,576 B SwiGLU staging = 287,744 B.
    split4_bytes = mxfp8_tc_gemv_workspace_bytes(8, 2048, 4, 16)
    activation_bytes = ((8 * 1536 * 2 + 255) // 256) * 256
    assert split4_bytes == 263168
    assert activation_bytes == 24576

    base = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=8,
        in_features=1536,
        padded_in_features=1536,
        out_features=2048,
        activation_mode="a16",
        source_activation="swiglu_bf16",
        workspace_form="provided",
        workspace_nbytes=split4_bytes,
        autotune_effort="off",
    )

    # At workspace_nbytes=263,168, split_k=4 cannot fit alongside SwiGLU staging.
    assert 4 not in mxfp8_a16_tc_gemv_splits(base, 16, device=sm121)
    assert 4 not in mxfp8_a16_tc_gemv_splits(base, 16, device=sm120)
    for effort in ("off", "default", "audit"):
        q = replace(base, autotune_effort=effort)
        cfg = TUNING.default_config(q, sm121)
        TUNING.validate_config(q, cfg, sm121)
        assert cfg.mode == "a16"
        assert cfg.a16_backend == "tc_gemv"
        assert cfg.tile_n == 16
        assert cfg.split_k == 1
        choices = {c for _, c in TUNING.choices(q, sm121)}
        assert cfg in choices
        assert all(c.split_k != 4 for c in choices if c.a16_backend == "tc_gemv")
        if effort == "off":
            assert choices == {cfg}

    # One byte short of activation_bytes + split4_bytes still excludes split_k=4.
    q_short = replace(base, workspace_nbytes=activation_bytes + split4_bytes - 1)
    assert TUNING.default_config(q_short, sm121).split_k == 1
    TUNING.validate_config(q_short, TUNING.default_config(q_short, sm121), sm121)

    # Exact combined budget admits split_k=4 cleanly.
    q_exact = replace(base, workspace_nbytes=activation_bytes + split4_bytes)
    cfg_exact = TUNING.default_config(q_exact, sm121)
    TUNING.validate_config(q_exact, cfg_exact, sm121)
    assert cfg_exact.split_k == 4
    assert cfg_exact in {c for _, c in TUNING.choices(q_exact, sm121)}

    # Identity activation (0 B staging) retains split_k=4 at workspace_nbytes=263,168.
    q_ident = replace(base, source_activation="identity")
    cfg_ident = TUNING.default_config(q_ident, sm121)
    TUNING.validate_config(q_ident, cfg_ident, sm121)
    assert cfg_ident.split_k == 4


def test_sm121_mxfp8_tc_gemv_swiglu_provided_workspace_cuda_graph_parity() -> None:
    device = require_b12x()
    if torch.cuda.get_device_capability(device) != (12, 1):
        pytest.skip("SM121 default-path GPU parity test")
    torch.manual_seed(34801)
    m, n, k = 8, 2048, 1536
    weight, decoded, _ = make_weight("mxfp8", n, k)
    source = torch.randn(m, 2 * k, device=device, dtype=torch.bfloat16) * 0.25
    out = torch.full((m, n), float("nan"), device=device, dtype=torch.bfloat16)
    ws = torch.full((263168,), 255, device=device, dtype=torch.uint8)

    with prepared_execution(
        source,
        weight,
        activation_mode="a16",
        source_activation="swiglu_bf16",
        out=out,
        workspace=ws,
    ) as (_, plan):
        cfg = plan.selection.config
        assert cfg.mode == "a16"
        assert cfg.a16_backend == "tc_gemv"
        assert cfg.tile_n == 16
        assert cfg.split_k == 1

        graph = torch.cuda.CUDAGraph()
        with kernel_resolution_guard("sm121 mxfp8 tc_gemv swiglu tight workspace"):
            with torch.cuda.graph(graph):
                blockscaled.mm(
                    source,
                    weight,
                    out=out,
                    workspace=ws,
                    plan=plan,
                )
            try:
                for _ in range(3):
                    source.normal_(std=0.25)
                    out.fill_(float("nan"))
                    ws.fill_(255)
                    graph.replay()
                    torch.cuda.synchronize()
                    assert torch.isfinite(out).all()
                    gate, up = source[:, :k].float(), source[:, k:].float()
                    silu = (gate * torch.sigmoid(gate)).to(torch.bfloat16).float()
                    act = (silu * up).to(torch.bfloat16).float()
                    ref = act @ decoded.T
                    assert_close(out, ref)
            finally:
                graph.reset()
