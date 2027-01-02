# Copyright (c) 2026 by the b12x authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""CPU-runnable multi-GPU device-scoping tests for blockscaled epilogues and TC-GEMV runners."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from b12x._lib.utils import device as device_utils
from b12x.gemm.blockscaled import (
    _epilogues,
    _iq2_xs_gemv,
    _mxfp8_tc_gemv,
    _nrv2_tc_gemv,
    _nrv3_tc_gemv,
    _nvfp4_tc_gemv,
    _q8_0_tc_gemv,
)


class _FakeCudaTensor:
    """Minimal aligned CUDA tensor stand-in safe on CPU-only and 1-GPU hosts."""

    def __init__(
        self,
        device: str | torch.device,
        shape: tuple[int, ...] = (1, 128),
        *,
        dtype: torch.dtype = torch.bfloat16,
        ptr: int = 0x1000,
        contiguous: bool = True,
    ) -> None:
        self.device = torch.device(device)
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.dtype = dtype
        self._ptr = ptr
        self._contiguous = contiguous

    def data_ptr(self) -> int:
        return self._ptr

    def is_contiguous(self) -> bool:
        return self._contiguous

    def numel(self) -> int:
        n = 1
        for dim in self.shape:
            n *= dim
        return n

    def element_size(self) -> int:
        return torch.empty((), dtype=self.dtype).element_size()

    def stride(self, dim: int | None = None):
        strides = []
        acc = 1
        for size in reversed(self.shape):
            strides.append(acc)
            acc *= size
        strides.reverse()
        return strides[dim] if dim is not None else tuple(strides)

    def view(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], torch.dtype):
            new_dtype = shape[0]
            new_elem = torch.empty((), dtype=new_dtype).element_size()
            old_elem = self.element_size()
            if new_elem == old_elem:
                new_shape = self.shape
            else:
                total_bytes = self.numel() * old_elem
                new_shape = (total_bytes // new_elem,)
            return _FakeCudaTensor(
                self.device,
                new_shape,
                dtype=new_dtype,
                ptr=self._ptr,
                contiguous=self._contiguous,
            )
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        if shape == (-1,):
            shape = (self.numel(),)
        return _FakeCudaTensor(
            self.device,
            tuple(shape),
            dtype=self.dtype,
            ptr=self._ptr,
            contiguous=self._contiguous,
        )

    def __getitem__(self, item):
        if isinstance(item, slice):
            start = 0 if item.start is None else item.start
            stop = self.shape[0] if item.stop is None else item.stop
            return _FakeCudaTensor(
                self.device,
                (max(0, stop - start), *self.shape[1:]),
                dtype=self.dtype,
                ptr=self._ptr + start * self.element_size(),
                contiguous=self._contiguous,
            )
        raise TypeError(f"unsupported slice {item!r}")

    def permute(self, *dims):
        return _FakeCudaTensor(
            self.device,
            tuple(self.shape[d] for d in dims),
            dtype=self.dtype,
            ptr=self._ptr,
            contiguous=False,
        )


def _install_fake_cuda(monkeypatch: pytest.MonkeyPatch, *, initial: int = 0):
    state = {"current": initial, "entered": [], "streams_queried": []}

    @contextmanager
    def _fake_device(dev):
        if isinstance(dev, int):
            idx = dev
        else:
            parsed = torch.device(dev)
            if parsed.type != "cuda":
                raise RuntimeError(f"expected CUDA device, got {parsed}")
            idx = state["current"] if parsed.index is None else int(parsed.index)
        prev = state["current"]
        state["current"] = idx
        state["entered"].append(idx)
        try:
            yield
        finally:
            state["current"] = prev

    def _fake_current_stream(dev=None):
        if dev is None:
            idx = state["current"]
        elif isinstance(dev, int):
            idx = dev
        else:
            parsed = torch.device(dev)
            idx = state["current"] if parsed.index is None else int(parsed.index)
        state["streams_queried"].append((idx, state["current"]))
        return SimpleNamespace(cuda_stream=1000 + idx)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: state["current"])
    monkeypatch.setattr(torch.cuda, "device", _fake_device)
    monkeypatch.setattr(torch.cuda, "current_stream", _fake_current_stream)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev=None: SimpleNamespace(
            major=12, minor=1, multi_processor_count=48, L2_cache_size=24 << 20
        ),
    )
    return state


def _clear_all_caches() -> None:
    _mxfp8_tc_gemv.compile_mxfp8_tc_gemv.cache_clear()
    _mxfp8_tc_gemv.compile_mxfp8_tc_gemv_rope.cache_clear()
    _nvfp4_tc_gemv.compile_nvfp4_tc_gemv.cache_clear()
    _nrv2_tc_gemv.compile_nrv2_tc_gemv.cache_clear()
    _nrv3_tc_gemv.compile_nrv3_tc_gemv.cache_clear()
    _q8_0_tc_gemv.compile_q8_0_tc_gemv.cache_clear()
    _iq2_xs_gemv.compile_gemv.cache_clear()
    _epilogues.compile_swiglu_down.cache_clear()


def test_tc_gemv_and_swiglu_down_reject_invalid_ordinals_on_warm_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """bool/float/negative/None ordinals must fail closed even when ordinal 0/1 are cached."""
    _clear_all_caches()
    _install_fake_cuda(monkeypatch, initial=0)
    raw = SimpleNamespace(__b12x_programs__=())

    for mod in (
        _mxfp8_tc_gemv,
        _nvfp4_tc_gemv,
        _nrv2_tc_gemv,
        _nrv3_tc_gemv,
        _q8_0_tc_gemv,
        _iq2_xs_gemv,
    ):
        monkeypatch.setattr(mod, "b12x_compile", lambda *a, **k: raw)
    monkeypatch.setattr(_epilogues, "prefill_128x256_pdl_enabled", lambda _o: False)
    monkeypatch.setattr(_epilogues, "get_l2_cache_size", lambda _o: 24 << 20)
    monkeypatch.setattr(
        _epilogues, "_get_compiled_swiglu_mxfp8_rows_quant", lambda *a, **k: raw
    )
    monkeypatch.setattr(_epilogues, "_get_compiled_dense_gemm", lambda *a, **k: raw)

    swiglu_q = _epilogues.SwiGLUDownQuery(
        rows=128,
        width=256,
        padded_k=256,
        out_features=256,
        limit_finite=False,
        limit=0.0,
        round_silu=False,
        clamp_after_silu=False,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        residual_capable=False,
        write_scale_rows=False,
    )
    swiglu_payload = _epilogues.SWIGLU_DOWN_CONTRACT.encode_query(swiglu_q)

    # Warm caches for ordinals 0 and 1 so typed=False aliases (False/True/0.0/1.0) would hit if unvalidated.
    for ordinal in (0, 1):
        _mxfp8_tc_gemv.compile_mxfp8_tc_gemv(
            ordinal, 128, 256, 256, 8, 1, 4, use_pdl=False, use_dsmem=False
        )
        _mxfp8_tc_gemv.compile_mxfp8_tc_gemv_rope(
            ordinal, 128, 256, 256, 8, 1, 4, use_pdl=False, use_dsmem=False
        )
        _nvfp4_tc_gemv.compile_nvfp4_tc_gemv(
            ordinal, 128, 256, 256, 8, 1, 4, use_pdl=False, use_dsmem=False
        )
        _nrv2_tc_gemv.compile_nrv2_tc_gemv(
            ordinal, 128, 256, 8, 16, 1, 1, use_dsmem=False
        )
        _nrv3_tc_gemv.compile_nrv3_tc_gemv(
            ordinal, 128, 256, 8, 16, 1, 1, use_dsmem=False
        )
        _q8_0_tc_gemv.compile_q8_0_tc_gemv(ordinal, 128, 256, 8, 1, 4)
        _iq2_xs_gemv.compile_gemv(ordinal, 128, 256, 4)
        _epilogues.compile_swiglu_down(swiglu_payload, ordinal, 48, "cutedsl")

    for bad in (True, False, 0.0, 1.0, -1, None):
        with pytest.raises(ValueError, match="non-negative integer CUDA ordinal"):
            _mxfp8_tc_gemv.compile_mxfp8_tc_gemv(
                bad, 128, 256, 256, 8, 1, 4, use_pdl=False, use_dsmem=False
            )
        with pytest.raises(ValueError, match="non-negative integer CUDA ordinal"):
            _mxfp8_tc_gemv.compile_mxfp8_tc_gemv_rope(
                bad, 128, 256, 256, 8, 1, 4, use_pdl=False, use_dsmem=False
            )
        with pytest.raises(ValueError, match="non-negative integer CUDA ordinal"):
            _nvfp4_tc_gemv.compile_nvfp4_tc_gemv(
                bad, 128, 256, 256, 8, 1, 4, use_pdl=False, use_dsmem=False
            )
        with pytest.raises(ValueError, match="non-negative integer CUDA ordinal"):
            _nrv2_tc_gemv.compile_nrv2_tc_gemv(
                bad, 128, 256, 8, 16, 1, 1, use_dsmem=False
            )
        with pytest.raises(ValueError, match="non-negative integer CUDA ordinal"):
            _nrv3_tc_gemv.compile_nrv3_tc_gemv(
                bad, 128, 256, 8, 16, 1, 1, use_dsmem=False
            )
        with pytest.raises(ValueError, match="non-negative integer CUDA ordinal"):
            _q8_0_tc_gemv.compile_q8_0_tc_gemv(bad, 128, 256, 8, 1, 4)
        with pytest.raises(ValueError, match="non-negative integer CUDA ordinal"):
            _iq2_xs_gemv.compile_gemv(bad, 128, 256, 4)
        with pytest.raises(ValueError, match="non-negative integer CUDA ordinal"):
            _epilogues.compile_swiglu_down(swiglu_payload, bad, 48, "cutedsl")


def test_all_tc_gemv_runners_scope_compile_zero_and_launch_to_target_ordinal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every blockscaled TC-GEMV / SIMT-GEMV runner must compile, zero flags, and launch on ordinal 1 while ambient is 0."""
    _clear_all_caches()
    state = _install_fake_cuda(monkeypatch, initial=0)
    raw = SimpleNamespace(__b12x_programs__=())
    events: list[tuple[str, int, int | None]] = []

    def _record_compile(name):
        def _fn(*_args, **_kwargs):
            events.append((f"compile:{name}", state["current"], None))
            return raw

        return _fn

    def _record_run(name):
        def _fn(_raw, args):
            cu_stream = args[-1]
            events.append((f"run:{name}", state["current"], int(cu_stream)))

        return _fn

    def _record_zero(name):
        def _fn(_flags, cu_stream):
            events.append((f"zero:{name}", state["current"], int(cu_stream)))

        return _fn

    specs = [
        ("mxfp8", _mxfp8_tc_gemv, True),
        ("nvfp4", _nvfp4_tc_gemv, True),
        ("nrv2", _nrv2_tc_gemv, True),
        ("nrv3", _nrv3_tc_gemv, True),
        ("q8_0", _q8_0_tc_gemv, True),
        ("iq2_xs", _iq2_xs_gemv, False),
    ]
    for name, mod, has_zero in specs:
        monkeypatch.setattr(mod, "b12x_compile", _record_compile(name))
        monkeypatch.setattr(mod, "run_compiled", _record_run(name))
        if has_zero:
            monkeypatch.setattr(mod, "zero_u32_async", _record_zero(name))

    dev1 = torch.device("cuda", 1)
    dev0 = torch.device("cuda", 0)
    src = _FakeCudaTensor(dev1, (1, 256), dtype=torch.bfloat16, ptr=0x2000)
    vals = _FakeCudaTensor(dev1, (128, 256), dtype=torch.uint8, ptr=0x4000)
    scales = _FakeCudaTensor(dev1, (128, 8), dtype=torch.uint8, ptr=0x6000)
    out = _FakeCudaTensor(dev1, (1, 128), dtype=torch.bfloat16, ptr=0x8000)
    cos_sin = _FakeCudaTensor(dev1, (1, 64), dtype=torch.float32, ptr=0xA000)
    gs = _FakeCudaTensor(dev1, (1,), dtype=torch.float32, ptr=0xC000)
    lut = _FakeCudaTensor(dev1, (512,), dtype=torch.uint16, ptr=0xE000)
    ws = _FakeCudaTensor(dev1, (1 << 20,), dtype=torch.uint8, ptr=0x10000)
    bad_dev0 = _FakeCudaTensor(dev0, (1, 128), dtype=torch.bfloat16, ptr=0x20000)
    bad_cpu = _FakeCudaTensor("cpu", (1, 128), dtype=torch.bfloat16, ptr=0x30000)

    r_mxfp8 = _mxfp8_tc_gemv.compile_mxfp8_tc_gemv(
        1, 128, 256, 256, 8, 2, 4, use_pdl=False, use_dsmem=False
    )
    r_mxfp8_rope = _mxfp8_tc_gemv.compile_mxfp8_tc_gemv_rope(
        1, 128, 256, 256, 8, 2, 4, use_pdl=False, use_dsmem=False
    )
    r_nvfp4 = _nvfp4_tc_gemv.compile_nvfp4_tc_gemv(
        1, 128, 256, 256, 8, 2, 4, use_pdl=False, use_dsmem=False
    )
    r_nrv2 = _nrv2_tc_gemv.compile_nrv2_tc_gemv(
        1, 128, 512, 8, 16, 2, 1, use_dsmem=False
    )
    r_nrv3 = _nrv3_tc_gemv.compile_nrv3_tc_gemv(
        1, 128, 512, 8, 16, 2, 1, use_dsmem=False
    )
    r_q8 = _q8_0_tc_gemv.compile_q8_0_tc_gemv(1, 128, 256, 8, 2, 4)
    r_iq2 = _iq2_xs_gemv.compile_gemv(1, 128, 256, 4)

    r_mxfp8(src, vals, scales, out, ws, None, None)
    r_mxfp8_rope(src, vals, scales, out, cos_sin, ws, None, None)
    r_nvfp4(src, vals, scales, gs, out, ws, None, None)
    r_nrv2(src, vals, scales, out, ws, None, None)
    r_nrv3(src, vals, scales, out, ws, None, None)
    r_q8(src, vals, scales, out, ws, None, None)
    r_iq2(src, vals, lut, scales, out, None, None)

    assert state["current"] == 0
    for tag, active_dev, stream_handle in events:
        assert active_dev == 1, f"{tag} ran on ambient device {active_dev}"
        if not tag.startswith("compile:"):
            assert stream_handle == 1001, f"{tag} got wrong stream {stream_handle}"

    # Verify fail-closed operand device validation before launch or flag zeroing.
    before = len(events)
    for bad_out in (bad_dev0, bad_cpu):
        with pytest.raises(ValueError, match="output must reside on cuda:1"):
            r_mxfp8(src, vals, scales, bad_out, ws, None, None)
        with pytest.raises(ValueError, match="output must reside on cuda:1"):
            r_mxfp8_rope(src, vals, scales, bad_out, cos_sin, ws, None, None)
        with pytest.raises(ValueError, match="output must reside on cuda:1"):
            r_nvfp4(src, vals, scales, gs, bad_out, ws, None, None)
        with pytest.raises(ValueError, match="output must reside on cuda:1"):
            r_nrv2(src, vals, scales, bad_out, ws, None, None)
        with pytest.raises(ValueError, match="output must reside on cuda:1"):
            r_nrv3(src, vals, scales, bad_out, ws, None, None)
        with pytest.raises(ValueError, match="output must reside on cuda:1"):
            r_q8(src, vals, scales, bad_out, ws, None, None)
        with pytest.raises(ValueError, match="output must reside on cuda:1"):
            r_iq2(src, vals, lut, scales, bad_out, None, None)
    with pytest.raises(ValueError, match="flags must reside on cuda:1"):
        r_mxfp8(src, vals, scales, out, ws, bad_dev0, None)
    assert len(events) == before
    assert state["current"] == 0

    # Ambient device restores on launch error.
    def _boom(_raw, _args):
        assert state["current"] == 1
        raise RuntimeError("boom")

    monkeypatch.setattr(_mxfp8_tc_gemv, "run_compiled", _boom)
    with pytest.raises(RuntimeError, match="boom"):
        r_mxfp8(src, vals, scales, out, ws, None, None)
    assert state["current"] == 0


def test_tc_gemv_survives_cpu_only_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    """When CUDA is unavailable, compile and launch skip torch.cuda.device cleanly."""
    _clear_all_caches()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def _forbid_device(_dev):
        raise AssertionError(
            "torch.cuda.device must not be called when CUDA is unavailable"
        )

    monkeypatch.setattr(torch.cuda, "device", _forbid_device)
    raw = SimpleNamespace(__b12x_programs__=())
    monkeypatch.setattr(_q8_0_tc_gemv, "b12x_compile", lambda *a, **k: raw)
    monkeypatch.setattr(_q8_0_tc_gemv, "current_cuda_stream", lambda *_a: 77)
    monkeypatch.setattr(_q8_0_tc_gemv, "cuda_stream_from_int_or_current", lambda _s: 77)
    launched = []
    monkeypatch.setattr(
        _q8_0_tc_gemv, "run_compiled", lambda r, a: launched.append((r, a))
    )

    runner = _q8_0_tc_gemv.compile_q8_0_tc_gemv(1, 128, 256, 8, 1, 4)
    dev1 = torch.device("cuda", 1)
    runner(
        _FakeCudaTensor(dev1, (1, 256), dtype=torch.bfloat16),
        _FakeCudaTensor(dev1, (128, 256), dtype=torch.uint8),
        _FakeCudaTensor(dev1, (128, 8), dtype=torch.uint8),
        _FakeCudaTensor(dev1, (1, 128), dtype=torch.bfloat16),
        None,
        None,
        77,
    )
    # All-CPU operands and mixed CPU+CUDA operands must both fail closed against a cuda:1 runner.
    with pytest.raises(ValueError, match="source must reside on cuda:1, got cpu"):
        runner(
            _FakeCudaTensor("cpu", (1, 256), dtype=torch.bfloat16),
            _FakeCudaTensor("cpu", (128, 256), dtype=torch.uint8),
            _FakeCudaTensor("cpu", (128, 8), dtype=torch.uint8),
            _FakeCudaTensor("cpu", (1, 128), dtype=torch.bfloat16),
            None,
            None,
            77,
        )
    with pytest.raises(ValueError, match="source must reside on cuda:1, got cpu"):
        runner(
            _FakeCudaTensor("cpu", (1, 256), dtype=torch.bfloat16),
            _FakeCudaTensor(dev1, (128, 256), dtype=torch.uint8),
            _FakeCudaTensor(dev1, (128, 8), dtype=torch.uint8),
            _FakeCudaTensor(dev1, (1, 128), dtype=torch.bfloat16),
            None,
            None,
            77,
        )
    with pytest.raises(TypeError, match="source must be a torch.Tensor"):
        runner(
            object(),
            _FakeCudaTensor(dev1, (128, 256), dtype=torch.uint8),
            _FakeCudaTensor(dev1, (128, 8), dtype=torch.uint8),
            _FakeCudaTensor(dev1, (1, 128), dtype=torch.bfloat16),
            None,
            None,
            77,
        )
    assert len(launched) == 1


def test_epilogues_prepare_materialize_and_run_scope_to_target_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """prepare_dense_rope, prepare_dense_residual, prepare_tc_gemv_rope, run_encoded_dense_rope, and plan_swiglu_down scope to ordinal 1."""
    _clear_all_caches()
    state = _install_fake_cuda(monkeypatch, initial=0)
    raw = SimpleNamespace(__b12x_programs__=())
    events: list[tuple[str, int]] = []

    monkeypatch.setattr(
        _epilogues,
        "_get_compiled_dense_gemm",
        lambda **kw: (events.append(("dense_compile", state["current"])), raw)[1],
    )
    monkeypatch.setattr(
        _epilogues,
        "load_programs",
        lambda _p: events.append(("load_programs", state["current"])),
    )
    monkeypatch.setattr(
        _epilogues,
        "_cached_alpha_one",
        lambda dev: (
            events.append(("alpha_one", state["current"])),
            _FakeCudaTensor(dev, (1,), dtype=torch.float32),
        )[1],
    )
    monkeypatch.setattr(
        _epilogues,
        "compile_mxfp8_tc_gemv_rope",
        lambda *a, **k: (events.append(("tc_rope_compile", state["current"])), raw)[1],
    )
    monkeypatch.setattr(
        _epilogues,
        "_get_compiled_swiglu_mxfp8_rows_quant",
        lambda *a, **k: (
            events.append(("swiglu_quant_compile", state["current"])),
            raw,
        )[1],
    )
    monkeypatch.setattr(_epilogues, "prefill_128x256_pdl_enabled", lambda _o: False)
    monkeypatch.setattr(_epilogues, "get_l2_cache_size", lambda _o: 24 << 20)
    monkeypatch.setattr(_epilogues, "get_cutlass_dtype", lambda dt: dt)

    lowering = SimpleNamespace(
        m=16,
        n=256,
        k=256,
        l=1,
        kernel_c_l=1,
        ab_dtype="float8_e4m3fn",
        sf_dtype="float8_e8m0fnu",
        c_dtype="bfloat16",
        alpha_dtype="float32",
        sf_vec_size=32,
        mma_k=32,
        tile_k=64,
        mma_tiler_mn=(128, 128),
        cluster_shape_mn=(1, 1),
        policy=SimpleNamespace(split_k_slices=1),
        sm_count=48,
        load_path="tma",
        swap_ab=False,
        sfb_k_reuse=False,
        b_tile_major=False,
        alpha_is_one=True,
        plain_fp8=False,
        block_fp8=False,
        is_mxfp6=False,
        target_occupancy_override=None,
        programmatic_serialization=False,
        evict_first=False,
    )
    dense_plan = SimpleNamespace(
        prepared=SimpleNamespace(
            state=SimpleNamespace(
                core=SimpleNamespace(
                    lowering=lowering,
                    device=torch.device("cuda", 1),
                    alpha_one=None,
                )
            )
        )
    )
    rope_runner = _epilogues.prepare_dense_rope(dense_plan, head_dim=128)
    assert rope_runner is not None
    res_runner = _epilogues.prepare_dense_residual(dense_plan)
    assert res_runner is not None

    tc_plan = SimpleNamespace(
        prepared=SimpleNamespace(
            state=SimpleNamespace(
                device=torch.device("cuda", 1),
                query=SimpleNamespace(
                    recipe="mxfp8",
                    out_features=256,
                    in_features=256,
                    padded_in_features=256,
                    num_tokens=4,
                    rhs_prefetch_ready=False,
                ),
                config=SimpleNamespace(
                    mode="a16",
                    a16_backend="tc_gemv",
                    split_k=1,
                    mma_warps=4,
                    tile_n=16,
                    tc_gemv_dsmem=False,
                ),
            )
        )
    )
    tc_runner = _epilogues.prepare_tc_gemv_rope(tc_plan, head_dim=128)
    assert tc_runner is not None

    swiglu_q = _epilogues.SwiGLUDownQuery(
        rows=128,
        width=256,
        padded_k=256,
        out_features=256,
        limit_finite=False,
        limit=0.0,
        round_silu=False,
        clamp_after_silu=False,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        residual_capable=True,
        write_scale_rows=False,
    )
    plan = _epilogues.plan_swiglu_down(swiglu_q, device=torch.device("cuda", 1))
    detected = SimpleNamespace(ordinal=1, identity=SimpleNamespace(sm_count=48))
    selection = SimpleNamespace(config=SimpleNamespace(backend="cutedsl"))
    mat_state = plan._materialize(selection, detected)
    assert mat_state.device == torch.device("cuda", 1)

    assert state["current"] == 0
    assert events, "expected prepare and materialize events"
    for label, active_dev in events:
        assert active_dev == 1, f"{label} ran on ambient device {active_dev}"

    # Verify fail-closed plan_swiglu_down and prepare_* validation on invalid / mismatched devices.
    for bad_dev in (None, True, "not_a_device"):
        with pytest.raises(ValueError, match="valid torch.device"):
            _epilogues.plan_swiglu_down(swiglu_q, device=bad_dev)
    with pytest.raises(ValueError, match="mismatches plan device"):
        plan._materialize(
            selection,
            SimpleNamespace(ordinal=0, identity=SimpleNamespace(sm_count=48)),
        )
    for bad_ord in (True, False, -1, None):
        with pytest.raises(ValueError, match="non-negative integer CUDA ordinal"):
            plan._materialize(
                selection,
                SimpleNamespace(ordinal=bad_ord, identity=SimpleNamespace(sm_count=48)),
            )

    bad_tc_plan = SimpleNamespace(
        prepared=SimpleNamespace(
            state=SimpleNamespace(
                device=None,
                query=tc_plan.prepared.state.query,
                config=tc_plan.prepared.state.config,
            )
        )
    )
    with pytest.raises(ValueError, match="valid torch.device"):
        _epilogues.prepare_tc_gemv_rope(bad_tc_plan, head_dim=128)

    # Index-less torch.device("cuda") resolves to current_device (1), never hardcoded 0.
    state["current"] = 1
    idxless_plan = SimpleNamespace(
        prepared=SimpleNamespace(
            state=SimpleNamespace(
                device=torch.device("cuda"),
                query=tc_plan.prepared.state.query,
                config=tc_plan.prepared.state.config,
            )
        )
    )
    called_ordinals: list[int] = []
    monkeypatch.setattr(
        _epilogues,
        "compile_mxfp8_tc_gemv_rope",
        lambda ordinal, *a, **k: (called_ordinals.append(ordinal), raw)[1],
    )
    _epilogues.prepare_tc_gemv_rope(idxless_plan, head_dim=128)
    assert called_ordinals == [1]


def test_run_encoded_dense_rope_and_swiglu_down_state_run_scope_to_target_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_encoded_dense_rope and SwiGLUDownState.run must scope launches to cuda:1 and reject cross-device operands."""
    state = _install_fake_cuda(monkeypatch, initial=0)
    dev1 = torch.device("cuda", 1)
    dev0 = torch.device("cuda", 0)

    called_devices: list[tuple[str, int]] = []
    rope_runner = _epilogues.DenseRopeRunner(
        runner=lambda **_kw: called_devices.append(("encoded_rope", state["current"])),
        alpha_one=_FakeCudaTensor(dev1, (1,), dtype=torch.float32),
        lowering=None,
        rows=16,
        head_dim=128,
        rope_dim=64,
        rope_split=True,
        rope_inverse=False,
    )
    values = _FakeCudaTensor(dev1, (16, 128), dtype=torch.float8_e4m3fn)
    mma = _FakeCudaTensor(dev1, (1, 1, 1, 32, 4, 4), dtype=torch.uint8)
    w_vals = _FakeCudaTensor(dev1, (128, 128), dtype=torch.float8_e4m3fn)
    w_mma = _FakeCudaTensor(dev1, (1, 1, 1, 32, 4, 4), dtype=torch.uint8)
    out = _FakeCudaTensor(dev1, (16, 128), dtype=torch.bfloat16)
    angles = _FakeCudaTensor(dev1, (16, 64), dtype=torch.float32)

    assert (
        _epilogues.run_encoded_dense_rope(
            rope_runner, values, mma, w_vals, w_mma, out, angles
        )
        is True
    )
    assert called_devices == [("encoded_rope", 1)]
    assert state["current"] == 0

    with pytest.raises(ValueError, match="angles must reside on cuda:1"):
        _epilogues.run_encoded_dense_rope(
            rope_runner,
            values,
            mma,
            w_vals,
            w_mma,
            out,
            _FakeCudaTensor(dev0, (16, 64), dtype=torch.float32),
        )

    swiglu_q = _epilogues.SwiGLUDownQuery(
        rows=16,
        width=128,
        padded_k=128,
        out_features=128,
        limit_finite=False,
        limit=0.0,
        round_silu=False,
        clamp_after_silu=False,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        residual_capable=False,
        write_scale_rows=False,
    )
    sw_state = _epilogues.SwiGLUDownState(
        query=swiglu_q,
        device=dev1,
        swiglu_quant=lambda *a, **k: called_devices.append(
            ("swiglu_quant", state["current"])
        ),
        dense=lambda *a, **k: called_devices.append(("swiglu_dense", state["current"])),
        dense_residual=None,
        alpha_one=_FakeCudaTensor(dev1, (1,), dtype=torch.float32),
        writes_scale_rows=False,
        uses_128x256=False,
    )
    gate_up = _FakeCudaTensor(dev1, (16, 256), dtype=torch.bfloat16)
    sw_state.run(gate_up, values, None, mma, w_vals, w_mma, out)
    assert called_devices[-2:] == [("swiglu_quant", 1), ("swiglu_dense", 1)]
    assert state["current"] == 0

    with pytest.raises(ValueError, match="output must reside on cuda:1"):
        sw_state.run(
            gate_up,
            values,
            None,
            mma,
            w_vals,
            w_mma,
            _FakeCudaTensor(dev0, (16, 128), dtype=torch.bfloat16),
        )
    assert state["current"] == 0

    # run_tc_gemv_rope must reject a stream belonging to a different CUDA device.
    class _FakeCudaStream:
        def __init__(self, device, cuda_stream: int):
            self.device = device
            self.cuda_stream = cuda_stream

    monkeypatch.setattr(torch.cuda, "Stream", _FakeCudaStream)
    fake_stream_dev0 = _FakeCudaStream(dev0, 1000)
    tc_runner = _epilogues.TcGemvRopeRunner(
        runner=lambda *_a: called_devices.append(("tc_gemv_rope", state["current"])),
        tc_flags=None,
        head_dim=128,
        rope_dim=64,
        device=dev1,
    )
    src_bf16 = _FakeCudaTensor(dev1, (1, 128), dtype=torch.bfloat16)
    _epilogues.run_tc_gemv_rope(
        tc_runner,
        src_bf16,
        w_vals,
        w_mma,
        out,
        angles,
        None,
    )
    assert called_devices[-1] == ("tc_gemv_rope", 1)
    assert state["current"] == 0
    with pytest.raises(ValueError, match="source must reside on cuda:1, got cpu"):
        _epilogues.run_tc_gemv_rope(
            tc_runner,
            _FakeCudaTensor("cpu", (1, 128), dtype=torch.bfloat16),
            _FakeCudaTensor("cpu", (128, 128), dtype=torch.uint8),
            _FakeCudaTensor("cpu", (128, 4), dtype=torch.uint8),
            _FakeCudaTensor("cpu", (1, 128), dtype=torch.bfloat16),
            _FakeCudaTensor("cpu", (1, 64), dtype=torch.float32),
            None,
        )
    with pytest.raises(ValueError, match="stream must be on the operand device"):
        _epilogues.run_encoded_dense_rope(
            rope_runner,
            values,
            mma,
            w_vals,
            w_mma,
            out,
            angles,
            stream=fake_stream_dev0,
        )
    with pytest.raises(ValueError, match="stream must be on the operand device"):
        _epilogues.run_tc_gemv_rope(
            tc_runner,
            src_bf16,
            w_vals,
            w_mma,
            out,
            angles,
            None,
            stream=fake_stream_dev0,
        )
    assert state["current"] == 0

    # All-CPU operands fail closed on SwiGLUDownState.run, run_swiglu_down, and run_encoded_dense_rope.
    state["current"] = 1
    ambient_plan = _epilogues.plan_swiglu_down(swiglu_q, device=torch.device("cuda"))
    assert ambient_plan._device == dev1
    state["current"] = 0
    cpu_gate_up = _FakeCudaTensor("cpu", (16, 256), dtype=torch.bfloat16)
    cpu_vals = _FakeCudaTensor("cpu", (16, 128), dtype=torch.uint8)
    cpu_s_mma = _FakeCudaTensor("cpu", (1, 1, 1, 32, 4, 4), dtype=torch.uint8)
    cpu_w_vals = _FakeCudaTensor("cpu", (128, 128), dtype=torch.uint8)
    cpu_w_mma = _FakeCudaTensor("cpu", (1, 1, 1, 32, 4, 4), dtype=torch.uint8)
    cpu_out = _FakeCudaTensor("cpu", (16, 128), dtype=torch.bfloat16)
    cpu_angles = _FakeCudaTensor("cpu", (16, 64), dtype=torch.float32)
    with pytest.raises(ValueError, match="values_base must reside on cuda:1, got cpu"):
        _epilogues.run_encoded_dense_rope(
            rope_runner, cpu_vals, cpu_s_mma, cpu_w_vals, cpu_w_mma, cpu_out, cpu_angles
        )
    with pytest.raises(ValueError, match="gate_up must reside on cuda:1, got cpu"):
        sw_state.run(
            cpu_gate_up, cpu_vals, None, cpu_s_mma, cpu_w_vals, cpu_w_mma, cpu_out
        )
    object.__setattr__(
        ambient_plan,
        "_prepared",
        SimpleNamespace(
            closed=False,
            device=SimpleNamespace(ordinal=1),
            state=sw_state,
        ),
    )
    with pytest.raises(ValueError, match="plan and tensor device differ"):
        _epilogues.run_swiglu_down(
            ambient_plan,
            cpu_gate_up,
            cpu_vals,
            None,
            cpu_s_mma,
            cpu_w_vals,
            cpu_w_mma,
            cpu_out,
        )
    assert state["current"] == 0


def test_run_encoded_dense_rope_cpu_mock_runner_enforces_parity_and_skips_cuda_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A CPU mock DenseRopeRunner succeeds on all-CPU operands without entering torch.cuda.device and fails closed on CUDA operands or streams."""
    calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    class _FakeCudaStream:
        def __init__(self, device, cuda_stream: int):
            self.device = device
            self.cuda_stream = cuda_stream

    def _forbid_device(_dev):
        raise AssertionError(
            "torch.cuda.device must not be entered for a CPU DenseRopeRunner"
        )

    monkeypatch.setattr(torch.cuda, "device", _forbid_device)
    monkeypatch.setattr(torch.cuda, "Stream", _FakeCudaStream)

    cpu_runner = _epilogues.DenseRopeRunner(
        runner=lambda **kw: calls.append(
            (tuple(kw["a_tensor_gpu"].shape), tuple(kw["c_tensor_gpu"].shape))
        ),
        alpha_one=torch.ones((1,), dtype=torch.float32),
        lowering=None,
        rows=16,
        head_dim=128,
        rope_dim=64,
        rope_split=True,
        rope_inverse=False,
    )
    values = torch.zeros((16, 128), dtype=torch.float8_e4m3fn)
    mma = torch.zeros((1, 1, 1, 32, 4, 4), dtype=torch.uint8)
    w_vals = torch.zeros((128, 128), dtype=torch.float8_e4m3fn)
    w_mma = torch.zeros((1, 1, 1, 32, 4, 4), dtype=torch.uint8)
    out = torch.zeros((16, 128), dtype=torch.bfloat16)
    angles = torch.zeros((16, 64), dtype=torch.float32)

    for cuda_avail in (False, True):
        monkeypatch.setattr(torch.cuda, "is_available", lambda _v=cuda_avail: _v)
        assert (
            _epilogues.run_encoded_dense_rope(
                cpu_runner, values, mma, w_vals, w_mma, out, angles
            )
            is True
        )
    assert calls == [((16, 128, 1), (16, 128, 1)), ((16, 128, 1), (16, 128, 1))]

    # CUDA operands and CUDA streams fail closed against a CPU runner without invoking it.
    before = len(calls)
    with pytest.raises(ValueError, match="angles must reside on cpu, got cuda:0"):
        _epilogues.run_encoded_dense_rope(
            cpu_runner,
            values,
            mma,
            w_vals,
            w_mma,
            out,
            _FakeCudaTensor(torch.device("cuda", 0), (16, 64), dtype=torch.float32),
        )
    with pytest.raises(ValueError, match="values_base must reside on cpu, got cuda:1"):
        _epilogues.run_encoded_dense_rope(
            cpu_runner,
            _FakeCudaTensor(
                torch.device("cuda", 1), (16, 128), dtype=torch.float8_e4m3fn
            ),
            mma,
            w_vals,
            w_mma,
            out,
            angles,
        )
    with pytest.raises(ValueError, match="stream must be on the operand device"):
        _epilogues.run_encoded_dense_rope(
            cpu_runner,
            values,
            mma,
            w_vals,
            w_mma,
            out,
            angles,
            stream=_FakeCudaStream(torch.device("cuda", 0), 1000),
        )
    assert len(calls) == before


def test_quantized_epilogues_reject_cross_device_operands_and_runner() -> None:
    """_validate_quantized_epilogue_inputs must reject mismatched live operand devices."""
    dev1 = torch.device("cuda", 1)
    dev0 = torch.device("cuda", 0)
    fake_state = SimpleNamespace(
        config=SimpleNamespace(mode="quantized", fuse_swiglu=False),
        query=SimpleNamespace(
            recipe="mxfp8", num_tokens=16, in_features=128, source_aligned=True
        ),
        offsets=(0, 0, 0, 0),
        programs={"quantize": object()},
        required_workspace=64,
    )
    src = _FakeCudaTensor(dev1, (16, 128), dtype=torch.bfloat16, ptr=0x1000)
    ws = _FakeCudaTensor(dev1, (256,), dtype=torch.uint8, ptr=0x2000)
    ok_op = _FakeCudaTensor(dev1, (16, 128), dtype=torch.bfloat16, ptr=0x4000)
    bad_op = _FakeCudaTensor(dev0, (16, 128), dtype=torch.bfloat16, ptr=0x6000)

    assert (
        _epilogues._validate_quantized_epilogue_inputs(fake_state, src, ws, ok_op)
        is True
    )
    assert (
        _epilogues._validate_quantized_epilogue_inputs(fake_state, src, ws, bad_op)
        is False
    )


def test_cuda_device_scope_skips_torch_cuda_device_under_fake_tensor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FakeTensor operands must not enter torch.cuda.device during tracing (1-GPU host safe)."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from b12x.gemm.blockscaled._device_scope import cuda_device_scope

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    def _forbid_device(_dev):
        raise AssertionError("torch.cuda.device must not be entered for FakeTensor")

    monkeypatch.setattr(torch.cuda, "device", _forbid_device)
    # Allocate FakeTensor strictly on cuda:0 so 1-GPU CUDA hosts never hit invalid ordinal.
    with FakeTensorMode():
        fake_t = torch.empty((1, 128), device="cuda:0", dtype=torch.bfloat16)
        with cuda_device_scope(fake_t.device, fake_t):
            pass


def test_device_utils_current_cuda_stream_uses_explicit_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """cuda_stream_from_int_or_current(None, cuda:1) queries cuda:1 even if ambient is 0."""
    state = _install_fake_cuda(monkeypatch, initial=0)
    stream = device_utils.cuda_stream_from_int_or_current(None, torch.device("cuda", 1))
    assert int(stream) == 1001
    assert state["streams_queried"][-1] == (1, 0)
