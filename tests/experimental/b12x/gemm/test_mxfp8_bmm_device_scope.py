"""Multi-ordinal CUDA device and stream scoping tests for mxfp8_bmm."""

from __future__ import annotations

from contextlib import contextmanager
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch._subclasses.functional_tensor import FunctionalTensor, FunctionalTensorMode
from torch.fx.experimental.proxy_tensor import make_fx

from b12x.gemm._shared import mxfp8_bmm


class _FakeCudaTensor:
    """CPU-backed tensor proxy reporting an arbitrary CUDA device ordinal."""

    def __init__(self, tensor: torch.Tensor, device: torch.device):
        self._t = tensor
        self.device = device

    @property
    def is_cuda(self) -> bool:
        return self.device.type == "cuda"

    @property
    def is_meta(self) -> bool:
        return False

    @property
    def dtype(self) -> torch.dtype:
        return self._t.dtype

    @property
    def shape(self):
        return self._t.shape

    @property
    def ndim(self) -> int:
        return self._t.ndim

    def stride(self, dim: int | None = None):
        return self._t.stride() if dim is None else self._t.stride(dim)

    def data_ptr(self) -> int:
        return self._t.data_ptr()


def _install_two_ordinal_env(
    monkeypatch: pytest.MonkeyPatch,
    *,
    ambient: int = 0,
    capturing_by_ordinal: dict[int, bool] | None = None,
    initialized: bool | None = None,
):
    """Simulate two CUDA ordinals (0 -> 0xAAA0, 1 -> 0xBBB1) with per-ordinal capture state."""
    active = [ambient]
    streams = {0: 0xAAA0, 1: 0xBBB1}
    capturing = {0: False, 1: False}
    if capturing_by_ordinal:
        capturing.update(capturing_by_ordinal)
    entered: list[int] = []
    capture_probes: list[int] = []
    stream_probes: list[int] = []

    @contextmanager
    def fake_device(dev):
        prev = active[0]
        if isinstance(dev, int):
            idx = dev
        else:
            d = torch.device(dev)
            idx = prev if d.index is None else int(d.index)
        active[0] = idx
        entered.append(idx)
        try:
            yield
        finally:
            active[0] = prev

    def fake_is_capturing() -> bool:
        capture_probes.append(active[0])
        return capturing[active[0]]

    def fake_torch_current_stream(dev=None):
        if dev is None:
            idx = active[0]
        elif isinstance(dev, int):
            idx = dev
        else:
            d = torch.device(dev)
            idx = active[0] if d.index is None else int(d.index)
        stream_probes.append(idx)
        return SimpleNamespace(
            cuda_stream=streams[idx], device=torch.device("cuda", idx)
        )

    def fake_b12x_current_stream():
        return fake_torch_current_stream().cuda_stream

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    if initialized is not None:
        monkeypatch.setattr(torch.cuda, "is_initialized", lambda: initialized)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: active[0])
    monkeypatch.setattr(torch.cuda, "device", fake_device)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", fake_is_capturing)
    monkeypatch.setattr(torch.cuda, "current_stream", fake_torch_current_stream)
    monkeypatch.setattr(mxfp8_bmm, "current_cuda_stream", fake_b12x_current_stream)
    monkeypatch.setattr(
        mxfp8_bmm,
        "_record_stream_if_needed",
        lambda *_a, **_kw: None,
    )
    return active, streams, entered, capture_probes, stream_probes, capturing


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_compile_bmm_scopes_capture_check_and_stream_both_polarities(
    monkeypatch: pytest.MonkeyPatch,
    ambient: int,
    target: int,
) -> None:
    saved_cache = dict(mxfp8_bmm._LAUNCH_CACHE)
    mxfp8_bmm._LAUNCH_CACHE.clear()
    try:
        active, streams, _, capture_probes, stream_probes, capturing = (
            _install_two_ordinal_env(
                monkeypatch,
                ambient=ambient,
                capturing_by_ordinal={ambient: True, target: False},
            )
        )
        compile_events: list[tuple[int, object]] = []

        def fake_compile(_kernel, *args, compile_spec=None):
            del compile_spec
            compile_events.append((active[0], args[-1]))
            return SimpleNamespace(__b12x_programs__=())

        monkeypatch.setattr(mxfp8_bmm, "b12x_compile", fake_compile)

        # Polarity A: ambient ordinal is capturing, target ordinal is idle -> compile succeeds on target.
        mxfp8_bmm._compile(
            b_major=mxfp8_bmm._BMajor.K,
            groups=128,
            m=1,
            n=128,
            k=512,
            device=torch.device("cuda", target),
        )
        assert capture_probes == [target]
        assert stream_probes == [target]
        assert compile_events == [(target, streams[target])]
        assert active[0] == ambient

        # Polarity B: ambient ordinal is idle, target ordinal is capturing -> compile miss must raise.
        mxfp8_bmm._LAUNCH_CACHE.clear()
        capture_probes.clear()
        stream_probes.clear()
        compile_events.clear()
        capturing[ambient] = False
        capturing[target] = True

        with pytest.raises(
            RuntimeError, match="BMM MXFP8 compile miss during CUDA-graph capture"
        ):
            mxfp8_bmm._compile(
                b_major=mxfp8_bmm._BMajor.K,
                groups=128,
                m=1,
                n=128,
                k=512,
                device=torch.device("cuda", target),
            )
        assert capture_probes == [target]
        assert compile_events == []
        assert active[0] == ambient
    finally:
        mxfp8_bmm._LAUNCH_CACHE.clear()
        mxfp8_bmm._LAUNCH_CACHE.update(saved_cache)


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_compile_mla_query_projection_scopes_capture_check_and_stream_both_polarities(
    monkeypatch: pytest.MonkeyPatch,
    ambient: int,
    target: int,
) -> None:
    saved_cache = dict(mxfp8_bmm._MLA_QUERY_LAUNCH_CACHE)
    mxfp8_bmm._MLA_QUERY_LAUNCH_CACHE.clear()
    try:
        active, streams, _, capture_probes, stream_probes, capturing = (
            _install_two_ordinal_env(
                monkeypatch,
                ambient=ambient,
                capturing_by_ordinal={ambient: True, target: False},
            )
        )
        compile_events: list[tuple[int, object]] = []

        def fake_compile(_kernel, *args, compile_spec=None):
            del compile_spec
            compile_events.append((active[0], args[-1]))
            return SimpleNamespace(__b12x_programs__=())

        monkeypatch.setattr(mxfp8_bmm, "b12x_compile", fake_compile)

        # Polarity A: ambient ordinal is capturing, target ordinal is idle -> compile succeeds on target.
        mxfp8_bmm._compile_mla_query_projection(
            b_major=mxfp8_bmm._BMajor.K,
            groups=128,
            m=1,
            n=512,
            k=192,
            output_fp8=False,
            device=torch.device("cuda", target),
        )
        assert capture_probes == [target]
        assert stream_probes == [target]
        assert compile_events == [(target, streams[target])]
        assert active[0] == ambient

        # Polarity B: ambient ordinal is idle, target ordinal is capturing -> compile miss must raise.
        mxfp8_bmm._MLA_QUERY_LAUNCH_CACHE.clear()
        capture_probes.clear()
        stream_probes.clear()
        compile_events.clear()
        capturing[ambient] = False
        capturing[target] = True

        with pytest.raises(
            RuntimeError, match="MLA query compile miss during CUDA-graph capture"
        ):
            mxfp8_bmm._compile_mla_query_projection(
                b_major=mxfp8_bmm._BMajor.K,
                groups=128,
                m=1,
                n=512,
                k=192,
                output_fp8=False,
                device=torch.device("cuda", target),
            )
        assert capture_probes == [target]
        assert compile_events == []
        assert active[0] == ambient
    finally:
        mxfp8_bmm._MLA_QUERY_LAUNCH_CACHE.clear()
        mxfp8_bmm._MLA_QUERY_LAUNCH_CACHE.update(saved_cache)


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_launch_prepared_bmm_and_mla_scope_active_device_both_polarities(
    monkeypatch: pytest.MonkeyPatch,
    ambient: int,
    target: int,
) -> None:
    active, streams, _, _, _, _ = _install_two_ordinal_env(monkeypatch, ambient=ambient)
    dev = torch.device("cuda", target)
    launches: list[tuple[int, int]] = []

    def fake_compiled(*args):
        launches.append((active[0], int(args[-1])))

    fake_launch = mxfp8_bmm._Mxfp8Launch(compiled=fake_compiled, kernel=object())

    a = _FakeCudaTensor(torch.zeros((2, 1, 64), dtype=torch.bfloat16), dev)
    b_values = _FakeCudaTensor(torch.zeros((2, 64, 64), dtype=torch.uint8), dev)
    b_scales = _FakeCudaTensor(torch.zeros((2, 64, 2), dtype=torch.uint8), dev)
    out = _FakeCudaTensor(torch.zeros((2, 1, 64), dtype=torch.bfloat16), dev)
    q_pe = _FakeCudaTensor(torch.zeros((1, 2, 64), dtype=torch.bfloat16), dev)
    out_mla = _FakeCudaTensor(torch.zeros((1, 2, 128), dtype=torch.bfloat16), dev)

    mxfp8_bmm._launch_prepared(
        a,  # type: ignore[arg-type]
        b_values,  # type: ignore[arg-type]
        b_scales,  # type: ignore[arg-type]
        out,  # type: ignore[arg-type]
        launch=fake_launch,
    )
    assert launches == [(target, streams[target])]
    assert active[0] == ambient

    launches.clear()
    mxfp8_bmm._launch_prepared(
        a,  # type: ignore[arg-type]
        b_values,  # type: ignore[arg-type]
        b_scales,  # type: ignore[arg-type]
        out,  # type: ignore[arg-type]
        launch=fake_launch,
        stream=streams[target],
    )
    assert launches == [(target, streams[target])]
    assert active[0] == ambient

    launches.clear()
    mxfp8_bmm._launch_mla_query_prepared(
        a,  # type: ignore[arg-type]
        b_values,  # type: ignore[arg-type]
        b_scales,  # type: ignore[arg-type]
        q_pe,  # type: ignore[arg-type]
        None,
        out_mla,  # type: ignore[arg-type]
        launch=fake_launch,
        output_fp8=False,
    )
    assert launches == [(target, streams[target])]
    assert active[0] == ambient


def test_mxfp8_bmm_device_scope_skips_fake_and_fx_tracing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, _, entered, _, _, _ = _install_two_ordinal_env(monkeypatch, ambient=0)
    dev1 = torch.device("cuda", 1)

    with FakeTensorMode():
        fake_cuda = torch.empty((2, 4), dtype=torch.bfloat16, device=dev1)
        with mxfp8_bmm._cuda_device_scope(dev1, fake_cuda):
            pass
        with FunctionalTensorMode():
            func_fake = FunctionalTensor.to_functional(fake_cuda)
            with mxfp8_bmm._cuda_device_scope(dev1, func_fake):
                pass

    def _traced(x: torch.Tensor) -> torch.Tensor:
        with mxfp8_bmm._cuda_device_scope(dev1):
            return x + 1

    make_fx(_traced)(torch.zeros((2,), dtype=torch.bfloat16))
    assert entered == []


@pytest.mark.parametrize("ordinal", [0, 1])
def test_same_device_eager_launch_skips_device_context_and_tracing_probes(
    monkeypatch: pytest.MonkeyPatch,
    ordinal: int,
) -> None:
    active, streams, entered, _, _, _ = _install_two_ordinal_env(
        monkeypatch, ambient=ordinal, initialized=True
    )
    monkeypatch.setattr(
        mxfp8_bmm,
        "_is_tracing_or_fake",
        lambda *_args: (_ for _ in ()).throw(
            AssertionError("same-device eager launch must not probe tracing/fake state")
        ),
    )
    monkeypatch.setattr(
        mxfp8_bmm,
        "is_fake_or_meta_tensor",
        lambda *_args: (_ for _ in ()).throw(
            AssertionError("same-device eager launch must not probe fake/meta tensors")
        ),
    )
    monkeypatch.setattr(
        mxfp8_bmm,
        "cuda_device_context",
        lambda *_args: (_ for _ in ()).throw(
            AssertionError(
                "same-device eager launch must not build cuda_device_context"
            )
        ),
    )

    dev = torch.device("cuda", ordinal)
    launches: list[tuple[int, int]] = []

    def fake_compiled(*args):
        launches.append((active[0], int(args[-1])))

    fake_launch = mxfp8_bmm._Mxfp8Launch(compiled=fake_compiled, kernel=object())

    a = _FakeCudaTensor(torch.zeros((2, 1, 64), dtype=torch.bfloat16), dev)
    b_values = _FakeCudaTensor(torch.zeros((2, 64, 64), dtype=torch.uint8), dev)
    b_scales = _FakeCudaTensor(torch.zeros((2, 64, 2), dtype=torch.uint8), dev)
    out = _FakeCudaTensor(torch.zeros((2, 1, 64), dtype=torch.bfloat16), dev)
    q_pe = _FakeCudaTensor(torch.zeros((1, 2, 64), dtype=torch.bfloat16), dev)
    q_scale = _FakeCudaTensor(torch.ones((1,), dtype=torch.float32), dev)
    out_mla = _FakeCudaTensor(torch.zeros((1, 2, 128), dtype=torch.bfloat16), dev)

    mxfp8_bmm._launch_prepared(
        a,  # type: ignore[arg-type]
        b_values,  # type: ignore[arg-type]
        b_scales,  # type: ignore[arg-type]
        out,  # type: ignore[arg-type]
        launch=fake_launch,
    )
    mxfp8_bmm._launch_prepared(
        a,  # type: ignore[arg-type]
        b_values,  # type: ignore[arg-type]
        b_scales,  # type: ignore[arg-type]
        out,  # type: ignore[arg-type]
        launch=fake_launch,
        stream=streams[ordinal],
    )
    mxfp8_bmm._launch_mla_query_prepared(
        a,  # type: ignore[arg-type]
        b_values,  # type: ignore[arg-type]
        b_scales,  # type: ignore[arg-type]
        q_pe,  # type: ignore[arg-type]
        None,
        out_mla,  # type: ignore[arg-type]
        launch=fake_launch,
        output_fp8=False,
    )
    mxfp8_bmm._launch_mla_query_prepared(
        a,  # type: ignore[arg-type]
        b_values,  # type: ignore[arg-type]
        b_scales,  # type: ignore[arg-type]
        q_pe,  # type: ignore[arg-type]
        q_scale,  # type: ignore[arg-type]
        out_mla,  # type: ignore[arg-type]
        launch=fake_launch,
        output_fp8=True,
        stream=streams[ordinal],
    )

    assert entered == []
    assert launches == [(ordinal, streams[ordinal])] * 4
    assert active[0] == ordinal


@pytest.mark.parametrize("ordinal", [0, 1])
def test_same_device_compile_and_capture_guard_skip_redundant_device_context(
    monkeypatch: pytest.MonkeyPatch,
    ordinal: int,
) -> None:
    saved_bmm = dict(mxfp8_bmm._LAUNCH_CACHE)
    saved_mla = dict(mxfp8_bmm._MLA_QUERY_LAUNCH_CACHE)
    mxfp8_bmm._LAUNCH_CACHE.clear()
    mxfp8_bmm._MLA_QUERY_LAUNCH_CACHE.clear()
    try:
        active, streams, entered, capture_probes, stream_probes, capturing = (
            _install_two_ordinal_env(
                monkeypatch,
                ambient=ordinal,
                capturing_by_ordinal={ordinal: False},
                initialized=True,
            )
        )
        monkeypatch.setattr(
            mxfp8_bmm,
            "_is_tracing_or_fake",
            lambda *_args: (_ for _ in ()).throw(
                AssertionError("same-device compile must not probe tracing/fake state")
            ),
        )
        monkeypatch.setattr(
            mxfp8_bmm,
            "cuda_device_context",
            lambda *_args: (_ for _ in ()).throw(
                AssertionError("same-device compile must not build cuda_device_context")
            ),
        )
        compile_events: list[tuple[int, object]] = []

        def fake_compile(_kernel, *args, compile_spec=None):
            del compile_spec
            compile_events.append((active[0], args[-1]))
            return SimpleNamespace(__b12x_programs__=())

        monkeypatch.setattr(mxfp8_bmm, "b12x_compile", fake_compile)

        target_dev = torch.device("cuda", ordinal)
        mxfp8_bmm._compile(
            b_major=mxfp8_bmm._BMajor.K,
            groups=128,
            m=1,
            n=128,
            k=512,
            device=target_dev,
        )
        mxfp8_bmm._compile_mla_query_projection(
            b_major=mxfp8_bmm._BMajor.K,
            groups=128,
            m=1,
            n=512,
            k=192,
            output_fp8=False,
            device=target_dev,
        )
        assert entered == []
        assert capture_probes == [ordinal, ordinal]
        assert stream_probes == [ordinal, ordinal]
        assert compile_events == [(ordinal, streams[ordinal])] * 2
        assert active[0] == ordinal

        mxfp8_bmm._LAUNCH_CACHE.clear()
        mxfp8_bmm._MLA_QUERY_LAUNCH_CACHE.clear()
        capture_probes.clear()
        compile_events.clear()
        capturing[ordinal] = True

        with pytest.raises(
            RuntimeError, match="BMM MXFP8 compile miss during CUDA-graph capture"
        ):
            mxfp8_bmm._compile(
                b_major=mxfp8_bmm._BMajor.K,
                groups=128,
                m=1,
                n=128,
                k=512,
                device=target_dev,
            )
        with pytest.raises(
            RuntimeError, match="MLA query compile miss during CUDA-graph capture"
        ):
            mxfp8_bmm._compile_mla_query_projection(
                b_major=mxfp8_bmm._BMajor.K,
                groups=128,
                m=1,
                n=512,
                k=192,
                output_fp8=False,
                device=target_dev,
            )
        assert entered == []
        assert capture_probes == [ordinal, ordinal]
        assert compile_events == []
        assert active[0] == ordinal
    finally:
        mxfp8_bmm._LAUNCH_CACHE.clear()
        mxfp8_bmm._LAUNCH_CACHE.update(saved_bmm)
        mxfp8_bmm._MLA_QUERY_LAUNCH_CACHE.clear()
        mxfp8_bmm._MLA_QUERY_LAUNCH_CACHE.update(saved_mla)


@pytest.mark.parametrize(("ambient", "target"), [(0, 1), (1, 0)])
def test_cross_ordinal_launch_enters_and_restores_device_context_when_initialized(
    monkeypatch: pytest.MonkeyPatch,
    ambient: int,
    target: int,
) -> None:
    active, streams, entered, _, _, _ = _install_two_ordinal_env(
        monkeypatch, ambient=ambient, initialized=True
    )
    dev = torch.device("cuda", target)
    launches: list[tuple[int, int]] = []

    def fake_compiled(*args):
        launches.append((active[0], int(args[-1])))

    def failing_compiled(*_args):
        assert active[0] == target
        raise RuntimeError("boom")

    a = _FakeCudaTensor(torch.zeros((2, 1, 64), dtype=torch.bfloat16), dev)
    b_values = _FakeCudaTensor(torch.zeros((2, 64, 64), dtype=torch.uint8), dev)
    b_scales = _FakeCudaTensor(torch.zeros((2, 64, 2), dtype=torch.uint8), dev)
    out = _FakeCudaTensor(torch.zeros((2, 1, 64), dtype=torch.bfloat16), dev)
    q_pe = _FakeCudaTensor(torch.zeros((1, 2, 64), dtype=torch.bfloat16), dev)
    out_mla = _FakeCudaTensor(torch.zeros((1, 2, 128), dtype=torch.bfloat16), dev)

    ok_launch = mxfp8_bmm._Mxfp8Launch(compiled=fake_compiled, kernel=object())
    bad_launch = mxfp8_bmm._Mxfp8Launch(compiled=failing_compiled, kernel=object())

    current_device_calls = 0

    def counting_current_device() -> int:
        nonlocal current_device_calls
        current_device_calls += 1
        return active[0]

    monkeypatch.setattr(torch.cuda, "current_device", counting_current_device)

    mxfp8_bmm._launch_prepared(
        a,  # type: ignore[arg-type]
        b_values,  # type: ignore[arg-type]
        b_scales,  # type: ignore[arg-type]
        out,  # type: ignore[arg-type]
        launch=ok_launch,
    )
    assert current_device_calls == 1
    mxfp8_bmm._launch_mla_query_prepared(
        a,  # type: ignore[arg-type]
        b_values,  # type: ignore[arg-type]
        b_scales,  # type: ignore[arg-type]
        q_pe,  # type: ignore[arg-type]
        None,
        out_mla,  # type: ignore[arg-type]
        launch=ok_launch,
        output_fp8=False,
    )
    assert current_device_calls == 2
    assert entered == [target, target]
    assert launches == [(target, streams[target])] * 2
    assert active[0] == ambient

    with pytest.raises(RuntimeError, match="boom"):
        mxfp8_bmm._launch_prepared(
            a,  # type: ignore[arg-type]
            b_values,  # type: ignore[arg-type]
            b_scales,  # type: ignore[arg-type]
            out,  # type: ignore[arg-type]
            launch=bad_launch,
        )
    assert entered == [target, target, target]
    assert active[0] == ambient

    with pytest.raises(RuntimeError, match="boom"):
        mxfp8_bmm._launch_mla_query_prepared(
            a,  # type: ignore[arg-type]
            b_values,  # type: ignore[arg-type]
            b_scales,  # type: ignore[arg-type]
            q_pe,  # type: ignore[arg-type]
            None,
            out_mla,  # type: ignore[arg-type]
            launch=bad_launch,
            output_fp8=False,
        )
    assert entered == [target, target, target, target]
    assert active[0] == ambient


def test_device_scope_preserves_uninitialized_bare_non_cuda_fake_proxy_and_compile_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Uninitialized CUDA must not query current_device (no lazy CUDA init) and must
    #    still bypass torch.cuda.device for fake/functional/FX tracing.
    dev0 = torch.device("cuda", 0)
    dev1 = torch.device("cuda", 1)
    with monkeypatch.context() as mp:
        _, _, entered, _, _, _ = _install_two_ordinal_env(
            mp, ambient=0, initialized=False
        )
        mp.setattr(
            torch.cuda,
            "current_device",
            lambda: (_ for _ in ()).throw(
                AssertionError(
                    "must not call current_device when CUDA is uninitialized"
                )
            ),
        )
        with FakeTensorMode():
            fake0 = torch.empty((2, 4), dtype=torch.bfloat16, device=dev0)
            with mxfp8_bmm._cuda_device_scope(dev0, fake0):
                pass
            with FunctionalTensorMode():
                func_fake0 = FunctionalTensor.to_functional(fake0)
                with mxfp8_bmm._cuda_device_scope(dev0, func_fake0):
                    pass
        assert entered == []

    # 2. Initialized CUDA on ordinal 0: fake/functional/FX on cuda:0 and cuda:1 never
    #    enter torch.cuda.device; meta and cpu:0 never take the CUDA fast path; bare
    #    torch.device("cuda") (index=None) falls back to cuda_device_context.
    with monkeypatch.context() as mp:
        _, _, entered, _, _, _ = _install_two_ordinal_env(
            mp, ambient=0, initialized=True
        )
        assert not mxfp8_bmm._is_same_active_cuda_device(torch.device("cpu", 0))
        assert not mxfp8_bmm._is_same_active_cuda_device(torch.device("meta"))
        assert not mxfp8_bmm._is_same_active_cuda_device(torch.device("cuda"))

        meta_tensor = torch.empty((2, 4), dtype=torch.bfloat16, device="meta")
        with mxfp8_bmm._cuda_device_scope(meta_tensor.device, meta_tensor):
            pass
        with mxfp8_bmm._cuda_device_scope(torch.device("cpu", 0)):
            pass

        with FakeTensorMode():
            fake0 = torch.empty((2, 4), dtype=torch.bfloat16, device=dev0)
            fake1 = torch.empty((2, 4), dtype=torch.bfloat16, device=dev1)
            with mxfp8_bmm._cuda_device_scope(dev0, fake0):
                pass
            with mxfp8_bmm._cuda_device_scope(dev1, fake1):
                pass
            with FunctionalTensorMode():
                with mxfp8_bmm._cuda_device_scope(
                    dev1, FunctionalTensor.to_functional(fake1)
                ):
                    pass

        def _traced(x: torch.Tensor) -> torch.Tensor:
            with mxfp8_bmm._cuda_device_scope(dev0):
                y = x + 1
            with mxfp8_bmm._cuda_device_scope(dev1):
                return y + 2

        make_fx(_traced)(torch.zeros((2,), dtype=torch.bfloat16))
        assert entered == []

        # Concrete bare torch.device("cuda") falls through to cuda_device_context.
        with mxfp8_bmm._cuda_device_scope(torch.device("cuda")):
            pass
        assert entered == [0]
        entered.clear()

        # 3a. Under is_compiling(), never probe is_initialized, current_device, or enter
        #     torch.cuda.device.
        mp.setattr(torch.compiler, "is_compiling", lambda: True)
        mp.setattr(
            torch.cuda,
            "is_initialized",
            lambda: (_ for _ in ()).throw(
                AssertionError("must not call is_initialized while compiling")
            ),
        )
        mp.setattr(
            torch.cuda,
            "current_device",
            lambda: (_ for _ in ()).throw(
                AssertionError("must not call current_device while compiling")
            ),
        )
        assert not mxfp8_bmm._is_same_active_cuda_device(dev0)
        with mxfp8_bmm._cuda_device_scope(dev0):
            pass
        with mxfp8_bmm._cuda_device_scope(dev1):
            pass
        assert entered == []

    # 3b. Real torch.compile(fullgraph=True) traces cleanly without calling
    #     cuda_device_context (keep torch.cuda.device as a real class so Dynamo's
    #     internal isinstance(..., torch.cuda.device) checks remain valid on CUDA hosts).
    compile_entered: list[object] = []
    orig_cuda_device_context = mxfp8_bmm.cuda_device_context

    def _record_device_context(dev):
        compile_entered.append(dev)
        return orig_cuda_device_context(dev)

    monkeypatch.setattr(mxfp8_bmm, "cuda_device_context", _record_device_context)

    @torch.compile(backend="eager", fullgraph=True)
    def _compiled(x: torch.Tensor) -> torch.Tensor:
        with mxfp8_bmm._cuda_device_scope(dev0, x):
            y = x + 1
        with mxfp8_bmm._cuda_device_scope(dev1, x):
            return y + 2

    out = _compiled(torch.zeros((2,), dtype=torch.bfloat16))
    assert torch.equal(out, torch.full((2,), 3.0, dtype=torch.bfloat16))
    assert compile_entered == []


def test_same_device_check_honors_pre_import_and_dynamic_device_patches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dev0 = torch.device("cuda", 0)
    dev1 = torch.device("cuda", 1)
    entered: list[object] = []

    @contextmanager
    def _record_device_context(dev):
        entered.append(dev)
        yield

    # 1. With unpatched torch.cuda.current_device, dynamic patches to
    #    torch._C._cuda_getDevice are honored immediately (no import-time capture).
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_initialized", lambda: True)
        mp.setattr(mxfp8_bmm, "cuda_device_context", _record_device_context)
        mp.setattr(torch._C, "_cuda_getDevice", lambda: 0, raising=False)

        assert mxfp8_bmm._is_same_active_cuda_device(dev0)
        assert not mxfp8_bmm._is_same_active_cuda_device(dev1)
        with mxfp8_bmm._cuda_device_scope(dev0):
            pass
        assert entered == []
        with mxfp8_bmm._cuda_device_scope(dev1):
            pass
        assert entered == [dev1]

        entered.clear()
        mp.setattr(torch._C, "_cuda_getDevice", lambda: 1, raising=False)
        assert not mxfp8_bmm._is_same_active_cuda_device(dev0)
        assert mxfp8_bmm._is_same_active_cuda_device(dev1)
        with mxfp8_bmm._cuda_device_scope(dev1):
            pass
        assert entered == []
        with mxfp8_bmm._cuda_device_scope(dev0):
            pass
        assert entered == [dev0]

    # 2. A monkeypatch of torch.cuda.current_device installed BEFORE mxfp8_bmm is
    #    imported must not be bypassed while active, and restoring the original
    #    function must take effect cleanly afterwards.
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    code = (
        "import torch\n"
        "orig_current_device = torch.cuda.current_device\n"
        "torch.cuda.is_initialized = lambda: True\n"
        "torch._C._cuda_getDevice = lambda: 0\n"
        "torch.cuda.current_device = lambda: 1\n"
        "from b12x.gemm._shared import mxfp8_bmm\n"
        "dev0 = torch.device('cuda', 0)\n"
        "dev1 = torch.device('cuda', 1)\n"
        "assert not mxfp8_bmm._is_same_active_cuda_device(dev0)\n"
        "assert mxfp8_bmm._is_same_active_cuda_device(dev1)\n"
        "torch.cuda.current_device = orig_current_device\n"
        "assert mxfp8_bmm._is_same_active_cuda_device(dev0)\n"
        "assert not mxfp8_bmm._is_same_active_cuda_device(dev1)\n"
        "torch._C._cuda_getDevice = lambda: 1\n"
        "assert not mxfp8_bmm._is_same_active_cuda_device(dev0)\n"
        "assert mxfp8_bmm._is_same_active_cuda_device(dev1)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
