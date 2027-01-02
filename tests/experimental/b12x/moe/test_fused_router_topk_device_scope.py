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
"""CPU-runnable multi-GPU device-scoping tests for b12x.moe._fused_router_topk."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from b12x.moe import _fused_router_topk as mod
from b12x.moe._fused_router_topk_tuning import (
    FusedRouterTopKConfig,
    FusedRouterTopKQuery,
    TUNING,
)


class _FakeCudaTensor(torch.Tensor):
    """Concrete torch.Tensor subclass carrying synthetic CUDA metadata on CPU-only/1-GPU hosts."""

    @staticmethod
    def __new__(
        cls,
        device: str | torch.device,
        shape: tuple[int, ...],
        *,
        dtype: torch.dtype,
        ptr: int = 0x1000,
    ):
        base = torch.empty(shape, dtype=dtype, device="cpu")
        inst = torch.Tensor._make_subclass(cls, base, require_grad=False)
        inst._fake_device = torch.device(device)
        inst._fake_ptr = ptr
        return inst

    @property
    def device(self) -> torch.device:
        return self._fake_device

    def data_ptr(self) -> int:
        return self._fake_ptr


def _install_fake_cuda(monkeypatch: pytest.MonkeyPatch, *, initial: int = 0):
    state = {"current": initial, "entered": [], "streams": []}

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
        state["streams"].append((idx, state["current"]))
        return SimpleNamespace(cuda_stream=2000 + idx)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: state["current"])
    monkeypatch.setattr(torch.cuda, "device", _fake_device)
    monkeypatch.setattr(torch.cuda, "current_stream", _fake_current_stream)
    return state


def _make_tensors(
    device: torch.device,
    *,
    rows: int = 4,
    hidden: int = 128,
    experts: int = 16,
    top_k: int = 4,
):
    return {
        "x": _FakeCudaTensor(device, (rows, hidden), dtype=torch.bfloat16, ptr=0x2000),
        "weight": _FakeCudaTensor(
            device, (experts, hidden), dtype=torch.bfloat16, ptr=0x4000
        ),
        "partials": _FakeCudaTensor(
            device, (1, 1, rows, 16), dtype=torch.float32, ptr=0x6000
        ),
        "arrive_counter": _FakeCudaTensor(device, (2,), dtype=torch.int32, ptr=0x8000),
        "router_logits": _FakeCudaTensor(
            device, (rows, experts), dtype=torch.float32, ptr=0xA000
        ),
        "topk_logits": _FakeCudaTensor(
            device, (rows, top_k), dtype=torch.float32, ptr=0xC000
        ),
        "topk_ids": _FakeCudaTensor(
            device, (rows, top_k), dtype=torch.int32, ptr=0xE000
        ),
        "topk_weights": _FakeCudaTensor(
            device, (rows, top_k), dtype=torch.float32, ptr=0x10000
        ),
        "correction_bias": _FakeCudaTensor(
            device, (experts,), dtype=torch.float32, ptr=0x12000
        ),
    }


def test_compile_and_prepared_cache_reject_invalid_ordinals_on_warm_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """bool/float/negative ordinals fail closed on active warm caches; compile resolves None to current_device."""
    from b12x._lib.program_cache import PreparationProgramCache

    mod.compile_fused_router_topk.cache_clear()
    mod._compile_prepared_fused_router_topk.cache_clear()
    state = _install_fake_cuda(monkeypatch, initial=1)
    raw = SimpleNamespace(__b12x_programs__=())
    compiled_ordinals: list[int] = []
    monkeypatch.setattr(
        mod,
        "b12x_compile",
        lambda *a, **k: (compiled_ordinals.append(state["current"]), raw)[1],
    )
    monkeypatch.setattr(mod, "get_active_sm_count", lambda _o: 48)
    monkeypatch.setattr(mod, "sm120_dsmem_cluster_feasible", lambda _o, **_k: True)
    monkeypatch.setattr(mod, "validate_launcher_dsmem_cluster", lambda *_a, **_k: True)

    query = FusedRouterTopKQuery(hidden=128, experts=16, top_k=4, max_rows=8)
    cfg = FusedRouterTopKConfig(split_k=1, use_dsmem=False, warps=2)
    q_payload = mod._compile_query_payload(query, cfg)
    c_payload = TUNING.encode_config(cfg)

    # Warm caches on ordinals 0 and 1 inside an active PreparationProgramCache so
    # @program_cache(scope="preparation") actually memoizes and exercises _prepared_dsmem_context_key.
    with PreparationProgramCache().activate():
        for ordinal in (0, 1):
            mod.compile_fused_router_topk(
                ordinal, 128, 16, 4, max_rows=8, split_k=1, warps=2, use_dsmem=False
            )
            mod._compile_prepared_fused_router_topk(q_payload, c_payload, ordinal)

        for bad in (True, False, 0.0, 1.0, -1, "cuda:0"):
            with pytest.raises(ValueError, match="non-negative integer CUDA ordinal"):
                mod.compile_fused_router_topk(
                    bad, 128, 16, 4, max_rows=8, split_k=1, warps=2, use_dsmem=False
                )
            with pytest.raises(ValueError, match="non-negative integer CUDA ordinal"):
                mod._compile_prepared_fused_router_topk(q_payload, c_payload, bad)

        # Materialize / prepared compile reject None fail-closed.
        with pytest.raises(ValueError, match="non-negative integer CUDA ordinal"):
            mod._compile_prepared_fused_router_topk(q_payload, c_payload, None)

    # Direct compile_fused_router_topk(None, ...) resolves to current_device (1) when CUDA is available.
    mod.compile_fused_router_topk.cache_clear()
    compiled_ordinals.clear()
    runner = mod.compile_fused_router_topk(
        None, 128, 16, 4, max_rows=8, split_k=1, warps=2, use_dsmem=False
    )
    assert callable(runner)
    assert compiled_ordinals == [1, 1]

    # When CUDA is unavailable, compile_fused_router_topk(None, ...) fails closed.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="when CUDA is unavailable"):
        mod.compile_fused_router_topk(
            None, 128, 16, 4, max_rows=8, split_k=1, warps=2, use_dsmem=False
        )


def test_fused_router_topk_runner_scopes_compile_and_launch_and_rejects_cross_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compiled runner compiles and launches on ordinal 1 while ambient is 0, restoring on error."""
    mod.compile_fused_router_topk.cache_clear()
    state = _install_fake_cuda(monkeypatch, initial=0)
    raw = SimpleNamespace(__b12x_programs__=())
    events: list[tuple[str, int, int | None]] = []

    monkeypatch.setattr(
        mod,
        "b12x_compile",
        lambda *a, **k: (events.append(("compile", state["current"], None)), raw)[1],
    )
    monkeypatch.setattr(
        mod,
        "run_compiled",
        lambda _raw, args: events.append(("run", state["current"], int(args[-1]))),
    )

    runner = mod.compile_fused_router_topk(
        1, 128, 16, 4, max_rows=8, split_k=1, warps=2, use_dsmem=False
    )
    assert state["current"] == 0
    assert events == [("compile", 1, None), ("compile", 1, None)]

    dev1 = torch.device("cuda", 1)
    dev0 = torch.device("cuda", 0)
    t = _make_tensors(dev1)
    runner(
        t["x"],
        t["weight"],
        t["partials"],
        t["arrive_counter"],
        t["topk_logits"],
        t["topk_ids"],
        t["topk_weights"],
        router_logits=t["router_logits"],
        correction_bias=t["correction_bias"],
    )
    assert state["current"] == 0
    assert events[-1] == ("run", 1, 2001)

    # Reject mismatched operand devices (both cuda:0 and cpu) before launch.
    before = len(events)
    for bad_dev in (dev0, torch.device("cpu")):
        bad_weight = _FakeCudaTensor(
            bad_dev, (16, 128), dtype=torch.bfloat16, ptr=0x4000
        )
        with pytest.raises(ValueError, match="weight must reside on cuda:1"):
            runner(
                t["x"],
                bad_weight,
                t["partials"],
                t["arrive_counter"],
                t["topk_logits"],
                t["topk_ids"],
                t["topk_weights"],
                router_logits=t["router_logits"],
                correction_bias=t["correction_bias"],
            )
        bad_bias = _FakeCudaTensor(bad_dev, (16,), dtype=torch.float32, ptr=0x12000)
        with pytest.raises(ValueError, match="correction_bias must reside on cuda:1"):
            runner(
                t["x"],
                t["weight"],
                t["partials"],
                t["arrive_counter"],
                t["topk_logits"],
                t["topk_ids"],
                t["topk_weights"],
                router_logits=t["router_logits"],
                correction_bias=bad_bias,
            )

    # Reject non-tensor operands with TypeError (preserving _validate_tensor contract, not AttributeError).
    with pytest.raises(TypeError, match="partials must be a torch.Tensor"):
        runner(
            t["x"],
            t["weight"],
            object(),
            t["arrive_counter"],
            t["topk_logits"],
            t["topk_ids"],
            t["topk_weights"],
            router_logits=t["router_logits"],
            correction_bias=t["correction_bias"],
        )

    # Reject explicit torch.cuda.Stream, duck-typed stream wrappers, bool, negative, and foreign raw handles.
    class _FakeCudaStream:
        def __init__(self, device, cuda_stream: int):
            self.device = device
            self.cuda_stream = cuda_stream

    monkeypatch.setattr(torch.cuda, "Stream", _FakeCudaStream)
    with pytest.raises(ValueError, match="stream must reside on cuda:1"):
        runner(
            t["x"],
            t["weight"],
            t["partials"],
            t["arrive_counter"],
            t["topk_logits"],
            t["topk_ids"],
            t["topk_weights"],
            router_logits=t["router_logits"],
            correction_bias=t["correction_bias"],
            stream=_FakeCudaStream(dev0, 2000),
        )
    with pytest.raises(ValueError, match="stream must reside on cuda:1"):
        runner(
            t["x"],
            t["weight"],
            t["partials"],
            t["arrive_counter"],
            t["topk_logits"],
            t["topk_ids"],
            t["topk_weights"],
            router_logits=t["router_logits"],
            correction_bias=t["correction_bias"],
            stream=SimpleNamespace(device=dev0, cuda_stream=2000),
        )
    with pytest.raises(TypeError, match="stream cannot be a bool"):
        runner(
            t["x"],
            t["weight"],
            t["partials"],
            t["arrive_counter"],
            t["topk_logits"],
            t["topk_ids"],
            t["topk_weights"],
            router_logits=t["router_logits"],
            correction_bias=t["correction_bias"],
            stream=True,
        )
    with pytest.raises(ValueError, match="stream handle must be non-negative"):
        runner(
            t["x"],
            t["weight"],
            t["partials"],
            t["arrive_counter"],
            t["topk_logits"],
            t["topk_ids"],
            t["topk_weights"],
            router_logits=t["router_logits"],
            correction_bias=t["correction_bias"],
            stream=-5,
        )

    # Foreign raw int / cuda.CUstream handle (owning device 0 != cuda:1) fails closed via driver query.
    import cuda.bindings.driver as cuda_driver

    monkeypatch.setattr(
        cuda_driver,
        "cuStreamGetCtx_v2",
        lambda _h: (cuda_driver.CUresult.CUDA_SUCCESS, 0xCAFE, 0),
    )
    monkeypatch.setattr(
        cuda_driver,
        "cuCtxPushCurrent",
        lambda _c: (cuda_driver.CUresult.CUDA_SUCCESS,),
    )
    monkeypatch.setattr(
        cuda_driver,
        "cuCtxGetDevice",
        lambda: (cuda_driver.CUresult.CUDA_SUCCESS, 0),
    )
    monkeypatch.setattr(
        cuda_driver,
        "cuCtxPopCurrent",
        lambda: (cuda_driver.CUresult.CUDA_SUCCESS, 0xCAFE),
    )
    for foreign_handle in (0xBEEF, cuda_driver.CUstream(0xBEEF)):
        with pytest.raises(
            ValueError, match="stream device cuda:0 differs from cuda:1"
        ):
            runner(
                t["x"],
                t["weight"],
                t["partials"],
                t["arrive_counter"],
                t["topk_logits"],
                t["topk_ids"],
                t["topk_weights"],
                router_logits=t["router_logits"],
                correction_bias=t["correction_bias"],
                stream=foreign_handle,
            )
    assert len(events) == before

    # Ambient device restores on launch error.
    def _boom(_raw, _args):
        assert state["current"] == 1
        raise RuntimeError("launch boom")

    monkeypatch.setattr(mod, "run_compiled", _boom)
    with pytest.raises(RuntimeError, match="launch boom"):
        runner(
            t["x"],
            t["weight"],
            t["partials"],
            t["arrive_counter"],
            t["topk_logits"],
            t["topk_ids"],
            t["topk_weights"],
            router_logits=t["router_logits"],
            correction_bias=t["correction_bias"],
        )
    assert state["current"] == 0


def test_plan_materialize_and_prepared_run_scope_to_target_ordinal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """plan_fused_router_topk.materialize scopes compile, load_programs, and DSMEM checks to ordinal 1."""
    mod.compile_fused_router_topk.cache_clear()
    mod._compile_prepared_fused_router_topk.cache_clear()
    state = _install_fake_cuda(monkeypatch, initial=0)
    raw = SimpleNamespace(__b12x_programs__=())
    events: list[tuple[str, int]] = []

    monkeypatch.setattr(
        mod,
        "b12x_compile",
        lambda *a, **k: (events.append(("compile", state["current"])), raw)[1],
    )
    monkeypatch.setattr(
        mod,
        "load_programs",
        lambda _p: events.append(("load_programs", state["current"])),
    )
    monkeypatch.setattr(
        mod,
        "run_compiled",
        lambda _raw, args: events.append(("run", state["current"])),
    )
    monkeypatch.setattr(mod, "get_active_sm_count", lambda _o: 48)
    monkeypatch.setattr(mod, "sm120_dsmem_cluster_feasible", lambda _o, **_k: True)
    monkeypatch.setattr(
        mod,
        "validate_launcher_dsmem_cluster",
        lambda *_a, **_k: (events.append(("dsmem_validate", state["current"])), True)[
            1
        ],
    )

    query = FusedRouterTopKQuery(hidden=256, experts=16, top_k=4, max_rows=8)
    cfg = FusedRouterTopKConfig(split_k=2, use_dsmem=True, warps=2)
    plan = mod.plan_fused_router_topk(query)
    selection = SimpleNamespace(config=cfg)

    for bad_detected in (
        None,
        SimpleNamespace(ordinal=None),
        SimpleNamespace(ordinal=True),
        SimpleNamespace(ordinal=-1),
    ):
        with pytest.raises(ValueError, match="non-negative integer CUDA ordinal"):
            plan._materialize(selection, bad_detected)

    prepared = plan._materialize(selection, SimpleNamespace(ordinal=1))
    assert prepared.device == torch.device("cuda", 1)
    assert state["current"] == 0
    assert events == [
        ("compile", 1),
        ("compile", 1),
        ("dsmem_validate", 1),
        ("load_programs", 1),
        ("dsmem_validate", 1),
    ]

    dev1 = torch.device("cuda", 1)
    dev0 = torch.device("cuda", 0)
    t = _make_tensors(dev1, hidden=256)
    entered_before = len(state["entered"])
    prepared.run(
        t["x"],
        t["weight"],
        t["partials"],
        t["arrive_counter"],
        t["topk_logits"],
        t["topk_ids"],
        t["topk_weights"],
        router_logits=t["router_logits"],
        correction_bias=t["correction_bias"],
    )
    assert events[-1] == ("run", 1)
    assert state["current"] == 0
    # Compiled runner delegates without nested double torch.cuda.device entry.
    assert state["entered"][entered_before:] == [1]

    # PreparedFusedRouterTopK.run rejects cross-device operand and non-tensor operand cleanly.
    with pytest.raises(ValueError, match="x must reside on cuda:1"):
        prepared.run(
            _FakeCudaTensor(dev0, (4, 256), dtype=torch.bfloat16, ptr=0x2000),
            t["weight"],
            t["partials"],
            t["arrive_counter"],
            t["topk_logits"],
            t["topk_ids"],
            t["topk_weights"],
            router_logits=t["router_logits"],
            correction_bias=t["correction_bias"],
        )
    with pytest.raises(TypeError, match="weight must be a torch.Tensor"):
        prepared.run(
            t["x"],
            object(),
            t["partials"],
            t["arrive_counter"],
            t["topk_logits"],
            t["topk_ids"],
            t["topk_weights"],
            router_logits=t["router_logits"],
            correction_bias=t["correction_bias"],
        )
    assert state["current"] == 0


def test_benchmark_call_produce_and_restore_scope_to_state_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_fused_router_benchmark_call._produce and _restore execute under state.device."""
    state = _install_fake_cuda(monkeypatch, initial=0)
    dev1 = torch.device("cuda", 1)
    ops: list[tuple[str, int]] = []

    class _RecordingTensor(_FakeCudaTensor):
        def copy_(self, _src):
            ops.append(("copy_", state["current"]))
            return self

        def zero_(self):
            ops.append(("zero_", state["current"]))
            return self

    mod._BENCHMARK_FIXTURES.clear()
    q = FusedRouterTopKQuery(hidden=128, experts=16, top_k=4, max_rows=4)
    cfg = FusedRouterTopKConfig(split_k=1, use_dsmem=False, warps=2)
    key = (
        dev1.type,
        dev1.index,
        q.hidden,
        q.experts,
        q.top_k,
        q.max_rows,
        q.has_correction_bias,
        q.has_image_bias,
        q.has_valid_tokens,
        q.bias_dtype,
    )
    bundle = mod._BenchmarkFixtures(
        {
            "x_seed": _RecordingTensor(dev1, (4, 128), dtype=torch.bfloat16),
            "x": _RecordingTensor(dev1, (4, 128), dtype=torch.bfloat16),
            "arrive_counter": _RecordingTensor(dev1, (2,), dtype=torch.int32),
            "topk_weights": _RecordingTensor(dev1, (4, 4), dtype=torch.float32),
        }
    )
    mod._BENCHMARK_FIXTURES[key] = bundle
    partials_stub = _RecordingTensor(dev1, (0,), dtype=torch.float32)
    monkeypatch.setattr(torch, "empty", lambda *_a, **_kw: partials_stub)
    prep_state = mod.PreparedFusedRouterTopK(
        query=q, config=cfg, device=dev1, runner=lambda *a, **k: None
    )
    call = mod._fused_router_benchmark_call(prep_state)
    call.produce()
    call.restore()
    call.close()
    assert ops == [("copy_", 1), ("zero_", 1)]
    assert state["current"] == 0


def test_fused_router_topk_survives_cpu_only_torch_and_fake_tensor_tracing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CPU-only torch skips torch.cuda.device; FakeTensor on cuda:0 skips torch.cuda.device."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    mod.compile_fused_router_topk.cache_clear()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def _forbid_device(_dev):
        raise AssertionError("torch.cuda.device must not be called")

    monkeypatch.setattr(torch.cuda, "device", _forbid_device)
    raw = SimpleNamespace(__b12x_programs__=())
    monkeypatch.setattr(mod, "b12x_compile", lambda *a, **k: raw)
    monkeypatch.setattr(mod, "current_cuda_stream", lambda *_a: 88)
    monkeypatch.setattr(mod, "cuda_stream_from_int_or_current", lambda _s, _d=None: 88)
    launched = []
    monkeypatch.setattr(mod, "run_compiled", lambda r, a: launched.append((r, a)))

    runner = mod.compile_fused_router_topk(
        1, 128, 16, 4, max_rows=8, split_k=1, warps=2, use_dsmem=False
    )
    t = _make_tensors(torch.device("cuda", 1))
    runner(
        t["x"],
        t["weight"],
        t["partials"],
        t["arrive_counter"],
        t["topk_logits"],
        t["topk_ids"],
        t["topk_weights"],
        router_logits=t["router_logits"],
        correction_bias=t["correction_bias"],
        stream=88,
    )
    assert len(launched) == 1

    # FakeTensor allocated strictly on cuda:0 (safe on physical 1-GPU CUDA hosts).
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    with FakeTensorMode():
        fake_t = torch.empty((1, 128), device="cuda:0", dtype=torch.bfloat16)
        with mod._cuda_device_scope(fake_t.device, fake_t):
            pass
