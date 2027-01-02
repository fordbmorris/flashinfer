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
"""CPU-runnable multi-GPU device-scoping tests for norm, gemm, and moe preparation modules."""

from __future__ import annotations

from contextlib import contextmanager
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from b12x._lib.program_cache import PreparationProgramCache
from b12x._lib.utils.cuda_context import (
    cuda_device_context,
    validate_cuda_ordinal,
    validate_materialize_ordinal,
)
from b12x._lib.utils import device as device_utils
from b12x.gemm._bmm import _preparation as bmm_prep
from b12x.gemm._bmm._tuning import BmmConfig, BmmQuery, TUNING as BMM_TUNING
from b12x.gemm._tuning import DenseGemmConfig
from b12x.gemm.block_fp8_linear import _preparation as bfp8_prep
from b12x.gemm.block_fp8_linear._tuning import (
    BlockFp8LinearQuery,
    TUNING as BFP8_TUNING,
)
from b12x.gemm._shared.block_fp8 import BlockFP8LinearScratchCaps
from b12x.moe.ep_moe import _impl as ep_impl
from b12x.moe.ep_moe import _preparation as ep_prep
from b12x.moe.ep_moe._tuning import EpMoeConfig, EpMoeQuery, TUNING as EP_TUNING
from b12x.moe.fused_moe._impl import plan_b12x_fp4_moe_weights
from b12x.moe.situ_moe import _preparation as situ_prep
from b12x.moe.situ_moe._tuning import SituMoeConfig, SituMoeQuery
from b12x.moe.situ_moe.api import Caps as SituCaps
from b12x.norm import _torch_rmsnorm_preparation as rms_prep
from b12x.norm import _vision_preparation as vis_prep
from b12x.preparation import FrozenMapping


def _install_fake_cuda(monkeypatch: pytest.MonkeyPatch, *, initial: int = 0):
    state = {"current": initial, "entered": []}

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

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: state["current"])
    monkeypatch.setattr(torch.cuda, "device", _fake_device)
    return state


def _make_ep_weight_plan():
    return plan_b12x_fp4_moe_weights(
        quant_modes="w4a16",
        source_format="modelopt_nvfp4",
        activation="silu",
        params_dtype=torch.bfloat16,
        num_experts=4,
        hidden_size=128,
        intermediate_size=128,
        w13_layout="w13",
    )


def test_validate_cuda_and_materialize_ordinal_contracts() -> None:
    """Shared ordinal helpers reject bool/float/negative/None and mismatched or non-CUDA plan devices."""
    assert validate_cuda_ordinal(0) == 0
    assert validate_cuda_ordinal(3) == 3
    for bad in (True, False, 0.0, 1.0, -1, None, "0"):
        with pytest.raises(ValueError, match="non-negative integer CUDA ordinal"):
            validate_cuda_ordinal(bad)

    assert validate_materialize_ordinal(1, plan_device=torch.device("cuda", 1)) == 1
    assert validate_materialize_ordinal(1, plan_device="cuda:1") == 1
    assert validate_materialize_ordinal(1, plan_device="cuda") == 1
    assert (
        validate_materialize_ordinal(
            0, plan_device="cpu", require_cuda_plan_device=False
        )
        == 0
    )

    for bad_plan in ("cpu", torch.device("cpu"), "meta"):
        with pytest.raises(ValueError, match="requires a CUDA device"):
            validate_materialize_ordinal(0, plan_device=bad_plan)
    for bad_plan in ("cuda:1", torch.device("cuda", 1)):
        with pytest.raises(ValueError, match="mismatches plan device"):
            validate_materialize_ordinal(0, plan_device=bad_plan)
        with pytest.raises(ValueError, match="mismatches plan device"):
            validate_materialize_ordinal(
                0, plan_device=bad_plan, require_cuda_plan_device=False
            )


def test_all_six_preparation_compiles_reject_invalid_ordinals_on_warm_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """bool/float/negative/None ordinals fail closed on active warm caches; keyword calls hit cache."""
    from b12x.gemm._shared import mxfp8_bmm
    from b12x.norm import torch_rmsnorm, vision

    assert device_utils.validate_cuda_ordinal is validate_cuda_ordinal
    assert device_utils.validate_materialize_ordinal is validate_materialize_ordinal
    assert device_utils.cuda_device_context is cuda_device_context

    _install_fake_cuda(monkeypatch, initial=0)
    raw = SimpleNamespace(__b12x_programs__=())
    counts = {"rms": 0, "vis": 0, "bmm": 0, "bfp8": 0, "ep": 0, "situ": 0}

    def _inc(name: str, result):
        counts[name] += 1
        return result

    rms_prep.compile_program.cache_clear()
    vis_prep.compile_vision.cache_clear()
    bmm_prep.compile_bmm.cache_clear()
    bfp8_prep.compile_block_fp8.cache_clear()
    ep_prep.compile_ep_moe.cache_clear()
    situ_prep.compile_situ_moe.cache_clear()

    monkeypatch.setattr(torch_rmsnorm, "_compile", lambda *a, **k: _inc("rms", raw))
    monkeypatch.setattr(vision, "_compile", lambda *a, **k: _inc("vis", raw))
    monkeypatch.setattr(mxfp8_bmm, "_compile", lambda *a, **k: _inc("bmm", raw))
    monkeypatch.setattr(
        "b12x._lib.dense_gemm._prefill_128x256.prefill_128x256_pdl_enabled",
        lambda _o: False,
    )
    monkeypatch.setattr("b12x._lib.utils.l2.get_l2_cache_size", lambda _o: 24 << 20)
    monkeypatch.setattr(
        "b12x._lib.quant.mxfp8_rows._get_compiled_mxfp8_rows_quant",
        lambda *a, **k: _inc("bfp8", raw),
    )
    monkeypatch.setattr(
        bfp8_prep,
        "_dense_lowering",
        lambda *a, **k: SimpleNamespace(
            to_dict=lambda: {},
            alpha_is_one=True,
            policy=SimpleNamespace(split_k_slices=1, split_k_atomic_bf16=False),
            m=4,
            n=256,
        ),
    )
    monkeypatch.setattr(
        bfp8_prep._module__lib_dense_gemm_preparation,
        "_compile_dense_lowering",
        lambda *a, **k: {"gemm": raw},
    )
    monkeypatch.setattr(
        ep_prep,
        "_compile_arguments",
        lambda *a, **k: _inc(
            "ep",
            {
                "fused": raw,
                "topk_sum": raw,
                "route_pack": None,
                "route_id_sanitize": None,
            },
        ),
    )
    monkeypatch.setattr(situ_prep, "b12x_compile", lambda *a, **k: _inc("situ", raw))
    monkeypatch.setattr("b12x._lib.utils.device.current_cuda_stream", lambda *_a: 1000)

    rms_payload = rms_prep.TUNING.encode_query(rms_prep.RMSNormQuery(hidden_size=128))
    vis_payload = vis_prep.TUNING.encode_query(
        vis_prep.VisionQuery(operation="gelu", channels=128, heads=1, ratio=1)
    )
    bmm_q = BmmQuery(
        batch=16,
        max_rows=256,
        out_features=256,
        in_features=512,
        b_major="k",
        sf_axis="k",
    )
    bmm_qp = bmm_prep._compile_query_payload(bmm_q)
    bmm_cp = BMM_TUNING.encode_config(BMM_TUNING.default_config(bmm_q, None))

    bfp8_q = BlockFp8LinearQuery(
        max_tokens=4,
        in_features=128,
        out_features=256,
        source_dtype="bfloat16",
        output_dtype="bfloat16",
        output_mode="2d",
        weight_block_size=128,
    )
    bfp8_qp = BFP8_TUNING.encode_query(bfp8_q)
    bfp8_cp = BFP8_TUNING.encode_config(
        DenseGemmConfig(
            backend="cutedsl",
            tile_m=16,
            tile_n=64,
            tile_k=128,
            load_path="tma",
            swap_ab=False,
            split_k_slices=1,
            large_m_unroll=False,
            target_occupancy=None,
            programmatic_serialization=False,
            evict_first=False,
        )
    )

    ep_q = EpMoeQuery(
        max_tokens=4,
        num_tokens=4,
        top_k=2,
        num_experts=8,
        local_num_experts=4,
        hidden_size=256,
        intermediate_size=128,
        activation="silu",
        apply_router_weight_on_input=False,
        swiglu_limit=None,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        route_ids_dtype="int32",
        fast_math=True,
        reserve_sms=0,
        weight_layout="packed",
        scale_format="e4m3_k16",
        w13_layout="w13",
        trellis_bits=None,
        trellis_tile_config=None,
        trellis_pair_kinds=None,
        intermediate_hadamard=False,
        trellis_decode_table=None,
        small_m_occupancy_env=None,
    )
    ep_qp = FrozenMapping(EP_TUNING.encode_query(ep_q))
    ep_cp = FrozenMapping(
        EP_TUNING.encode_config(
            EpMoeConfig(
                route_mode="direct",
                block_size_m=None,
                tile_config=None,
                pipeline_stages=None,
                small_m_occupancy=1,
                packed_schedule="fused",
            )
        )
    )

    situ_q = SituMoeQuery(
        weight_format="nvfp4",
        hidden=256,
        intermediate=128,
        num_experts=4,
        top_k=2,
        max_tokens=4,
        has_csf=False,
        deterministic_output=False,
        sm_count=48,
    )
    situ_cfg = SituMoeConfig(
        use_decode_kernel=True,
        fused_route_sum=False,
        prefill_tile_m=64,
    )
    situ_qp = situ_prep._compile_query_payload(situ_q, situ_cfg)
    situ_cp = FrozenMapping(situ_cfg.to_dict())

    with PreparationProgramCache().activate():
        for ordinal in (0, 1):
            rms_prep.compile_program(rms_payload, ordinal)
            vis_prep.compile_vision(vis_payload, ordinal)
            bmm_prep.compile_bmm(bmm_qp, bmm_cp, ordinal)
            bfp8_prep.compile_block_fp8(bfp8_qp, bfp8_cp, ordinal, 48)
            ep_prep.compile_ep_moe(
                ep_qp, ep_cp, FrozenMapping(), FrozenMapping(), ordinal, 48
            )
            situ_prep.compile_situ_moe(situ_qp, situ_cp, ordinal, False)

        warmed_pos = dict(counts)
        assert all(v > 0 for v in warmed_pos.values())

        # Repeated positional calls must hit the active preparation cache.
        for ordinal in (0, 1):
            rms_prep.compile_program(rms_payload, ordinal)
            vis_prep.compile_vision(vis_payload, ordinal)
            bmm_prep.compile_bmm(bmm_qp, bmm_cp, ordinal)
            bfp8_prep.compile_block_fp8(bfp8_qp, bfp8_cp, ordinal, 48)
            ep_prep.compile_ep_moe(
                ep_qp, ep_cp, FrozenMapping(), FrozenMapping(), ordinal, 48
            )
            situ_prep.compile_situ_moe(situ_qp, situ_cp, ordinal, False)
        assert counts == warmed_pos

        # Keyword calls must pass through *_context_key without TypeError and
        # hit the active preparation cache on repetition.
        for ordinal in (0, 1):
            rms_prep.compile_program(query_payload=rms_payload, ordinal=ordinal)
            vis_prep.compile_vision(query_payload=vis_payload, ordinal=ordinal)
            bmm_prep.compile_bmm(
                query_payload=bmm_qp, config_payload=bmm_cp, device_ordinal=ordinal
            )
            bfp8_prep.compile_block_fp8(
                query_payload=bfp8_qp,
                config_payload=bfp8_cp,
                ordinal=ordinal,
                sm_count=48,
            )
            ep_prep.compile_ep_moe(
                query_payload=ep_qp,
                config_payload=ep_cp,
                invocation_payload=FrozenMapping(),
                weight_payload=FrozenMapping(),
                ordinal=ordinal,
                sm_count=48,
            )
            situ_prep.compile_situ_moe(
                query_payload=situ_qp,
                config_payload=situ_cp,
                ordinal=ordinal,
                use_pdl=False,
            )
        warmed_kw = dict(counts)
        for ordinal in (0, 1):
            rms_prep.compile_program(query_payload=rms_payload, ordinal=ordinal)
            vis_prep.compile_vision(query_payload=vis_payload, ordinal=ordinal)
            bmm_prep.compile_bmm(
                query_payload=bmm_qp, config_payload=bmm_cp, device_ordinal=ordinal
            )
            bfp8_prep.compile_block_fp8(
                query_payload=bfp8_qp,
                config_payload=bfp8_cp,
                ordinal=ordinal,
                sm_count=48,
            )
            ep_prep.compile_ep_moe(
                query_payload=ep_qp,
                config_payload=ep_cp,
                invocation_payload=FrozenMapping(),
                weight_payload=FrozenMapping(),
                ordinal=ordinal,
                sm_count=48,
            )
            situ_prep.compile_situ_moe(
                query_payload=situ_qp,
                config_payload=situ_cp,
                ordinal=ordinal,
                use_pdl=False,
            )
        assert counts == warmed_kw

        for bad in (True, False, 0.0, 1.0, -1, None):
            with pytest.raises(ValueError, match="non-negative integer CUDA ordinal"):
                rms_prep.compile_program(rms_payload, bad)
            with pytest.raises(ValueError, match="non-negative integer CUDA ordinal"):
                vis_prep.compile_vision(vis_payload, bad)
            with pytest.raises(ValueError, match="non-negative integer CUDA ordinal"):
                bmm_prep.compile_bmm(bmm_qp, bmm_cp, bad)
            with pytest.raises(ValueError, match="non-negative integer CUDA ordinal"):
                bfp8_prep.compile_block_fp8(bfp8_qp, bfp8_cp, bad, sm_count=48)
            with pytest.raises(ValueError, match="non-negative integer CUDA ordinal"):
                ep_prep.compile_ep_moe(
                    ep_qp, ep_cp, FrozenMapping(), FrozenMapping(), bad, sm_count=48
                )
            with pytest.raises(ValueError, match="non-negative integer CUDA ordinal"):
                situ_prep.compile_situ_moe(situ_qp, situ_cp, bad, use_pdl=False)
        assert counts == warmed_kw


def test_all_six_preparation_materializations_scope_to_target_ordinal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All 6 materialize paths compile, load_programs, and allocate device constants on ordinal 1 while ambient is 0."""
    from b12x.norm import torch_rmsnorm, vision

    state = _install_fake_cuda(monkeypatch, initial=0)
    raw = SimpleNamespace(__b12x_programs__=())
    events: list[tuple[str, int]] = []
    dev1 = torch.device("cuda", 1)
    detected1 = SimpleNamespace(ordinal=1, identity=SimpleNamespace(sm_count=48))
    detected0 = SimpleNamespace(ordinal=0, identity=SimpleNamespace(sm_count=48))

    # 1. Torch-order RMSNorm
    monkeypatch.setattr(
        torch_rmsnorm,
        "_compile",
        lambda w, o: (events.append(("rms_compile", state["current"])), raw)[1],
    )
    monkeypatch.setattr(
        rms_prep,
        "load_programs",
        lambda _p: events.append(("rms_load", state["current"])),
    )
    rms_plan = rms_prep.plan(rms_prep.RMSNormQuery(hidden_size=128), device=dev1)
    rms_plan._materialize(SimpleNamespace(config=None), detected1)
    with pytest.raises(ValueError, match="mismatches plan device"):
        rms_plan._materialize(SimpleNamespace(config=None), detected0)

    # 2. Native vision
    monkeypatch.setattr(
        vision,
        "_compile",
        lambda *a: (events.append(("vis_compile", state["current"])), raw)[1],
    )
    monkeypatch.setattr(
        vis_prep,
        "load_programs",
        lambda _p: events.append(("vis_load", state["current"])),
    )
    vis_plan = vis_prep.plan(
        vis_prep.VisionQuery(operation="gelu", channels=128, heads=1, ratio=1),
        device=dev1,
    )
    vis_plan._materialize(SimpleNamespace(config=None), detected1)
    with pytest.raises(ValueError, match="mismatches plan device"):
        vis_plan._materialize(SimpleNamespace(config=None), detected0)

    # 3. MXFP8 BMM
    monkeypatch.setattr(
        bmm_prep,
        "compile_bmm",
        lambda *a: (events.append(("bmm_compile", state["current"])), raw)[1],
    )
    monkeypatch.setattr(
        bmm_prep,
        "load_programs",
        lambda _p: events.append(("bmm_load", state["current"])),
    )
    bmm_plan = bmm_prep.plan(
        BmmQuery(
            batch=1,
            max_rows=16,
            out_features=128,
            in_features=128,
            b_major="k",
            sf_axis="k",
        )
    )
    bmm_sel = SimpleNamespace(config=BmmConfig(schedule="default"))
    bmm_plan._materialize(bmm_sel, detected1)
    for bad_det in (None, SimpleNamespace(ordinal=None), SimpleNamespace(ordinal=True)):
        with pytest.raises(ValueError, match="non-negative integer CUDA ordinal"):
            bmm_plan._materialize(bmm_sel, bad_det)

    # 4. Block-FP8 linear
    fake_lowering = SimpleNamespace(
        alpha_is_one=True,
        policy=SimpleNamespace(split_k_slices=1, split_k_atomic_bf16=False),
        m=4,
        n=256,
    )
    monkeypatch.setattr(
        bfp8_prep,
        "compile_block_fp8",
        lambda *a: (
            events.append(("bfp8_compile", state["current"])),
            SimpleNamespace(lowering=fake_lowering, quantize=raw, dense={"gemm": raw}),
        )[1],
    )
    monkeypatch.setattr(
        bfp8_prep,
        "load_programs",
        lambda _p: events.append(("bfp8_load", state["current"])),
    )
    monkeypatch.setattr(
        bfp8_prep._module__lib_dense_gemm_buffers,
        "_cached_alpha_one",
        lambda _d: (events.append(("bfp8_alpha", state["current"])), torch.ones(1))[1],
    )
    bfp8_cfg = DenseGemmConfig(
        backend="cutedsl",
        tile_m=16,
        tile_n=64,
        tile_k=128,
        load_path="tma",
        swap_ab=False,
        split_k_slices=1,
        large_m_unroll=False,
        target_occupancy=None,
        programmatic_serialization=False,
        evict_first=False,
    )
    bfp8_caps_1 = BlockFP8LinearScratchCaps(
        device=dev1, max_tokens=4, in_features=128, out_features=256
    )
    bfp8_plan_1 = bfp8_prep.plan(bfp8_caps_1)
    bfp8_plan_1._materialize(SimpleNamespace(config=bfp8_cfg), detected1)
    with pytest.raises(ValueError, match="mismatches plan device"):
        bfp8_plan_1._materialize(SimpleNamespace(config=bfp8_cfg), detected0)
    bfp8_plan_cpu = bfp8_prep.plan(
        BlockFP8LinearScratchCaps(
            device="cpu", max_tokens=4, in_features=128, out_features=256
        )
    )
    with pytest.raises(ValueError, match="requires a CUDA device"):
        bfp8_plan_cpu._materialize(SimpleNamespace(config=bfp8_cfg), detected0)

    # 5. EP MoE
    monkeypatch.setattr(ep_impl, "get_active_sm_count", lambda _d: 48)
    wp = _make_ep_weight_plan()
    emap_dev1 = SimpleNamespace(
        global_num_experts=8,
        local_num_experts=4,
        device=dev1,
        tensor=SimpleNamespace(
            data_ptr=lambda: 0x1000, numel=lambda: 8, element_size=lambda: 4
        ),
        _version=1,
        validate_static=lambda: None,
    )
    monkeypatch.setattr(ep_prep, "EPExpertMap", type(emap_dev1))
    monkeypatch.setattr(
        ep_prep,
        "compile_ep_moe",
        lambda *a: (
            events.append(("ep_compile", state["current"])),
            {
                "fused": raw,
                "topk_sum": raw,
                "route_pack": None,
                "route_id_sanitize": None,
            },
        )[1],
    )
    monkeypatch.setattr(
        ep_prep,
        "load_programs",
        lambda _p: events.append(("ep_load", state["current"])),
    )
    monkeypatch.setattr(
        ep_prep,
        "_rot_scales_dummy",
        lambda _d: events.append(("ep_rot_dummy", state["current"])),
    )
    ep_caps_1 = ep_impl.EPMoEScratchCaps(
        max_tokens=4, num_topk=2, global_num_experts=8, device=dev1, weight_plan=wp
    )
    ep_plan_1 = ep_prep.plan(ep_caps_1, expert_map=emap_dev1)
    ep_cfg = EpMoeConfig(
        route_mode="direct",
        block_size_m=None,
        tile_config=None,
        pipeline_stages=None,
        small_m_occupancy=1,
        packed_schedule="fused",
    )
    ep_plan_1._materialize(SimpleNamespace(config=ep_cfg), detected1)
    with pytest.raises(ValueError, match="mismatches plan device"):
        ep_plan_1._materialize(SimpleNamespace(config=ep_cfg), detected0)

    # 6. SiTU MoE
    monkeypatch.setattr("b12x._lib.utils.device.get_active_sm_count", lambda _d: 48)
    monkeypatch.setattr(
        situ_prep,
        "_situ_pdl_enabled",
        lambda _d, _c: (events.append(("situ_pdl", state["current"])), False)[1],
    )
    monkeypatch.setattr(
        situ_prep,
        "compile_situ_moe",
        lambda *a: (events.append(("situ_compile", state["current"])), {"fc1": raw})[1],
    )
    monkeypatch.setattr(
        situ_prep,
        "load_programs",
        lambda _p: events.append(("situ_load", state["current"])),
    )

    class _FakeZeroTensor:
        def zero_(self):
            events.append(("situ_zero", state["current"]))
            return self

    monkeypatch.setattr(
        situ_prep,
        "allocate_constant",
        lambda *a, **k: (
            events.append(("situ_alloc", state["current"])),
            _FakeZeroTensor(),
        )[1],
    )
    situ_plan = situ_prep.make_plan(
        SituCaps(
            weight_format="nvfp4",
            hidden=256,
            intermediate=128,
            num_experts=4,
            top_k=2,
            max_tokens=4,
            device=dev1,
        )
    )
    situ_cfg = SituMoeConfig(
        use_decode_kernel=True, fused_route_sum=False, prefill_tile_m=64
    )
    situ_plan._materialize(SimpleNamespace(config=situ_cfg), detected1)
    with pytest.raises(ValueError, match="mismatches plan device"):
        situ_plan._materialize(SimpleNamespace(config=situ_cfg), detected0)

    assert state["current"] == 0
    expected_tags = {
        "rms_compile",
        "rms_load",
        "vis_compile",
        "vis_load",
        "bmm_compile",
        "bmm_load",
        "bfp8_compile",
        "bfp8_load",
        "bfp8_alpha",
        "ep_compile",
        "ep_load",
        "ep_rot_dummy",
        "situ_pdl",
        "situ_compile",
        "situ_load",
        "situ_alloc",
        "situ_zero",
    }
    assert {tag for tag, _ in events} == expected_tags
    for tag, active_dev in events:
        assert active_dev == 1, f"{tag} ran on ambient device {active_dev}"


def test_preparation_compiles_survive_cpu_only_torch_and_restore_on_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When CUDA is unavailable, compile/materialize skip torch.cuda.device; live CUDA restores on error."""
    from b12x.norm import torch_rmsnorm

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def _forbid_device(_dev):
        raise AssertionError(
            "torch.cuda.device must not be called when CUDA is unavailable"
        )

    monkeypatch.setattr(torch.cuda, "device", _forbid_device)
    raw = SimpleNamespace(__b12x_programs__=())
    monkeypatch.setattr(torch_rmsnorm, "_compile", lambda *a: raw)
    monkeypatch.setattr(rms_prep, "load_programs", lambda _p: None)
    rms_prep.compile_program.cache_clear()
    rms_plan = rms_prep.plan(
        rms_prep.RMSNormQuery(hidden_size=128), device=torch.device("cuda", 1)
    )
    rms_plan._materialize(SimpleNamespace(config=None), SimpleNamespace(ordinal=1))

    # Live CUDA error inside load_programs still restores ambient device 0.
    state = _install_fake_cuda(monkeypatch, initial=0)

    def _boom(_p):
        assert state["current"] == 1
        raise RuntimeError("load boom")

    monkeypatch.setattr(rms_prep, "load_programs", _boom)
    with pytest.raises(RuntimeError, match="load boom"):
        rms_plan._materialize(SimpleNamespace(config=None), SimpleNamespace(ordinal=1))
    assert state["current"] == 0


def test_cutlass_free_preparation_modules_import_without_cutlass() -> None:
    """CUTLASS-free preparation modules import cleanly when cutlass and cuda.bindings are unavailable."""
    code = """
import sys
for blocked in ("cutlass", "cuda", "cuda.bindings", "cuda.bindings.driver"):
    sys.modules[blocked] = None

import b12x._lib.utils.cuda_context
import b12x.gemm._bmm._preparation
import b12x.moe.situ_moe._preparation
import b12x.norm._torch_rmsnorm_preparation
import b12x.norm._vision_preparation
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
