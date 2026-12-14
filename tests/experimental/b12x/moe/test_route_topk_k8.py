# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract and CUDA parity/graph-replay tests for E=384, top_k=8 route_topk."""

from __future__ import annotations

import pytest
import torch

from b12x.moe._shared.routing import (
    _CUTE_ROUTE_EXPERTS,
    _CUTE_ROUTE_TOP_K,
    _CUTE_ROUTE_TOP_KS,
    _WarpRouteTopK384K6Kernel,
    _can_use_cute_route_topk,
    _cute_route_compile_key,
    route_topk,
)

from ..conftest import require_b12x


def _reference_route_topk_fp32(
    logits: torch.Tensor,
    top_k: int,
    *,
    score_func: str,
    renormalize: bool,
    correction_bias: torch.Tensor | None = None,
    routed_scaling_factor: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = logits.float()
    if score_func == "sigmoid":
        scores = torch.sigmoid(x)
    elif score_func == "sqrtsoftplus":
        scores = torch.sqrt(torch.nn.functional.softplus(x))
    elif score_func == "softmax":
        scores = torch.softmax(x, dim=-1)
    else:
        raise ValueError(score_func)
    sel = scores if correction_bias is None else (scores + correction_bias.float())
    _, topk_ids = torch.topk(sel, k=top_k, dim=-1, largest=True, sorted=True)
    topk_logits = torch.gather(x, -1, topk_ids)
    topk_scores = torch.gather(scores, -1, topk_ids)
    if renormalize:
        if score_func == "softmax":
            weights = torch.softmax(topk_logits, dim=-1) * routed_scaling_factor
        else:
            denom = topk_scores.sum(dim=-1, keepdim=True) + 1e-20
            weights = topk_scores / denom * routed_scaling_factor
    else:
        weights = (
            topk_logits * routed_scaling_factor
            if score_func == "softmax"
            else topk_scores * routed_scaling_factor
        )
    return topk_logits, topk_ids.to(torch.int32), weights


def test_cute_route_topk_k8_eligibility_and_cache_keys_cpu() -> None:
    assert _CUTE_ROUTE_EXPERTS == 384
    assert _CUTE_ROUTE_TOP_K == 6
    assert _CUTE_ROUTE_TOP_KS == (6, 8)

    k6 = _cute_route_compile_key(
        top_k=6,
        is_bf16=True,
        score_func="sigmoid",
        renormalize=True,
        has_correction_bias=True,
        has_image_bias=False,
        has_valid_tokens=False,
    )
    k8 = _cute_route_compile_key(
        top_k=8,
        is_bf16=True,
        score_func="sigmoid",
        renormalize=True,
        has_correction_bias=True,
        has_image_bias=False,
        has_valid_tokens=False,
    )
    assert k6 != k8
    kern6 = _WarpRouteTopK384K6Kernel(
        top_k=6,
        is_bf16=True,
        score_func="sigmoid",
        renormalize=True,
        has_correction_bias=False,
        has_image_bias=False,
        has_valid_tokens=False,
    )
    kern8 = _WarpRouteTopK384K6Kernel(
        top_k=8,
        is_bf16=True,
        score_func="sigmoid",
        renormalize=True,
        has_correction_bias=False,
        has_image_bias=False,
        has_valid_tokens=False,
    )
    assert kern6.top_k == 6
    assert kern8.top_k == 8

    logits = torch.zeros((256, 384), dtype=torch.bfloat16)
    bias_kw = dict(correction_bias=None, image_correction_bias=None, image_mask=None)
    assert _can_use_cute_route_topk(
        logits, num_tokens=256, num_experts=384, top_k=6, **bias_kw
    )
    assert _can_use_cute_route_topk(
        logits, num_tokens=256, num_experts=384, top_k=8, **bias_kw
    )
    assert not _can_use_cute_route_topk(
        logits, num_tokens=256, num_experts=384, top_k=4, **bias_kw
    )
    assert not _can_use_cute_route_topk(
        logits, num_tokens=64, num_experts=384, top_k=8, **bias_kw
    )


@pytest.mark.parametrize("num_tokens", [64, 1024])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("score_func", ["sigmoid", "softmax", "sqrtsoftplus"])
def test_route_topk_e384_k8_parity_and_graph_replay_cuda(
    num_tokens: int, dtype: torch.dtype, score_func: str
) -> None:
    device = require_b12x()
    gen = torch.Generator(device=device).manual_seed(9001 + num_tokens)
    logits = (
        torch.randn(
            (num_tokens, 384), device=device, generator=gen, dtype=torch.float32
        )
        * 0.5
    ).to(dtype)
    cb = torch.randn((384,), device=device, generator=gen, dtype=torch.float32) * 0.1

    tl = torch.empty((num_tokens, 8), dtype=torch.float32, device=device)
    ids = torch.empty((num_tokens, 8), dtype=torch.int32, device=device)
    rw = torch.empty((num_tokens, 8), dtype=torch.float32, device=device)

    route_topk(
        logits,
        tl,
        ids,
        rw,
        renormalize=True,
        score_func=score_func,
        correction_bias=cb,
        routed_scaling_factor=1.5,
    )
    torch.cuda.synchronize()

    ref_tl, ref_ids, ref_rw = _reference_route_topk_fp32(
        logits,
        8,
        score_func=score_func,
        renormalize=True,
        correction_bias=cb,
        routed_scaling_factor=1.5,
    )
    assert torch.equal(ids, ref_ids)
    torch.testing.assert_close(rw, ref_rw, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(tl, ref_tl, atol=2e-5, rtol=2e-5)

    # Verify CUDA-graph replay determinism and zero-allocation execution.
    g_tl = torch.empty_like(tl)
    g_ids = torch.empty_like(ids)
    g_rw = torch.empty_like(rw)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        route_topk(
            logits,
            g_tl,
            g_ids,
            g_rw,
            renormalize=True,
            score_func=score_func,
            correction_bias=cb,
            routed_scaling_factor=1.5,
        )
    g_tl.fill_(float("nan"))
    g_ids.fill_(-1)
    g_rw.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(g_ids, ids)
    assert torch.equal(g_rw, rw)
    assert torch.equal(g_tl, tl)


def test_route_topk_out_cta_counts_rejects_top_k_8_cuda() -> None:
    device = require_b12x()
    logits = torch.randn((256, 384), device=device, dtype=torch.bfloat16)
    tl = torch.empty((256, 8), dtype=torch.float32, device=device)
    ids = torch.empty((256, 8), dtype=torch.int32, device=device)
    rw = torch.empty((256, 8), dtype=torch.float32, device=device)
    cta_counts = torch.zeros((32, 384), dtype=torch.int32, device=device)
    with pytest.raises(ValueError, match="out_cta_counts"):
        route_topk(
            logits,
            tl,
            ids,
            rw,
            renormalize=True,
            score_func="sigmoid",
            out_cta_counts=cta_counts,
        )
