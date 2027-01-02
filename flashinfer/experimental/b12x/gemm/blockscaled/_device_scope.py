"""Shared host CUDA device-scoping and ordinal validation helpers for blockscaled GEMM."""

from __future__ import annotations

from contextlib import nullcontext

import torch

from b12x._lib.utils.device import cuda_device_context

try:
    from torch.fx.experimental.proxy_tensor import get_proxy_mode as _get_proxy_mode
except ImportError:
    _get_proxy_mode = None

try:
    from torch._subclasses.fake_tensor import (
        FakeTensor as _FakeTensor,
        is_fake as _is_fake_fn,
    )
except ImportError:
    _FakeTensor = ()
    _is_fake_fn = None

try:
    from torch._subclasses.functional_tensor import (
        FunctionalTensor as _FunctionalTensor,
    )
except ImportError:
    _FunctionalTensor = ()

_IS_FUNCTIONAL_TENSOR = getattr(torch, "_is_functional_tensor", None)
_FROM_FUNCTIONAL_TENSOR = getattr(torch, "_from_functional_tensor", None)
_IS_FUNCTORCH_WRAPPED = getattr(
    getattr(torch._C, "_functorch", None),
    "is_functorch_wrapped_tensor",
    None,
)


def _is_fake_or_meta_tensor(tensor: object) -> bool:
    """Return True when ``tensor`` (after unwrapping) is a FakeTensor or meta tensor."""
    if not isinstance(tensor, torch.Tensor):
        return False
    inner = tensor
    while True:
        if _FunctionalTensor and isinstance(inner, _FunctionalTensor):
            inner = inner.elem
        elif (
            _IS_FUNCTIONAL_TENSOR is not None
            and _FROM_FUNCTIONAL_TENSOR is not None
            and _IS_FUNCTIONAL_TENSOR(inner)
        ):
            inner = _FROM_FUNCTIONAL_TENSOR(inner)
        else:
            break
    if inner.is_meta:
        return True
    if (
        type(inner) is torch.Tensor
        and not getattr(inner, "_is_fake", False)
        and (_IS_FUNCTORCH_WRAPPED is None or not _IS_FUNCTORCH_WRAPPED(inner))
    ):
        return False
    return bool(
        getattr(inner, "_is_fake", False)
        or (bool(_FakeTensor) and isinstance(inner, _FakeTensor))
        or (_is_fake_fn is not None and _is_fake_fn(inner))
    )


def is_tracing_or_fake(*tensors: torch.Tensor | None) -> bool:
    """Return True when compiling, FX proxy tracing, or given a fake/meta tensor."""
    if torch.compiler.is_compiling():
        return True
    if _get_proxy_mode is not None and _get_proxy_mode() is not None:
        return True
    return any(t is not None and _is_fake_or_meta_tensor(t) for t in tensors)


def validate_cuda_ordinal(ordinal: object, *, label: str) -> int:
    """Validate an exact non-negative integer CUDA device ordinal."""
    if isinstance(ordinal, bool) or not isinstance(ordinal, int) or ordinal < 0:
        raise ValueError(
            f"{label} requires a non-negative integer CUDA ordinal, got {ordinal!r}"
        )
    return ordinal


def resolve_epilogue_device_ordinal(
    device: object, *, label: str
) -> tuple[torch.device, int]:
    """Resolve an epilogue plan device to ``(resolved_device, ordinal)``.

    CUDA devices with an omitted index resolve to ``torch.cuda.current_device()``
    when CUDA is available (otherwise ``0``) so non-zero ambient ranks are never
    aliased to ordinal ``0``. Non-CUDA devices (used by CPU preparation tests)
    preserve their device type and map to compile ordinal ``0`` while keeping
    ``cuda_device_context(resolved_device)`` a no-op.
    """
    if device is None or isinstance(device, bool):
        raise ValueError(f"{label} requires a valid torch.device, got {device!r}")
    try:
        parsed = torch.device(device)
    except (TypeError, RuntimeError, ValueError) as exc:
        raise ValueError(
            f"{label} requires a valid torch.device, got {device!r}"
        ) from exc
    if parsed.type == "cuda":
        if parsed.index is None:
            ordinal = (
                int(torch.cuda.current_device()) if torch.cuda.is_available() else 0
            )
        else:
            ordinal = validate_cuda_ordinal(parsed.index, label=label)
        return torch.device("cuda", ordinal), ordinal
    return parsed, 0


def validate_materialize_ordinal(
    detected_ordinal: object,
    *,
    plan_device: object = None,
    label: str,
) -> int:
    """Validate materialization ordinal and fail closed on mismatched CUDA plan devices."""
    ordinal = validate_cuda_ordinal(detected_ordinal, label=label)
    if plan_device is not None:
        if isinstance(plan_device, bool):
            raise ValueError(
                f"{label} plan requires a valid torch.device, got {plan_device!r}"
            )
        try:
            parsed_plan = torch.device(plan_device)
        except (TypeError, RuntimeError, ValueError) as exc:
            raise ValueError(
                f"{label} plan requires a valid torch.device, got {plan_device!r}"
            ) from exc
        if (
            parsed_plan.type == "cuda"
            and parsed_plan.index is not None
            and int(parsed_plan.index) != ordinal
        ):
            raise ValueError(
                f"{label} materialize ordinal {ordinal} mismatches plan device {parsed_plan}"
            )
    return ordinal


def validate_operand_devices(
    target_device: torch.device,
    *named_tensors: tuple[str, torch.Tensor | None],
    label: str,
) -> None:
    """Verify every non-None operand resides on ``target_device``."""
    for name, tensor in named_tensors:
        if tensor is None:
            continue
        tensor_device = getattr(tensor, "device", None)
        if tensor_device is None:
            raise TypeError(f"{label} {name} must be a torch.Tensor")
        if tensor_device != target_device:
            raise ValueError(
                f"{label} {name} must reside on {target_device}, got {tensor_device}"
            )


def cuda_device_scope(device: torch.device, *tensors: torch.Tensor | None):
    """Enter ``cuda_device_context(device)`` for concrete CUDA operands outside tracing."""
    if device.type != "cuda" or is_tracing_or_fake(*tensors):
        return nullcontext()
    return cuda_device_context(device)
