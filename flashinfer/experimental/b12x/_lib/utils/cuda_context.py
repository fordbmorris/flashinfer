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

"""CUTLASS-free CUDA ordinal validation and device-context helpers."""

from __future__ import annotations

from contextlib import nullcontext

import torch


def validate_cuda_ordinal(ordinal: object, *, label: str = "CUDA") -> int:
    """Validate an exact non-negative integer CUDA device ordinal."""
    if isinstance(ordinal, bool) or not isinstance(ordinal, int) or ordinal < 0:
        raise ValueError(
            f"{label} requires a non-negative integer CUDA ordinal, got {ordinal!r}"
        )
    return ordinal


def validate_materialize_ordinal(
    detected_ordinal: object,
    *,
    plan_device: object = None,
    require_cuda_plan_device: bool = True,
    label: str = "CUDA",
) -> int:
    """Validate materialization ordinal and fail closed on invalid or mismatched plan devices."""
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
        if require_cuda_plan_device and parsed_plan.type != "cuda":
            raise ValueError(f"{label} plan requires a CUDA device, got {parsed_plan}")
        if (
            parsed_plan.type == "cuda"
            and parsed_plan.index is not None
            and int(parsed_plan.index) != ordinal
        ):
            raise ValueError(
                f"{label} materialize ordinal {ordinal} mismatches plan device {parsed_plan}"
            )
    return ordinal


def cuda_device_context(
    device: torch.device | int | str | None,
):
    """Return ``torch.cuda.device(device)`` for CUDA devices when CUDA is available.

    Returns ``nullcontext()`` when CUDA is unavailable or ``device`` is ``None``,
    a boolean, a negative integer, or a non-CUDA device (including string names
    such as ``"cpu"`` or ``"meta"``).
    """
    if device is None or isinstance(device, bool) or not torch.cuda.is_available():
        return nullcontext()
    if isinstance(device, int):
        return torch.cuda.device(device) if device >= 0 else nullcontext()
    dev = torch.device(device) if isinstance(device, str) else device
    if isinstance(dev, torch.device) and dev.type == "cuda":
        return torch.cuda.device(dev)
    return nullcontext()
