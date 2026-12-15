# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for RoCE all-reduce default two-shot pipe threshold selection."""

from __future__ import annotations

import pytest

from b12x.comm.roce.roce_oneshot import default_pipe_threshold


@pytest.mark.parametrize(
    "world_size,ring,ring_open,expected",
    [
        # 4-rank closed ring raises crossover from 256 KiB to 768 KiB.
        (4, True, False, 768 << 10),
        # 4-rank switched / non-ring and open-chain stay at 256 KiB.
        (4, False, False, 256 << 10),
        (4, True, True, 256 << 10),
        (4, False, True, 256 << 10),
        # Other world sizes are unaffected by ring flags.
        (2, False, False, 2 << 20),
        (2, True, False, 2 << 20),
        (2, True, True, 2 << 20),
        (8, False, False, 1 << 20),
        (8, True, False, 1 << 20),
        (8, True, True, 1 << 20),
    ],
)
def test_default_pipe_threshold_topology_matrix(
    world_size: int, ring: bool, ring_open: bool, expected: int
) -> None:
    assert (
        default_pipe_threshold(world_size, ring=ring, ring_open=ring_open) == expected
    )


def test_default_pipe_threshold_backward_compatible_positional_call() -> None:
    assert default_pipe_threshold(2) == 2 << 20
    assert default_pipe_threshold(4) == 256 << 10
    assert default_pipe_threshold(8) == 1 << 20
