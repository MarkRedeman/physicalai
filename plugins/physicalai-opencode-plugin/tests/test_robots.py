# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the robot state ring buffer."""

from __future__ import annotations

import time

from physicalai_opencode_plugin.bridge.robots import HistoryRing, StateSample


def _sample(t: float, positions: tuple[float, ...] = (0.0,)) -> StateSample:
    return StateSample(t=t, positions=positions, connected=True)


def test_latest_empty() -> None:
    ring = HistoryRing(maxlen=4)
    assert ring.latest() is None
    assert ring.since(60.0) == []


def test_append_and_latest() -> None:
    ring = HistoryRing(maxlen=4)
    ring.append(_sample(1.0))
    ring.append(_sample(2.0, (1.0,)))
    latest = ring.latest()
    assert latest is not None
    assert latest.t == 2.0
    assert latest.positions == (1.0,)


def test_maxlen_evicts_oldest() -> None:
    ring = HistoryRing(maxlen=3)
    for index in range(5):
        ring.append(_sample(float(index)))
    assert [sample.t for sample in ring.since(60.0, now=4.0)] == [2.0, 3.0, 4.0]


def test_since_filters_by_window() -> None:
    ring = HistoryRing(maxlen=100)
    now = time.time()
    ring.append(_sample(now - 120.0))
    ring.append(_sample(now - 10.0))
    ring.append(_sample(now - 1.0))
    assert [sample.t for sample in ring.since(60.0, now=now)] == [now - 10.0, now - 1.0]
    assert len(ring.since(3600.0, now=now)) == 3
