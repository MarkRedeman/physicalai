# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for frame-to-JPEG conversion."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from physicalai_opencode_plugin.bridge.cameras import CameraError, to_jpeg


def test_color_frame_roundtrip() -> None:
    image = np.zeros((16, 24, 3), dtype=np.uint8)
    image[:, :, 2] = 200  # red-ish in BGR
    jpeg = to_jpeg(image)
    assert jpeg[:2] == b"\xff\xd8"
    decoded = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    assert decoded.shape == (16, 24, 3)


def test_grayscale_frame_promoted_to_bgr() -> None:
    gray = np.full((8, 8), 128, dtype=np.uint8)
    decoded = cv2.imdecode(np.frombuffer(to_jpeg(gray), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    assert decoded.shape == (8, 8, 3)


def test_depth_frame_rescaled_to_uint8() -> None:
    depth = np.full((8, 8), 0x8000, dtype=np.uint16)  # mid-range depth
    decoded = cv2.imdecode(np.frombuffer(to_jpeg(depth), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    # 0x8000 >> 8 == 128 — the value must survive encoding approximately.
    assert abs(int(decoded[4, 4, 0]) - 128) <= 8


def test_max_side_downscales() -> None:
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    decoded = cv2.imdecode(np.frombuffer(to_jpeg(image, max_side=100), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    height, width = decoded.shape[:2]
    assert max(height, width) == 100
    assert (height, width) == (50, 100)  # aspect preserved


@pytest.mark.parametrize("bad", [np.zeros((4,), dtype=np.uint8), np.zeros((4, 4, 3), dtype=np.float32)])
def test_invalid_arrays_raise(bad: np.ndarray) -> None:
    with pytest.raises(CameraError):
        to_jpeg(bad)
