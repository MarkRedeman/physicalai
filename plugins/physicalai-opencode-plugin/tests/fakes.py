# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Fixtures: fake robot/camera sources injected into the bridge app.

The fakes implement the same interface the real ``RobotMonitor`` and
``CameraManager`` expose to :func:`create_app`, so the HTTP layer is
tested without zenoh, iceoryx2, or camera hardware.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np

from physicalai_opencode_plugin.bridge.cameras import CameraError, to_jpeg
from physicalai_opencode_plugin.bridge.robots import RobotUnavailableError

JOINT_NAMES = ["shoulder_pan", "elbow_flex", "gripper"]


class FakeMonitor:
    """In-memory stand-in for :class:`RobotMonitor`."""

    poll_hz = 30.0

    def __init__(self) -> None:
        self.closed = False
        self._history: dict[str, deque[dict[str, Any]]] = {}

    def discover(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "sim",
                "attached": True,
                "connected": True,
                "joint_names": JOINT_NAMES,
                "metadata": {"robot_class": "FakeRobot"},
                "last_sample_age": 0.05,
            }
        ]

    def state(self, name: str) -> dict[str, Any]:
        if name != "sim":
            raise RobotUnavailableError(f"robot {name!r} is not reachable")
        return {
            "name": name,
            "connected": True,
            "joint_names": JOINT_NAMES,
            "joint_positions": [0.1, 0.2, 0.3],
            "timestamp": 100.0,
            "age": 0.0,
        }

    def history(self, name: str, *, seconds: float | None = None) -> dict[str, Any]:
        samples = list(self._history.get(name, deque()))
        return {"name": name, "joint_names": JOINT_NAMES, "poll_hz": self.poll_hz, "samples": samples}

    def latest(self, name: str) -> dict[str, Any] | None:
        history = self._history.get(name)
        return history[-1] if history else None

    def record(self, name: str, sample: dict[str, Any]) -> None:
        self._history.setdefault(name, deque(maxlen=1000)).append(sample)

    def poll_once(self) -> None:
        return None

    def close(self) -> None:
        self.closed = True


class FakeCameras:
    """Stand-in for :class:`CameraManager` producing synthetic frames."""

    def __init__(self) -> None:
        self.closed = False

    def discover(self) -> list[dict[str, Any]]:
        return [
            {
                "camera_id": "uvc:/dev/video0",
                "camera_type": "uvc",
                "device_id": "/dev/video0",
                "name": "Testcam",
                "model": "C920",
                "manufacturer": "Logitech",
                "index": 0,
                "open": False,
            }
        ]

    def snapshot(self, camera_id: str, *, quality: int = 85, max_side: int | None = None) -> bytes:
        if camera_id not in {"uvc:/dev/video0"}:
            raise CameraError(f"camera {camera_id!r} not found")
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        image[:, :, 2] = 255
        return to_jpeg(image, quality=quality, max_side=max_side)

    async def mjpeg_stream(self, camera_id: str, *, quality: int = 85) -> Any:  # noqa: ANN401, ARG002
        jpeg = self.snapshot(camera_id, quality=quality)
        yield (
            b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
            + str(len(jpeg)).encode()
            + b"\r\n\r\n"
            + jpeg
            + b"\r\n"
        )

    def sweep_idle(self) -> list[str]:
        return []

    def close_all(self) -> None:
        self.closed = True

