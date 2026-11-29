# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""HTTP API tests for the bridge daemon (fakes, no hardware)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from fakes import FakeCameras, FakeMonitor
from physicalai_opencode_plugin.bridge.app import BridgeSettings, create_app


def test_health(client: TestClient) -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "app": "physicalai-opencode-bridge"}


def test_list_robots(client: TestClient) -> None:
    robots = client.get("/api/robots").json()["robots"]
    assert len(robots) == 1
    assert robots[0]["name"] == "sim"
    assert robots[0]["connected"] is True
    assert robots[0]["joint_names"] == ["shoulder_pan", "elbow_flex", "gripper"]


def test_robot_state(client: TestClient) -> None:
    state = client.get("/api/robots/sim/state").json()
    assert state["connected"] is True
    assert state["joint_positions"] == [0.1, 0.2, 0.3]
    assert state["joint_names"] == ["shoulder_pan", "elbow_flex", "gripper"]


def test_robot_state_unknown_returns_404(client: TestClient) -> None:
    response = client.get("/api/robots/ghost/state")
    assert response.status_code == 404
    assert "not reachable" in response.json()["error"]


def test_robot_history(client: TestClient, fake_monitor: FakeMonitor) -> None:
    fake_monitor.record("sim", {"t": 1.0, "positions": [0.0, 0.0, 0.0], "connected": True})
    fake_monitor.record("sim", {"t": 2.0, "positions": [0.5, 0.5, 0.5], "connected": True})
    history = client.get("/api/robots/sim/history", params={"seconds": 60}).json()
    assert history["joint_names"] == ["shoulder_pan", "elbow_flex", "gripper"]
    assert len(history["samples"]) == 2
    assert history["samples"][1]["positions"] == [0.5, 0.5, 0.5]


def test_robot_history_invalid_seconds(client: TestClient) -> None:
    response = client.get("/api/robots/sim/history", params={"seconds": 0})
    assert response.status_code == 422


def test_list_cameras(client: TestClient) -> None:
    cameras = client.get("/api/cameras").json()
    assert len(cameras) == 1
    assert cameras[0]["camera_id"] == "uvc:/dev/video0"
    assert cameras[0]["camera_type"] == "uvc"


def test_camera_snapshot_is_jpeg(client: TestClient) -> None:
    response = client.get("/api/cameras/snapshot", params={"camera_id": "uvc:/dev/video0"})
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    assert response.content[:2] == b"\xff\xd8"  # JPEG SOI marker


def test_camera_snapshot_unknown_returns_404(client: TestClient) -> None:
    response = client.get("/api/cameras/snapshot", params={"camera_id": "uvc:/dev/missing"})
    assert response.status_code == 404
    assert "not found" in response.json()["error"]


def test_camera_stream_multipart(client: TestClient) -> None:
    response = client.get("/api/cameras/stream.mjpeg", params={"camera_id": "uvc:/dev/video0"})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("multipart/x-mixed-replace")
    assert b"--frame\r\n" in response.content
    assert b"\xff\xd8" in response.content


def test_camera_stream_unknown_returns_404(client: TestClient) -> None:
    response = client.get("/api/cameras/stream.mjpeg", params={"camera_id": "uvc:/dev/missing"})
    assert response.status_code == 404


def test_dashboard_served(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "Physical AI" in response.text


def test_uplot_served(client: TestClient) -> None:
    response = client.get("/uplot.min.js")
    assert response.status_code == 200
    assert b"uPlot" in response.content


def test_shutdown_closes_sources(fake_monitor: FakeMonitor, fake_cameras: FakeCameras) -> None:
    with TestClient(create_app(BridgeSettings(), monitor=fake_monitor, cameras=fake_cameras)) as client:
        assert client.get("/api/health").status_code == 200
    # Exiting the context manager runs the lifespan shutdown.
    assert fake_monitor.closed
    assert fake_cameras.closed
