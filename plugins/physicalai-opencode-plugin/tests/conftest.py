# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""pytest fixtures for the bridge HTTP tests."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from fakes import FakeCameras, FakeMonitor
from physicalai_opencode_plugin.bridge.app import BridgeSettings, create_app


@pytest.fixture
def fake_monitor() -> FakeMonitor:
    return FakeMonitor()


@pytest.fixture
def fake_cameras() -> FakeCameras:
    return FakeCameras()


@pytest.fixture
def client(fake_monitor: FakeMonitor, fake_cameras: FakeCameras) -> Iterator[TestClient]:
    application = create_app(BridgeSettings(), monitor=fake_monitor, cameras=fake_cameras)
    with TestClient(application) as test_client:
        yield test_client
