# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Basler Studio camera catalog integration."""

from __future__ import annotations

import pytest

import physicalai_studio_plugin

if not hasattr(physicalai_studio_plugin, "CameraCatalogDefinition"):
    pytest.skip("requires physicalai-studio-plugin camera catalog API", allow_module_level=True)


class _FakeRegistry:
    def __init__(self) -> None:
        self.definitions: list[object] = []

    def register_camera(self, definition: object) -> None:
        self.definitions.append(definition)


class _CatalogCamera:
    def __init__(self, payload: object, fingerprint: dict[str, object]) -> None:
        self.payload = payload
        self.fingerprint = fingerprint


def test_registers_basler_camera_definition() -> None:
    from physicalai_basler_plugin.studio_catalog import register_physicalai_studio_plugin

    registry = _FakeRegistry()
    register_physicalai_studio_plugin(registry)

    assert len(registry.definitions) == 1
    definition = registry.definitions[0]
    assert definition.type == "basler"
    assert definition.display_name == "Basler Camera"


def test_payload_has_requested_rgb_defaults_and_profile_limitation() -> None:
    from physicalai_basler_plugin.studio_catalog import BaslerCameraPayload

    payload = BaslerCameraPayload()
    assert (payload.width, payload.height, payload.fps) == (None, None, 30)

    controls = BaslerCameraPayload.model_json_schema()["x-physicalai-ui"]
    assert controls[0]["kind"] == "camera_device"
    assert controls[1]["kind"] == "info"
    assert "does not expose supported stream profiles" in controls[1]["text"]
    assert controls[2]["kind"] == "stream_profile"


@pytest.mark.anyio
async def test_probe_uses_serial_discovery_and_reports_no_profile_api(monkeypatch: pytest.MonkeyPatch) -> None:
    from physicalai.capture.discovery import DeviceInfo
    from physicalai_basler_plugin.studio_catalog import BaslerCameraPayload, BaslerCameraProbe

    monkeypatch.setattr(
        "physicalai.capture.BaslerCamera.discover",
        lambda: [
            DeviceInfo(
                device_id="SN-001",
                index=0,
                name="Basler ace 2",
                driver="basler",
                hardware_payload={"serial": "SN-001"},
            ),
        ],
    )

    probe = BaslerCameraProbe()
    devices = await probe.discover()
    assert devices[0].fingerprint == {"serial": "SN-001"}
    assert devices[0].hardware_name == "Basler ace 2"
    assert await probe.query_formats({"serial": "SN-001"}) == []
    assert await probe.is_online({"serial": "SN-001"}, BaslerCameraPayload())


@pytest.mark.anyio
async def test_builder_returns_runtime_basler_camera() -> None:
    from physicalai.capture import BaslerCamera
    from physicalai_basler_plugin.studio_catalog import BaslerCameraPayload, build_basler_camera

    camera = await build_basler_camera(
        _CatalogCamera(BaslerCameraPayload(width=1280, height=720, fps=15), {"serial": "SN-001"}),
        None,  # type: ignore[arg-type]
    )

    assert isinstance(camera, BaslerCamera)
    assert camera.device_id == "basler:SN-001"
    assert (camera._requested_width, camera._requested_height, camera._fps) == (1280, 720, 15)  # noqa: SLF001


@pytest.mark.anyio
async def test_probe_and_builder_reject_missing_serial() -> None:
    from physicalai_basler_plugin.studio_catalog import BaslerCameraPayload, BaslerCameraProbe, build_basler_camera

    with pytest.raises(ValueError, match="serial"):
        await BaslerCameraProbe().query_formats({})
    with pytest.raises(ValueError, match="serial"):
        await build_basler_camera(_CatalogCamera(BaslerCameraPayload(), {}), None)  # type: ignore[arg-type]
