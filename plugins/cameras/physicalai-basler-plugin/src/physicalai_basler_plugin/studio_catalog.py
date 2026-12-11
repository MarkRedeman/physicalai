# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0


"""Studio catalog entry for the Runtime-provided Basler camera adapter."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, Protocol, override

from physicalai_studio_plugin import (
    CameraCatalogDefinition,
    CameraDeviceInfo,
    CameraFormat,
    CameraProbe,
    camera_field_ui,
    camera_payload_ui,
)
from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from physicalai_studio_plugin import CatalogCamera, CatalogCameraFactory

    from physicalai.capture import Camera
    from physicalai.capture.discovery import DeviceInfo


class _CameraCatalogRegistry(Protocol):
    """Subset of the combined Studio registry used by this plugin."""

    def register_camera(self, definition: CameraCatalogDefinition[Any]) -> None:
        """Register a camera definition."""


class BaslerCameraPayload(BaseModel):
    """Requested RGB output settings for a Basler camera."""

    width: int | None = Field(  # pyrefly: ignore [bad-argument-type, no-matching-overload]
        default=None,
        ge=1,
        le=10000,
        description="Requested RGB frame width in pixels.",
        json_schema_extra=camera_field_ui({"stream_profile_field": "width"}),
    )
    height: int | None = Field(  # pyrefly: ignore [bad-argument-type, no-matching-overload]
        default=None,
        ge=1,
        le=10000,
        description="Requested RGB frame height in pixels.",
        json_schema_extra=camera_field_ui({"stream_profile_field": "height"}),
    )
    fps: int = Field(  # pyrefly: ignore [bad-argument-type, no-matching-overload]
        default=30,
        ge=1,
        le=1000,
        description="Requested RGB frames per second.",
        json_schema_extra=camera_field_ui({"stream_profile_field": "fps"}),
    )

    # Preserve existing Studio rows; only stream settings are passed to Runtime.
    serial_number: str | None = Field(None, description="Camera serial number")
    exposure: float | None = Field(None, ge=1, le=1000000, description="Exposure time in microseconds")
    gain: float | None = Field(None, ge=0, le=40, description="Camera gain in decibels")
    is_mono: bool = Field(default=False, description="Camera outputs monochrome (grayscale) images")

    model_config = ConfigDict(
        json_schema_extra=camera_payload_ui(  # pyrefly: ignore [bad-argument-type]
            [
                {
                    "kind": "camera_device",
                    "label": "Select Basler camera",
                    "device_discovery": True,
                },
                {
                    "kind": "info",
                    "title": "Requested stream profile",
                    "text": (
                        "Basler Runtime discovery identifies cameras by serial number but does not expose "
                        "supported stream profiles. Width, height, and FPS are requested settings; Runtime "
                        "uses the camera's full sensor frame and resizes RGB output when needed."
                    ),
                    "variant": "info",
                },
                {
                    "kind": "stream_profile",
                    "label": "Requested RGB stream profile",
                    "bind": {"width": "width", "height": "height", "fps": "fps"},
                },
            ]
        ),
    )


def _serial_from_fingerprint(fingerprint: dict[str, object]) -> str:
    """Extract the required, stable Basler serial number from a fingerprint.

    Returns:
        The selected camera serial number.

    Raises:
        ValueError: The fingerprint does not contain a non-empty serial number.
    """
    serial = fingerprint.get("serial")
    if not isinstance(serial, str) or not serial:
        msg = "Basler camera fingerprint must include a non-empty 'serial' value"
        raise ValueError(msg)
    return serial


def _camera_device_info(device: DeviceInfo) -> CameraDeviceInfo:
    """Translate Runtime discovery metadata to Studio's camera device shape.

    Returns:
        The device information used by Studio camera catalog endpoints.

    Raises:
        ValueError: Runtime discovery returned no serial number for the device.
    """
    serial = device.hardware_payload.get("serial") if device.hardware_payload else device.device_id
    if not isinstance(serial, str) or not serial:
        msg = "Runtime returned a Basler device without a serial number"
        raise ValueError(msg)
    return CameraDeviceInfo(
        fingerprint={"serial": serial},
        hardware_name=device.name or device.model or f"Basler {serial}",
    )


class BaslerCameraProbe(CameraProbe[BaslerCameraPayload]):
    """Discover serial-addressed Basler cameras without opening a stream."""

    @override
    async def discover(self, *, only_usable: bool = True) -> list[CameraDeviceInfo]:
        """Return attached cameras keyed by their stable serial numbers."""
        from ._camera import (
            BaslerCamera,  # ruff: ignore[import-outside-top-level] - avoid loading pypylon during registration.
        )

        _ = only_usable  # Runtime's Basler enumeration does not distinguish cameras in use.
        devices = await asyncio.to_thread(BaslerCamera.discover)
        results: list[CameraDeviceInfo] = []
        for device in devices:
            try:
                results.append(_camera_device_info(device))
            except ValueError:
                continue
        return results

    @override
    async def query_formats(
        self,
        fingerprint: dict[str, object],
        payload: BaslerCameraPayload | None = None,
    ) -> list[CameraFormat]:
        """Return no profiles because Runtime has no non-streaming Basler profile API."""
        _ = payload
        _serial_from_fingerprint(fingerprint)
        return []

    @override
    async def is_online(self, fingerprint: dict[str, object], payload: BaslerCameraPayload) -> bool:
        """Return whether the serial number in the selected fingerprint is attached."""
        _ = payload
        serial = _serial_from_fingerprint(fingerprint)
        return any(device.fingerprint.get("serial") == serial for device in await self.discover())


async def build_basler_camera(  # ruff: ignore[unused-async] - catalog builder contract is asynchronous
    camera: CatalogCamera[BaslerCameraPayload],
    factory: CatalogCameraFactory,
) -> Camera:
    """Build a plain Runtime Basler camera; Studio adds shared transport separately.

    Returns:
        An unconnected Runtime camera for Studio to wrap in ``SharedCamera``.
    """
    _ = factory
    from ._camera import (
        BaslerCamera,  # ruff: ignore[import-outside-top-level] - avoid loading pypylon during registration.
    )

    payload = camera.payload
    if not isinstance(payload, BaslerCameraPayload):
        payload = BaslerCameraPayload.model_validate(payload)
    return BaslerCamera(
        serial_number=_serial_from_fingerprint(camera.fingerprint),
        width=payload.width,
        height=payload.height,
        fps=payload.fps,
    )


_BASLER_DEFINITION = CameraCatalogDefinition(
    type="basler",
    display_name="Basler Camera",
    camera_payload=BaslerCameraPayload,
    camera_builder=build_basler_camera,
    probe=BaslerCameraProbe(),
)


def register_physicalai_studio_plugin(registry: _CameraCatalogRegistry) -> None:
    """Register the Basler camera type with Physical AI Studio."""
    registry.register_camera(_BASLER_DEFINITION)
