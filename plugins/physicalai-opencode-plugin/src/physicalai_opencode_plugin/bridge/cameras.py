# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Local camera management for the OpenCode bridge.

Cameras are opened lazily through :func:`create_camera` — preferably in
shared-memory mode so the bridge cooperates with any other process that is
already publishing the device — read on demand, JPEG-encoded, and
disconnected again after an idle period. Frames are served to the
dashboard as snapshots or MJPEG streams. Remote (zenoh) camera transport
does not exist yet; the bridge therefore sees cameras on its own host.
"""

from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
from loguru import logger

from physicalai.capture import Camera, create_camera
from physicalai.capture.discovery import discover_all

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = ["CameraError", "CameraHandle", "CameraManager"]

# Frame dimensionality: grayscale (H, W) vs colour (H, W, 3).
_GRAY_DIMS = 2
_COLOR_DIMS = 3

# Constructor kwarg that selects the device for each camera type, as
# discovered by :func:`discover_all`. Types without an entry (e.g. the
# unimplemented ``genicam`` stub) cannot be opened by the bridge.
_DEVICE_KWARGS: dict[str, str] = {
    "uvc": "device",
    "ip": "url",
    "realsense": "serial_number",
    "basler": "serial_number",
}


class CameraError(RuntimeError):
    """Raised when a camera cannot be opened or read."""


def to_jpeg(data: NDArray[np.uint8] | NDArray[np.uint16], *, quality: int = 85, max_side: int | None = None) -> bytes:
    """Convert a capture frame to JPEG bytes.

    Depth frames (``uint16``) are rescaled to 8-bit grayscale; grayscale
    frames are promoted to BGR so every served image is a standard
    3-channel JPEG.

    Args:
        data: Image array, ``(H, W, 3)`` or ``(H, W)``.
        quality: JPEG quality (1-100).
        max_side: Downscale so the longest edge is at most this many
            pixels (preserving aspect). ``None`` keeps the native size.

    Returns:
        Encoded JPEG bytes.

    Raises:
        CameraError: If the array has an unexpected shape or dtype, or
            cannot be encoded.
    """
    image: NDArray[Any] = _to_bgr_u8(data)
    if max_side is not None:
        height, width = image.shape[:2]
        longest = max(height, width)
        if longest > max_side:
            scale = max_side / longest
            image = cv2.resize(image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)
    ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        msg = "failed to encode frame to JPEG"
        raise CameraError(msg)
    return buffer.tobytes()


def _to_bgr_u8(data: NDArray[Any]) -> NDArray[Any]:
    if data.ndim not in {_GRAY_DIMS, _COLOR_DIMS}:
        msg = f"expected a 2D or 3D image array, got shape {data.shape}"
        raise CameraError(msg)
    if data.dtype == np.uint16:
        data = (data >> np.uint16(8)).astype(np.uint8)
    elif data.dtype != np.uint8:
        msg = f"expected uint8 or uint16 pixel data, got {data.dtype}"
        raise CameraError(msg)
    if data.ndim == _GRAY_DIMS:
        return cv2.cvtColor(data, cv2.COLOR_GRAY2BGR)
    if data.shape[2] == 1:
        return cv2.cvtColor(data[:, :, 0], cv2.COLOR_GRAY2BGR)
    return data


@dataclass
class CameraHandle:
    """One open camera plus its concurrency and idleness bookkeeping."""

    camera_id: str
    camera_type: str
    device_id: str
    camera: Camera
    lock: threading.Lock = field(default_factory=threading.Lock)
    last_used: float = field(default_factory=time.monotonic)
    active_streams: int = 0


class CameraManager:
    """Discover, open, read, and idle-close local cameras.

    Args:
        shared: Open cameras through the iceoryx2 shared-memory transport
            so the bridge cooperates with other subscribers on the host.
        idle_timeout: Seconds a camera may sit unused before the janitor
            disconnects it.
    """

    def __init__(self, *, shared: bool = True, idle_timeout: float = 10.0) -> None:  # noqa: D107 — documented on the class
        self._shared = shared
        self._idle_timeout = idle_timeout
        self._handles: dict[str, CameraHandle] = {}
        self._lock = threading.Lock()

    @property
    def idle_timeout(self) -> float:
        """Seconds a camera may sit unused before being disconnected."""
        return self._idle_timeout

    def discover(self) -> list[dict[str, Any]]:
        """Enumerate available camera devices.

        Returns:
            One entry per device with a stable ``camera_id`` of the form
            ``"<type>:<device_id>"`` usable in snapshot/stream requests.
        """
        devices: list[dict[str, Any]] = []
        try:
            discovered = discover_all()
        except Exception:  # noqa: BLE001 — a broken backend must not kill discovery
            logger.warning("camera discovery failed", exc_info=True)
            return devices
        open_ids = set(self._handles)
        for camera_type, infos in sorted(discovered.items()):
            devices.extend(_describe_device(camera_type, info, open_ids=open_ids) for info in infos)
        return devices

    def snapshot(self, camera_id: str, *, quality: int = 85, max_side: int | None = None) -> bytes:
        """Read one frame from the camera and JPEG-encode it.

        Args:
            camera_id: Camera identifier from :meth:`discover`.
            quality: JPEG quality (1-100).
            max_side: Optional downscale bound on the longest edge.

        Returns:
            Encoded JPEG bytes. Fails with :class:`CameraError` when the
            camera cannot be opened or read.
        """
        handle = self._ensure_open(camera_id)
        handle.last_used = time.monotonic()
        with handle.lock:
            frame = handle.camera.read(timeout=2.0)
        return to_jpeg(frame.data, quality=quality, max_side=max_side)

    async def mjpeg_stream(self, camera_id: str, *, quality: int = 85) -> Any:  # noqa: ANN401
        """Yield multipart MJPEG chunks until the client disconnects.

        Args:
            camera_id: Camera identifier from :meth:`discover`.
            quality: JPEG quality (1-100).

        Yields:
            ``multipart/x-mixed-replace`` body chunks, one per frame.
        """
        handle = self._ensure_open(camera_id)
        handle.active_streams += 1
        try:
            while True:
                handle.last_used = time.monotonic()
                jpeg = await asyncio.to_thread(self.snapshot, camera_id, quality=quality)
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n"
                )
        finally:
            handle.active_streams -= 1
            handle.last_used = time.monotonic()

    def sweep_idle(self) -> list[str]:
        """Disconnect cameras that have been idle beyond the timeout.

        Returns:
            The camera ids that were closed.
        """
        closed: list[str] = []
        with self._lock:
            for camera_id, handle in list(self._handles.items()):
                if handle.active_streams > 0:
                    continue
                if time.monotonic() - handle.last_used < self._idle_timeout:
                    continue
                self._disconnect(handle)
                del self._handles[camera_id]
                closed.append(camera_id)
        return closed

    def close_all(self) -> None:
        """Disconnect every open camera (daemon shutdown)."""
        with self._lock:
            for handle in self._handles.values():
                self._disconnect(handle)
            self._handles.clear()

    # ── Internals ─────────────────────────────────────────────────────────

    def _ensure_open(self, camera_id: str) -> CameraHandle:
        camera_type, device_id = _parse_camera_id(camera_id)
        device_kwarg = _DEVICE_KWARGS.get(camera_type)
        if device_kwarg is None:
            msg = (
                f"camera type {camera_type!r} cannot be opened by the bridge "
                "(unsupported or stub backend); discovered types: "
                f"{', '.join(sorted(_DEVICE_KWARGS))}"
            )
            raise CameraError(msg)
        handle = self._handles.get(camera_id)
        if handle is not None:
            return handle
        with self._lock:
            handle = self._handles.get(camera_id)
            if handle is not None:
                return handle
            try:
                camera = create_camera(
                    camera_type,
                    shared=self._shared,
                    idle_timeout=self._idle_timeout,
                    **{device_kwarg: device_id},
                )
            except ValueError:
                if not self._shared:
                    raise
                # Types without a shared-transport registry entry (e.g. a
                # future backend) fall back to an exclusive connection.
                camera = create_camera(camera_type, device_id=device_id)
            try:
                camera.connect(timeout=5.0)
            except Exception as error:
                msg = f"failed to open camera {camera_id!r}: {error}"
                raise CameraError(msg) from error
            handle = CameraHandle(camera_id=camera_id, camera_type=camera_type, device_id=device_id, camera=camera)
            self._handles[camera_id] = handle
            logger.info(f"opened camera {camera_id!r}")
            return handle

    @staticmethod
    def _disconnect(handle: CameraHandle) -> None:
        try:
            handle.camera.disconnect()
        except Exception:  # noqa: BLE001 — teardown must not raise
            logger.debug(f"failed to disconnect camera {handle.camera_id!r}", exc_info=True)
        else:
            logger.info(f"closed idle camera {handle.camera_id!r}")


def _camera_id(camera_type: str, device_id: str) -> str:
    """Build the stable camera id: ``"<type>:<device_id>"``.

    Returns:
        The composed camera id.
    """
    return f"{camera_type}:{device_id}"


def _describe_device(camera_type: str, info: Any, *, open_ids: set[str]) -> dict[str, Any]:  # noqa: ANN401
    """Serialize one :class:`DeviceInfo` for the cameras list endpoint.

    Args:
        camera_type: Backend type the device was found under.
        info: The discovered device.
        open_ids: Camera ids the manager currently holds open.

    Returns:
        A JSON-ready device record with its ``camera_id``.
    """
    camera_id = _camera_id(camera_type, info.device_id)
    return {
        "camera_id": camera_id,
        "camera_type": camera_type,
        "device_id": info.device_id,
        "name": info.name,
        "model": info.model,
        "manufacturer": info.manufacturer,
        "index": info.index,
        "open": camera_id in open_ids,
    }


def _parse_camera_id(camera_id: str) -> tuple[str, str]:
    """Split a camera id into ``(<type>, <device_id>)``.

    Returns:
        The camera type and device id.

    Raises:
        CameraError: If the id has no ``<type>:<device_id>`` shape.
    """
    camera_type, separator, device_id = camera_id.partition(":")
    if not separator or not camera_type or not device_id:
        msg = f"invalid camera_id {camera_id!r}; expected '<type>:<device_id>' as returned by the cameras list endpoint"
        raise CameraError(msg)
    return camera_type.lower(), device_id
