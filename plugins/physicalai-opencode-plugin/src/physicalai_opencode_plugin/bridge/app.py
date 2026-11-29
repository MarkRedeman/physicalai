# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""HTTP/WebSocket API and dashboard serving for the bridge daemon.

All endpoints are read-only observations. The app binds to loopback by
default (see ``__main__``) — exposing it beyond localhost would leak
camera frames and robot telemetry to the network.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from importlib import resources
from typing import TYPE_CHECKING, Annotated, Any

from fastapi import FastAPI, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from loguru import logger

from .cameras import CameraError, CameraManager
from .robots import RobotMonitor, RobotUnavailableError

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

_DASHBOARD_DIR = resources.files("physicalai_opencode_plugin.bridge") / "dashboard"
_MJPEG_BOUNDARY = "frame"
_WS_SAMPLE_HZ = 10.0


@dataclass
class BridgeSettings:
    """Daemon behaviour knobs, surfaced as CLI flags in ``__main__``.

    Attributes:
        allow_remote: Let zenoh discovery reach owners beyond localhost.
            Mirrors the runtime's security default (``False``).
        poll_hz: Background robot state poll rate.
        history_seconds: Robot state look-back kept for graphs.
        camera_idle_timeout: Seconds an unused camera stays open.
    """

    allow_remote: bool = False
    poll_hz: float = 30.0
    history_seconds: float = 120.0
    camera_idle_timeout: float = 10.0


def create_app(
    settings: BridgeSettings | None = None,
    *,
    monitor: RobotMonitor | None = None,
    cameras: CameraManager | None = None,
) -> FastAPI:
    """Build the bridge FastAPI app.

    Args:
        settings: Behaviour knobs; defaults apply when omitted.
        monitor: Robot monitor to serve; a default one is created when
            omitted (tests inject fakes here).
        cameras: Camera manager to serve; a default one is created when
            omitted (tests inject fakes here).

    Returns:
        The configured, dashboard-serving application.
    """
    settings = settings or BridgeSettings()
    monitor = monitor or RobotMonitor(
        allow_remote=settings.allow_remote,
        history_seconds=settings.history_seconds,
        poll_hz=settings.poll_hz,
    )
    cameras = cameras or CameraManager(idle_timeout=settings.camera_idle_timeout)

    app = FastAPI(title="Physical AI OpenCode Bridge", version="0.1.0", lifespan=_lifespan(monitor, cameras))
    app.state.monitor = monitor
    app.state.cameras = cameras

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "app": "physicalai-opencode-bridge"}

    _register_robot_routes(app, monitor)
    _register_camera_routes(app, cameras)
    _register_dashboard_routes(app)
    return app


def _register_robot_routes(app: FastAPI, monitor: RobotMonitor) -> None:
    """Register the observe-only robot endpoints."""

    @app.get("/api/robots")
    async def list_robots() -> dict[str, Any]:
        robots = await asyncio.to_thread(monitor.discover)
        return {"robots": robots}

    @app.get("/api/robots/{name}/state")
    async def robot_state(name: str) -> Response:
        try:
            return JSONResponse(await asyncio.to_thread(monitor.state, name))
        except RobotUnavailableError as error:
            return _not_found(str(error))

    @app.get("/api/robots/{name}/history")
    async def robot_history(
        name: str,
        seconds: Annotated[float, Query(gt=0.0, le=3600.0)] = 60.0,
    ) -> dict[str, Any]:
        return monitor.history(name, seconds=seconds)

    @app.websocket("/ws/robots/{name}/state")
    async def robot_state_stream(websocket: WebSocket, name: str) -> None:
        await websocket.accept()
        try:
            if monitor.latest(name) is None:
                await asyncio.to_thread(monitor.state, name)
        except RobotUnavailableError as error:
            await websocket.send_json({"error": str(error)})
            await websocket.close(code=1008)  # policy violation: unknown robot
            return
        try:
            while True:
                sample = monitor.latest(name)
                if sample is not None:
                    await websocket.send_json({
                        "t": sample.t,
                        "positions": list(sample.positions),
                        "connected": sample.connected,
                    })
                await asyncio.sleep(1.0 / _WS_SAMPLE_HZ)
        except WebSocketDisconnect:
            return
        except (asyncio.CancelledError, RuntimeError):  # server shutdown / closed socket
            return


def _register_camera_routes(app: FastAPI, cameras: CameraManager) -> None:
    """Register the snapshot/stream camera endpoints."""

    @app.get("/api/cameras")
    async def list_cameras() -> list[dict[str, Any]]:
        return await asyncio.to_thread(cameras.discover)

    @app.get("/api/cameras/snapshot")
    async def camera_snapshot(
        camera_id: Annotated[str, Query(description="Camera id as returned by /api/cameras.")],
        quality: Annotated[int, Query(ge=1, le=100)] = 85,
        max_side: Annotated[int | None, Query(ge=16)] = None,
    ) -> Response:
        try:
            jpeg = await asyncio.to_thread(cameras.snapshot, camera_id, quality=quality, max_side=max_side)
        except CameraError as error:
            return _not_found(str(error))
        return Response(content=jpeg, media_type="image/jpeg")

    @app.get("/api/cameras/stream.mjpeg")
    async def camera_stream(
        camera_id: Annotated[str, Query(description="Camera id as returned by /api/cameras.")],
    ) -> Response:
        try:
            cameras.snapshot(camera_id)  # fail fast (404) before streaming starts
        except CameraError as error:
            return _not_found(str(error))
        return StreamingResponse(
            _mjpeg_chunks(cameras, camera_id),
            media_type=f"multipart/x-mixed-replace; boundary={_MJPEG_BOUNDARY}",
        )


def _register_dashboard_routes(app: FastAPI) -> None:
    """Register the static dashboard SPA."""

    @app.get("/")
    async def dashboard() -> Response:
        return FileResponse(str(_DASHBOARD_DIR / "index.html"))

    @app.get("/uplot.min.js")
    async def uplot_js() -> Response:
        return FileResponse(str(_DASHBOARD_DIR / "uplot.min.js"), media_type="text/javascript")


def _lifespan(monitor: RobotMonitor, cameras: CameraManager) -> Any:  # noqa: ANN401
    async def run(_app: FastAPI) -> AsyncIterator[None]:
        poll_task = asyncio.create_task(_poll_loop(monitor), name="robot-poll")
        janitor_task = asyncio.create_task(_janitor_loop(cameras), name="camera-janitor")
        logger.info("bridge daemon started")
        try:
            yield
        finally:
            for task in (poll_task, janitor_task):
                task.cancel()
            await asyncio.gather(poll_task, janitor_task, return_exceptions=True)
            cameras.close_all()
            monitor.close()
            logger.info("bridge daemon stopped")

    return run


async def _poll_loop(monitor: RobotMonitor) -> None:
    interval = 1.0 / monitor.poll_hz
    while True:
        await asyncio.sleep(interval)
        await asyncio.to_thread(monitor.poll_once)


async def _janitor_loop(cameras: CameraManager) -> None:
    while True:
        await asyncio.sleep(5.0)
        await asyncio.to_thread(cameras.sweep_idle)


async def _mjpeg_chunks(cameras: CameraManager, camera_id: str) -> AsyncIterator[bytes]:
    async for chunk in cameras.mjpeg_stream(camera_id):
        yield chunk


def _not_found(message: str) -> Response:
    return JSONResponse({"error": message}, status_code=404)
