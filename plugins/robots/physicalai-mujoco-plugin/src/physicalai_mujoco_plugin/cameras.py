# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Camera service: renders the simulation's cameras into the HTTP frame buffers.

The driver owns one :class:`CameraService` and publishes ``MjData`` to it once per tick; the
service never steps physics. By default it renders on its own thread (``camera_thread``).
"""

# MuJoCo model/data attributes are supplied by the C extension at runtime.
# pyrefly: ignore-errors [missing-attribute]

from __future__ import annotations

import contextlib
import functools
import subprocess  # noqa: S404 - runs this interpreter on a fixed script, never user input  # nosec B404
import sys
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from loguru import logger

from physicalai_mujoco_plugin.camera_thread import CameraThread, RateMeter

if TYPE_CHECKING:
    from physicalai_mujoco_plugin.http_server import FrameBuffer

GL_PROBE_TIMEOUT_S = 10.0
"""How long the rendering probe may take; a host without a usable GL backend can hang instead of failing."""
CAMERA_ONLY_GEOM_GROUP = 5
"""Geom group that camera streams render and the viewers hide (MuJoCo and mjviser show groups 0-2).

A scene puts geometry there that the cameras must see as on the real robot but that would block
the operator's view in the 3D viewer, such as the OpenArm Cell's opaque walls behind its glass ones.
"""
SOFT_SHADOW_STRENGTH = 0.70
"""How much of MuJoCo's hard shadow remains after the camera-stream shadow softening pass."""
SOFT_SHADOW_BLUR_FRACTION = 2.0 / 480.0
"""Gaussian shadow-mask blur sigma as a fraction of the frame height (2 px at 640x480)."""
SOFT_SHADOW_DOWNSAMPLE_MIN_SIZE = 64
"""Smallest frame side that still blurs the shadow mask at half resolution."""
PLAIN_LIGHT_DISTANCE = 1000.0
"""How far the shadowless reference pass moves a directional shadow light along its own axis."""


@functools.cache
def camera_scene_option() -> object:
    """Return the scene option of camera streams: MuJoCo's default, plus :data:`CAMERA_ONLY_GEOM_GROUP`.

    Returns:
        A ``mujoco.MjvOption``, shared and never modified after this call.
    """
    import mujoco  # noqa: PLC0415

    option = mujoco.MjvOption()
    option.geomgroup[CAMERA_ONLY_GEOM_GROUP] = 1
    return option


def soften_shadow_frame(shadowed: np.ndarray, plain: np.ndarray) -> np.ndarray:
    """Soften and lighten the hard cast shadows of a camera frame.

    MuJoCo's classic renderer draws hard-edged shadows that remove all direct light, while the
    browser viewer draws soft, light shadows over the lit scene. The per-pixel ratio of the
    shadowed frame to the same scene rendered without shadows is the shadow mask; blurring and
    attenuating it gives camera streams a similar soft, translucent shadow.

    Args:
        shadowed: Frame rendered with shadows enabled, shape ``(H, W, 3)``.
        plain: The same frame rendered with shadows disabled.

    Returns:
        The softened RGB frame, or *shadowed* unchanged if the shapes differ.
    """
    if shadowed.shape != plain.shape:
        return shadowed
    import cv2  # noqa: PLC0415 - only needed when a shadow-casting scene streams

    height, width = plain.shape[:2]
    sigma = max(1.0, height * SOFT_SHADOW_BLUR_FRACTION)
    factor = 2 if min(height, width) >= SOFT_SHADOW_DOWNSAMPLE_MIN_SIZE else 1
    if factor > 1:
        size = (width // factor, height // factor)
        shadowed = cv2.resize(shadowed, size, interpolation=cv2.INTER_AREA)
        plain_small = cv2.resize(plain, size, interpolation=cv2.INTER_AREA)
    else:
        plain_small = plain
    # OpenCV's uint8 divide leaves the mask at 255 where there is no shadow and 0 in full shadow.
    mask = cv2.divide(shadowed, plain_small, scale=255.0)
    if factor > 1:
        mask = cv2.GaussianBlur(mask, (0, 0), sigma / factor)
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_LINEAR)
    else:
        mask = cv2.GaussianBlur(mask, (0, 0), sigma)
    gain = cv2.convertScaleAbs(mask, alpha=SOFT_SHADOW_STRENGTH, beta=255.0 * (1.0 - SOFT_SHADOW_STRENGTH))
    return cv2.multiply(plain, gain, scale=1.0 / 255.0)


def _render_camera_frame(renderer: object) -> np.ndarray:
    """Render one RGB frame, using the softened-shadow pass when the scene casts shadows.

    Returns:
        The rendered RGB frame.
    """
    import mujoco  # noqa: PLC0415

    scene = getattr(renderer, "scene", None)
    model = getattr(renderer, "model", None)
    if not isinstance(scene, mujoco.MjvScene) or not isinstance(model, mujoco.MjModel):
        return renderer.render()[:, :, :3]  # type: ignore[attr-defined]
    shadow_flag = int(mujoco.mjtRndFlag.mjRND_SHADOW)
    if not scene.flags[shadow_flag] or not bool(np.any(model.light_castshadow)):
        return renderer.render()[:, :, :3]  # type: ignore[attr-defined]
    scene.flags[shadow_flag] = 1
    shadowed = renderer.render()[:, :, :3]  # type: ignore[attr-defined]
    # Keep the shadow pass enabled for the reference frame: with shadows off, MuJoCo's classic
    # renderer drops a shadow-casting directional light from textured surfaces. Moving that light
    # far along its own axis leaves its directional lighting unchanged but puts the scene outside
    # its shadow map, giving the same lighting without shadows.
    directional = int(mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    moved: list[tuple[object, np.ndarray]] = []
    for light in scene.lights[: scene.nlight]:
        if light.castshadow and not light.headlight and int(light.type) == directional:
            moved.append((light, np.array(light.pos, dtype=np.float64, copy=True)))
            light.pos[:] = light.pos + light.dir * PLAIN_LIGHT_DISTANCE
    if not moved:
        return shadowed
    try:
        plain = renderer.render()[:, :, :3]  # type: ignore[attr-defined]
    finally:
        for light, position in moved:
            light.pos[:] = position  # type: ignore[attr-defined]
    return soften_shadow_frame(shadowed, plain)


_GL_PROBE = """
import mujoco
with mujoco.Renderer(mujoco.MjModel.from_xml_string("<mujoco/>"), 8, 8) as renderer:
    renderer.render()
"""


class RenderingProbe:
    """Tell whether MuJoCo can render here; :data:`offscreen_rendering_available` is the shared instance.

    Creating a GL context on a headless host without ``MUJOCO_GL=egl`` or ``osmesa`` can hang
    rather than fail, so a child process with a timeout tries it; the child inherits
    ``MUJOCO_GL``. Success is remembered for the process. A failure is not: the next call probes
    again, so a host that gains a GL backend gets its cameras back on the next connect or scene
    switch. One warning covers each run of failures.
    """

    def __init__(self) -> None:
        """Start with no probe result."""
        self.available = False
        self.warned = False

    def __call__(self) -> bool:
        """Probe unless an earlier probe succeeded.

        Returns:
            ``True`` when a child process rendered a frame, now or earlier.
        """
        if self.available:
            return True
        reason = self._probe()
        if reason is None:
            self.available = True
            self.warned = False
            return True
        if not self.warned:
            self.warned = True
            logger.warning(
                "Simulated cameras are disabled: MuJoCo cannot render here ({}). "
                "On a headless host, set MUJOCO_GL=egl or MUJOCO_GL=osmesa.",
                reason,
            )
        return False

    @staticmethod
    def _probe() -> str | None:
        """Render one frame in a child process.

        Returns:
            ``None`` on success, else why it failed.
        """
        try:
            result = subprocess.run(  # noqa: S603 - fixed argv: this interpreter and a constant script  # nosec B603
                [sys.executable, "-c", _GL_PROBE],
                capture_output=True,
                text=True,
                timeout=GL_PROBE_TIMEOUT_S,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return f"creating an OpenGL context took longer than {GL_PROBE_TIMEOUT_S:.0f} s"
        except OSError as exc:
            return str(exc)
        if result.returncode == 0:
            return None
        lines = result.stderr.strip().splitlines()
        return lines[-1] if lines else f"the probe exited with code {result.returncode}"


offscreen_rendering_available = RenderingProbe()
"""Whether MuJoCo can render in this process; call it before creating default camera streams."""


@dataclass(frozen=True)
class CameraConfig:
    """Output configuration for a virtual camera.

    The camera is served over HTTP (MJPEG stream and JPEG snapshot). Frames
    are streamed as MuJoCo renders them; ``mirror_horizontal`` flips them
    left to right.
    """

    name: str
    width: int = 640
    height: int = 480
    fps: int = 30
    mirror_horizontal: bool = False

    def __post_init__(self) -> None:
        """Reject sizes and frame rates the renderer cannot use.

        Raises:
            ValueError: If the width, height or frame rate is not positive.
        """
        if self.width <= 0 or self.height <= 0 or self.fps <= 0:
            size = f"{self.width}x{self.height}@{self.fps}"
            msg = f"Camera {self.name!r} needs a positive size and frame rate, got {size}"
            raise ValueError(msg)


class CameraService:
    """Render configured cameras of the current model into one :class:`FrameBuffer` each."""

    def __init__(self, configs: list[CameraConfig], *, render_in_thread: bool = True) -> None:
        """Create a stopped service.

        Args:
            configs: Cameras to stream, by model camera name.
            render_in_thread: Render on a dedicated thread (tests render synchronously instead).
        """
        self.configs = list(configs)
        self.render_in_thread = render_in_thread
        self.frame_buffers: dict[str, FrameBuffer] = {}
        self.meters: dict[str, RateMeter] = {}
        self._lock = threading.RLock()
        self._renderers: dict[str, object] = {}
        self._set_up: dict[str, object] | None = None
        """The renderer dict whose setup has finished; its missing cameras have no renderer."""
        self._last_frame_ts: dict[str, float] = {}
        self._thread: CameraThread | None = None
        self._data: object | None = None

    @property
    def renderers(self) -> dict[str, object]:
        """The current renderers, by camera name."""
        return self._renderers

    @property
    def on_thread(self) -> bool:
        """Whether a camera thread is rendering, or has not stopped yet."""
        return self._thread is not None

    def rendering(self) -> set[str]:
        """Return the names of the cameras that have a renderer (any thread)."""
        with self._lock:
            return set(self._renderers)

    def with_frames(self) -> set[str]:
        """Return the names of the configured cameras that have published a frame.

        Returns:
            Camera names; a camera is listed once its first frame is in its buffer.
        """
        return {
            config.name
            for config in self.configs
            if (buffer := self.frame_buffers.get(config.name)) is not None and buffer.snapshot() is not None
        }

    def failed(self) -> set[str]:
        """Return the names of the configured cameras that got no renderer.

        Empty while the renderers are still being created; afterwards, the cameras whose renderer
        could not be created, or every camera once the camera thread stopped on an error.

        Returns:
            Camera names.
        """
        with self._lock:
            if self._set_up is None or self._set_up is not self._renderers:
                return set()
            return {config.name for config in self.configs if config.name not in self._renderers}

    def fps(self) -> dict[str, float | None]:
        """Return each camera's frame rate over the last ~2 s."""
        return {name: meter.rate() for name, meter in self.meters.items()}

    def start(self, model: object, data: object) -> None:
        """Create the buffers and renderers for *model* and start rendering *data*."""
        self._data = data
        configured = {config.name for config in self.configs}
        for name in [name for name in self.frame_buffers if name not in configured]:
            del self.frame_buffers[name]  # a camera of the previous model; the HTTP server shares this dict
        if not self.configs:
            return
        for config in self.configs:
            if config.name not in self.frame_buffers:
                from physicalai_mujoco_plugin.http_server import FrameBuffer  # noqa: PLC0415

                self.frame_buffers[config.name] = FrameBuffer(config.name)
            self._last_frame_ts[config.name] = 0.0
            self.meters.setdefault(config.name, RateMeter())
            logger.info(
                "Camera started: {} ({}x{}@{} fps, {})",
                config.name,
                config.width,
                config.height,
                config.fps,
                "own thread" if self.render_in_thread else "control loop",
            )
        # Each camera thread gets its own renderer dict, bound to its own model. A thread that
        # outlives stop() can then only touch its own renderers, never the next scene's.
        renderers: dict[str, object] = {}
        with self._lock:
            self._renderers = renderers
        if self.render_in_thread:
            self._thread = CameraThread(
                model,
                setup=functools.partial(self._create_renderers, renderers),
                render=functools.partial(self.render, renderers=renderers),
                teardown=functools.partial(self._close_renderers, renderers),
            )
            self._thread.publish(data)  # the first frame shows the real scene
            self._thread.start()
        else:
            self._create_renderers(renderers, model)

    def publish(self, data: object) -> None:
        """Hand the tick's state to the camera thread, or render due cameras now (sim thread)."""
        self._data = data
        if self._thread is not None:
            self._thread.publish(data)
        else:
            self.render(data)

    def stop(self, timeout_s: float = 5.0) -> bool:
        """Stop rendering and release the renderers; the frame buffers stay for the next model.

        Args:
            timeout_s: How long to wait for the camera thread to finish its current render.

        Returns:
            Whether rendering stopped. If not, the camera thread is still inside a render of the
            current model and stays `on_thread`; call `stop` again to wait for it again.
        """
        thread = self._thread
        stopped = thread is None or thread.stop(timeout_s)
        if stopped:
            self._thread = None
        with self._lock:
            renderers, self._renderers = self._renderers, {}
        if stopped:
            self._close_renderers(renderers)  # no-op after the thread closed its own
        else:
            logger.warning("Leaving {} camera renderer(s) to the camera thread that did not stop", len(renderers))
        self._last_frame_ts.clear()
        return stopped

    def close(self) -> None:
        """Stop rendering and drop the frame buffers."""
        self.stop()
        self.frame_buffers.clear()

    def render(self, data: object | None = None, renderers: dict[str, object] | None = None) -> None:
        """Render every camera that is due, from `data` with `renderers` (the current ones by default)."""
        data = self._data if data is None else data
        renderers = self._renderers if renderers is None else renderers
        now = time.monotonic()
        for config in self.configs:
            if renderers is not self._renderers:
                return  # a camera thread that outlived stop(): the scene moved on, publish nothing
            renderer = renderers.get(config.name)
            if renderer is None:
                continue

            period = 1.0 / config.fps
            if now - self._last_frame_ts[config.name] < period:
                continue

            try:
                renderer.update_scene(data, camera=config.name, scene_option=camera_scene_option())
                # mujoco.Renderer already returns the image upright (it flips the
                # OpenGL read-back itself), so the frame is used as rendered.
                frame = _render_camera_frame(renderer)
            except (RuntimeError, ValueError) as exc:
                logger.debug("Camera render error for '{}': {}", config.name, exc)
                continue

            if renderers is not self._renderers:
                return  # the scene switched while this frame rendered
            if config.mirror_horizontal:
                frame = frame[:, ::-1, :]
            frame = np.ascontiguousarray(frame)

            buffer = self.frame_buffers.get(config.name)
            if buffer is not None:
                buffer.put(frame)

            # Keep a fixed frame grid so polling jitter does not lower the rate; after a stall, restart it.
            last = self._last_frame_ts[config.name]
            self._last_frame_ts[config.name] = last + period if now - last < 2 * period else now
            meter = self.meters.get(config.name)
            if meter is not None:
                meter.add(now=now)

    def _create_renderers(self, renderers: dict[str, object], model: object) -> None:
        """Fill `renderers` with one renderer per camera, on the thread that will use them."""
        import mujoco  # noqa: PLC0415

        created: dict[str, object] = {}
        try:
            for config in self.configs:
                try:
                    created[config.name] = mujoco.Renderer(model, config.height, config.width)
                except OSError as exc:
                    logger.warning("Camera '{}' renderer unavailable: {}", config.name, exc)
        finally:
            with self._lock:
                renderers.update(created)
                self._set_up = renderers

    def _close_renderers(self, renderers: dict[str, object]) -> None:
        with self._lock:
            closing = list(renderers.values())
            renderers.clear()
        for renderer in closing:
            with contextlib.suppress(Exception):
                renderer.close()


__all__ = [
    "CAMERA_ONLY_GEOM_GROUP",
    "GL_PROBE_TIMEOUT_S",
    "CameraConfig",
    "CameraService",
    "RenderingProbe",
    "camera_scene_option",
    "offscreen_rendering_available",
    "soften_shadow_frame",
]
