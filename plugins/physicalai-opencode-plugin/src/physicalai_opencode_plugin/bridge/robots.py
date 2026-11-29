# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Robot monitoring over the zenoh shared-robot transport.

The monitor is observe-only: it attaches to running owners with
:class:`SharedRobotClient` (never spawning a hardware driver), polls each
attached robot's latest observation, and keeps a per-robot ring buffer of
samples for the dashboard's joint-position graphs.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from itertools import starmap
from typing import Any

from loguru import logger

from physicalai.robot.errors import RobotError
from physicalai.robot.transport import SharedRobot, SharedRobotClient

__all__ = ["HistoryRing", "RobotMonitor", "RobotUnavailableError", "StateSample"]


class RobotUnavailableError(RuntimeError):
    """Raised when a robot cannot be discovered or attached."""


@dataclass(frozen=True, slots=True)
class StateSample:
    """One timestamped joint-position sample.

    Attributes:
        t: Wall-clock receive time (``time.time()``), matching the
            browser's clock for the dashboard graphs.
        positions: Joint positions, ordered per :attr:`joint_names`.
        connected: Whether the robot reported a live owner connection.
    """

    t: float
    positions: tuple[float, ...]
    connected: bool


class HistoryRing:
    """Bounded, append-only buffer of state samples."""

    def __init__(self, maxlen: int) -> None:
        """Create a ring holding the *maxlen* newest samples."""
        self._samples: deque[StateSample] = deque(maxlen=maxlen)

    def append(self, sample: StateSample) -> None:
        """Record one sample, evicting the oldest when full."""
        self._samples.append(sample)

    def latest(self) -> StateSample | None:
        """Return the newest sample, or ``None`` when empty."""
        return self._samples[-1] if self._samples else None

    def since(self, seconds: float, *, now: float | None = None) -> list[StateSample]:
        """Return samples newer than *seconds* ago.

        Args:
            seconds: Look-back window in seconds.
            now: Current wall-clock time; defaults to ``time.time()``.

        Returns:
            The matching samples in chronological order.
        """
        cutoff = (time.time() if now is None else now) - seconds
        return [sample for sample in self._samples if sample.t >= cutoff]


class RobotMonitor:
    """Discover shared robots and buffer their live state.

    Args:
        allow_remote: Whether zenoh discovery may reach owners beyond
            localhost. Mirrors the runtime's security default (``False``);
            enabling it is the deployer's responsibility.
        history_seconds: Wall-clock look-back kept per robot.
        poll_hz: Background poll rate for attached robots.
    """

    def __init__(  # noqa: D107 — arguments documented on the class
        self,
        *,
        allow_remote: bool = False,
        history_seconds: float = 120.0,
        poll_hz: float = 30.0,
    ) -> None:
        self._allow_remote = allow_remote
        self._history_seconds = history_seconds
        self._poll_hz = poll_hz
        self._client: SharedRobotClient | None = None
        self._robots: dict[str, SharedRobot] = {}
        self._metadata: dict[str, dict[str, Any]] = {}
        self._history: dict[str, HistoryRing] = {}

    @property
    def poll_hz(self) -> float:
        """Background poll rate in hertz."""
        return self._poll_hz

    @property
    def history_seconds(self) -> float:
        """Wall-clock look-back kept per robot."""
        return self._history_seconds

    def close(self) -> None:
        """Detach all robots and close the shared zenoh session."""
        for name, robot in list(self._robots.items()):
            try:
                robot.disconnect()
            except Exception:  # noqa: BLE001 — teardown must not raise
                logger.debug(f"failed to disconnect robot {name!r}", exc_info=True)
        self._robots.clear()
        if self._client is not None:
            self._client.close()
            self._client = None

    # ── Discovery ─────────────────────────────────────────────────────────

    def discover(self) -> list[dict[str, Any]]:
        """Enumerate reachable robots.

        Returns:
            One entry per known robot: its metadata (name, robot class,
            transport scope, ...) plus ``attached`` and ``connected``
            status flags for this monitor.
        """
        discovered: dict[str, dict[str, Any]] = {}
        try:
            for metadata in self._ensure_client().discover():
                name = metadata.get("name")
                if name:
                    self._metadata[name] = metadata
                    discovered[name] = metadata
        except Exception:  # noqa: BLE001 — discovery must never kill the daemon
            logger.warning("robot discovery failed", exc_info=True)
        if not discovered:
            # Fall back to metadata of robots we already hold attached, so
            # a transient zenoh outage does not blank the dashboard.
            discovered = {name: dict(meta) for name, meta in self._metadata.items()}

        return list(starmap(self._entry, sorted(discovered.items())))

    def _entry(self, name: str, metadata: dict[str, Any]) -> dict[str, Any]:
        robot = self._robots.get(name)
        ring = self._history.get(name)
        latest = ring.latest() if ring is not None else None
        return {
            "name": name,
            "attached": robot is not None,
            "connected": robot.is_connected() if robot is not None else False,
            "joint_names": list(robot.joint_names) if robot is not None else metadata.get("joint_names"),
            "metadata": metadata,
            "last_sample_age": None if latest is None else round(time.time() - latest.t, 3),
        }

    # ── State ─────────────────────────────────────────────────────────────

    def state(self, name: str) -> dict[str, Any]:
        """Return the robot's newest observation, attaching on first use.

        Args:
            name: The owner's logical name.

        Returns:
            A JSON-ready record: joint names, positions, sensor data
            keys, sample timestamp and age, and connection status. Fails
            with :class:`RobotUnavailableError` when the robot cannot be
            attached or has no state yet.
        """
        robot = self._robots.get(name)
        if robot is None:
            robot = self._attach(name)
        observation = robot.get_observation()
        sample = StateSample(
            t=time.time(),
            positions=tuple(float(value) for value in observation.joint_positions),
            connected=robot.is_connected(),
        )
        self._record(name, sample)
        return self._state_payload(name, robot, sample)

    def history(self, name: str, *, seconds: float | None = None) -> dict[str, Any]:
        """Return buffered samples for the dashboard graphs.

        Args:
            name: The owner's logical name.
            seconds: Look-back window; defaults to the monitor's full
                history span.

        Returns:
            A JSON-ready record with ``joint_names`` and ``samples``.
        """
        ring = self._history.get(name)
        samples = ring.since(self._history_seconds if seconds is None else seconds) if ring else []
        robot = self._robots.get(name)
        return {
            "name": name,
            "joint_names": list(robot.joint_names) if robot is not None else None,
            "poll_hz": self._poll_hz,
            "samples": [
                {"t": sample.t, "positions": list(sample.positions), "connected": sample.connected}
                for sample in samples
            ],
        }

    def latest(self, name: str) -> StateSample | None:
        """Return the newest buffered sample for *name*, if any."""
        ring = self._history.get(name)
        return ring.latest() if ring else None

    # ── Background polling ────────────────────────────────────────────────

    def poll_once(self) -> None:
        """Poll every attached robot once; called by the background loop.

        Failures are logged and never propagate: a misbehaving robot must
        not take down the dashboard feed.
        """
        for name, robot in list(self._robots.items()):
            if not robot.is_connected():
                logger.debug(f"robot {name!r} disconnected; dropping from monitor")
                self._robots.pop(name, None)
                continue
            try:
                observation = robot.get_observation()
            except Exception:  # noqa: BLE001 — keep polling the other robots
                logger.warning(f"failed to read state for {name!r}", exc_info=True)
                continue
            self._record(
                name,
                StateSample(
                    t=time.time(),
                    positions=tuple(float(value) for value in observation.joint_positions),
                    connected=True,
                ),
            )

    # ── Internals ─────────────────────────────────────────────────────────

    def _ensure_client(self) -> SharedRobotClient:
        if self._client is None:
            self._client = SharedRobotClient(allow_remote=self._allow_remote)
        return self._client

    def _attach(self, name: str) -> SharedRobot:
        try:
            robot = self._ensure_client().attach(name)
            robot.connect()
        except RobotError as error:
            msg = f"robot {name!r} is not reachable"
            raise RobotUnavailableError(msg) from error
        self._robots[name] = robot
        self._history.setdefault(name, HistoryRing(maxlen=max(1, int(self._history_seconds * self._poll_hz))))
        if self._metadata.get(name) is None and robot.metadata is not None:
            self._metadata[name] = dict(robot.metadata)
        return robot

    def _record(self, name: str, sample: StateSample) -> None:
        ring = self._history.get(name)
        if ring is None:
            ring = HistoryRing(maxlen=max(1, int(self._history_seconds * self._poll_hz)))
            self._history[name] = ring
        ring.append(sample)

    @staticmethod
    def _state_payload(name: str, robot: SharedRobot, sample: StateSample) -> dict[str, Any]:
        return {
            "name": name,
            "connected": sample.connected,
            "joint_names": list(robot.joint_names),
            "joint_positions": list(sample.positions),
            "timestamp": sample.t,
            "age": round(time.time() - sample.t, 3),
        }
