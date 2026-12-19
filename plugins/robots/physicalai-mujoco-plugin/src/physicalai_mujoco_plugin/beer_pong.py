# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The beer-pong scene: randomized ball placement, cup scoring and episode bookkeeping.

The ball starts on the table somewhere in a reachable rectangle in front of the reBot. The
task resets the ball and cup, and reports whether the ball has passed down through the cup's
opening and come to rest inside it. The cup is a free body, so scoring follows its live pose.
"""

# MuJoCo model/data attributes are supplied by the C extension at runtime.
# pyrefly: ignore-errors [missing-attribute]

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from physicalai_mujoco_plugin.spawn import arm_footprint

if TYPE_CHECKING:
    from physicalai_mujoco_plugin.spawn import ArmFootprint

BALL_BODY = "ball"
BALL_JOINT = "ball:joint"
CUP_BODY = "cup"
CUP_JOINT = "cup:joint"

BALL_RADIUS = 0.020
"""Ping-pong ball radius in metres (:data:`BALL_DIAMETER` / 2)."""

CUP_TOP_RADIUS = 0.04605
CUP_BASE_RADIUS = 0.0286
CUP_HEIGHT = 0.1175
CUP_WALL = 0.0015
CUP_INNER_TOP_RADIUS = CUP_TOP_RADIUS - CUP_WALL
CUP_INNER_BASE_RADIUS = CUP_BASE_RADIUS - CUP_WALL
CUP_BOTTOM = 0.005
"""Interior floor height above the cup's table contact plane."""
CUP_WATER_Z = 0.062
"""Height of the simplified water surface above the cup base."""
CUP_REST_POSITION = (0.90, 0.0, 0.0)
"""Where the cup is reset, in metres at the centre of the table contact footprint."""

BALL_SPAWN_X = (0.22, 0.36)
BALL_SPAWN_Y = (-0.15, 0.15)
"""Rectangle the ball is sampled from, in world metres: verified to be reachable and graspable."""

BALL_DROP = 0.0005
"""Height above the table at reset, small enough that the ball does not bounce or roll."""

CUP_CLEARANCE = 0.08
"""Minimum horizontal gap between the ball's spawn point and the cup's outer wall."""

SETTLE_SPEED = 0.08
"""Linear speed (m/s) below which the ball is considered at rest."""
SETTLE_SPIN = 5.0
"""Angular speed (rad/s) below which the ball is considered at rest."""

RIM_TOLERANCE = 0.003
"""Extra horizontal tolerance at the rim (m) for a ball grazing the inner edge on entry."""

SUCCESS_DWELL_S = 1.0
"""How long a ball must rest inside the cup before an episode is scored."""

Phase = Literal["idle", "success_hold"]


def _body(model: object, name: str) -> int:
    import mujoco  # noqa: PLC0415

    body = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name))
    if body < 0:
        msg = f"The beer_pong model has no body {name!r}"
        raise ValueError(msg)
    return body


def _joint(model: object, name: str) -> int:
    import mujoco  # noqa: PLC0415

    joint = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name))
    if joint < 0:
        msg = f"The beer_pong model has no joint {name!r}"
        raise ValueError(msg)
    return joint


def _set_free_pose(
    model: object, data: object, joint_name: str, position: tuple[float, float, float], yaw: float = 0.0
) -> None:
    """Put a free joint at *position*, turned *yaw* about the vertical, at rest."""
    joint = _joint(model, joint_name)
    adr, dof = int(model.jnt_qposadr[joint]), int(model.jnt_dofadr[joint])
    data.qpos[adr : adr + 3] = position
    half = yaw / 2.0
    data.qpos[adr + 3 : adr + 7] = (np.cos(half), 0.0, 0.0, np.sin(half))
    data.qvel[dof : dof + 6] = 0.0


def cup_inner_radius(z: float) -> float:
    """Return the cup's interior radius at height *z* above its base, clamped to the cup."""
    fraction = float(np.clip(z / CUP_HEIGHT, 0.0, 1.0))
    return CUP_INNER_BASE_RADIUS + (CUP_INNER_TOP_RADIUS - CUP_INNER_BASE_RADIUS) * fraction


def cup_local(model: object, data: object, point: np.ndarray) -> np.ndarray:
    """Return *point* in the live cup body's frame."""
    body = _body(model, CUP_BODY)
    rotation = np.asarray(data.xmat[body], dtype=np.float64).reshape(3, 3)
    return rotation.T @ (np.asarray(point, dtype=np.float64) - np.asarray(data.xpos[body], dtype=np.float64))


def _inside_cup(local: np.ndarray) -> bool:
    """Whether a point is inside the cup's open interior, below the rim and above the bottom."""
    z = float(local[2])
    if not (CUP_BOTTOM <= z <= CUP_HEIGHT):
        return False
    return float(np.hypot(local[0], local[1])) <= cup_inner_radius(z)


def _touching_robot(model: object, data: object, robot_roots: tuple[int, ...]) -> bool:
    """Whether the ball is in contact with one of the robots."""
    ncon = int(data.ncon)
    if ncon == 0 or not robot_roots:
        return False
    ball = _body(model, BALL_BODY)
    robot = np.isin(np.asarray(model.body_rootid), robot_roots)
    bodies = np.asarray(model.geom_bodyid)
    b1 = bodies[np.asarray(data.contact.geom1[:ncon])]
    b2 = bodies[np.asarray(data.contact.geom2[:ncon])]
    return bool(np.any(((b1 == ball) & robot[b2]) | ((b2 == ball) & robot[b1])))


@dataclass(frozen=True)
class BeerPongState:
    """Where the ball is relative to the cup and whether it has scored."""

    in_cup: bool
    entered: bool
    resting: bool
    success: bool
    ball_position: tuple[float, float, float]
    ball_speed: float
    cup_position: tuple[float, float, float]
    cup_wxyz: tuple[float, float, float, float]
    ball_in_cup_xy: tuple[float, float] | None = None

    def as_dict(self) -> dict[str, object]:
        """Return the state for JSON."""
        return {
            "in_cup": self.in_cup,
            "entered": self.entered,
            "resting": self.resting,
            "success": self.success,
            "ball_position": list(self.ball_position),
            "ball_speed": self.ball_speed,
            "cup_position": list(self.cup_position),
            "cup_wxyz": list(self.cup_wxyz),
            "ball_in_cup_xy": list(self.ball_in_cup_xy) if self.ball_in_cup_xy is not None else None,
        }


def sample_ball_position(
    rng: np.random.Generator,
    footprint: ArmFootprint | None,
    cup_position: tuple[float, float] = CUP_REST_POSITION[:2],
    *,
    attempts: int = 200,
) -> tuple[float, float]:
    """Sample a ball spawn point in the reachable rectangle, clear of the arm and cup.

    Returns:
        ``(x, y)`` in metres.
    """
    cup_x, cup_y = cup_position
    clear_cup = CUP_TOP_RADIUS + BALL_RADIUS + CUP_CLEARANCE
    best: tuple[float, float] | None = None
    best_score = -np.inf
    for _ in range(attempts):
        x = float(rng.uniform(*BALL_SPAWN_X))
        y = float(rng.uniform(*BALL_SPAWN_Y))
        arm_gap = float("inf") if footprint is None else footprint.distance((x, y))
        cup_gap = float(np.hypot(x - cup_x, y - cup_y)) - clear_cup
        score = min(arm_gap - (BALL_RADIUS + 0.01), cup_gap)
        if score >= 0.0:
            return x, y
        if score > best_score:
            best_score, best = score, (x, y)
    assert best is not None
    return best


class BeerPongTask:
    """The scene's reset and success test.

    Called as ``task(model, data, rng)``: puts the arm at home, resets the cup upright and places
    the ball at a freshly sampled reachable location on the table. :meth:`evaluate` tracks whether
    the ball passed down through the cup opening and is resting inside.
    """

    def __init__(
        self,
        *,
        place_home: Callable[[object, object], None] | None = None,
        robot_roots: tuple[int, ...] = (),
        cup_position: tuple[float, float, float] = CUP_REST_POSITION,
    ) -> None:
        self._place_home = place_home
        self._robot_roots = tuple(robot_roots)
        self.cup_position = cup_position
        self.reset_count = 0
        """How many resets have run: a new value starts a new layout."""
        self.spawn_position: tuple[float, float] | None = None
        """Where the last reset put the ball, in world metres."""
        self._previous_local: np.ndarray | None = None
        self._entered = False
        self._state: BeerPongState | None = None

    def __call__(self, model: object, data: object, rng: np.random.Generator) -> None:
        """Reset the arm, cup and ball, then forward the model."""
        import mujoco  # noqa: PLC0415

        if self._place_home is not None:
            self._place_home(model, data)
        _set_free_pose(model, data, CUP_JOINT, self.cup_position)
        mujoco.mj_forward(model, data)
        footprint = arm_footprint(model, data, self._robot_roots)
        x, y = sample_ball_position(rng, footprint, self.cup_position[:2])
        _set_free_pose(model, data, BALL_JOINT, (x, y, BALL_RADIUS + BALL_DROP))
        self.spawn_position = (x, y)
        self._previous_local = None
        self._entered = False
        self._state = None
        self.reset_count += 1
        mujoco.mj_forward(model, data)

    def evaluate(self, model: object, data: object) -> BeerPongState:
        """Update rim-crossing history and return the current task state."""
        ball_body = _body(model, BALL_BODY)
        cup_body = _body(model, CUP_BODY)
        dof = int(model.jnt_dofadr[_joint(model, BALL_JOINT)])
        ball_position = np.asarray(data.xpos[ball_body], dtype=np.float64).copy()
        local = cup_local(model, data, ball_position)
        previous = self._previous_local

        if previous is not None and previous[2] > CUP_HEIGHT >= local[2]:
            span = float(previous[2] - local[2])
            fraction = (float(previous[2]) - CUP_HEIGHT) / span if span > 1e-12 else 1.0
            crossing = previous + fraction * (local - previous)
            radius = float(np.hypot(crossing[0], crossing[1]))
            if radius <= CUP_INNER_TOP_RADIUS - BALL_RADIUS + RIM_TOLERANCE:
                self._entered = True

        in_cup = _inside_cup(local)
        if self._entered and not in_cup and local[2] < CUP_HEIGHT - 0.01:
            # Left through the side or bounced far out: this ball is no longer in the cup.
            if float(np.hypot(local[0], local[1])) > CUP_TOP_RADIUS + BALL_RADIUS:
                self._entered = False

        speed = float(np.linalg.norm(data.qvel[dof : dof + 3]))
        spin = float(np.linalg.norm(data.qvel[dof + 3 : dof + 6]))
        resting = (
            speed <= SETTLE_SPEED
            and spin <= SETTLE_SPIN
            and not _touching_robot(model, data, self._robot_roots)
        )
        success = self._entered and in_cup and resting
        self._previous_local = local
        state = BeerPongState(
            in_cup=in_cup,
            entered=self._entered,
            resting=resting,
            success=success,
            ball_position=(float(ball_position[0]), float(ball_position[1]), float(ball_position[2])),
            ball_speed=speed,
            cup_position=(
                float(data.xpos[cup_body][0]),
                float(data.xpos[cup_body][1]),
                float(data.xpos[cup_body][2]),
            ),
            cup_wxyz=(
                float(data.xquat[cup_body][0]),
                float(data.xquat[cup_body][1]),
                float(data.xquat[cup_body][2]),
                float(data.xquat[cup_body][3]),
            ),
            ball_in_cup_xy=(float(local[0]), float(local[1])),
        )
        self._state = state
        return state

    def describe(self) -> dict[str, object]:
        """Return the current spawn and scoring state for JSON."""
        state = self._state
        return {
            "spawn_position": list(self.spawn_position) if self.spawn_position is not None else None,
            "state": state.as_dict() if state is not None else None,
        }


class BeerPongEpisode:
    """Report beer-pong status and reset the scene after a scored ball rests for the dwell."""

    def __init__(
        self,
        task: BeerPongTask,
        reset_scene: Callable[[], None],
        *,
        success_dwell_s: float = SUCCESS_DWELL_S,
        active: bool = True,
    ) -> None:
        self.task = task
        self._reset_scene = reset_scene
        self._dwell_s = float(success_dwell_s)
        self._active = active
        self._phase: Phase = "idle"
        self._success_since: float | None = None
        self._resets_suspended = False
        self._countdown_s: float | None = None
        self._episode_count = 0
        self._state: BeerPongState | None = None

    @property
    def active(self) -> bool:
        return self._active

    def set_active(self, active: bool) -> None:  # noqa: FBT001
        self._active = active
        if not active:
            self.notify_manual_reset()

    @property
    def dwell_s(self) -> float:
        return self._dwell_s

    def set_dwell(self, dwell_s: float) -> None:
        self._dwell_s = float(dwell_s)

    def notify_manual_reset(self) -> None:
        self._phase = "idle"
        self._success_since = None
        self._countdown_s = None

    def suspend_resets(self, suspended: bool) -> None:  # noqa: FBT001
        if suspended and not self._resets_suspended:
            self.notify_manual_reset()
        self._resets_suspended = suspended

    def status(self) -> dict[str, object]:
        state = self._state
        return {
            "enabled": True,
            "kind": "beer_pong",
            "active": self._active,
            "phase": self._phase,
            "episode_count": self._episode_count,
            "success_dwell_s": self._dwell_s,
            "countdown_s": self._countdown_s,
            **self.task.describe(),
            "success": state.success if state is not None else False,
            "in_cup": state.in_cup if state is not None else False,
            "entered": state.entered if state is not None else False,
            "resting": state.resting if state is not None else False,
        }

    def update(self, model: object, data: object) -> None:
        state = self.task.evaluate(model, data)
        self._state = state
        if not self._active or self._resets_suspended:
            return
        if not state.success:
            self.notify_manual_reset()
            return
        now = float(data.time)
        if self._success_since is None:
            self._success_since = now
            self._phase = "success_hold"
        self._countdown_s = max(0.0, self._dwell_s - (now - self._success_since))
        if self._countdown_s > 0.0:
            return
        self._reset_scene()
        self._episode_count += 1
        self.notify_manual_reset()
        self._state = self.task.evaluate(model, data)


__all__ = [
    "BALL_BODY",
    "BALL_JOINT",
    "BALL_RADIUS",
    "BALL_SPAWN_X",
    "BALL_SPAWN_Y",
    "CUP_BASE_RADIUS",
    "CUP_BODY",
    "CUP_HEIGHT",
    "CUP_INNER_BASE_RADIUS",
    "CUP_INNER_TOP_RADIUS",
    "CUP_JOINT",
    "CUP_REST_POSITION",
    "CUP_TOP_RADIUS",
    "CUP_WATER_Z",
    "BeerPongEpisode",
    "BeerPongState",
    "BeerPongTask",
    "cup_inner_radius",
    "cup_local",
    "sample_ball_position",
]
