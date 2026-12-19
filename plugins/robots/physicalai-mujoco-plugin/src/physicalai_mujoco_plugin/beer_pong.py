# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The beer-pong scene: randomized ball placement, ten cups and per-cup scoring.

Ten filled cups stand in a 1-2-3-4 pyramid at the far end of the table. Their rest positions are perturbed by a few
millimetres at every reset, so the scripted throw is tested against a slightly irregular rack
instead of one exact layout. The ball starts on the table in a reachable rectangle in front of
the reBot. A ball that passes down through an active cup's opening and comes to rest inside it
scores that cup; the cup is then parked off the table and the next ball is thrown at the
remaining cups. When the last cup is removed the game is complete, and the scene's normal reset
puts all ten cups back with fresh perturbations.
"""

# MuJoCo model/data attributes are supplied by the C extension at runtime.
# pyrefly: ignore-errors [missing-attribute]

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from physicalai_mujoco_plugin.spawn import arm_footprint

if TYPE_CHECKING:
    from physicalai_mujoco_plugin.spawn import ArmFootprint

BALL_BODY = "ball"
BALL_JOINT = "ball:joint"

BALL_RADIUS = 0.020
"""Ping-pong ball radius in metres."""
BALL_DIAMETER = 2.0 * BALL_RADIUS

CUP_COUNT = 10
CUP_BODIES = tuple(f"cup_{index}" for index in range(CUP_COUNT))
CUP_JOINTS = tuple(f"{body}:joint" for body in CUP_BODIES)

CUP_TOP_RADIUS = 0.04605
CUP_DIAMETER = 2.0 * CUP_TOP_RADIUS
CUP_BASE_RADIUS = 0.0286
CUP_HEIGHT = 0.1175
CUP_WALL = 0.0015
CUP_INNER_TOP_RADIUS = CUP_TOP_RADIUS - CUP_WALL
CUP_INNER_BASE_RADIUS = CUP_BASE_RADIUS - CUP_WALL
CUP_BOTTOM = 0.005
"""Interior floor height above the cup's table contact plane."""
CUP_WATER_Z = 0.062
"""Height of the simplified water surface above the cup base."""

CUP_LAYOUT = (
    (0.7910, 0.0000),
    (0.8724, -0.0650),
    (0.8724, 0.0650),
    (0.9550, -0.1300),
    (0.9550, 0.0000),
    (0.9550, 0.1300),
    (1.0509, -0.1950),
    (1.0509, -0.0650),
    (1.0509, 0.0650),
    (1.0509, 0.1950),
)
"""Nominal positions of the ten cups in metres: a 1-2-3-4 pyramid from near to far.

The row radii from the robot are about 0.791, 0.875, 0.955-0.964 and 1.053-1.069 m, matching the
four calibrated release choices in :mod:`physicalai_mujoco_plugin.beer_pong_demo`. The landing
point is kept a little short of each cup centre so a steeply descending ball stays inside the
taper.
"""

CUP_JITTER_XY = 0.004
"""Each cup's rest position is perturbed by at most this many metres in x and y at every rack reset."""

CUP_MIN_SEPARATION = CUP_DIAMETER + 0.001
"""Minimum centre distance when sampling jittered cup positions, so cups never start overlapping."""

CUP_REST_POSITION = (*CUP_LAYOUT[4], 0.0)
"""The central cup (index 4) at reset, kept for callers that refer to a central cup."""

FLOOR_Z = -0.75
"""Height of the scene floor below the tabletop."""
CUP_REMOVED_POSITIONS = tuple((-2.0 - 0.25 * index, -2.5, FLOOR_Z) for index in range(CUP_COUNT))
"""Where scored cups are parked below the camera view, each at its own spot on the floor."""
BALL_PARKED_POSITION = (-5.5, -2.5, FLOOR_Z + BALL_RADIUS + 0.001)
"""Where the ball is parked while the arm returns to its home pose between throws."""

BALL_SPAWN_X = (0.22, 0.36)
BALL_SPAWN_Y = (-0.15, 0.15)
"""Rectangle the ball is sampled from, in world metres: verified to be reachable and graspable."""

BALL_DROP = 0.0005
"""Height above the table at reset, small enough that the ball does not bounce or roll."""

CUP_CLEARANCE = 0.08
"""Minimum horizontal gap between the ball's spawn point and any cup's outer wall."""

SETTLE_SPEED = 0.08
"""Linear speed (m/s) below which the ball is considered at rest."""
SETTLE_SPIN = 5.0
"""Angular speed (rad/s) below which the ball is considered at rest."""

RIM_TOLERANCE = 0.003
"""Extra horizontal tolerance at the rim (m) for a ball grazing the inner edge on entry."""

SUCCESS_DWELL_S = 1.0
"""How long the final cup must have been removed before a new rack is put out."""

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


def cup_local(model: object, data: object, point: np.ndarray, cup_body: str = CUP_BODIES[0]) -> np.ndarray:
    """Return *point* in the live frame of *cup_body*."""
    body = _body(model, cup_body)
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
    """Where the ball is relative to the active cups, and the game score."""

    in_cup: bool
    entered: bool
    resting: bool
    success: bool
    scored_cup: str | None
    score: int
    cups_remaining: int
    game_complete: bool
    ball_position: tuple[float, float, float]
    ball_speed: float
    active_cups: tuple[str, ...] = ()
    ball_in_cup_xy: tuple[float, float] | None = None

    def as_dict(self) -> dict[str, object]:
        """Return the state for JSON."""
        return {
            "in_cup": self.in_cup,
            "entered": self.entered,
            "resting": self.resting,
            "success": self.success,
            "scored_cup": self.scored_cup,
            "score": self.score,
            "cups_remaining": self.cups_remaining,
            "game_complete": self.game_complete,
            "ball_position": list(self.ball_position),
            "ball_speed": self.ball_speed,
            "active_cups": list(self.active_cups),
            "ball_in_cup_xy": list(self.ball_in_cup_xy) if self.ball_in_cup_xy is not None else None,
        }


def sample_ball_position(
    rng: np.random.Generator,
    footprint: ArmFootprint | None,
    cup_positions: Iterable[tuple[float, float]] | None = None,
    *,
    attempts: int = 200,
) -> tuple[float, float]:
    """Sample a ball spawn point in the reachable rectangle, clear of the arm and cups.

    Returns:
        ``(x, y)`` in metres.
    """
    cups = tuple(CUP_LAYOUT if cup_positions is None else cup_positions)
    clear_cup = CUP_TOP_RADIUS + BALL_RADIUS + CUP_CLEARANCE
    best: tuple[float, float] | None = None
    best_score = -np.inf
    for _ in range(attempts):
        x = float(rng.uniform(*BALL_SPAWN_X))
        y = float(rng.uniform(*BALL_SPAWN_Y))
        arm_gap = float("inf") if footprint is None else footprint.distance((x, y)) - (BALL_RADIUS + 0.01)
        cup_gap = (
            float("inf") if not cups else min(float(np.hypot(x - cx, y - cy)) for cx, cy in cups) - clear_cup
        )
        score = min(arm_gap, cup_gap)
        if score >= 0.0:
            return x, y
        if score > best_score:
            best_score, best = score, (x, y)
    assert best is not None
    return best


def sample_cup_positions(rng: np.random.Generator) -> tuple[tuple[float, float], ...]:
    """Return the nominal 10-cup rack with each cup slightly perturbed in x and y.

    A jittered candidate that would start overlapping an earlier cup is redrawn; if none fits
    after a few tries, the nominal spot is kept.

    Returns:
        One ``(x, y)`` position per cup, in :data:`CUP_LAYOUT` order.
    """
    positions: list[tuple[float, float]] = []
    for base_x, base_y in CUP_LAYOUT:
        chosen = (base_x, base_y)
        for _ in range(50):
            x = base_x + float(rng.uniform(-CUP_JITTER_XY, CUP_JITTER_XY))
            y = base_y + float(rng.uniform(-CUP_JITTER_XY, CUP_JITTER_XY))
            if all(float(np.hypot(x - px, y - py)) >= CUP_MIN_SEPARATION for px, py in positions):
                chosen = (x, y)
                break
        positions.append(chosen)
    return tuple(positions)


class BeerPongTask:
    """The scene's reset, multi-cup scoring and ball placement for each throw.

    Call it as the scene's full reset, ``task(model, data, rng)``: it puts the arm at home,
    restores all ten cups and places a fresh ball. Between throws, call :meth:`reset_ball`
    after the arm has returned home; :meth:`park_ball` hides the current ball while the arm
    returns. :meth:`evaluate` tracks rim entry per active cup and parks a cup as soon as a ball
    rests inside it.
    """

    def __init__(
        self,
        *,
        place_home: Callable[[object, object], None] | None = None,
        robot_roots: tuple[int, ...] = (),
    ) -> None:
        self._place_home = place_home
        self._robot_roots = tuple(robot_roots)
        self._rng: np.random.Generator | None = None
        self._active: list[str] = list(CUP_BODIES)
        self.cup_positions: tuple[tuple[float, float], ...] = CUP_LAYOUT
        self._entered: dict[str, bool] = {}
        self._previous_local: dict[str, np.ndarray] = {}
        self._scored_this_throw = False
        self.reset_count = 0
        """How many full rack resets have run."""
        self.score = 0
        """How many cups have been removed in the current game."""
        self.throws = 0
        """How many balls have been placed in the current game, including the first."""
        self.last_scored_cup: str | None = None
        self.spawn_position: tuple[float, float] | None = None
        """Where the current ball was placed, in world metres."""
        self._state: BeerPongState | None = None

    @property
    def active_cups(self) -> tuple[str, ...]:
        """The cups still standing, in layout order."""
        return tuple(self._active)

    @property
    def game_complete(self) -> bool:
        """Whether all ten cups have been removed."""
        return not self._active

    def home_arm(self, model: object, data: object) -> None:
        """Put the arm at its scene home pose, if a home callback was given."""
        if self._place_home is not None:
            self._place_home(model, data)

    def __call__(self, model: object, data: object, rng: np.random.Generator) -> None:
        """Full reset: arm home, nine upright cups, fresh ball and a cleared score."""
        import mujoco  # noqa: PLC0415

        self._rng = rng
        self.home_arm(model, data)
        self.cup_positions = sample_cup_positions(rng)
        for name, (x, y) in zip(CUP_BODIES, self.cup_positions, strict=True):
            _set_free_pose(model, data, f"{name}:joint", (x, y, 0.0))
        self._active = list(CUP_BODIES)
        self._entered = dict.fromkeys(CUP_BODIES, False)
        self._previous_local = {}
        self._scored_this_throw = False
        self.last_scored_cup = None
        self.score = 0
        self.throws = 0
        self._state = None
        mujoco.mj_forward(model, data)
        self._place_ball(model, data)
        self.reset_count += 1
        mujoco.mj_forward(model, data)

    def reset_ball(self, model: object, data: object, rng: np.random.Generator | None = None) -> None:
        """Place the next ball at a random reachable table spot, clearing per-throw state."""
        import mujoco  # noqa: PLC0415

        if rng is not None:
            self._rng = rng
        self._place_ball(model, data)
        mujoco.mj_forward(model, data)

    def _place_ball(self, model: object, data: object) -> None:
        import mujoco  # noqa: PLC0415

        if self._rng is None:
            self._rng = np.random.default_rng()
        self._entered = dict.fromkeys(self._active, False)
        self._previous_local = {}
        self._scored_this_throw = False
        self.last_scored_cup = None
        self._state = None
        footprint = arm_footprint(model, data, self._robot_roots)
        cup_positions = []
        for name in self._active:
            body = _body(model, name)
            cup_positions.append((float(data.xpos[body][0]), float(data.xpos[body][1])))
        x, y = sample_ball_position(self._rng, footprint, cup_positions)
        _set_free_pose(model, data, BALL_JOINT, (x, y, BALL_RADIUS + BALL_DROP))
        self.spawn_position = (x, y)
        self.throws += 1

    def park_ball(self, model: object, data: object) -> None:
        """Move the current ball off the table while the arm returns between throws."""
        _set_free_pose(model, data, BALL_JOINT, BALL_PARKED_POSITION)
        self._previous_local = {}
        self._entered = dict.fromkeys(self._active, False)

    def evaluate(self, model: object, data: object) -> BeerPongState:
        """Update entry history, remove a scored cup and return the current state."""
        import mujoco  # noqa: PLC0415

        ball_body = _body(model, BALL_BODY)
        dof = int(model.jnt_dofadr[_joint(model, BALL_JOINT)])
        ball_position = np.asarray(data.xpos[ball_body], dtype=np.float64).copy()
        speed = float(np.linalg.norm(data.qvel[dof : dof + 3]))
        spin = float(np.linalg.norm(data.qvel[dof + 3 : dof + 6]))
        resting = (
            speed <= SETTLE_SPEED
            and spin <= SETTLE_SPIN
            and not _touching_robot(model, data, self._robot_roots)
        )

        in_cup_any = False
        entered_any = False
        inside: dict[str, bool] = {}
        ball_local_xy: tuple[float, float] | None = None
        for name in list(self._active):
            local = cup_local(model, data, ball_position, name)
            previous = self._previous_local.get(name)
            if previous is not None and previous[2] > CUP_HEIGHT >= local[2]:
                span = float(previous[2] - local[2])
                fraction = (float(previous[2]) - CUP_HEIGHT) / span if span > 1e-12 else 1.0
                crossing = previous + fraction * (local - previous)
                radius = float(np.hypot(crossing[0], crossing[1]))
                if radius <= CUP_INNER_TOP_RADIUS - BALL_RADIUS + RIM_TOLERANCE:
                    self._entered[name] = True
            self._previous_local[name] = local
            entered_any = entered_any or self._entered.get(name, False)
            is_inside = _inside_cup(local)
            inside[name] = is_inside
            if is_inside:
                in_cup_any = True
                ball_local_xy = (float(local[0]), float(local[1]))

        if not self._scored_this_throw:
            scored_name = next(
                (name for name in self._active if inside.get(name, False) and self._entered.get(name, False) and resting),
                None,
            )
            if scored_name is not None:
                self._scored_this_throw = True
                self.last_scored_cup = scored_name
                self.score += 1
                self._park_cup(model, data, scored_name)
                mujoco.mj_forward(model, data)

        scored_name = self.last_scored_cup if self._scored_this_throw else None
        success = self._scored_this_throw
        in_cup = in_cup_any or success
        entered = entered_any or success
        state = BeerPongState(
            in_cup=in_cup,
            entered=entered,
            resting=resting,
            success=success,
            scored_cup=scored_name,
            score=self.score,
            cups_remaining=len(self._active),
            game_complete=not self._active,
            ball_position=(float(ball_position[0]), float(ball_position[1]), float(ball_position[2])),
            ball_speed=speed,
            active_cups=tuple(self._active),
            ball_in_cup_xy=ball_local_xy,
        )
        self._state = state
        return state

    def _park_cup(self, model: object, data: object, name: str) -> None:
        index = CUP_BODIES.index(name)
        _set_free_pose(model, data, f"{name}:joint", CUP_REMOVED_POSITIONS[index])
        self._active.remove(name)
        self._entered.pop(name, None)
        self._previous_local.pop(name, None)

    def describe(self) -> dict[str, object]:
        """Return the current score, active cups and state for JSON."""
        state = self._state
        return {
            "spawn_position": list(self.spawn_position) if self.spawn_position is not None else None,
            "active_cups": list(self._active),
            "cup_count": CUP_COUNT,
            "cup_positions": [list(position) for position in self.cup_positions],
            "score": self.score,
            "throws": self.throws,
            "cups_remaining": len(self._active),
            "game_complete": self.game_complete,
            "state": state.as_dict() if state is not None else None,
        }


class BeerPongEpisode:
    """Report beer-pong status and reset the scene after the last cup has been removed."""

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
            "success": state.game_complete if state is not None else False,
            "in_cup": state.in_cup if state is not None else False,
            "entered": state.entered if state is not None else False,
            "resting": state.resting if state is not None else False,
        }

    def update(self, model: object, data: object) -> None:
        state = self.task.evaluate(model, data)
        self._state = state
        if not self._active or self._resets_suspended:
            return
        if not state.game_complete:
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
    "BALL_DIAMETER",
    "BALL_JOINT",
    "BALL_PARKED_POSITION",
    "BALL_RADIUS",
    "BALL_SPAWN_X",
    "BALL_SPAWN_Y",
    "CUP_BASE_RADIUS",
    "CUP_BODIES",
    "CUP_COUNT",
    "CUP_DIAMETER",
    "CUP_HEIGHT",
    "CUP_INNER_BASE_RADIUS",
    "CUP_INNER_TOP_RADIUS",
    "CUP_JOINTS",
    "CUP_JITTER_XY",
    "CUP_LAYOUT",
    "CUP_MIN_SEPARATION",
    "CUP_REMOVED_POSITIONS",
    "CUP_REST_POSITION",
    "CUP_TOP_RADIUS",
    "CUP_WALL",
    "CUP_WATER_Z",
    "FLOOR_Z",
    "BeerPongEpisode",
    "BeerPongState",
    "BeerPongTask",
    "cup_inner_radius",
    "cup_local",
    "sample_ball_position",
    "sample_cup_positions",
]
