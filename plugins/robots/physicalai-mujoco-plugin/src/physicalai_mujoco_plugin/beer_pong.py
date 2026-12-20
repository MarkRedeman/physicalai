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
from loguru import logger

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

CUP_FALLEN_TILT_DEG = 30.0
"""Tilt from vertical above which an active cup counts as fallen and is put back upright between throws."""

CUP_FALLEN_MIN_Z = -0.005
"""Cup body-origin height below the tabletop (m) that counts as fallen off the table."""

_CUP_UPRIGHT_MIN_COS = float(np.cos(np.radians(CUP_FALLEN_TILT_DEG)))

BALL_AIRBORNE_Z = BALL_RADIUS + 0.03
"""Ball-centre height (m) above which a throw counts as airborne, so its later table bounces count."""

BALL_BOUNCE_MAX_Z = BALL_RADIUS + 0.07
"""Highest ball-centre height (m) above the tabletop at which a table bounce is counted."""

BALL_BOUNCE_MIN_SPEED = 0.2
"""Minimum vertical speed (m/s) before and after a table bounce for it to count as a bounce."""

BEER_PONG_INSTRUCTION = "Throw the ball into a cup."
"""Studio task instruction for the direct-shot beer-pong scenes."""

BEER_PONG_BOUNCE_INSTRUCTION = "Throw the ball into a cup after one bounce."
"""Studio task instruction for the one-bounce beer-pong scene."""

PRACTICE_CUP_LAYOUT = (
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
"""Nominal positions of the ten cups on the 1.45 m practice table: rows of 1, 2, 3 and 4.

The row radii from the robot are about 0.791, 0.875, 0.955-0.964 and 1.053-1.069 m, matching the
four calibrated release choices for this rack. Landing slightly short of each cup centre keeps a
steeply descending ball inside the cup's taper.
"""

LARGE_CUP_LAYOUT = (
    (0.8748, 0.0000),
    (0.9680, -0.0650),
    (0.9680, 0.0650),
    (1.1375, -0.1300),
    (1.1375, 0.0000),
    (1.1375, 0.1300),
    (1.2385, -0.1950),
    (1.2385, -0.0650),
    (1.2385, 0.0650),
    (1.2385, 0.1950),
)
"""Nominal positions of the ten cups on the 1.70 m large table.

The rows reach about 0.875, 0.970, 1.137-1.145 and 1.240-1.254 m from the robot. These are the
farthest radial choices that still enter a regulation cup reliably with the B601 swing; the
table extends to x = 1.50 m so the rack still sits near its far end.
"""

CUP_LAYOUT = PRACTICE_CUP_LAYOUT
"""The practice rack, kept as the default position list for callers that do not choose a layout."""

TABLE_VARIANTS = ("blue", "white", "wood")
"""Table visuals the task chooses among on rack resets."""

TABLE_STYLE_MATERIALS = {
    "blue": {"top": "table_top", "leg": "table_leg", "line": "line_white"},
    "white": {"top": "table_white", "leg": "table_leg_white", "line": "line_dark"},
    "wood": {"top": "table_wood", "leg": "table_leg_wood", "line": "line_white"},
}
"""Per visual variant, the material assigned to the table top, legs and boundary lines."""

TABLE_START_X = -0.20
"""Near edge of every table, in metres. The far edge and length change with the rack preset."""


@dataclass(frozen=True)
class RackLayout:
    """One table size with its nominal cup rack and calibrated throw choices."""

    name: str
    table_end_x: float
    cup_layout: tuple[tuple[float, float], ...]
    release_options: tuple[tuple[float, float, float, float], ...]
    """``(swing time, release time, landing radius, landing angle)`` options, one per row."""
    bounce: bool = False
    """Whether a throw must bounce once on the table before entering a cup."""


PRACTICE_RACK = RackLayout(
    name="practice",
    table_end_x=1.25,
    cup_layout=PRACTICE_CUP_LAYOUT,
    release_options=(
        (0.62, 0.44, 0.7810, 0.0356),
        (0.54, 0.38, 0.8648, 0.0075),
        (0.48, 0.34, 0.9429, -0.0082),
        (0.42, 0.30, 1.0429, -0.0324),
    ),
)
"""The original 1.45 m practice table, reaching 1.25 m along x."""

LARGE_RACK = RackLayout(
    name="large",
    table_end_x=1.50,
    cup_layout=LARGE_CUP_LAYOUT,
    release_options=(
        (0.54, 0.38, 0.8648, 0.0075),
        (0.46, 0.34, 0.9602, 0.0360),
        (0.38, 0.28, 1.1275, -0.0249),
        (0.34, 0.26, 1.2302, -0.0170),
    ),
)
"""The 1.70 m table, reaching 1.50 m along x, with a rack at the far end of the reliable range."""

BOUNCE_RACK = RackLayout(
    name="bounce",
    table_end_x=PRACTICE_RACK.table_end_x,
    cup_layout=PRACTICE_CUP_LAYOUT,
    release_options=(
        (1.05, 0.550, 0.7810, -0.0961),
        (0.85, 0.595, 0.8648, 0.1616),
        (0.75, 0.525, 0.9429, 0.1887),
        (0.70, 0.455, 1.0429, 0.0363),
    ),
    bounce=True,
)
"""The 1.45 m practice table with calibrated one-bounce throws: the ball rebounds once off the table into a cup."""

BOUNCE_LARGE_RACK = RackLayout(
    name="bounce_large",
    table_end_x=LARGE_RACK.table_end_x,
    cup_layout=LARGE_CUP_LAYOUT,
    release_options=(
        (0.85, 0.595, 0.8648, 0.1616),
        (0.80, 0.480, 0.9602, -0.0506),
        (1.20, 0.840, 1.1275, 0.1310),
        (0.57, 0.422, 1.2302, 0.1155),
    ),
    bounce=True,
)
"""The 1.70 m table with calibrated one-bounce throws for its far-end rack."""

RACK_LAYOUTS = {layout.name: layout for layout in (PRACTICE_RACK, LARGE_RACK, BOUNCE_RACK, BOUNCE_LARGE_RACK)}
"""Table and rack presets by name (``practice``, ``large``, ``bounce`` or ``bounce_large``)."""

VARIABLE_RACK_LAYOUT = "variable"
"""Rack layout name for the scene that randomizes the table length on every full reset."""
VARIABLE_BOUNCE_RACK_LAYOUT = "variable_bounce"
"""Rack layout name for the one-bounce scene that randomizes the table length on every full reset."""
VARIABLE_TABLE_LENGTH_RANGE = (1.45, 1.70)
"""Random table lengths in metres for the variable scenes: the calibrated practice-to-large range."""
VARIABLE_RACK_SWITCH_LENGTH = 1.575
"""Variable tables up to this length use the practice rack; longer tables use the large rack."""
VARIABLE_RACKS = (PRACTICE_RACK, LARGE_RACK)
"""Calibrated direct-shot racks the variable scene chooses between by table length."""
VARIABLE_BOUNCE_RACKS = (BOUNCE_RACK, BOUNCE_LARGE_RACK)
"""Calibrated one-bounce racks the variable bounce scene chooses between by table length."""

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

SCORE_DWELL_S = 1.5
"""How long a resting ball stays in its cup before the cup is removed and the ball reset."""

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
    pending_cup: str | None
    score: int
    cups_remaining: int
    game_complete: bool
    ball_position: tuple[float, float, float]
    ball_speed: float
    active_cups: tuple[str, ...] = ()
    ball_in_cup_xy: tuple[float, float] | None = None
    ball_bounces: int = 0

    def as_dict(self) -> dict[str, object]:
        """Return the state for JSON."""
        return {
            "in_cup": self.in_cup,
            "entered": self.entered,
            "resting": self.resting,
            "success": self.success,
            "scored_cup": self.scored_cup,
            "pending_cup": self.pending_cup,
            "score": self.score,
            "cups_remaining": self.cups_remaining,
            "game_complete": self.game_complete,
            "ball_position": list(self.ball_position),
            "ball_speed": self.ball_speed,
            "active_cups": list(self.active_cups),
            "ball_in_cup_xy": list(self.ball_in_cup_xy) if self.ball_in_cup_xy is not None else None,
            "ball_bounces": self.ball_bounces,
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
    cups = tuple(PRACTICE_CUP_LAYOUT if cup_positions is None else cup_positions)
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


def sample_cup_positions(
    rng: np.random.Generator, layout: tuple[tuple[float, float], ...] = PRACTICE_CUP_LAYOUT
) -> tuple[tuple[float, float], ...]:
    """Return *layout* with each cup slightly perturbed in x and y.

    A jittered candidate that would start overlapping an earlier cup is redrawn; if none fits
    after a few tries, the nominal spot is kept.

    Returns:
        One ``(x, y)`` position per cup, in *layout* order.
    """
    positions: list[tuple[float, float]] = []
    for base_x, base_y in layout:
        chosen = (base_x, base_y)
        for _ in range(50):
            x = base_x + float(rng.uniform(-CUP_JITTER_XY, CUP_JITTER_XY))
            y = base_y + float(rng.uniform(-CUP_JITTER_XY, CUP_JITTER_XY))
            if all(float(np.hypot(x - px, y - py)) >= CUP_MIN_SEPARATION for px, py in positions):
                chosen = (x, y)
                break
        positions.append(chosen)
    return tuple(positions)


def apply_table_geometry(model: object, table_end_x: float) -> None:
    """Resize and reposition the fixed table top, legs and boundary lines to *table_end_x*.

    The table starts at :data:`TABLE_START_X`; the width, height and thickness stay fixed.
    """
    import mujoco  # noqa: PLC0415

    def geom(name: str) -> int:
        identifier = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name))
        if identifier < 0:
            msg = f"The beer_pong model has no geom {name!r}"
            raise ValueError(msg)
        return identifier

    center_x = 0.5 * (TABLE_START_X + table_end_x)
    half_length = 0.5 * (table_end_x - TABLE_START_X)
    top = geom("table_top")
    model.geom_pos[top, 0] = center_x
    model.geom_size[top, 0] = half_length
    for name in ("table_leg_1", "table_leg_2"):
        model.geom_pos[geom(name), 0] = TABLE_START_X + 0.06
    for name in ("table_leg_3", "table_leg_4"):
        model.geom_pos[geom(name), 0] = table_end_x - 0.06
    for name in ("table_line_y_pos", "table_line_y_neg"):
        identifier = geom(name)
        model.geom_pos[identifier, 0] = center_x
        model.geom_size[identifier, 0] = half_length - 0.01
    model.geom_pos[geom("table_line_x_neg"), 0] = TABLE_START_X + 0.015
    model.geom_pos[geom("table_line_x_pos"), 0] = table_end_x - 0.015


def apply_table_style(model: object, variant: str) -> None:
    """Assign *variant*'s materials to the table top, legs and boundary lines.

    Raises:
        ValueError: If *variant* is unknown or the model lacks a named geom or material.
    """
    import mujoco  # noqa: PLC0415

    if variant not in TABLE_STYLE_MATERIALS:
        msg = f"Unknown beer_pong table variant {variant!r}; choose one of {TABLE_VARIANTS}"
        raise ValueError(msg)

    def material(name: str) -> int:
        identifier = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, name))
        if identifier < 0:
            msg = f"The beer_pong model has no material {name!r}"
            raise ValueError(msg)
        return identifier

    def geom(name: str) -> int:
        identifier = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name))
        if identifier < 0:
            msg = f"The beer_pong model has no geom {name!r}"
            raise ValueError(msg)
        return identifier

    names = TABLE_STYLE_MATERIALS[variant]
    model.geom_matid[geom("table_top")] = material(names["top"])
    for leg in ("table_leg_1", "table_leg_2", "table_leg_3", "table_leg_4"):
        model.geom_matid[geom(leg)] = material(names["leg"])
    for line in ("table_line_y_pos", "table_line_y_neg", "table_line_x_neg", "table_line_x_pos"):
        model.geom_matid[geom(line)] = material(names["line"])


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
        rack_layout: str = "practice",
        table_variant: str | None = None,
    ) -> None:
        variable_layouts = (VARIABLE_RACK_LAYOUT, VARIABLE_BOUNCE_RACK_LAYOUT)
        if rack_layout not in (*RACK_LAYOUTS, *variable_layouts):
            choices = (*RACK_LAYOUTS, *variable_layouts)
            msg = f"Unknown beer_pong rack layout {rack_layout!r}; choose one of {choices}"
            raise ValueError(msg)
        if table_variant is not None and table_variant not in TABLE_VARIANTS:
            msg = f"Unknown beer_pong table variant {table_variant!r}; choose one of {TABLE_VARIANTS}"
            raise ValueError(msg)
        self._place_home = place_home
        self._robot_roots = tuple(robot_roots)
        self._variable_rack = rack_layout in variable_layouts
        self._variable_racks = (
            VARIABLE_BOUNCE_RACKS if rack_layout == VARIABLE_BOUNCE_RACK_LAYOUT else VARIABLE_RACKS
        )
        self._rack = self._variable_racks[0] if self._variable_rack else RACK_LAYOUTS[rack_layout]
        self._table_rng = np.random.default_rng()
        self._table_end_x = self._rack.table_end_x
        self.table_length = self._table_end_x - TABLE_START_X
        """Current table length in metres (fixed for the preset layouts, random for the variable scene)."""
        self._table_variant = table_variant
        self._style_rng = np.random.default_rng()
        self.table_variant: str | None = None
        """The table visual applied at the last reset (``blue``, ``white`` or ``wood``)."""
        self.visual_revision = 0
        """Increments whenever the table visual changes, so a browser viewer can rebuild."""
        self._rng: np.random.Generator | None = None
        self._active: list[str] = list(CUP_BODIES)
        self.cup_positions: tuple[tuple[float, float], ...] = self._rack.cup_layout
        self._entered: dict[str, bool] = {}
        self._previous_local: dict[str, np.ndarray] = {}
        self._pending_cup: str | None = None
        self._pending_since: float | None = None
        self._defer_removal = False
        self._pending_removed_cup: str | None = None
        self.reset_count = 0
        """How many full rack resets have run."""
        self.score = 0
        """How many cups have been removed in the current game."""
        self.throws = 0
        """How many balls have been placed in the current game, including the first."""
        self.last_scored_cup: str | None = None
        self.restored_cups = 0
        """Fallen cups put back upright during the current rack."""
        self.spawn_position: tuple[float, float] | None = None
        """Where the current ball was placed, in world metres."""
        self._ball_bounces = 0
        self._previous_ball_vz = 0.0
        self._ball_airborne = False
        self._state: BeerPongState | None = None

    @property
    def active_cups(self) -> tuple[str, ...]:
        """The cups still standing, in layout order."""
        return tuple(self._active)

    @property
    def rack_layout(self) -> RackLayout:
        """The table size and rack preset this task uses."""
        return self._rack

    @property
    def table_end_x(self) -> float:
        """Far edge of the table along x, in metres."""
        return self._table_end_x

    @property
    def release_options(self) -> tuple[tuple[float, float, float, float], ...]:
        """The calibrated throw options for this task's rack preset."""
        return self._rack.release_options

    @property
    def bounce_required(self) -> bool:
        """Whether a throw must bounce exactly once on the table before entering a cup."""
        return self._rack.bounce

    @property
    def instruction(self) -> str:
        """The Studio task instruction for this rack's throw rule."""
        return BEER_PONG_BOUNCE_INSTRUCTION if self.bounce_required else BEER_PONG_INSTRUCTION

    def set_table_variant(self, variant: str | None) -> None:
        """Force later rack resets to *variant*, or ``None`` to choose one at random."""
        if variant is not None and variant not in TABLE_VARIANTS:
            msg = f"Unknown beer_pong table variant {variant!r}; choose one of {TABLE_VARIANTS}"
            raise ValueError(msg)
        self._table_variant = variant

    @property
    def game_complete(self) -> bool:
        """Whether all ten cups have been removed."""
        return not self._active

    @property
    def has_pending_removal(self) -> bool:
        """Whether a scored cup is still on the table, waiting for its episode to finish."""
        return self._pending_removed_cup is not None

    def set_defer_removal(self, defer: bool) -> None:  # noqa: FBT001
        """Keep a scored cup visible after the dwell until :meth:`finalize_scored_cup` moves it away."""
        self._defer_removal = defer

    def finalize_scored_cup(self, model: object, data: object) -> bool:
        """Move a deferred scored cup off the table and place the next ball, between episodes.

        Returns:
            Whether a deferred cup was waiting.
        """
        import mujoco  # noqa: PLC0415

        name, self._pending_removed_cup = self._pending_removed_cup, None
        if name is None:
            return False
        self._park_cup(model, data, name)
        self._spawn_or_park_ball(model, data)
        mujoco.mj_forward(model, data)
        return True

    def home_arm(self, model: object, data: object) -> None:
        """Put the arm at its scene home pose, if a home callback was given."""
        if self._place_home is not None:
            self._place_home(model, data)

    def restore_fallen_cups(self, model: object, data: object) -> tuple[str, ...]:
        """Put active cups that fell over or off the table back upright at their rack positions.

        A previous throw can knock a cup over or off the table, leaving a target the autopilot can
        no longer score. Restoring it between throws keeps the remaining rack playable. Scored and
        parked cups are not active and are left alone.

        Returns:
            The cup bodies restored, in rack order.
        """
        import mujoco  # noqa: PLC0415

        restored: list[str] = []
        for name in self._active:
            body = _body(model, name)
            rotation = np.asarray(data.xmat[body], dtype=np.float64).reshape(3, 3)
            upright = float(rotation[2, 2])
            height = float(data.xpos[body][2])
            if upright >= _CUP_UPRIGHT_MIN_COS and height >= CUP_FALLEN_MIN_Z:
                continue
            index = CUP_BODIES.index(name)
            x, y = self.cup_positions[index]
            _set_free_pose(model, data, f"{name}:joint", (x, y, 0.0))
            self._entered[name] = False
            self._previous_local.pop(name, None)
            if self._pending_cup == name:
                self._pending_cup = None
                self._pending_since = None
            restored.append(name)
        if restored:
            self.restored_cups += len(restored)
            mujoco.mj_forward(model, data)
            logger.info("Beer pong: restored {} fallen cup(s): {}", len(restored), ", ".join(restored))
        return tuple(restored)

    def __call__(self, model: object, data: object, rng: np.random.Generator) -> None:
        """Full reset: table and visual, arm home, ten upright cups, fresh ball and a cleared score."""
        import mujoco  # noqa: PLC0415

        self._rng = rng
        self.home_arm(model, data)
        previous_end = self._table_end_x
        if self._variable_rack:
            self.table_length = float(self._table_rng.uniform(*VARIABLE_TABLE_LENGTH_RANGE))
            near_rack, far_rack = self._variable_racks
            self._rack = far_rack if self.table_length > VARIABLE_RACK_SWITCH_LENGTH else near_rack
            self._table_end_x = self.table_length + TABLE_START_X
            logger.info("Beer pong: table length {:.2f} m", self.table_length)
        else:
            self._table_end_x = self._rack.table_end_x
            self.table_length = self._table_end_x - TABLE_START_X
        length_changed = self._table_end_x != previous_end
        apply_table_geometry(model, self._table_end_x)
        if self._table_variant is not None:
            variant = self._table_variant
        else:
            # Keep the visual change independent of a fixed layout seed, and never pick the
            # style already on the table, so every fresh rack visibly changes surface.
            choices = tuple(style for style in TABLE_VARIANTS if style != self.table_variant)
            variant = choices[int(self._style_rng.integers(0, len(choices)))]
        style_changed = variant != self.table_variant
        if style_changed:
            apply_table_style(model, variant)
            self.table_variant = variant
            logger.info("Beer pong: table style {}", variant)
        if length_changed or style_changed:
            self.visual_revision += 1
        self.cup_positions = sample_cup_positions(rng, self._rack.cup_layout)
        for name, (x, y) in zip(CUP_BODIES, self.cup_positions, strict=True):
            _set_free_pose(model, data, f"{name}:joint", (x, y, 0.0))
        self._active = list(CUP_BODIES)
        self._entered = dict.fromkeys(CUP_BODIES, False)
        self._previous_local = {}
        self._pending_cup = None
        self._pending_since = None
        self._pending_removed_cup = None
        self.last_scored_cup = None
        self.restored_cups = 0
        self.score = 0
        self.throws = 0
        self._ball_bounces = 0
        self._previous_ball_vz = 0.0
        self._ball_airborne = False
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
        self.restore_fallen_cups(model, data)
        self._place_ball(model, data)
        mujoco.mj_forward(model, data)

    def _place_ball(self, model: object, data: object) -> None:
        import mujoco  # noqa: PLC0415

        if self._rng is None:
            self._rng = np.random.default_rng()
        self._entered = dict.fromkeys(self._active, False)
        self._previous_local = {}
        self._pending_cup = None
        self._pending_since = None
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
        self._ball_bounces = 0
        self._previous_ball_vz = 0.0
        self._ball_airborne = False

    def park_ball(self, model: object, data: object) -> None:
        """Move the current ball off the table while the arm returns between throws."""
        _set_free_pose(model, data, BALL_JOINT, BALL_PARKED_POSITION)
        self._previous_local = {}
        self._entered = dict.fromkeys(self._active, False)
        self._pending_cup = None
        self._pending_since = None
        self._ball_bounces = 0
        self._previous_ball_vz = 0.0
        self._ball_airborne = False

    def evaluate(self, model: object, data: object) -> BeerPongState:
        """Update entry history, remove a scored cup and return the current state."""
        import mujoco  # noqa: PLC0415

        ball_body = _body(model, BALL_BODY)
        dof = int(model.jnt_dofadr[_joint(model, BALL_JOINT)])
        ball_position = np.asarray(data.xpos[ball_body], dtype=np.float64).copy()
        speed = float(np.linalg.norm(data.qvel[dof : dof + 3]))
        spin = float(np.linalg.norm(data.qvel[dof + 3 : dof + 6]))
        ball_vz = float(data.qvel[dof + 2])
        if float(ball_position[2]) > BALL_AIRBORNE_Z:
            self._ball_airborne = True
        if (
            self._ball_airborne
            and self._previous_ball_vz <= -BALL_BOUNCE_MIN_SPEED
            and ball_vz >= BALL_BOUNCE_MIN_SPEED
            and float(ball_position[2]) <= BALL_BOUNCE_MAX_Z
        ):
            self._ball_bounces += 1
        self._previous_ball_vz = ball_vz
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
                if radius <= CUP_INNER_TOP_RADIUS - BALL_RADIUS + RIM_TOLERANCE and (
                    not self._rack.bounce or self._ball_bounces == 1
                ):
                    self._entered[name] = True
            self._previous_local[name] = local
            entered_any = entered_any or self._entered.get(name, False)
            is_inside = _inside_cup(local)
            inside[name] = is_inside
            if is_inside:
                in_cup_any = True
                ball_local_xy = (float(local[0]), float(local[1]))

        now = float(data.time)
        removed_this_tick: str | None = None
        if self._pending_cup is not None:
            pending = self._pending_cup
            if not inside.get(pending, False) or not resting or pending not in self._active:
                self._pending_cup = None
                self._pending_since = None
            elif self._pending_since is not None and now - self._pending_since >= SCORE_DWELL_S:
                removed_this_tick = pending
                self._pending_cup = None
                self._pending_since = None

        if removed_this_tick is not None:
            scoring_bounces = self._ball_bounces
            self.last_scored_cup = removed_this_tick
            self.score += 1
            self._active.remove(removed_this_tick)
            self._entered.pop(removed_this_tick, None)
            self._previous_local.pop(removed_this_tick, None)
            if self._defer_removal:
                # Keep the cup and ball on camera for the rest of the Studio episode; the next
                # episode's preparation, or finalize_scored_cup, moves them between recordings.
                self._pending_removed_cup = removed_this_tick
            else:
                self._park_cup(model, data, removed_this_tick)
                self._spawn_or_park_ball(model, data)
            mujoco.mj_forward(model, data)
            new_ball = np.asarray(data.xpos[ball_body], dtype=np.float64)
            state = BeerPongState(
                in_cup=False,
                entered=False,
                resting=False,
                success=True,
                scored_cup=removed_this_tick,
                pending_cup=None,
                score=self.score,
                cups_remaining=len(self._active),
                game_complete=not self._active,
                ball_position=(float(new_ball[0]), float(new_ball[1]), float(new_ball[2])),
                ball_speed=0.0,
                active_cups=tuple(self._active),
                ball_in_cup_xy=None,
                ball_bounces=scoring_bounces,
            )
            self._state = state
            return state

        if self._pending_cup is None:
            scored_name = next(
                (name for name in self._active if inside.get(name, False) and self._entered.get(name, False) and resting),
                None,
            )
            if scored_name is not None:
                self._pending_cup = scored_name
                self._pending_since = now

        state = BeerPongState(
            in_cup=in_cup_any,
            entered=entered_any,
            resting=resting,
            success=False,
            scored_cup=None,
            pending_cup=self._pending_cup,
            score=self.score,
            cups_remaining=len(self._active),
            game_complete=not self._active,
            ball_position=(float(ball_position[0]), float(ball_position[1]), float(ball_position[2])),
            ball_speed=speed,
            active_cups=tuple(self._active),
            ball_in_cup_xy=ball_local_xy,
            ball_bounces=self._ball_bounces,
        )
        self._state = state
        return state

    def _park_cup(self, model: object, data: object, name: str) -> None:
        index = CUP_BODIES.index(name)
        _set_free_pose(model, data, f"{name}:joint", CUP_REMOVED_POSITIONS[index])

    def _spawn_or_park_ball(self, model: object, data: object) -> None:
        self.restore_fallen_cups(model, data)
        if self._active:
            self._place_ball(model, data)
        else:
            _set_free_pose(model, data, BALL_JOINT, BALL_PARKED_POSITION)
            self._previous_local = {}
            self._entered = {}

    def describe(self) -> dict[str, object]:
        """Return the current score, active cups and state for JSON."""
        state = self._state
        return {
            "spawn_position": list(self.spawn_position) if self.spawn_position is not None else None,
            "active_cups": list(self._active),
            "cup_count": CUP_COUNT,
            "cup_positions": [list(position) for position in self.cup_positions],
            "table_layout": self._rack.name,
            "table_length": self.table_length,
            "table_end_x": self._table_end_x,
            "table_variant": self.table_variant,
            "score": self.score,
            "throws": self.throws,
            "cups_remaining": len(self._active),
            "game_complete": self.game_complete,
            "restored_cups": self.restored_cups,
            "bounce_required": self.bounce_required,
            "ball_bounces": self._ball_bounces,
            "instruction": self.instruction,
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
    "BALL_AIRBORNE_Z",
    "BALL_BODY",
    "BALL_BOUNCE_MAX_Z",
    "BALL_BOUNCE_MIN_SPEED",
    "BALL_DIAMETER",
    "BALL_JOINT",
    "BALL_PARKED_POSITION",
    "BALL_RADIUS",
    "BALL_SPAWN_X",
    "BALL_SPAWN_Y",
    "BEER_PONG_BOUNCE_INSTRUCTION",
    "BEER_PONG_INSTRUCTION",
    "BOUNCE_LARGE_RACK",
    "BOUNCE_RACK",
    "CUP_BASE_RADIUS",
    "CUP_BODIES",
    "CUP_COUNT",
    "CUP_DIAMETER",
    "CUP_FALLEN_MIN_Z",
    "CUP_FALLEN_TILT_DEG",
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
    "LARGE_CUP_LAYOUT",
    "LARGE_RACK",
    "PRACTICE_CUP_LAYOUT",
    "PRACTICE_RACK",
    "RACK_LAYOUTS",
    "SCORE_DWELL_S",
    "TABLE_START_X",
    "TABLE_STYLE_MATERIALS",
    "TABLE_VARIANTS",
    "VARIABLE_BOUNCE_RACK_LAYOUT",
    "VARIABLE_BOUNCE_RACKS",
    "VARIABLE_RACK_LAYOUT",
    "VARIABLE_RACKS",
    "VARIABLE_RACK_SWITCH_LENGTH",
    "VARIABLE_TABLE_LENGTH_RANGE",
    "BeerPongEpisode",
    "BeerPongState",
    "BeerPongTask",
    "RackLayout",
    "apply_table_geometry",
    "apply_table_style",
    "cup_inner_radius",
    "cup_local",
    "sample_ball_position",
    "sample_cup_positions",
]
