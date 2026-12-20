# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Scripted pick-and-throw demonstrator for the ten-cup beer-pong game.

Each game throws balls until all ten cups are gone: it picks the ball from a random table spot,
swings the reBot B601-RS through a release pose and opens the parallel gripper toward the nearest
remaining cup. A scored cup is parked by the task; the arm returns home, a new ball is placed
and the next cup is targeted. After the last cup the game is complete and the normal scene reset
puts all ten cups back. The swing, yaw and release choices are calibrated for the B601's MIT
position servos at 50 Hz.
"""

# MuJoCo model/data attributes are supplied by the C extension at runtime.
# pyrefly: ignore-errors [missing-attribute]

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from loguru import logger

from physicalai_mujoco_plugin.beer_pong import BALL_BODY, BALL_JOINT, BALL_RADIUS, BeerPongTask
from physicalai_mujoco_plugin.bucket_sort_arms import REBOT_ARM

# Grasp geometry: the tool point sits 8 mm below the ball centre so the pads straddle its equator.
GRASP_TCP_Z = BALL_RADIUS - 0.008
PREGRASP_TCP_Z = 0.060
LIFT_TCP_Z = 0.075
GRIP_OPEN = 0.050
"""Per-finger opening in metres, fully open."""
GRIP_BALL = 0.019
"""Per-finger opening on the 40 mm ball: a 2 mm total squeeze, enough to hold without wedging it out."""

BOUNCE_GRASP_YAW_DEG = 240.0
"""Reference grasp yaw for the bounce-shot scene; each throw adds its aim yaw so the release repeats."""

BOUNCE_WINDUP_TIME_S = 3.0
"""Longer wind-up for the bounce-shot scene, settling the arm and ball before the release swing."""

# End poses of the base swing before its aim yaw is added to joint 1. Both keep the wrist forward.
WINDUP_Q = np.array([-0.54, -0.92, -0.85, 1.17, -0.34, 0.88], dtype=np.float64)
FOLLOW_Q = np.array([0.09, -1.58, -1.72, -0.13, 0.32, 1.50], dtype=np.float64)

RETURN_TIME_S = 1.50
"""Arm return home between throws."""
MAX_THROWS = 40
"""Ball placements in one game before the scripted demonstrator gives up on a stuck rack."""

SETTLE_TIME_S = 0.40
APPROACH_TIME_S = 0.90
DESCEND_TIME_S = 0.36
CLOSE_TIME_S = 0.30
GRASP_HOLD_S = 0.16
LIFT_TIME_S = 0.60
WINDUP_TIME_S = 1.20
WINDUP_HOLD_S = 0.40
FOLLOW_TIME_S = 5.00
RESET_DELAY_S = 0.60

Phase = Literal[
    "idle",
    "settle",
    "approach",
    "descend",
    "close",
    "grasp_hold",
    "lift",
    "windup",
    "swing",
    "follow",
    "return",
    "done",
]


def _min_jerk(s: float) -> float:
    s = float(np.clip(s, 0.0, 1.0))
    return s * s * s * (10.0 + s * (-15.0 + 6.0 * s))


def _rotation(approach: np.ndarray, closing: np.ndarray) -> np.ndarray:
    """Return hand axes as columns: across, closing, approach."""
    a = np.asarray(approach, dtype=np.float64)
    a = a / np.linalg.norm(a)
    c = np.asarray(closing, dtype=np.float64)
    c = c - a * np.dot(c, a)
    c = c / np.linalg.norm(c)
    return np.column_stack([np.cross(c, a), c, a])


class BeerPongIK:
    """Damped least-squares IK for the reBot's six arm joints with explicit hand orientation."""

    def __init__(self, model: object) -> None:
        import mujoco  # noqa: PLC0415

        self._mujoco = mujoco
        self.model = model
        self.data = mujoco.MjData(model)
        arm = REBOT_ARM
        self.arm = arm
        joints = [model.joint(arm.name(name)).id for name in arm.joints]
        self.qadr = np.array([int(model.jnt_qposadr[j]) for j in joints])
        self.dadr = np.array([int(model.jnt_dofadr[j]) for j in joints])
        self.lower = np.array([float(model.jnt_range[j][0]) for j in joints]) + arm.joint_margin
        self.upper = np.array([float(model.jnt_range[j][1]) for j in joints]) - arm.joint_margin
        self.hand = int(model.body(arm.name(arm.tool_body)).id)
        self.tcp = np.asarray(arm.tcp, dtype=np.float64)
        self._jp = np.zeros((3, model.nv))
        self._jr = np.zeros((3, model.nv))
        rng = np.random.default_rng(0)
        self._fallback_seeds = [rng.uniform(self.lower, self.upper) for _ in range(4)]

    def solve(
        self, q0: np.ndarray, pos: np.ndarray, approach: np.ndarray, closing: np.ndarray, *, iters: int = 100
    ) -> tuple[np.ndarray, float, float]:
        """Solve for the tool point at *pos* with the hand's approach and closing axes in world frame."""
        mujoco = self._mujoco
        q = np.clip(np.asarray(q0, dtype=np.float64).copy(), self.lower, self.upper)
        target = _rotation(approach, closing)
        eye = np.eye(6)
        ep = er = np.inf
        for _ in range(iters):
            self.data.qpos[self.qadr] = q
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            rotation = self.data.xmat[self.hand].reshape(3, 3)
            p = self.data.xpos[self.hand] + rotation @ self.tcp
            ep_vec = np.asarray(pos, dtype=np.float64) - p
            quat = np.zeros(4)
            er_vec = np.zeros(3)
            mujoco.mju_mat2Quat(quat, (target @ rotation.T).ravel())
            mujoco.mju_quat2Vel(er_vec, quat, 1.0)
            ep = float(np.linalg.norm(ep_vec))
            er = float(np.linalg.norm(er_vec))
            if ep < 5e-4 and er < 5e-3:
                break
            mujoco.mj_jac(self.model, self.data, self._jp, self._jr, p, self.hand)
            jac = np.vstack([self._jp[:, self.dadr], self._jr[:, self.dadr]])
            error = np.concatenate([ep_vec, er_vec])
            dq = jac.T @ np.linalg.solve(jac @ jac.T + 1e-5 * eye, error)
            step = float(np.linalg.norm(dq))
            if step > 0.25:
                dq *= 0.25 / step
            q = np.clip(q + dq, self.lower, self.upper)
        return q, ep, er

    def grasp_pose(
        self, q_home: np.ndarray, ball_xy: tuple[float, float], *, fixed_yaw_deg: float | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float] | None:
        """Find pregrasp, grasp and lift joints with one yaw that reaches all three."""
        approach = np.array([0.0, 0.0, -1.0])
        x, y = ball_xy
        yaws_deg: tuple[float, ...] | range = (fixed_yaw_deg,) if fixed_yaw_deg is not None else range(0, 360, 15)
        for seed in (q_home, *self._fallback_seeds):
            for degrees in yaws_deg:
                yaw = np.radians(degrees)
                closing = np.array([np.cos(yaw), np.sin(yaw), 0.0])
                q_pre, ep1, er1 = self.solve(seed, np.array([x, y, PREGRASP_TCP_Z]), approach, closing)
                if ep1 > 1e-3 or er1 > 1e-2:
                    continue
                q_grasp, ep2, er2 = self.solve(q_pre, np.array([x, y, GRASP_TCP_Z]), approach, closing)
                if ep2 > 1e-3 or er2 > 1e-2:
                    continue
                q_lift, ep3, er3 = self.solve(q_grasp, np.array([x, y, LIFT_TCP_Z]), approach, closing)
                if ep3 > 1e-3 or er3 > 1e-2:
                    continue
                return q_pre, q_grasp, q_lift, yaw
        return None


@dataclass
class _Plan:
    q_pregrasp: np.ndarray
    q_grasp: np.ndarray
    q_lift: np.ndarray
    yaw: float


class BeerPongDemonstrator:
    """Pick and throw repeatedly until all ten cups are gone."""

    def __init__(
        self,
        model: object,
        task: BeerPongTask,
        *,
        reset_on_failure: bool = True,
    ) -> None:
        from physicalai_mujoco_plugin.profiles.derive import control_kind  # noqa: PLC0415

        self.model = model
        self.task = task
        self.reset_on_failure = reset_on_failure
        self._bounce = bool(getattr(task, "bounce_required", False))
        self._grasp_yaw_deg = BOUNCE_GRASP_YAW_DEG if self._bounce else None
        self._windup_time = BOUNCE_WINDUP_TIME_S if self._bounce else WINDUP_TIME_S
        self.ik = BeerPongIK(model)
        self.arm = REBOT_ARM
        self.phase: Phase = "idle"
        self.outcome: str | None = None
        self.failure: str | None = None
        self._episode_seen = -1
        self._phase_t = 0.0
        self._plan: _Plan | None = None
        self._home = np.asarray(self.arm.home, dtype=np.float64).copy()
        self._windup_q = WINDUP_Q.copy()
        self._follow_q = FOLLOW_Q.copy()
        self._swing_time = 0.50
        self._release_time = 0.36
        self._target_cup: str | None = None
        self._score_before = 0
        self._throws = 0
        self._ball_pending_reset = False
        self._pending_outcome: str | None = None
        self.awaiting_throw = True
        """True between throws, when the arm is home and the next ball is on the table."""
        self._start = np.concatenate([self._home, [GRIP_OPEN]])
        self._end = self._start.copy()
        self._duration = 1.0
        self._hold_target = self._start.copy()
        self._target = self._start.copy()
        self._ball_position = np.zeros(3)
        self._last_state = None
        self._reset_requested = False

        self._actuators = np.array(
            [int(model.actuator(self.arm.name(name)).id) for name in (*self.arm.actuators, self.arm.gripper)]
        )
        self._ctrl_per_unit = np.array(
            [control_kind(model, int(a))[1] * float(model.actuator_gear[a, 0]) for a in self._actuators]
        )
        self._followers = [
            (int(model.actuator(self.arm.name(name)).id), float(self._ctrl_per_unit[-1]))
            for name in self.arm.gripper_followers
        ]
        self._ball = int(model.body(BALL_BODY).id)
        self._ball_dof = int(model.jnt_dofadr[model.joint(BALL_JOINT).id])

    # ------------------------------------------------------------------
    # Demonstrator protocol
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Forget the current game; the next task reset starts a new one."""
        self.phase = "idle"
        self.outcome = None
        self.failure = None
        self._episode_seen = -1
        self._phase_t = 0.0
        self._plan = None
        self._windup_q = WINDUP_Q.copy()
        self._follow_q = FOLLOW_Q.copy()
        self._swing_time = 0.50
        self._release_time = 0.36
        self._target_cup = None
        self._score_before = 0
        self._throws = 0
        self._ball_pending_reset = False
        self._pending_outcome: str | None = None
        self.awaiting_throw = True
        """True between throws, when the arm is home and the next ball is on the table."""
        self._start = np.concatenate([self._home, [GRIP_OPEN]])
        self._end = self._start.copy()
        self._hold_target = self._start.copy()
        self._target = self._start.copy()
        self._reset_requested = False
        self._last_state = None

    def begin_throw(self) -> None:
        """Start one throw from the current table state (arm home, ball placed)."""
        self._episode_seen = self.task.reset_count
        self.phase = "settle"
        self._phase_t = 0.0
        self._plan = None
        self._target_cup = None
        self._score_before = self.task.score
        self._ball_pending_reset = False
        self._pending_outcome = None
        self.outcome = None
        self.failure = None
        self._reset_requested = False
        self.awaiting_throw = False
        self._target = np.concatenate([self._home, [GRIP_OPEN]])
        self._start = self._target.copy()
        self._end = self._target.copy()
        self._hold_target = self._target.copy()

    @property
    def target(self) -> np.ndarray | None:
        """Latest model-unit target."""
        return self._target

    def take_reset_request(self) -> bool:
        requested = self._reset_requested
        self._reset_requested = False
        return requested

    def status(self) -> dict[str, object]:
        return {
            "phase": self.phase,
            "outcome": self.outcome,
            "failure": self.failure,
            "target": [float(v) for v in self._target],
            "score": self.task.score,
            "cups_remaining": len(self.task.active_cups),
            "throws": self._throws,
            "target_cup": self._target_cup,
            "awaiting_throw": self.awaiting_throw,
        }

    # ------------------------------------------------------------------
    # Stepping
    # ------------------------------------------------------------------

    def step(self, data: object, dt: float, *, apply: bool = True) -> np.ndarray:
        """Produce this tick's target, then advance the phase clock for the next tick."""
        dt = float(dt)
        self._remember_ball(data)
        if self.task.reset_count != self._episode_seen:
            self._begin_episode()
        self._last_state = self.task.evaluate(self.model, data)

        target = self._target_for_now()
        if apply:
            self._write_target(data, target)
        self._target = target.copy()

        self._phase_t += dt
        self._advance(data)
        return target.copy()

    def _remember_ball(self, data: object) -> None:
        self._ball_position = np.asarray(data.xpos[self._ball], dtype=np.float64).copy()

    def _begin_episode(self) -> None:
        self._episode_seen = self.task.reset_count
        self.phase = "settle"
        self.outcome = None
        self.failure = None
        self._phase_t = 0.0
        self._plan = None
        self._target_cup = None
        self._score_before = self.task.score
        self._throws = 0
        self._ball_pending_reset = False
        self._pending_outcome = None
        self.awaiting_throw = False
        self._reset_requested = False

    def _target_for_now(self) -> np.ndarray:
        phase = self.phase
        if phase in {"idle", "settle"}:
            return np.concatenate([self._home, [GRIP_OPEN]])
        if phase == "swing":
            u = _min_jerk(self._phase_t / self._swing_time)
            q = (1.0 - u) * self._windup_q + u * self._follow_q
            grip = GRIP_OPEN if self._phase_t >= self._release_time - 1e-9 else GRIP_BALL
            return np.concatenate([q, [grip]])
        if phase in {"follow", "done"}:
            return self._hold_target.copy()
        u = _min_jerk(self._phase_t / self._duration)
        return (1.0 - u) * self._start + u * self._end

    def _advance(self, data: object) -> None:
        phase = self.phase
        if phase == "settle":
            if self._phase_t >= SETTLE_TIME_S:
                self._plan_and_approach(data)
        elif phase == "approach":
            if self._phase_t >= APPROACH_TIME_S:
                self._start_move(
                    "descend", self._plan.q_pregrasp, self._plan.q_grasp, GRIP_OPEN, GRIP_OPEN, DESCEND_TIME_S
                )
        elif phase == "descend":
            if self._phase_t >= DESCEND_TIME_S:
                self._start_move("close", self._plan.q_grasp, self._plan.q_grasp, GRIP_OPEN, GRIP_BALL, CLOSE_TIME_S)
        elif phase == "close":
            if self._phase_t >= CLOSE_TIME_S:
                self._start_move(
                    "grasp_hold", self._plan.q_grasp, self._plan.q_grasp, GRIP_BALL, GRIP_BALL, GRASP_HOLD_S
                )
        elif phase == "grasp_hold":
            if self._phase_t >= GRASP_HOLD_S:
                self._start_move("lift", self._plan.q_grasp, self._plan.q_lift, GRIP_BALL, GRIP_BALL, LIFT_TIME_S)
        elif phase == "lift":
            if self._phase_t >= LIFT_TIME_S:
                if self._ball_held():
                    self._start_move(
                        "windup", self._plan.q_lift, self._windup_q, GRIP_BALL, GRIP_BALL, self._windup_time
                    )
                else:
                    self._fail("grasp_lost")
        elif phase == "windup":
            if self._phase_t >= self._windup_time + WINDUP_HOLD_S:
                if not self._ball_held():
                    self._fail("windup_lost_ball")
                elif self._ball_position[2] <= 0.12:
                    self._fail("windup_clearance")
                else:
                    self.phase = "swing"
                    self._phase_t = 0.0
        elif phase == "swing":
            if self._phase_t >= self._swing_time:
                self.phase = "follow"
                self._phase_t = 0.0
                self._hold_target = np.concatenate([self._follow_q, [GRIP_OPEN]])
        elif phase == "follow":
            self.task.evaluate(self.model, data)
            self._hold_target = np.concatenate([self._follow_q, [GRIP_OPEN]])
            if self.task.score > self._score_before:
                # The task removed the cup and already placed the next ball (or parked the
                # ball with the final cup), so only the arm needs to return home.
                if self.task.game_complete:
                    self.outcome = "success"
                    self.phase = "done"
                    self._phase_t = 0.0
                    self.awaiting_throw = False
                    logger.info("Beer pong: all ten cups cleared in {} throws", self._throws)
                else:
                    self._ball_pending_reset = False
                    self._pending_outcome = "success"
                    self._start_move("return", self._follow_q, self._home, GRIP_OPEN, GRIP_OPEN, RETURN_TIME_S)
            elif self._phase_t >= FOLLOW_TIME_S:
                if self._throws >= MAX_THROWS:
                    self._fail("too_many_throws")
                else:
                    self.task.park_ball(self.model, data)
                    self._ball_pending_reset = True
                    self._pending_outcome = "miss"
                    self._start_move("return", self._follow_q, self._home, GRIP_OPEN, GRIP_OPEN, RETURN_TIME_S)
        elif phase == "return":
            if self._phase_t >= RETURN_TIME_S:
                if self._ball_pending_reset:
                    self.task.reset_ball(self.model, data)
                    self._ball_pending_reset = False
                self._plan = None
                self.outcome = self._pending_outcome
                self._pending_outcome = None
                self.phase = "done"
                self._phase_t = 0.0
                self.awaiting_throw = True
        elif phase == "done":
            if self.reset_on_failure and self.outcome != "success" and self._phase_t >= RESET_DELAY_S:
                self._reset_requested = True

    def _plan_and_approach(self, data: object) -> None:
        target = self._choose_target(data)
        if target is None:
            self._fail("no_cups")
            return
        self._target_cup, self._windup_q, self._follow_q, self._swing_time, self._release_time = target
        self._score_before = self.task.score
        self._throws += 1
        ball_xy = (float(self._ball_position[0]), float(self._ball_position[1]))
        grasp_yaw_deg = self._grasp_yaw_deg
        if grasp_yaw_deg is not None:
            grasp_yaw_deg += float(np.degrees(self._windup_q[0] - WINDUP_Q[0]))
        result = self.ik.grasp_pose(self._home, ball_xy, fixed_yaw_deg=grasp_yaw_deg)
        if result is None:
            self._fail("no_grasp_ik")
            return
        q_pre, q_grasp, q_lift, yaw = result
        self._plan = _Plan(q_pre, q_grasp, q_lift, yaw)
        self._start_move("approach", self._home, q_pre, GRIP_OPEN, GRIP_OPEN, APPROACH_TIME_S)

    def _choose_target(
        self, data: object
    ) -> tuple[str, np.ndarray, np.ndarray, float, float] | None:
        """Aim the base swing at the nearest remaining cup and return its rotated poses and timing."""
        choices: list[tuple[float, int, str, float, float]] = []
        for index, name in enumerate(self.task.active_cups):
            body = int(self.model.body(name).id)  # type: ignore[attr-defined]
            x, y = float(data.xpos[body][0]), float(data.xpos[body][1])  # type: ignore[attr-defined]
            choices.append((float(np.hypot(x, y)), index, name, x, y))
        if not choices:
            return None
        radius, _, name, x, y = min(choices)
        swing_time, release_time, option_radius, option_angle = min(
            self.task.release_options, key=lambda option: abs(option[2] - radius)
        )
        yaw = float(np.arctan2(y, x) - option_angle)
        windup = WINDUP_Q.copy()
        follow = FOLLOW_Q.copy()
        windup[0] += yaw
        follow[0] += yaw
        return name, windup, follow, swing_time, release_time

    def _start_move(
        self,
        phase: Phase,
        q_start: np.ndarray,
        q_end: np.ndarray,
        grip_start: float,
        grip_end: float,
        duration: float,
    ) -> None:
        self.phase = phase
        self._phase_t = 0.0
        self._start = np.concatenate([np.asarray(q_start, dtype=np.float64), [grip_start]])
        self._end = np.concatenate([np.asarray(q_end, dtype=np.float64), [grip_end]])
        self._duration = float(duration)

    def _fail(self, reason: str) -> None:
        self.failure = reason
        self.outcome = "failed"
        self.phase = "done"
        self._hold_target = self._target.copy()
        self._phase_t = 0.0
        logger.info("Beer pong: failed ({})", reason)

    def _ball_held(self) -> bool:
        return bool(self._ball_position[2] > 0.055)

    def _write_target(self, data: object, target: np.ndarray) -> None:
        data.ctrl[self._actuators] = target * self._ctrl_per_unit
        for actuator, per_unit in self._followers:
            data.ctrl[actuator] = target[-1] * per_unit
