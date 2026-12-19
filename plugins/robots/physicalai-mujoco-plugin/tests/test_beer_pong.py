# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Beer-pong scene: random ball placement, scoring, and the scripted pick-and-throw."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest
from physicalai_studio_plugin.autopilot import EpisodeRequest

from physicalai_mujoco_plugin.beer_pong import (
    BALL_JOINT,
    BALL_RADIUS,
    BALL_SPAWN_X,
    BALL_SPAWN_Y,
    CUP_HEIGHT,
    CUP_JOINT,
    CUP_REST_POSITION,
    BeerPongEpisode,
    BeerPongTask,
    cup_local,
)
from physicalai_mujoco_plugin.beer_pong_demo import BeerPongDemonstrator, BeerPongIK
from physicalai_mujoco_plugin.profiles import get_profile
from physicalai_mujoco_plugin.robot import MuJoCoRobot
from physicalai_mujoco_plugin.scene_registry import get_scene, list_scenes_for
from physicalai_mujoco_plugin.sim import load_sim

REBOT = get_profile("rebot_b601")


@pytest.fixture(scope="module")
def sim():
    scene = get_scene("beer_pong")
    return load_sim(
        scene.scene_xml_path,
        scene,
        REBOT,
        unit="degrees",
        torque_mode="pd",
        rng=np.random.default_rng(0),
        reseed=lambda: None,
        arms=1,
    )


def _reset(sim, seed: int) -> BeerPongTask:
    task = sim.on_reset
    task(sim.model, sim.data, np.random.default_rng(seed))
    mujoco.mj_forward(sim.model, sim.data)
    return task


def _set_ball(sim, position: tuple[float, float, float], velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)):
    model, data = sim.model, sim.data
    joint = model.joint(BALL_JOINT)
    adr, dof = int(joint.qposadr[0]), int(joint.dofadr[0])
    data.qpos[adr : adr + 3] = position
    data.qpos[adr + 3 : adr + 7] = (1.0, 0.0, 0.0, 0.0)
    data.qvel[dof : dof + 3] = velocity
    data.qvel[dof + 3 : dof + 6] = 0.0
    mujoco.mj_forward(model, data)


def _cup_drop(task: BeerPongTask, sim, velocity=(0.0, 0.0, 0.0)):
    """Give the ball a downward crossing of the rim, then land it at the water surface."""
    _set_ball(sim, (CUP_REST_POSITION[0], CUP_REST_POSITION[1], CUP_HEIGHT + 0.04))
    task.evaluate(sim.model, sim.data)
    _set_ball(sim, (CUP_REST_POSITION[0] + 0.005, CUP_REST_POSITION[1] - 0.004, 0.082), velocity)
    return task.evaluate(sim.model, sim.data)


class TestScene:
    def test_registered_for_one_rebot(self) -> None:
        scene = get_scene("beer_pong")
        assert scene.robots == ("rebot_b601",)
        assert scene.arm_counts == (1,)
        assert scene.free_joints == (BALL_JOINT, CUP_JOINT)
        assert scene.overview_styles == ("shoulder", "front")
        assert "beer_pong" in list_scenes_for(REBOT, 1)
        assert "beer_pong" not in list_scenes_for(REBOT, 2)

    def test_compiled_model_holds_the_ball_and_filled_cup(self, sim) -> None:
        model = sim.model
        assert sim.robot_roots
        assert model.camera("overview").id >= 0
        assert model.camera("cup").id >= 0
        ball = model.body("ball").id
        cup = model.body("cup").id
        assert model.body_mass[ball] == pytest.approx(0.0027, abs=1e-6)
        assert model.body_mass[cup] == pytest.approx(0.212, abs=1e-3)
        for joint_name in (BALL_JOINT, CUP_JOINT):
            joint = model.joint(joint_name)
            assert joint.type[0] == mujoco.mjtJoint.mjJNT_FREE
        ball_geom = int(np.flatnonzero(model.geom_bodyid == ball)[0])
        assert model.geom_type[ball_geom] == mujoco.mjtGeom.mjGEOM_SPHERE
        assert model.geom_size[ball_geom][0] == pytest.approx(BALL_RADIUS)


class TestTask:
    def test_reset_places_the_ball_reachably_and_repeats_with_a_seed(self, sim) -> None:
        first = _reset(sim, 7)
        first_position = first.spawn_position
        assert first_position is not None
        assert BALL_SPAWN_X[0] <= first_position[0] <= BALL_SPAWN_X[1]
        assert BALL_SPAWN_Y[0] <= first_position[1] <= BALL_SPAWN_Y[1]
        ball = sim.model.joint(BALL_JOINT)
        dof = int(ball.dofadr[0])
        assert np.allclose(sim.data.qvel[dof : dof + 6], 0.0)
        cup = sim.model.joint(CUP_JOINT)
        assert np.allclose(sim.data.qpos[cup.qposadr[0] : cup.qposadr[0] + 3], CUP_REST_POSITION, atol=1e-6)

        again = _reset(sim, 7)
        assert again.spawn_position == first_position

    def test_reset_samples_varied_positions(self, sim) -> None:
        positions = []
        for seed in range(12):
            task = _reset(sim, seed)
            positions.append(task.spawn_position)
        xs, ys = zip(*positions, strict=True)
        assert max(xs) - min(xs) > 0.04
        assert max(ys) - min(ys) > 0.10
        assert len(set(positions)) > 8

    def test_scores_only_a_resting_ball_that_entered_through_the_rim(self, sim) -> None:
        task = _reset(sim, 0)
        state = _cup_drop(task, sim)
        assert state.entered and state.in_cup and state.resting and state.success

        task = _reset(sim, 0)
        state = _cup_drop(task, sim, velocity=(0.25, 0.0, 0.0))
        assert state.in_cup and not state.resting and not state.success

        task = _reset(sim, 0)
        # Resting in the cup without ever crossing the rim from above does not count.
        _set_ball(sim, (CUP_REST_POSITION[0], CUP_REST_POSITION[1], 0.082))
        state = task.evaluate(sim.model, sim.data)
        assert state.in_cup and not state.entered and not state.success

    def test_ball_table_bounce_is_in_the_calibrated_range(self, sim) -> None:
        drop_bottom = 0.305
        _set_ball(sim, (0.50, 0.0, BALL_RADIUS + drop_bottom))
        lowest = np.inf
        apex = 0.0
        for _ in range(1600):
            mujoco.mj_step(sim.model, sim.data)
            z = float(sim.data.xpos[sim.model.body("ball").id][2])
            lowest = min(lowest, z)
            if lowest < BALL_RADIUS + 0.002:
                apex = max(apex, z)
        rebound = max(0.0, apex - BALL_RADIUS)
        restitution = float(np.sqrt(rebound / drop_bottom))
        assert 0.65 < restitution < 0.95

    def test_ball_outside_the_cup_does_not_score(self, sim) -> None:
        task = _reset(sim, 0)
        _set_ball(sim, (CUP_REST_POSITION[0] + 0.2, 0.0, CUP_HEIGHT + 0.04))
        task.evaluate(sim.model, sim.data)
        _set_ball(sim, (CUP_REST_POSITION[0] + 0.2, 0.0, BALL_RADIUS))
        state = task.evaluate(sim.model, sim.data)
        assert not state.in_cup and not state.success

    def test_episode_scores_once_and_resets_after_the_dwell(self, sim) -> None:
        task = _reset(sim, 2)
        resets = []
        episode = BeerPongEpisode(task, lambda: resets.append(True), success_dwell_s=0.5)
        assert episode.update(sim.model, sim.data) is None
        _cup_drop(task, sim, velocity=(0.2, 0.0, 0.0))  # moving, not successful yet
        episode.update(sim.model, sim.data)
        assert episode.status()["episode_count"] == 0
        _cup_drop(task, sim)
        episode.update(sim.model, sim.data)
        assert episode.status()["success"]
        sim.data.time += 0.6
        episode.update(sim.model, sim.data)
        assert resets == [True]
        assert episode.status()["episode_count"] == 1


class TestDemonstrator:
    def test_grasp_ik_reaches_the_spawn_rectangle_corners(self, sim) -> None:
        ik = BeerPongIK(sim.model)
        home = np.asarray(ik.arm.home)
        for xy in ((0.22, -0.15), (0.36, 0.15), (0.30, 0.0), (0.23, 0.14), (0.36, -0.14)):
            assert ik.grasp_pose(home, xy) is not None, xy

    def test_mujoco_robot_autopilot_drive_scores(self) -> None:
        robot = MuJoCoRobot("rebot_b601", scene="beer_pong", cameras=[], http_port=0, seed=0, substeps=40)
        robot.connect()
        try:
            robot._automation.set_autopilot("drive")
            for _ in range(500):
                robot.get_observation()
                status = robot._http_status()
                if status["autopilot"].get("outcome") in {"success", "miss", "failed"}:
                    break
            assert status["autopilot"]["outcome"] == "success"
            assert status["episode"]["kind"] == "beer_pong"
            assert status["episode"]["success"]
        finally:
            robot.disconnect()

    def test_autopilot_episode_scores_through_leader_loopback(self) -> None:
        robot = MuJoCoRobot("rebot_b601", scene="beer_pong", cameras=[], http_port=0, seed=0, substeps=40)
        robot.connect()
        try:
            book = robot._automation.book
            episode = book.create(EpisodeRequest())
            begun = False
            for _ in range(700):
                if begun:
                    leader = robot._automation.leader_snapshot()
                    if leader.get("joint_positions") is not None:
                        robot.send_action(np.asarray(leader["joint_positions"], dtype=np.float32))
                robot.get_observation()
                book.leader_fields()
                current = book.get(episode.id)
                if current.phase == "ready" and not begun:
                    book.begin(episode.id)
                    begun = True
                if current.phase == "ended":
                    break
            assert current.phase == "ended"
            assert current.outcome == "success"
        finally:
            robot.disconnect()

    def test_scripted_pick_and_throw_scores(self, sim) -> None:
        task = _reset(sim, 0)
        demo = BeerPongDemonstrator(sim.model, task)
        substeps = round(0.02 / float(sim.model.opt.timestep))
        for _ in range(500):
            demo.step(sim.data, 0.02, apply=True)
            for _ in range(substeps):
                mujoco.mj_step(sim.model, sim.data)
            task.evaluate(sim.model, sim.data)
            if demo.phase == "done":
                break
        assert demo.phase == "done"
        assert demo.outcome == "success", demo.failure
        ball = cup_local(sim.model, sim.data, sim.data.xpos[sim.model.body("ball").id])
        assert np.linalg.norm(ball[:2]) < 0.04
