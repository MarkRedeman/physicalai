# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Beer-pong scene: randomized rack and ball placement, cup scoring, and the scripted throws."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest
from physicalai_studio_plugin.autopilot import Episode, EpisodeRequest

from physicalai_mujoco_plugin import conveyor_automation
from physicalai_mujoco_plugin.beer_pong import (
    BALL_JOINT,
    BALL_RADIUS,
    BALL_SPAWN_X,
    BALL_SPAWN_Y,
    BEER_PONG_BOUNCE_INSTRUCTION,
    BOUNCE_RACK,
    CUP_BODIES,
    CUP_COUNT,
    CUP_DIAMETER,
    CUP_HEIGHT,
    CUP_JITTER_XY,
    CUP_JOINTS,
    CUP_LAYOUT,
    CUP_REMOVED_POSITIONS,
    LARGE_CUP_LAYOUT,
    LARGE_RACK,
    PRACTICE_RACK,
    SCORE_DWELL_S,
    TABLE_STYLE_MATERIALS,
    TABLE_VARIANTS,
    VARIABLE_BOUNCE_RACKS,
    VARIABLE_RACKS,
    VARIABLE_RACK_SWITCH_LENGTH,
    VARIABLE_TABLE_LENGTH_RANGE,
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


def _ball_at_cup_local(sim, cup_name: str, local: tuple[float, float, float], velocity=(0.0, 0.0, 0.0)) -> None:
    body = sim.model.body(cup_name).id
    rotation = sim.data.xmat[body].reshape(3, 3)
    world = sim.data.xpos[body] + rotation @ np.asarray(local, dtype=np.float64)
    _set_ball(sim, tuple(float(v) for v in world), velocity)


def _cup_drop(task: BeerPongTask, sim, cup_name: str = CUP_BODIES[0], velocity=(0.0, 0.0, 0.0)):
    """Give the ball a downward crossing of *cup_name*'s rim, then land it at the water surface."""
    _ball_at_cup_local(sim, cup_name, (0.0, 0.0, CUP_HEIGHT + 0.04))
    task.evaluate(sim.model, sim.data)
    _ball_at_cup_local(sim, cup_name, (0.005, -0.004, 0.082), velocity)
    return task.evaluate(sim.model, sim.data)


def _tip_cup(sim, cup_name: str, angle: float = np.pi / 2) -> int:
    """Tip *cup_name* by *angle* radians about the table X axis and return its body id."""
    joint = sim.model.joint(f"{cup_name}:joint")
    adr, dof = int(joint.qposadr[0]), int(joint.dofadr[0])
    sim.data.qpos[adr + 3 : adr + 7] = (np.cos(angle / 2), np.sin(angle / 2), 0.0, 0.0)
    sim.data.qvel[dof : dof + 6] = 0.0
    mujoco.mj_forward(sim.model, sim.data)
    return int(sim.model.body(cup_name).id)


class TestScene:
    def test_registered_for_one_rebot(self) -> None:
        for scene_id in ("beer_pong", "beer_pong_bounce", "beer_pong_large", "beer_pong_variable"):
            scene = get_scene(scene_id)
            assert scene.robots == ("rebot_b601",)
            assert scene.arm_counts == (1,)
            assert scene.free_joints == (BALL_JOINT, *CUP_JOINTS)
            assert scene.target_bodies == CUP_BODIES
            assert scene.overview_styles == ("shoulder", "front")
            assert scene_id in list_scenes_for(REBOT, 1)
            assert scene_id not in list_scenes_for(REBOT, 2)

    def test_compiled_model_holds_the_ball_and_ten_filled_cups(self, sim) -> None:
        model = sim.model
        assert sim.robot_roots
        assert model.camera("overview").id >= 0
        assert model.camera("cup").id >= 0
        ball = model.body("ball").id
        assert model.body_mass[ball] == pytest.approx(0.0027, abs=1e-6)
        for name in CUP_BODIES:
            cup = model.body(name).id
            assert model.body_mass[cup] == pytest.approx(0.212, abs=1e-3)
            joint = model.joint(f"{name}:joint")
            assert joint.type[0] == mujoco.mjtJoint.mjJNT_FREE
        ball_geom = int(np.flatnonzero(model.geom_bodyid == ball)[0])
        assert model.geom_type[ball_geom] == mujoco.mjtGeom.mjGEOM_SPHERE
        assert model.geom_size[ball_geom][0] == pytest.approx(BALL_RADIUS)

    def test_lighting_uses_one_angled_shadow_key_with_a_tight_shadow_map(self, sim) -> None:
        model = sim.model
        key = model.light("key_light").id
        fill = model.light("fill_light").id
        rim = model.light("rim_light").id
        assert model.light_castshadow[key]
        assert not model.light_castshadow[fill]
        assert not model.light_castshadow[rim]
        direction = np.asarray(model.light_dir[key], dtype=float)
        assert direction[2] < -0.9  # noqa: PLR2004 - overhead like the browser viewer
        assert direction[0] > 0.1  # noqa: PLR2004 - angled so shadows are visible beside objects
        assert direction[1] < -0.1
        # A directional light's position stays on its direction axis, keeping the shadow map clean.
        offset = np.asarray(model.light_pos[key], dtype=float) - np.array([0.525, 0.0, 0.0])
        assert np.linalg.norm(np.cross(offset, direction)) < 1e-3  # noqa: PLR2004
        assert float(np.dot(offset, direction)) < 0
        assert model.vis.map.shadowclip == pytest.approx(0.5)


    def test_table_visual_variants_switch_materials_and_revision(self, sim) -> None:
        task = _reset(sim, 0)
        assert task.table_variant in TABLE_VARIANTS
        task.set_table_variant("wood")
        task(sim.model, sim.data, np.random.default_rng(0))
        for variant in TABLE_VARIANTS:
            task.set_table_variant(variant)
            before = task.visual_revision
            task(sim.model, sim.data, np.random.default_rng(0))
            assert task.table_variant == variant
            for geom_name, role in (("table_top", "top"), ("table_leg_1", "leg"), ("table_line_x_pos", "line")):
                geom = sim.model.geom(geom_name).id
                material = sim.model.material(int(sim.model.geom_matid[geom])).name
                assert material == TABLE_STYLE_MATERIALS[variant][role]
            assert task.visual_revision == before + 1
        # Forcing the same variant again does not ask the viewer to rebuild.
        before = task.visual_revision
        task.set_table_variant("wood")
        task(sim.model, sim.data, np.random.default_rng(0))
        assert task.visual_revision == before

    def test_table_visual_randomly_varies_by_seed(self, sim) -> None:
        _reset(sim, 0).set_table_variant(None)
        variants = {_reset(sim, seed).table_variant for seed in range(12)}
        assert len(variants) > 1
        assert variants <= set(TABLE_VARIANTS)

    def test_table_visual_changes_every_reset_even_with_a_fixed_layout_seed(self, sim) -> None:
        task = _reset(sim, 123)
        task.set_table_variant(None)
        seen = []
        positions = []
        for _ in range(6):
            task = _reset(sim, 123)
            seen.append(task.table_variant)
            positions.append(task.cup_positions)
        assert positions[0] == positions[1] == positions[-1]  # layout still repeats with the seed
        assert all(a != b for a, b in zip(seen, seen[1:], strict=False))

    def test_bounce_scene_randomizes_table_length_and_uses_a_one_bounce_rack(self) -> None:
        scene = get_scene("beer_pong_bounce")
        bounce_sim = load_sim(
            scene.scene_xml_path,
            scene,
            REBOT,
            unit="degrees",
            torque_mode="pd",
            rng=np.random.default_rng(0),
            reseed=lambda: None,
            arms=1,
        )
        task = bounce_sim.on_reset
        task.set_table_variant("wood")
        model = bounce_sim.model
        top = model.geom("table_top").id
        lengths: list[float] = []
        racks: set[str] = set()
        for seed in range(24):
            task._table_rng = np.random.default_rng(seed)  # noqa: SLF001
            task(model, bounce_sim.data, np.random.default_rng(seed))
            low, high = VARIABLE_TABLE_LENGTH_RANGE
            assert low <= task.table_length <= high
            assert task.table_end_x == pytest.approx(task.table_length - 0.20)
            assert model.geom_pos[top][0] == pytest.approx(0.5 * (-0.20 + task.table_end_x))
            assert model.geom_size[top][0] == pytest.approx(0.5 * (task.table_end_x + 0.20))
            expected_rack = (
                VARIABLE_BOUNCE_RACKS[0]
                if task.table_length <= VARIABLE_RACK_SWITCH_LENGTH
                else VARIABLE_BOUNCE_RACKS[1]
            )
            assert task.rack_layout is expected_rack
            assert task.bounce_required
            assert task.instruction == BEER_PONG_BOUNCE_INSTRUCTION
            assert task.release_options == expected_rack.release_options
            assert len(task.cup_positions) == CUP_COUNT
            assert task.describe()["bounce_required"] is True
            lengths.append(task.table_length)
            racks.add(task.rack_layout.name)
        assert len(set(lengths)) > 1
        assert racks == {rack.name for rack in VARIABLE_BOUNCE_RACKS}

    def test_large_scene_resizes_table_and_uses_the_far_rack(self) -> None:
        scene = get_scene("beer_pong_large")
        large_sim = load_sim(
            scene.scene_xml_path,
            scene,
            REBOT,
            unit="degrees",
            torque_mode="pd",
            rng=np.random.default_rng(0),
            reseed=lambda: None,
            arms=1,
        )
        task = large_sim.on_reset
        task.set_table_variant("wood")
        task(large_sim.model, large_sim.data, np.random.default_rng(0))
        assert isinstance(task, BeerPongTask)
        assert task.rack_layout is LARGE_RACK
        assert task.release_options == LARGE_RACK.release_options
        top = large_sim.model.geom("table_top").id
        start = -0.20
        end = LARGE_RACK.table_end_x
        assert large_sim.model.geom_pos[top][0] == pytest.approx(0.5 * (start + end))
        assert large_sim.model.geom_size[top][0] == pytest.approx(0.5 * (end - start))
        for position, nominal in zip(task.cup_positions, LARGE_CUP_LAYOUT, strict=True):
            assert abs(position[0] - nominal[0]) <= CUP_JITTER_XY + 1e-9
            assert abs(position[1] - nominal[1]) <= CUP_JITTER_XY + 1e-9
        assert task.table_variant == "wood"

    def test_variable_scene_randomizes_table_length_and_uses_a_calibrated_rack(self) -> None:
        scene = get_scene("beer_pong_variable")
        variable_sim = load_sim(
            scene.scene_xml_path,
            scene,
            REBOT,
            unit="degrees",
            torque_mode="pd",
            rng=np.random.default_rng(0),
            reseed=lambda: None,
            arms=1,
        )
        task = variable_sim.on_reset
        task.set_table_variant("wood")
        model = variable_sim.model
        top = model.geom("table_top").id
        lengths: list[float] = []
        racks: set[str] = set()
        for seed in range(24):
            task(model, variable_sim.data, np.random.default_rng(seed))
            low, high = VARIABLE_TABLE_LENGTH_RANGE
            assert low <= task.table_length <= high
            assert task.table_end_x == pytest.approx(task.table_length - 0.20)
            assert model.geom_pos[top][0] == pytest.approx(0.5 * (-0.20 + task.table_end_x))
            assert model.geom_size[top][0] == pytest.approx(0.5 * (task.table_end_x + 0.20))
            expected_rack = VARIABLE_RACKS[0] if task.table_length <= VARIABLE_RACK_SWITCH_LENGTH else VARIABLE_RACKS[1]
            assert task.rack_layout is expected_rack
            assert task.release_options == expected_rack.release_options
            assert len(task.cup_positions) == CUP_COUNT
            for (x, y), (bx, by) in zip(task.cup_positions, expected_rack.cup_layout, strict=True):
                assert abs(x - bx) <= CUP_JITTER_XY + 1e-9
                assert abs(y - by) <= CUP_JITTER_XY + 1e-9
            lengths.append(task.table_length)
            racks.add(task.rack_layout.name)
        assert len(set(lengths)) > 1
        assert racks == {rack.name for rack in VARIABLE_RACKS}

class TestTask:
    def test_reset_places_a_jittered_non_overlapping_ten_cup_pyramid(self, sim) -> None:
        task = _reset(sim, 7)
        assert len(task.cup_positions) == CUP_COUNT
        assert len(set(task.cup_positions)) == CUP_COUNT
        for (x, y), (base_x, base_y) in zip(task.cup_positions, CUP_LAYOUT, strict=True):
            assert abs(x - base_x) <= CUP_JITTER_XY + 1e-9
            assert abs(y - base_y) <= CUP_JITTER_XY + 1e-9
        for index, (x, y) in enumerate(task.cup_positions):
            for other_x, other_y in task.cup_positions[index + 1 :]:
                assert np.hypot(x - other_x, y - other_y) >= CUP_DIAMETER
        first_positions = task.cup_positions
        ball_position = task.spawn_position
        assert ball_position is not None
        assert BALL_SPAWN_X[0] <= ball_position[0] <= BALL_SPAWN_X[1]
        assert BALL_SPAWN_Y[0] <= ball_position[1] <= BALL_SPAWN_Y[1]

        again = _reset(sim, 7)
        assert again.cup_positions == first_positions
        assert again.spawn_position == ball_position
        other = _reset(sim, 8)
        assert other.cup_positions != first_positions

    def test_reset_samples_varied_ball_positions(self, sim) -> None:
        positions = []
        for seed in range(12):
            task = _reset(sim, seed)
            positions.append(task.spawn_position)
        xs, ys = zip(*positions, strict=True)
        assert max(xs) - min(xs) > 0.04
        assert max(ys) - min(ys) > 0.10
        assert len(set(positions)) > 8

    def test_scores_waits_then_removes_cup_and_resets_ball_together(self, sim) -> None:
        task = _reset(sim, 0)
        cup_name = task.active_cups[0]
        throws_before = task.throws
        state = _cup_drop(task, sim, cup_name)
        assert state.pending_cup == cup_name
        assert not state.success
        assert state.score == 0
        assert cup_name in task.active_cups
        assert task.throws == throws_before

        sim.data.time += SCORE_DWELL_S - 0.1
        state = task.evaluate(sim.model, sim.data)
        assert state.pending_cup == cup_name
        assert not state.success
        assert cup_name in task.active_cups
        assert state.in_cup

        sim.data.time += 0.2
        state = task.evaluate(sim.model, sim.data)
        assert state.success
        assert state.scored_cup == cup_name
        assert state.pending_cup is None
        assert state.score == 1
        assert state.cups_remaining == CUP_COUNT - 1
        assert CUP_COUNT - 1 == len(task.active_cups)
        assert cup_name not in task.active_cups
        assert not state.game_complete
        # The old ball went with the cup; a fresh ball is already at a new table spot.
        assert task.throws == throws_before + 1
        ball = sim.data.xpos[sim.model.body("ball").id]
        assert state.ball_position == pytest.approx(tuple(float(v) for v in ball))
        assert ball[2] == pytest.approx(BALL_RADIUS + 0.0005, abs=1e-3)
        assert task.spawn_position is not None
        assert np.hypot(ball[0] - task.spawn_position[0], ball[1] - task.spawn_position[1]) < 1e-3

        state = task.evaluate(sim.model, sim.data)
        assert not state.success and state.score == 1

    def test_deferred_scoring_keeps_the_cup_on_camera_until_the_next_episode(self, sim) -> None:
        task = _reset(sim, 0)
        task.set_defer_removal(True)
        cup_name = task.active_cups[0]
        cup_body = sim.model.body(cup_name).id
        before = sim.data.xpos[cup_body].copy()
        _cup_drop(task, sim, cup_name)
        sim.data.time += SCORE_DWELL_S + 0.01
        state = task.evaluate(sim.model, sim.data)
        assert state.success and task.score == 1
        assert task.has_pending_removal
        assert cup_name not in task.active_cups
        np.testing.assert_allclose(sim.data.xpos[cup_body], before, atol=1e-6)
        throws_before = task.throws
        assert task.finalize_scored_cup(sim.model, sim.data)
        assert not task.has_pending_removal
        removed = CUP_REMOVED_POSITIONS[CUP_BODIES.index(cup_name)]
        np.testing.assert_allclose(sim.data.xpos[cup_body], removed, atol=1e-5)
        assert task.throws == throws_before + 1

    def test_fallen_cups_are_restored_upright_before_the_next_ball(self, sim) -> None:
        task = _reset(sim, 5)
        name = task.active_cups[1]
        body = _tip_cup(sim, name)
        assert float(sim.data.xmat[body].reshape(3, 3)[2, 2]) < 0.7

        restored = task.restore_fallen_cups(sim.model, sim.data)
        assert restored == (name,)
        assert task.restored_cups == 1
        index = CUP_BODIES.index(name)
        expected = task.cup_positions[index]
        np.testing.assert_allclose(sim.data.xpos[body][:2], expected, atol=1e-6)
        assert float(sim.data.xpos[body][2]) == pytest.approx(0.0, abs=1e-6)
        np.testing.assert_allclose(sim.data.xmat[body].reshape(3, 3)[:, 2], (0.0, 0.0, 1.0), atol=1e-6)
        assert task.restore_fallen_cups(sim.model, sim.data) == ()
        assert task.restored_cups == 1

        other = task.active_cups[2]
        other_body = _tip_cup(sim, other)
        task.reset_ball(sim.model, sim.data, np.random.default_rng(9))
        assert task.restored_cups == 2
        np.testing.assert_allclose(
            sim.data.xpos[other_body][:2], task.cup_positions[CUP_BODIES.index(other)], atol=1e-6
        )
        assert float(sim.data.xmat[other_body].reshape(3, 3)[2, 2]) > 0.99

    def test_moving_ball_is_not_scored_or_removed(self, sim) -> None:
        task = _reset(sim, 0)
        cup_name = task.active_cups[0]
        state = _cup_drop(task, sim, cup_name, velocity=(0.25, 0.0, 0.0))
        assert state.in_cup and not state.resting
        assert state.pending_cup is None
        assert not state.success
        assert len(task.active_cups) == CUP_COUNT

    def test_resting_in_a_cup_without_rim_entry_does_not_score(self, sim) -> None:
        task = _reset(sim, 0)
        cup_name = task.active_cups[0]
        _ball_at_cup_local(sim, cup_name, (0.0, 0.0, 0.082))
        state = task.evaluate(sim.model, sim.data)
        assert state.in_cup and not state.entered
        assert not state.success
        assert len(task.active_cups) == CUP_COUNT

    def test_ball_outside_the_cups_does_not_score(self, sim) -> None:
        task = _reset(sim, 0)
        _set_ball(sim, (0.55, 0.0, CUP_HEIGHT + 0.04))
        task.evaluate(sim.model, sim.data)
        _set_ball(sim, (0.55, 0.0, BALL_RADIUS))
        state = task.evaluate(sim.model, sim.data)
        assert not state.in_cup
        assert not state.success
        assert len(task.active_cups) == CUP_COUNT

    def test_bounce_scene_rejects_a_cup_entry_without_a_table_bounce(self) -> None:
        scene = get_scene("beer_pong_bounce")
        bounce_sim = load_sim(
            scene.scene_xml_path,
            scene,
            REBOT,
            unit="degrees",
            torque_mode="pd",
            rng=np.random.default_rng(0),
            reseed=lambda: None,
            arms=1,
        )
        task = bounce_sim.on_reset
        task.set_table_variant("wood")
        task(bounce_sim.model, bounce_sim.data, np.random.default_rng(0))
        cup_name = task.active_cups[0]
        _cup_drop(task, bounce_sim, cup_name)
        bounce_sim.data.time += SCORE_DWELL_S + 0.01
        state = task.evaluate(bounce_sim.model, bounce_sim.data)
        assert not state.entered
        assert not state.success
        assert task.score == 0
        assert len(task.active_cups) == CUP_COUNT

    def test_all_ten_cups_complete_the_game_and_reset_the_rack(self, sim) -> None:
        task = _reset(sim, 2)
        resets: list[int] = []

        def reset() -> None:
            resets.append(task.score)
            task(sim.model, sim.data, np.random.default_rng(100 + len(resets)))

        episode = BeerPongEpisode(task, reset, success_dwell_s=0.5)
        for index in range(CUP_COUNT):
            assert not task.game_complete
            cup_name = task.active_cups[0]
            _cup_drop(task, sim, cup_name)
            episode.update(sim.model, sim.data)
            assert task.score == index
            sim.data.time += SCORE_DWELL_S + 0.01
            state = task.evaluate(sim.model, sim.data)
            assert state.success
            assert task.score == index + 1
            episode.update(sim.model, sim.data)
            if index < CUP_COUNT - 1:
                assert episode.status()["phase"] == "idle"
        assert task.game_complete
        assert episode.status()["success"]
        sim.data.time += 0.6
        episode.update(sim.model, sim.data)
        assert resets == [CUP_COUNT]
        assert episode.status()["episode_count"] == 1
        assert len(task.active_cups) == CUP_COUNT
        assert task.score == 0

    def test_ball_table_bounce_is_in_the_calibrated_range(self, sim) -> None:
        _reset(sim, 0)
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


class TestDemonstrator:
    def test_grasp_ik_reaches_the_spawn_rectangle_corners(self, sim) -> None:
        ik = BeerPongIK(sim.model)
        home = np.asarray(ik.arm.home)
        for xy in ((0.22, -0.15), (0.36, 0.15), (0.30, 0.0), (0.23, 0.14), (0.36, -0.14)):
            assert ik.grasp_pose(home, xy) is not None, xy

    def test_scripted_bounce_throw_scores_after_one_table_bounce(self) -> None:
        scene = get_scene("beer_pong_bounce")
        bounce_sim = load_sim(
            scene.scene_xml_path,
            scene,
            REBOT,
            unit="degrees",
            torque_mode="pd",
            rng=np.random.default_rng(0),
            reseed=lambda: None,
            arms=1,
        )
        task = bounce_sim.on_reset
        task.set_table_variant("wood")
        task._table_rng = np.random.default_rng(2)  # noqa: SLF001 - a practice-length table for this throw
        task(bounce_sim.model, bounce_sim.data, np.random.default_rng(0))
        assert task.table_length <= VARIABLE_RACK_SWITCH_LENGTH
        demo = BeerPongDemonstrator(bounce_sim.model, task)
        substeps = round(0.02 / float(bounce_sim.model.opt.timestep))
        demo.begin_throw()
        scoring_state = None
        for _ in range(1000):
            demo.step(bounce_sim.data, 0.02, apply=True)
            for _ in range(substeps):
                mujoco.mj_step(bounce_sim.model, bounce_sim.data)
            state = task.evaluate(bounce_sim.model, bounce_sim.data)
            if state.success:
                scoring_state = state
            if demo.phase == "done":
                break
        assert demo.phase == "done"
        assert demo.outcome == "success", demo.failure
        assert demo.awaiting_throw
        assert task.score == 1
        assert scoring_state is not None
        assert scoring_state.ball_bounces == 1
        assert task.describe()["ball_bounces"] == 0  # the next throw's fresh ball

    def test_scripted_pick_and_throw_scores_a_cup(self, sim) -> None:
        task = _reset(sim, 0)
        demo = BeerPongDemonstrator(sim.model, task)
        substeps = round(0.02 / float(sim.model.opt.timestep))
        demo.begin_throw()
        for _ in range(1000):
            demo.step(sim.data, 0.02, apply=True)
            for _ in range(substeps):
                mujoco.mj_step(sim.model, sim.data)
            task.evaluate(sim.model, sim.data)
            if demo.phase == "done":
                break
        assert demo.phase == "done"
        assert demo.outcome == "success", demo.failure
        assert demo.awaiting_throw
        assert task.score == 1
        assert len(task.active_cups) == CUP_COUNT - task.score
        assert task.last_scored_cup is not None

    def test_studio_episode_preparation_restores_fallen_cups_without_resetting_the_rack(self) -> None:
        robot = MuJoCoRobot("rebot_b601", scene="beer_pong", cameras=[], http_port=0, seed=0, substeps=40)
        robot.connect()
        try:
            book = robot._automation.book
            task = robot._sim.on_reset
            cup = task.active_cups[0]
            body = _tip_cup(robot._sim, cup)
            reset_count = task.reset_count
            positions = task.cup_positions

            episode = book.create(EpisodeRequest())
            for _ in range(200):
                robot.get_observation()
                book.leader_fields()
                if book.get(episode.id).phase == "ready":
                    break
            assert book.get(episode.id).phase == "ready"
            assert task.reset_count == reset_count
            assert task.cup_positions == positions
            assert task.restored_cups == 1
            np.testing.assert_allclose(robot._sim.data.xpos[body][:2], positions[0], atol=1e-5)
            assert float(robot._sim.data.xmat[body].reshape(3, 3)[2, 2]) > 0.99
            book.abort(episode.id)
        finally:
            robot.disconnect()

    def test_studio_beer_pong_resets_to_a_fresh_rack_after_failed_throws(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(conveyor_automation, "BEER_PONG_MAX_RETRIES", 2)
        robot = MuJoCoRobot("rebot_b601", scene="beer_pong", cameras=[], http_port=0, seed=0, substeps=40)
        robot.connect()
        try:
            automation = robot._automation
            book = automation.book
            task = robot._sim.on_reset
            demo = automation._beer_pong_demo
            assert demo is not None

            def miss(data: object, dt: float, *, apply: bool = True) -> np.ndarray:
                demo.phase = "done"
                demo.outcome = "miss"
                demo.failure = None
                demo.awaiting_throw = True
                return demo.target

            monkeypatch.setattr(demo, "step", miss)
            initial_reset_count = task.reset_count

            def run_failed_episode() -> Episode:
                episode = book.create(EpisodeRequest())
                for _ in range(200):
                    robot.get_observation()
                    book.leader_fields()
                    if book.get(episode.id).phase == "ready":
                        break
                assert book.get(episode.id).phase == "ready"
                book.begin(episode.id)
                for _ in range(100):
                    robot.get_observation()
                    book.leader_fields()
                    if book.get(episode.id).phase == "ended":
                        break
                return book.get(episode.id)

            for _ in range(2):
                ended = run_failed_episode()
                assert (ended.phase, ended.outcome) == ("ended", "failure")
                assert "missed" in (ended.reason or "")
                assert task.reset_count == initial_reset_count

            episode = book.create(EpisodeRequest())
            for _ in range(500):
                robot.get_observation()
                book.leader_fields()
                if book.get(episode.id).phase == "ready":
                    break
            assert book.get(episode.id).phase == "ready"
            assert task.reset_count == initial_reset_count + 1
            assert task.score == 0
            assert len(task.active_cups) == CUP_COUNT
            assert automation._beer_pong_failed_throws == 0
            book.abort(episode.id)
        finally:
            robot.disconnect()

    def test_mujoco_robot_autopilot_drive_removes_a_cup(self) -> None:
        robot = MuJoCoRobot("rebot_b601", scene="beer_pong", cameras=[], http_port=0, seed=0, substeps=40)
        robot.connect()
        try:
            robot._automation.set_autopilot("drive")
            status = robot._http_status()
            for _ in range(1000):
                robot.get_observation()
                status = robot._http_status()
                if status["episode"].get("score", 0) >= 1 or status["autopilot"].get("outcome") == "failed":
                    break
            assert status["episode"]["kind"] == "beer_pong"
            assert status["episode"]["score"] >= 1
        finally:
            robot.disconnect()

    def test_autopilot_episode_records_one_throw_and_keeps_the_next_cup_rack(self) -> None:
        robot = MuJoCoRobot("rebot_b601", scene="beer_pong", cameras=[], http_port=0, seed=0, substeps=40)
        robot.connect()
        try:
            book = robot._automation.book
            task = robot._sim.on_reset
            episode = book.create(EpisodeRequest())
            begun = False
            current = episode
            previous_leader = None
            for _ in range(1200):
                leader = robot._automation.leader_snapshot()
                if begun and previous_leader is not None and previous_leader.get("joint_positions") is not None:
                    # Studio reads the leader at 100 Hz and feeds it back as an eased follower
                    # action; beer_pong leader targets bypass that easing and must still score.
                    robot._action_interval = 0.01
                    robot.send_action(np.asarray(previous_leader["joint_positions"], dtype=np.float32))
                previous_leader = leader
                robot.get_observation()
                book.leader_fields()
                current = book.get(episode.id)
                if current.phase == "ready" and not begun:
                    book.begin(episode.id)
                    begun = True
                if current.phase == "ended":
                    break
            assert begun
            assert current.phase == "ended"
            assert current.outcome == "success", current.reason
            assert task.score == 1
            assert len(task.active_cups) == CUP_COUNT - 1
            # The scored cup stays on the table with the ball in it while the episode finishes.
            assert task.has_pending_removal
            scored = task.last_scored_cup
            assert scored is not None
            scored_body = robot._sim.model.body(scored).id
            assert robot._sim.data.xpos[scored_body][2] > -0.1  # noqa: PLR2004 - still at the rack
            reset_count = task.reset_count
            positions = task.cup_positions
            throws_before = task.throws

            # Starting the next episode keeps the remaining rack and just records the next throw.
            next_episode = book.create(EpisodeRequest())
            for _ in range(200):
                robot.get_observation()
                book.leader_fields()
                next = book.get(next_episode.id)
                if next.phase == "ready":
                    break
            assert next.phase == "ready"
            assert task.reset_count == reset_count
            assert task.score == 1
            assert task.cup_positions == positions
            assert not task.has_pending_removal
            removed = CUP_REMOVED_POSITIONS[CUP_BODIES.index(scored)]
            np.testing.assert_allclose(robot._sim.data.xpos[scored_body], removed, atol=1e-5)
            assert task.throws == throws_before + 1
            book.abort(next_episode.id)
        finally:
            robot.disconnect()
