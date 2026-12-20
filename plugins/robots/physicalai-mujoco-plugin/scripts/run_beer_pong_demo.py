#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Run the scripted beer-pong pick-and-throw demonstrator headless.

Examples (from the package directory):

    uv run python scripts/run_beer_pong_demo.py --episodes 10
    uv run python scripts/run_beer_pong_demo.py --episodes 20 --seed 7 --video /tmp/beer_pong.mp4
"""

# ruff: noqa: INP001

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np

from physicalai_mujoco_plugin.beer_pong import BeerPongTask
from physicalai_mujoco_plugin.beer_pong_demo import BeerPongDemonstrator
from physicalai_mujoco_plugin.compose import compose_scene
from physicalai_mujoco_plugin.profiles.registry import get_profile
from physicalai_mujoco_plugin.scene_registry import get_reset_fn, get_scene
from physicalai_mujoco_plugin.sim import robot_roots

CONTROL_DT = 0.02
"""50 Hz control, matching the plugin's default owner loop."""


def _build(seed: int, scene_id: str = "beer_pong") -> tuple[object, object, BeerPongTask, np.random.Generator]:
    profile = get_profile("rebot_b601")
    scene = get_scene(scene_id)
    composed = compose_scene(scene.scene_xml_path, profile, scene_layout=scene.layout_for(profile, 1, "shoulder"))
    model = composed.model
    data = mujoco.MjData(model)
    reset = get_reset_fn(scene_id, profile, 1, robot_roots(model, composed.robots))
    if reset is None or not isinstance(reset, BeerPongTask):
        msg = f"{scene_id} has no BeerPongTask reset"
        raise RuntimeError(msg)
    rng = np.random.default_rng(seed)
    reset(model, data, rng)
    mujoco.mj_forward(model, data)
    return model, data, reset, rng


def run(
    episodes: int,
    seed: int,
    video: Path | None = None,
    fps: int = 30,
    max_episode_s: float = 180.0,
    scene_id: str = "beer_pong",
) -> Counter[str]:
    """Run *episodes* episodes and return the outcome counts."""
    model, data, task, rng = _build(seed, scene_id)
    demo = BeerPongDemonstrator(model, task)
    substeps = max(1, round(CONTROL_DT / float(model.opt.timestep)))

    renderer = None
    writer = None
    frame_every = max(1, round(1.0 / (fps * CONTROL_DT)))
    if video is not None:
        import cv2  # noqa: PLC0415

        renderer = mujoco.Renderer(model, 480, 640)
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter.fourcc(*"mp4v"), fps, (640, 480))

    outcomes: Counter[str] = Counter()
    completed = 0
    tick = 0
    while completed < episodes:
        demo.begin_throw()
        game_ticks = 0
        while True:
            demo.step(data, CONTROL_DT, apply=True)
            for _ in range(substeps):
                mujoco.mj_step(model, data)
            task.evaluate(model, data)
            game_ticks += 1
            tick += 1
            if writer is not None and renderer is not None and tick % frame_every == 0:
                renderer.update_scene(data, camera="overview")
                writer.write(cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR))
            if demo.phase == "done":
                if task.game_complete:
                    outcome = demo.outcome or "unknown"
                    outcomes[outcome] += 1
                    completed += 1
                    print(
                        f"game {completed}: {outcome} cups={task.score}/10 throws={task.throws}"
                        f" failure={demo.failure} time={data.time:.2f}s"
                    )
                    if completed < episodes:
                        demo.reset()
                        task(model, data, rng)
                        mujoco.mj_forward(model, data)
                    break
                if demo.outcome == "failed":
                    outcomes["failed"] += 1
                    completed += 1
                    print(
                        f"game {completed}: failed cups={task.score}/10 throws={task.throws}"
                        f" failure={demo.failure} time={data.time:.2f}s"
                    )
                    if completed < episodes:
                        demo.reset()
                        task(model, data, rng)
                        mujoco.mj_forward(model, data)
                    break
                demo.begin_throw()
            if game_ticks * CONTROL_DT > max_episode_s:
                outcomes["timeout"] += 1
                completed += 1
                print(f"game {completed}: timeout score={task.score}/10 throws={task.throws}")
                if completed < episodes:
                    demo.reset()
                    task(model, data, rng)
                    mujoco.mj_forward(model, data)
                break

    if writer is not None:
        writer.release()
    if renderer is not None:
        renderer.close()
    return outcomes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--scene",
        choices=("beer_pong", "beer_pong_bounce", "beer_pong_large", "beer_pong_variable"),
        default="beer_pong",
    )
    parser.add_argument("--video", type=Path)
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()
    outcomes = run(args.episodes, args.seed, video=args.video, fps=args.fps, scene_id=args.scene)
    total = sum(outcomes.values())
    print("outcomes:", dict(outcomes), f"success rate {outcomes['success']}/{total}")


if __name__ == "__main__":
    main()
