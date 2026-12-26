#!/usr/bin/env python3
"""Render a three-friction, three-strength impulse calibration matrix."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import sys
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
IMPULSE_SCRIPT = (
    REPO_ROOT
    / "scripts/render_libero_push_box_legacy_impulse_mu0080_6demos_2026-07-20_hai-machine.py"
)
DEFAULT_CONFIG = (
    REPO_ROOT
    / "configs/libero_push_box_impulse_3friction_3strength_9demos_2026-07-20_hai-machine.json"
)


def load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


impulse = load_module(IMPULSE_SCRIPT, "push_box_impulse_matrix_base_hai_machine")
play = impulse.play


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    output = (
        args.output.resolve()
        if args.output is not None
        else play.resolve_repo_path(config["output"]).resolve()
    )
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output exists; pass --overwrite to replace it: {output}")
        shutil.rmtree(output)
    (output / "videos").mkdir(parents=True, exist_ok=True)
    (output / "trajectories").mkdir(parents=True, exist_ok=True)

    scene = config["scene"]
    play.base.FPS = int(scene["fps"])
    play.base.CAMERA_RESOLUTION = int(scene["camera_resolution"])
    play.base.VIDEO_CRF = int(scene["video_crf"])
    play.base.CONTROLLER_SCALE = float(scene["controller_scale"])
    play.base.CONTACT_Z = float(scene["contact_z_m"])

    bddl_file = play.base.write_geometry_bddl(
        repo_root=REPO_ROOT,
        bddl_dir=output / "bddl",
        geometry_id="push_box_impulse_3friction_3strength_hidden_2026-07-20_hai-machine",
        init_xy=play.base.INIT_XY,
        target_xy=play.base.TARGET_XY,
        init_half_size=0.002,
        target_radius=0.025,
        target_rgba=(0.0, 0.8, 0.2, 0.0),
    )

    episodes = list(config["episodes"])
    combined_path = output / "videos/00_all_impulse_3friction_3strength_9demos.mp4"
    combined_writer = play.base.make_writer(combined_path)
    manifest: list[dict[str, Any]] = []
    try:
        for demo_index, episode_spec in enumerate(episodes, start=1):
            mu = float(episode_spec["friction_mu"])
            play.base.FRICTION_MU = mu
            case = play.base.build_demo_case(bddl_file)
            name = str(episode_spec["name"])
            description = str(episode_spec["description"])
            card = play.base.title_card(name, f"mu={mu:.3f} | {description}")
            for _ in range(int(play.base.FPS)):
                combined_writer.append_data(card)
            video_path = output / "videos" / f"{demo_index:02d}_{name}.mp4"
            trajectory_path = output / "trajectories" / f"{demo_index:02d}_{name}.json"
            env = play.base.LiberoPushBoxEnv(
                case,
                repo_root=REPO_ROOT,
                seed=int(config["seed"]) + demo_index,
            )
            writer = play.base.make_writer(video_path)
            try:
                recorder = play.base.DemoRecorder(
                    env=env,
                    demo_name=name,
                    description=description,
                    writer=writer,
                    combined_writer=combined_writer,
                )
                rng = np.random.default_rng(int(config["seed"]) + demo_index * 1009)
                results = play.run_episode(
                    recorder,
                    episode_spec,
                    config["planner"],
                    rng,
                )
                push_rows = [row for row in recorder.rows if "_push" in str(row["phase"])]
                contact_steps = int(sum(bool(row["observation_tp1"]["robot_box_contact"]) for row in push_rows))
                box_travel_m = float(sum(row["box_displacement_m"] for row in results))
                max_box_speed_mps = max(
                    (float(np.linalg.norm(row["observation_tp1"]["box_qvel"][:2])) for row in push_rows),
                    default=0.0,
                )
                max_eef_speed_mps = max(
                    (float(np.linalg.norm(row["realized_eef_velocity_mps"][:2])) for row in push_rows),
                    default=0.0,
                )
                result = {
                    "demo_index": demo_index,
                    "name": name,
                    "friction_mu": mu,
                    "strength": episode_spec["strength"],
                    "contact_steps_during_push": contact_steps,
                    "box_travel_m": box_travel_m,
                    "max_box_speed_mps": max_box_speed_mps,
                    "max_eef_speed_mps": max_eef_speed_mps,
                    "segments": results,
                    "video": str(video_path),
                }
                play.write_json(trajectory_path, result)
                manifest.append(result)
                print(
                    f"[{demo_index:02d}/{len(episodes):02d}] mu={mu:.3f} "
                    f"{episode_spec['strength']} box={box_travel_m * 100.0:.1f}cm "
                    f"contact={contact_steps} v_box={max_box_speed_mps:.2f}m/s "
                    f"v_eef={max_eef_speed_mps:.2f}m/s",
                    flush=True,
                )
            finally:
                writer.close()
                env.close()
    finally:
        combined_writer.close()

    play.write_json(
        output / "manifest.json",
        {"config": config, "episodes": manifest, "combined_video": str(combined_path)},
    )
    shutil.copy2(config_path, output / config_path.name)
    print(f"output={output}")
    print(f"combined_video={combined_path}")


if __name__ == "__main__":
    main()
