#!/usr/bin/env python3
"""Render six natural-contact demos using the legacy mu=0.08 impulse profile."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import shutil
import sys
from typing import Any

import imageio.v2 as imageio
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_SCRIPT = (
    REPO_ROOT
    / "scripts/render_libero_push_box_play_20demos_2026-07-19_hai-machine.py"
)
DEFAULT_CONFIG = (
    REPO_ROOT
    / "configs/libero_push_box_legacy_impulse_mu0080_6demos_2026-07-20_hai-machine.json"
)


def load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


play = load_module(BASE_SCRIPT, "push_box_legacy_impulse_base_hai_machine")
play.DEFAULT_CONFIG = DEFAULT_CONFIG


def make_writer_2x(path: Path) -> Any:
    path.parent.mkdir(parents=True, exist_ok=True)
    return imageio.get_writer(
        path,
        fps=int(round(float(play.base.FPS) * 2.0)),
        codec="libx264",
        macro_block_size=None,
        ffmpeg_params=["-crf", str(play.base.VIDEO_CRF)],
    )


play.base.make_writer = make_writer_2x
original_speed_factors = play.speed_factors


def speed_factors(
    profile: str,
    steps: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if profile != "legacy_impulse":
        return original_speed_factors(profile, steps, rng)
    count = int(steps)
    if count < 4:
        raise ValueError(f"legacy impulse requires at least 4 steps, got {count}")
    return np.asarray(
        [0.5] + [1.0] * (count - 3) + [0.5, 0.0],
        dtype=np.float64,
    )


play.speed_factors = speed_factors
original_execute_pulse = play.execute_pulse


def execute_pulse(
    recorder: Any,
    direction: np.ndarray,
    line_xy: np.ndarray,
    segment: dict[str, Any],
    rng: np.random.Generator,
    *,
    phase: str,
) -> None:
    if str(segment["profile"]) != "contact_latched_impulse":
        original_execute_pulse(
            recorder,
            direction,
            line_xy,
            segment,
            rng,
            phase=phase,
        )
        return
    recorder.contact_triggered_pulse(
        direction,
        peak=float(segment["peak"]),
        line_xy=line_xy,
        contact_z=float(play.base.CONTACT_Z),
        max_precontact_steps=int(segment.get("max_precontact_steps", 18)),
        hold_after_contact=int(segment.get("hold_after_contact", 3)),
        phase=phase,
    )
    backoff = float(segment.get("backoff_action", 0.10))
    recorder.directional_pulse(
        direction,
        [-backoff, -0.5 * backoff, 0.0],
        line_xy=line_xy,
        contact_z=float(play.base.CONTACT_Z),
        phase=f"{phase}_gentle_clear",
    )


play.execute_pulse = execute_pulse


def main() -> None:
    args = play.parse_args()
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
    play.base.FRICTION_MU = float(scene["friction_mu"])
    play.base.CONTROLLER_SCALE = float(scene["controller_scale"])
    play.base.CONTACT_Z = float(scene["contact_z_m"])

    bddl_file = play.base.write_geometry_bddl(
        repo_root=REPO_ROOT,
        bddl_dir=output / "bddl",
        geometry_id="push_box_legacy_impulse_mu0080_hidden_2026-07-20_hai-machine",
        init_xy=play.base.INIT_XY,
        target_xy=play.base.TARGET_XY,
        init_half_size=0.002,
        target_radius=0.025,
        target_rgba=(0.0, 0.8, 0.2, 0.0),
    )
    case = play.base.build_demo_case(bddl_file)
    episodes = list(config["episodes"])
    combined_path = output / "videos/00_all_legacy_impulse_mu0080_6demos.mp4"
    combined_writer = play.base.make_writer(combined_path)
    manifest: list[dict[str, Any]] = []
    try:
        for demo_index, episode_spec in enumerate(episodes, start=1):
            name = str(episode_spec["name"])
            description = str(episode_spec["description"])
            card = play.base.title_card(name, description)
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
                contact_steps = int(sum(row["robot_box_contact_steps"] for row in results))
                box_travel_m = float(sum(row["box_displacement_m"] for row in results))
                push_rows = [
                    item for item in recorder.rows if "_push" in str(item["phase"])
                ]
                max_box_speed_mps = max(
                    (
                        float(np.linalg.norm(item["observation_tp1"]["box_qvel"][:2]))
                        for item in push_rows
                    ),
                    default=0.0,
                )
                max_eef_speed_mps = max(
                    (
                        float(np.linalg.norm(item["realized_eef_velocity_mps"][:2]))
                        for item in push_rows
                    ),
                    default=0.0,
                )
                row = {
                    "demo_index": demo_index,
                    "name": name,
                    "description": description,
                    "friction_mu": float(scene["friction_mu"]),
                    "profile_rule": config["impulse_recipe"]["profile_rule"],
                    "video": str(video_path),
                    "contact_steps": contact_steps,
                    "box_travel_m": box_travel_m,
                    "max_box_speed_mps": max_box_speed_mps,
                    "max_eef_speed_mps": max_eef_speed_mps,
                    "segments": results,
                }
                play.write_json(trajectory_path, row)
                manifest.append(row)
                print(
                    f"[{demo_index:02d}/{len(episodes):02d}] {name} "
                    f"box={box_travel_m * 100.0:.1f}cm contact={contact_steps} "
                    f"v_box={max_box_speed_mps:.2f}m/s v_eef={max_eef_speed_mps:.2f}m/s"
                )
            finally:
                writer.close()
                env.close()
    finally:
        combined_writer.close()

    play.write_json(
        output / "manifest.json",
        {
            "config": config,
            "episodes": manifest,
            "combined_video": str(combined_path),
        },
    )
    shutil.copy2(config_path, output / config_path.name)
    print(f"output={output}")
    print(f"combined_video={combined_path}")


if __name__ == "__main__":
    main()
