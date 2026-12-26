#!/usr/bin/env python3
"""Render 20 state-aware play-style LIBERO push-box videos.

This is a video-only pilot. It deliberately does not create a LeRobot dataset.
All robot-object contacts remain native MuJoCo contacts; no contact-triggered
collision disabling, velocity injection, or object-state override is used.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import math
from pathlib import Path
import shutil
import sys
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
LIBERO_REPO = REPO_ROOT.parent / "LIBERO"
for path in (REPO_ROOT, SCRIPTS_DIR, LIBERO_REPO):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

BASE_DEMO_SCRIPT = (
    SCRIPTS_DIR
    / "render_libero_action_world_model_diverse_demos_2026-07-15_hai-machine.py"
)
DEFAULT_CONFIG = (
    REPO_ROOT
    / "configs/libero_push_box_play_20demos_2026-07-19_hai-machine.json"
)


def load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


base = load_module(BASE_DEMO_SCRIPT, "push_box_play_base_demo_hai_machine")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resolve_repo_path(path: str | Path) -> Path:
    result = Path(path)
    return result if result.is_absolute() else REPO_ROOT / result


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(base.to_jsonable(value), indent=2), encoding="utf-8")


def yaw_from_wxyz(quat: np.ndarray) -> float:
    w, x, y, z = np.asarray(quat, dtype=np.float64)
    return float(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def direction_from_angle(angle_deg: float) -> np.ndarray:
    angle = math.radians(float(angle_deg))
    return np.asarray([math.cos(angle), math.sin(angle)], dtype=np.float64)


def effective_direction(
    requested: np.ndarray,
    box_xy: np.ndarray,
    expected_travel_m: float,
    planner: dict[str, Any],
) -> np.ndarray:
    """Keep play on the visible table while preserving direction when feasible."""
    direction = base.normalized(requested)
    predicted = np.asarray(box_xy, dtype=np.float64) + direction * float(expected_travel_m)
    x_lo, x_hi = (float(value) for value in planner["safe_box_x_m"])
    y_lo, y_hi = (float(value) for value in planner["safe_box_y_m"])
    if predicted[0] < x_lo:
        direction[0] = abs(direction[0])
    elif predicted[0] > x_hi:
        direction[0] = -abs(direction[0])
    if predicted[1] < y_lo:
        direction[1] = abs(direction[1])
    elif predicted[1] > y_hi:
        direction[1] = -abs(direction[1])
    return base.normalized(direction)


def speed_factors(
    profile: str,
    steps: int,
    rng: np.random.Generator,
) -> np.ndarray:
    count = max(6, int(steps))
    t = (np.arange(count, dtype=np.float64) + 0.5) / float(count)
    if profile == "trapezoid":
        factors = np.ones(count, dtype=np.float64)
        ramp = max(2, min(4, count // 4))
        factors[:ramp] = np.linspace(0.30, 1.0, ramp)
        factors[-ramp:] = np.linspace(1.0, 0.30, ramp)
    elif profile == "sine_bell":
        factors = np.sin(np.pi * t)
    elif profile == "sudden_accel":
        factors = np.ones(count, dtype=np.float64)
        factors[0] = 0.50
        factors[-2:] = [0.70, 0.30]
    elif profile == "fast_slow_fast":
        factors = np.ones(count, dtype=np.float64)
        one_third = max(2, count // 3)
        factors[one_third : 2 * one_third] = 0.42
        factors[-2:] = [0.65, 0.30]
    elif profile == "periodic":
        phase = float(rng.uniform(-math.pi, math.pi))
        factors = 0.68 + 0.32 * np.sin(4.0 * np.pi * t + phase)
        factors[0] = min(factors[0], 0.55)
        factors[-1] = 0.30
    elif profile == "filtered_random":
        raw = rng.uniform(0.25, 1.0, count + 8)
        kernel = np.asarray([1.0, 2.0, 3.0, 2.0, 1.0], dtype=np.float64)
        kernel /= np.sum(kernel)
        factors = np.convolve(raw, kernel, mode="valid")[:count]
        factors -= float(np.min(factors))
        peak_to_peak = float(np.max(factors))
        factors = 0.35 + 0.65 * factors / max(peak_to_peak, 1e-9)
        factors[0] = min(factors[0], 0.55)
        factors[-1] = 0.30
    else:
        raise ValueError(f"Unknown speed profile: {profile}")
    return np.clip(factors, 0.0, 1.0)


def profile_progress(
    profile: str,
    steps: int,
    rng: np.random.Generator,
) -> np.ndarray:
    factors = speed_factors(profile, steps, rng)
    cumulative = np.cumsum(np.maximum(factors, 1e-4))
    return cumulative / cumulative[-1]


def box_pose(recorder: Any) -> tuple[np.ndarray, float]:
    xyz, quat = recorder.env.box_pose()
    return np.asarray(xyz, dtype=np.float64), yaw_from_wxyz(quat)


def approach_current_box(
    recorder: Any,
    direction: np.ndarray,
    segment: dict[str, Any],
    planner: dict[str, Any],
    *,
    phase: str,
) -> tuple[np.ndarray, np.ndarray]:
    box_xyz, _ = box_pose(recorder)
    lateral = np.asarray([-direction[1], direction[0]], dtype=np.float64)
    offset = float(segment.get("approach_offset_m", 0.15))
    lateral_offset = float(segment.get("lateral_offset_m", 0.0))
    behind_xy = box_xyz[:2] - direction * offset + lateral * lateral_offset
    behind_xy[0] = float(np.clip(behind_xy[0], *planner["eef_x_m"]))
    behind_xy[1] = float(np.clip(behind_xy[1], *planner["eef_y_m"]))
    approach_z = float(planner["approach_z_m"])
    contact_z = float(base.CONTACT_Z)
    recorder.move_to(
        (float(behind_xy[0]), float(behind_xy[1]), approach_z),
        steps=int(planner["approach_steps"]),
        gripper=1.0,
        phase=f"{phase}_approach_above",
        gain=3.6,
        max_action=0.22,
    )
    recorder.move_to(
        (float(behind_xy[0]), float(behind_xy[1]), contact_z),
        steps=int(planner["descend_steps"]),
        gripper=1.0,
        phase=f"{phase}_descend",
        gain=3.5,
        max_action=0.15,
    )
    line_xy = box_xyz[:2] + lateral * lateral_offset
    return behind_xy, line_xy


def execute_pulse(
    recorder: Any,
    direction: np.ndarray,
    line_xy: np.ndarray,
    segment: dict[str, Any],
    rng: np.random.Generator,
    *,
    phase: str,
) -> None:
    factors = speed_factors(str(segment["profile"]), int(segment["steps"]), rng)
    amplitudes = (float(segment["peak"]) * factors).tolist()
    amplitudes.append(0.0)
    recorder.directional_pulse(
        direction,
        amplitudes,
        line_xy=line_xy,
        contact_z=float(base.CONTACT_Z),
        phase=phase,
    )


def execute_path(
    recorder: Any,
    direction: np.ndarray,
    segment: dict[str, Any],
    rng: np.random.Generator,
    *,
    phase: str,
) -> None:
    start = np.asarray(recorder.obs["robot0_eef_pos"], dtype=np.float64)
    lateral = np.asarray([-direction[1], direction[0]], dtype=np.float64)
    progress = profile_progress(str(segment["profile"]), int(segment["steps"]), rng)
    distance = float(segment["distance_m"])
    curvature = float(segment.get("curve_m", 0.0))
    points: list[np.ndarray] = []
    for value in progress:
        target = start.copy()
        target[:2] += direction * distance * float(value)
        target[:2] += lateral * curvature * math.sin(math.pi * float(value))
        target[2] = float(base.CONTACT_Z)
        points.append(target)
    gain = float(segment.get("gain", 3.0))
    max_action = float(segment.get("max_action", 0.11))
    for target in points:
        eef = np.asarray(recorder.obs["robot0_eef_pos"], dtype=np.float64)
        action = np.zeros(7, dtype=np.float64)
        action[:3] = np.clip(gain * (target - eef), -max_action, max_action)
        action[-1] = 1.0
        recorder.step(action, phase)
    recorder.directional_pulse(
        direction,
        [0.0],
        line_xy=np.asarray(points[-1])[:2],
        contact_z=float(base.CONTACT_Z),
        phase=f"{phase}_brake",
    )


def lift_clear(recorder: Any, planner: dict[str, Any], *, phase: str) -> None:
    eef = np.asarray(recorder.obs["robot0_eef_pos"], dtype=np.float64)
    recorder.move_to(
        (float(eef[0]), float(eef[1]), float(planner["approach_z_m"])),
        steps=int(planner["lift_steps"]),
        gripper=1.0,
        phase=phase,
        gain=3.5,
        max_action=0.18,
    )


def run_segment(
    recorder: Any,
    segment: dict[str, Any],
    planner: dict[str, Any],
    rng: np.random.Generator,
    segment_index: int,
) -> dict[str, Any]:
    requested_angle = float(segment["angle_deg"])
    requested_direction = direction_from_angle(requested_angle)
    before_xyz, before_yaw = box_pose(recorder)
    direction = effective_direction(
        requested_direction,
        before_xyz[:2],
        float(segment.get("expected_box_travel_m", 0.10)),
        planner,
    )
    effective_angle = math.degrees(math.atan2(float(direction[1]), float(direction[0])))
    phase = f"segment_{segment_index:02d}_{segment['kind']}_{segment['profile']}"
    row_start = len(recorder.rows)
    behind_xy, line_xy = approach_current_box(
        recorder,
        direction,
        segment,
        planner,
        phase=phase,
    )
    if segment["kind"] == "pulse":
        execute_pulse(recorder, direction, line_xy, segment, rng, phase=f"{phase}_push")
    elif segment["kind"] == "path":
        execute_path(recorder, direction, segment, rng, phase=f"{phase}_push")
    else:
        raise ValueError(f"Unknown segment kind: {segment['kind']}")
    recorder.hold(
        int(planner["inter_segment_settle_steps"]),
        gripper=1.0,
        phase=f"{phase}_observe_motion",
    )
    after_xyz, after_yaw = box_pose(recorder)
    segment_rows = recorder.rows[row_start:]
    yaw_change = math.atan2(
        math.sin(after_yaw - before_yaw),
        math.cos(after_yaw - before_yaw),
    )
    return {
        "segment_index": int(segment_index),
        "spec": segment,
        "requested_angle_deg": requested_angle,
        "effective_angle_deg": float(effective_angle),
        "effective_direction_xy": direction,
        "approach_behind_xy_m": behind_xy,
        "line_xy_m": line_xy,
        "box_before_xyz_m": before_xyz,
        "box_after_xyz_m": after_xyz,
        "box_displacement_m": float(np.linalg.norm(after_xyz[:2] - before_xyz[:2])),
        "box_yaw_change_rad": float(yaw_change),
        "robot_box_contact_steps": int(
            sum(bool(row["observation_tp1"]["robot_box_contact"]) for row in segment_rows)
        ),
        "transition_count": len(segment_rows),
    }


def run_episode(
    recorder: Any,
    episode_spec: dict[str, Any],
    planner: dict[str, Any],
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    recorder.hold(
        int(planner["initial_hold_steps"]),
        gripper=1.0,
        phase="initial_observation",
    )
    results: list[dict[str, Any]] = []
    for segment_index, segment in enumerate(episode_spec["segments"]):
        results.append(
            run_segment(recorder, segment, planner, rng, segment_index)
        )
        lift_clear(
            recorder,
            planner,
            phase=f"segment_{segment_index:02d}_lift_and_reposition",
        )
    recorder.hold(
        int(planner["final_hold_steps"]),
        gripper=1.0,
        phase="final_settle",
    )
    return results


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    output = (
        args.output.resolve()
        if args.output is not None
        else resolve_repo_path(config["output"]).resolve()
    )
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output exists; pass --overwrite to replace it: {output}")
        shutil.rmtree(output)
    (output / "videos").mkdir(parents=True, exist_ok=True)
    (output / "trajectories").mkdir(parents=True, exist_ok=True)

    scene = config["scene"]
    base.FPS = int(scene["fps"])
    base.CAMERA_RESOLUTION = int(scene["camera_resolution"])
    base.VIDEO_CRF = int(scene["video_crf"])
    base.FRICTION_MU = float(scene["friction_mu"])
    base.CONTROLLER_SCALE = float(scene["controller_scale"])
    base.CONTACT_Z = float(scene["contact_z_m"])

    episodes = list(config["episodes"])
    if len(episodes) != 20:
        raise RuntimeError(f"Expected exactly 20 demo specs, got {len(episodes)}")

    bddl_file = base.write_geometry_bddl(
        repo_root=REPO_ROOT,
        bddl_dir=output / "bddl",
        geometry_id="push_box_play_20demos_mu0100_hidden_2026-07-19_hai-machine",
        init_xy=base.INIT_XY,
        target_xy=base.TARGET_XY,
        init_half_size=0.002,
        target_radius=0.025,
        target_rgba=(0.0, 0.8, 0.2, 0.0),
    )
    case = base.build_demo_case(bddl_file)
    combined_path = output / "videos/00_all_push_box_play_20demos.mp4"
    combined_writer = base.make_writer(combined_path)
    manifest_rows: list[dict[str, Any]] = []
    try:
        for demo_index, episode_spec in enumerate(episodes, start=1):
            name = str(episode_spec["name"])
            description = str(episode_spec["description"])
            card = base.title_card(name, description)
            for _ in range(int(base.FPS)):
                combined_writer.append_data(card)
            video_path = output / "videos" / f"{demo_index:02d}_{name}.mp4"
            trajectory_path = output / "trajectories" / f"{demo_index:02d}_{name}.json"
            env = base.LiberoPushBoxEnv(
                case,
                repo_root=REPO_ROOT,
                seed=int(config["seed"]) + demo_index,
            )
            writer = base.make_writer(video_path)
            try:
                recorder = base.DemoRecorder(
                    env=env,
                    demo_name=name,
                    description=description,
                    writer=writer,
                    combined_writer=combined_writer,
                )
                rng = np.random.default_rng(int(config["seed"]) + demo_index * 1009)
                segment_results = run_episode(
                    recorder,
                    episode_spec,
                    config["planner"],
                    rng,
                )
                recorder.terminal_frames()
                summary = recorder.summary()
                trajectory = {
                    "demo_index": int(demo_index),
                    "demo_name": name,
                    "description": description,
                    "artifact_type": config["artifact_type"],
                    "config": str(config_path),
                    "friction_mu": float(scene["friction_mu"]),
                    "fps": int(scene["fps"]),
                    "camera_resolution_per_view": int(scene["camera_resolution"]),
                    "collision_policy": scene["physics_collision_policy"],
                    "event_triggered_collision_override": False,
                    "episode_spec": episode_spec,
                    "segment_results": segment_results,
                    "summary": summary,
                    "transitions": recorder.rows,
                }
                write_json(trajectory_path, trajectory)
                manifest_row = {
                    **summary,
                    "demo_index": int(demo_index),
                    "video": str(video_path),
                    "trajectory": str(trajectory_path),
                    "segment_results": segment_results,
                }
                manifest_rows.append(manifest_row)
                print(
                    f"[{demo_index:02d}/20] {name} "
                    f"box={summary['final_box_displacement_m'] * 100.0:.1f}cm "
                    f"contact={summary['robot_box_contact_steps']} "
                    f"frames={summary['video_frame_count']}",
                    flush=True,
                )
            finally:
                writer.close()
                env.close()
    finally:
        combined_writer.close()

    manifest = {
        "created_at": dt.datetime.now().isoformat(),
        "name": config["name"],
        "artifact_type": config["artifact_type"],
        "purpose": "Inspect state-aware play-style push-box interactions before dataset collection.",
        "output_root": str(output),
        "config": str(config_path),
        "combined_video": str(combined_path),
        "demo_count": len(manifest_rows),
        "scene": scene,
        "planner": config["planner"],
        "speed_profile_families": config["speed_profile_families"],
        "collision_guarantee": "Every action is passed to env.step; contacts are never disabled and object state is never injected.",
        "episodes": manifest_rows,
    }
    write_json(output / "manifest.json", manifest)
    write_json(
        output / "summary.json",
        {
            "demo_count": len(manifest_rows),
            "combined_video": str(combined_path),
            "individual_videos": [row["video"] for row in manifest_rows],
            "friction_mu": float(scene["friction_mu"]),
            "total_video_frames": int(sum(row["video_frame_count"] for row in manifest_rows)),
            "total_contact_steps": int(sum(row["robot_box_contact_steps"] for row in manifest_rows)),
        },
    )
    print(f"output={output}", flush=True)
    print(f"combined_video={combined_path}", flush=True)


if __name__ == "__main__":
    main()
