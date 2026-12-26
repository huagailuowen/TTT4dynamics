#!/usr/bin/env python3
"""Render diverse play previews varying only final-three joints and gripper."""

from __future__ import annotations

import argparse
import importlib.util
import json
from dataclasses import asdict
from pathlib import Path
import shutil
import sys
from typing import Any

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw


REPO_ROOT = Path(__file__).resolve().parents[1]
PNP_SCRIPT = REPO_ROOT / "scripts/render_libero_static_two_plate_last3_joint_gripper_pairs_2026-08-08_hai-machine.py"
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "output/various_machine_dynamics/"
    "last3_joint_gripper_play_pairs_2026-08-08_hai-machine"
)
FPS = 20
RESOLUTION = 224
PLAY_SEED = 20260808


def load_preview_module() -> Any:
    spec = importlib.util.spec_from_file_location("machine_tolerance_preview", PNP_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {PNP_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


preview = load_preview_module()


PLAY_PROFILES = (
    preview.MachineProfile(
        "w01_joint5_only",
        (4,),
        (20.0,),
        (0.78,),
        1.0,
        "Only joint index 4 differs.",
    ),
    preview.MachineProfile(
        "w02_joint6_joint7",
        (5, 6),
        (-20.0, 25.0),
        (0.80, 1.20),
        1.0,
        "Only the final two joints differ.",
    ),
    preview.MachineProfile(
        "w03_last3_mixed",
        (4, 5, 6),
        (15.0, -25.0, 30.0),
        (0.80, 1.20, 0.85),
        1.0,
        "All final three joints differ.",
    ),
    preview.MachineProfile(
        "w04_sticky_gripper_only",
        (),
        (),
        (),
        0.5,
        "Only absolute gripper closure is scaled by 0.5.",
    ),
    preview.MachineProfile(
        "w05_last3_plus_sticky",
        (4, 5, 6),
        (-20.0, 30.0, -25.0),
        (1.20, 0.80, 1.15),
        0.5,
        "All final three joints and absolute gripper closure differ.",
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def play_target(
    phase: str, index: int, count: int
) -> tuple[np.ndarray, np.ndarray, float]:
    center = np.asarray([-0.08, 0.0, 1.12], dtype=np.float64)
    t = index / max(count - 1, 1)
    theta = 2.0 * np.pi * t
    rotation = np.zeros(3, dtype=np.float64)
    if phase == "move_to_center":
        return center, rotation, -1.0
    if phase == "joint5_sweep":
        target = center + np.asarray([0.025 * np.sin(theta), 0.035 * np.sin(2.0 * theta), 0.0])
        rotation = np.asarray([0.28 * np.sin(theta), 0.06 * np.sin(2.0 * theta), 0.0])
        return target, rotation, -1.0
    if phase == "joint6_joint7_lissajous":
        target = center + np.asarray(
            [0.035 * np.sin(theta), 0.055 * np.sin(2.0 * theta), 0.018 * (1.0 - np.cos(theta))]
        )
        rotation = np.asarray([0.08 * np.sin(theta), 0.24 * np.sin(theta), 0.25 * np.sin(2.0 * theta)])
        return target, rotation, -1.0
    if phase == "small_xyz_orbit":
        target = center + np.asarray(
            [0.065 * np.sin(theta), 0.085 * np.sin(2.0 * theta), 0.035 * (1.0 - np.cos(theta))]
        )
        rotation = np.asarray([0.12 * np.sin(theta), 0.10 * np.sin(2.0 * theta), 0.14 * np.cos(theta)])
        return target, rotation, -1.0
    if phase == "smooth_random_wrist":
        target = center + np.asarray(
            [
                0.060 * np.sin(theta) + 0.025 * np.sin(2.3 * theta),
                0.125 * np.sin(0.73 * theta) + 0.045 * np.sin(2.1 * theta),
                0.035 * np.sin(0.61 * theta) + 0.015 * np.sin(1.7 * theta),
            ]
        )
        rotation = np.asarray(
            [0.16 * np.sin(0.8 * theta), 0.13 * np.sin(1.3 * theta), 0.18 * np.sin(theta)]
        )
        return target, rotation, -1.0
    if phase == "absolute_gripper_sweep":
        if index < 10:
            gripper = -1.0
        elif index < 26:
            gripper = 0.0
        elif index < 38:
            gripper = -1.0
        elif index < 54:
            gripper = 1.0
        else:
            gripper = -1.0
        return center, rotation, gripper
    raise ValueError(phase)


PLAY_PHASES = (
    ("move_to_center", 20),
    ("joint5_sweep", 60),
    ("joint6_joint7_lissajous", 72),
    ("small_xyz_orbit", 72),
    ("smooth_random_wrist", 90),
    ("absolute_gripper_sweep", 68),
)


def generate_reference() -> dict[str, Any]:
    nominal = preview.MachineProfile("nominal_play", (), (), (), 1.0, "Nominal machine")
    machine = preview.MachineEnv(nominal, PLAY_SEED)
    storage: dict[str, list[Any]] = {
        "actions": [],
        "phases": [],
        "frames": [],
        "qpos": [],
        "eef": [],
        "targets": [],
    }
    try:
        for phase, count in PLAY_PHASES:
            for index in range(count):
                target, rotation, gripper = play_target(phase, index, count)
                action = preview.cart_action(
                    machine.obs,
                    target,
                    gripper,
                    gain=10.0,
                    max_action=0.70,
                )
                action[3:6] = rotation
                agent, _ = preview.frame_images(machine.obs)
                storage["frames"].append(agent)
                storage["qpos"].append(machine.arm_qpos())
                storage["eef"].append(preview.eef_position(machine.obs))
                storage["targets"].append(target)
                storage["actions"].append(action.copy())
                storage["phases"].append(phase)
                machine.step(action)
    finally:
        machine.close()
    return {
        "actions": np.asarray(storage["actions"], dtype=np.float32),
        "phases": list(storage["phases"]),
        "frames": storage["frames"],
        "qpos": np.asarray(storage["qpos"], dtype=np.float32),
        "eef": np.asarray(storage["eef"], dtype=np.float32),
        "targets": np.asarray(storage["targets"], dtype=np.float32),
    }


def run_altered(profile: Any, actions: np.ndarray) -> dict[str, Any]:
    machine = preview.MachineEnv(profile, PLAY_SEED)
    frames: list[np.ndarray] = []
    qpos: list[np.ndarray] = []
    eef: list[np.ndarray] = []
    try:
        for action in actions:
            agent, _ = preview.frame_images(machine.obs)
            frames.append(agent)
            qpos.append(machine.arm_qpos())
            eef.append(preview.eef_position(machine.obs))
            machine.step(action)
    finally:
        machine.close()
    return {
        "frames": frames,
        "qpos": np.asarray(qpos, dtype=np.float32),
        "eef": np.asarray(eef, dtype=np.float32),
    }


def labeled(frame: np.ndarray, title: str, phase: str) -> np.ndarray:
    image = Image.new("RGB", (RESOLUTION, RESOLUTION + 32), (18, 18, 18))
    image.paste(Image.fromarray(frame), (0, 32))
    draw = ImageDraw.Draw(image)
    draw.text((7, 6), title, fill=(235, 235, 235))
    draw.text((7, 18), phase, fill=(100, 205, 255))
    return np.asarray(image, dtype=np.uint8)


def write_pair_video(
    path: Path,
    reference_frames: list[np.ndarray],
    altered_frames: list[np.ndarray],
    phases: list[str],
) -> None:
    writer = imageio.get_writer(
        path,
        fps=FPS,
        codec="libx264",
        pixelformat="yuv420p",
        ffmpeg_params=["-crf", "18", "-preset", "medium"],
    )
    try:
        for reference, altered, phase in zip(reference_frames, altered_frames, phases):
            pair = np.concatenate(
                [labeled(reference, "NOMINAL MACHINE", phase), labeled(altered, "ALTERED MACHINE", phase)],
                axis=1,
            )
            writer.append_data(pair)
    finally:
        writer.close()


def main() -> None:
    args = parse_args()
    output = args.output.resolve()
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(output)
        shutil.rmtree(output)
    output.mkdir(parents=True)

    reference = generate_reference()
    np.save(output / "shared_published_actions.npy", reference["actions"])
    manifest: dict[str, Any] = {
        "date": "2026-08-08",
        "machine": "hai-machine",
        "task": "focused final-three-joint and absolute-gripper play",
        "comparison": "Identical published actions on nominal and altered machines.",
        "scope_constraint": (
            "Only joint indices 4, 5, 6 and absolute gripper closure vary; "
            "joint indices 0 through 3 remain nominal."
        ),
        "fps": FPS,
        "resolution_per_view": RESOLUTION,
        "frames": len(reference["phases"]),
        "phase_counts": {name: count for name, count in PLAY_PHASES},
        "profiles": [],
    }
    for profile in PLAY_PROFILES:
        print(f"[{profile.machine_id}] replay", flush=True)
        altered = run_altered(profile, reference["actions"])
        qpos_error_deg = np.rad2deg(altered["qpos"] - reference["qpos"])
        eef_error = altered["eef"] - reference["eef"]
        video = output / f"{profile.machine_id}_nominal_vs_altered_agentview.mp4"
        write_pair_video(video, reference["frames"], altered["frames"], reference["phases"])
        trace = output / f"{profile.machine_id}_play_trace.npz"
        np.savez_compressed(
            trace,
            published_action=reference["actions"],
            target_xyz=reference["targets"],
            nominal_arm_qpos=reference["qpos"],
            altered_arm_qpos=altered["qpos"],
            nominal_eef_xyz=reference["eef"],
            altered_eef_xyz=altered["eef"],
        )
        row = {
            "machine_profile": asdict(profile),
            "video": str(video),
            "trace": str(trace),
            "joint_error_deg_max_abs": np.max(np.abs(qpos_error_deg), axis=0).astype(float).tolist(),
            "joint_error_deg_mean_abs": np.mean(np.abs(qpos_error_deg), axis=0).astype(float).tolist(),
            "eef_error_cm_max_norm": float(100.0 * np.max(np.linalg.norm(eef_error, axis=1))),
            "eef_error_cm_mean_norm": float(100.0 * np.mean(np.linalg.norm(eef_error, axis=1))),
        }
        manifest["profiles"].append(row)
        print(
            f"[{profile.machine_id}] max_eef_error_cm={row['eef_error_cm_max_norm']:.2f}",
            flush=True,
        )

    manifest_path = output / "play_preview_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "complete", "output": str(output), "videos": len(PLAY_PROFILES)}, indent=2))


if __name__ == "__main__":
    main()
