#!/usr/bin/env python3
"""Render triple PNP and explicit wrist-joint play for last-two-joint dynamics."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from dataclasses import asdict
from pathlib import Path
import shutil
import sys
import types
from typing import Any

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw


REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_SCRIPT = (
    REPO_ROOT
    / "scripts/render_libero_static_two_plate_last2_joint_gripper_pairs_2026-08-13_hai-machine.py"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "output/various_machine_dynamics/"
    "last2_joint_gripper_triple_previews_2026-08-13_hai-machine"
)
FPS = 20
RESOLUTION = 224
SEED = 20260813


def load_base() -> Any:
    spec = importlib.util.spec_from_file_location("last2_machine_dynamics", BASE_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {BASE_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


base = load_base()


PROFILES = base.PROFILES
GRASP_POSITIONS = (
    np.asarray([-0.12, 0.00]),
    np.asarray([-0.18, -0.10]),
    np.asarray([-0.18, 0.10]),
    np.asarray([-0.06, -0.16]),
    np.asarray([0.03, -0.12]),
)
PLAY_ANCHOR_OFFSETS_DEG = (
    # Deterministically sampled inside the tabletop task workspace, then
    # screened in agentview at every wrist-motion and machine-offset extremum.
    # The final two joints remain untouched by this scene-position variation.
    np.asarray([-26.1, 46.6, 31.6, 35.3, -18.1, 0.0, 0.0]),
    np.asarray([10.2, 52.1, 11.1, 43.7, -62.2, 0.0, 0.0]),
    np.asarray([-13.5, 41.8, 18.7, 24.1, 5.9, 0.0, 0.0]),
    np.asarray([3.9, 45.8, 0.8, 28.3, 63.7, 0.0, 0.0]),
    np.asarray([3.0, 45.2, -20.5, 32.3, 38.9, 0.0, 0.0]),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def closure_to_action(closure: float) -> float:
    return 2.0 * float(np.clip(closure, 0.0, 1.0)) - 1.0


def labeled(frame: np.ndarray, title: str, subtitle: str, success: bool | None) -> np.ndarray:
    image = Image.new("RGB", (RESOLUTION, RESOLUTION + 48), (17, 17, 17))
    image.paste(Image.fromarray(frame), (0, 48))
    draw = ImageDraw.Draw(image)
    color = (235, 235, 235) if success is None else ((80, 220, 110) if success else (245, 90, 80))
    draw.text((7, 7), title, fill=color)
    draw.text((7, 27), subtitle, fill=(205, 205, 205))
    return np.asarray(image, dtype=np.uint8)


def write_triple(
    path: Path,
    left_frames: list[np.ndarray],
    middle_frames: list[np.ndarray],
    right_frames: list[np.ndarray],
    subtitles: list[str],
    outcomes: tuple[bool | None, bool | None, bool | None],
) -> None:
    frame_count = max(len(left_frames), len(middle_frames), len(right_frames))
    writer = imageio.get_writer(
        path,
        fps=FPS,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=16,
        ffmpeg_params=["-crf", "18", "-preset", "medium"],
    )
    try:
        for index in range(frame_count):
            subtitle = subtitles[min(index, len(subtitles) - 1)]
            frame = np.concatenate(
                [
                    labeled(
                        left_frames[min(index, len(left_frames) - 1)],
                        "NOMINAL MACHINE",
                        subtitle,
                        outcomes[0],
                    ),
                    labeled(
                        middle_frames[min(index, len(middle_frames) - 1)],
                        "ALTERED | SAME ACTION",
                        subtitle,
                        outcomes[1],
                    ),
                    labeled(
                        right_frames[min(index, len(right_frames) - 1)],
                        "ALTERED | CORRECTED",
                        subtitle,
                        outcomes[2],
                    ),
                ],
                axis=1,
            )
            writer.append_data(frame)
    finally:
        writer.close()


class JointPlayEnv:
    """LIBERO environment with explicit joint-position action control."""

    def __init__(self, profile: Any, anchor_offset_deg: np.ndarray):
        profile.validate()
        self.profile = profile
        self.env = base.OffScreenRenderEnv(
            bddl_file_name=str(base.BDDL),
            controller="JOINT_POSITION",
            camera_heights=RESOLUTION,
            camera_widths=RESOLUTION,
        )
        self.env.seed(SEED)
        self.inner = self.env.env
        self.obs = self.env.reset()
        base.recolor_plates(self.inner)
        self.robot = self.inner.robots[0]
        self._install_absolute_gripper()
        self._place_payload_on_source()
        self._apply_response_scales()
        for _ in range(base.SETTLE_STEPS):
            action = np.zeros(8, dtype=np.float64)
            action[-1] = -1.0
            self.obs, _, _, _ = self.env.step(action)
        self._apply_anchor_offset(anchor_offset_deg)
        self._apply_initial_offsets()
        self.obs = base.refresh_obs(self.inner)

    def _install_absolute_gripper(self) -> None:
        def format_action(gripper: Any, action: np.ndarray) -> np.ndarray:
            command = float(np.clip(np.asarray(action).reshape(-1)[0], -1.0, 1.0))
            closure = 0.5 * (command + 1.0)
            gripper.current_action = np.asarray(
                [1.0 - 2.0 * closure, -1.0 + 2.0 * closure], dtype=np.float64
            )
            return gripper.current_action

        gripper = self.robot.gripper
        gripper.format_action = types.MethodType(format_action, gripper)
        gripper.current_action = np.asarray([1.0, -1.0], dtype=np.float64)

    def _place_payload_on_source(self) -> None:
        source, _ = base.object_pose(self.inner, "plate_1")
        payload = self.inner.get_object("cream_cheese_1")
        qpos = np.asarray(
            self.inner.sim.data.get_joint_qpos(payload.joints[-1]), dtype=np.float64
        ).copy()
        qpos[:3] = source + np.asarray([0.0, 0.0, 0.10])
        self.inner.sim.data.set_joint_qpos(payload.joints[-1], qpos)
        self.inner.sim.data.set_joint_qvel(payload.joints[-1], np.zeros(6))
        self.inner.sim.forward()

    def _apply_response_scales(self) -> None:
        dof_indexes = np.asarray(self.robot._ref_joint_vel_indexes, dtype=np.int64)
        for joint_index, scale in zip(
            self.profile.affected_joint_indices, self.profile.joint_response_scale
        ):
            dof_index = dof_indexes[joint_index]
            self.inner.sim.model.dof_damping[dof_index] /= float(scale)
            self.inner.sim.model.dof_armature[dof_index] /= float(scale) ** 2

    def _apply_initial_offsets(self) -> None:
        qpos_indexes = np.asarray(self.robot._ref_joint_pos_indexes, dtype=np.int64)
        qvel_indexes = np.asarray(self.robot._ref_joint_vel_indexes, dtype=np.int64)
        for joint_index, offset_deg in zip(
            self.profile.affected_joint_indices, self.profile.joint_initial_offset_deg
        ):
            self.inner.sim.data.qpos[qpos_indexes[joint_index]] += math.radians(offset_deg)
            self.inner.sim.data.qvel[qvel_indexes[joint_index]] = 0.0
        self.inner.sim.forward()
        self.robot.controller.update_initial_joints(self.arm_qpos())
        self.robot.controller.update(force=True)
        self.robot.controller.reset_goal()

    def _apply_anchor_offset(self, anchor_offset_deg: np.ndarray) -> None:
        offsets = np.asarray(anchor_offset_deg, dtype=np.float64)
        if offsets.shape != (7,):
            raise ValueError(f"anchor_offset_deg must have shape (7,), got {offsets.shape}")
        if np.any(np.abs(offsets[5:]) > 1e-9):
            raise ValueError("Random play anchors may only reposition joint indices 0 through 4")
        qpos_indexes = np.asarray(self.robot._ref_joint_pos_indexes, dtype=np.int64)
        qvel_indexes = np.asarray(self.robot._ref_joint_vel_indexes, dtype=np.int64)
        self.inner.sim.data.qpos[qpos_indexes] += np.deg2rad(offsets)
        self.inner.sim.data.qvel[qvel_indexes] = 0.0
        self.inner.sim.forward()

    def arm_qpos(self) -> np.ndarray:
        return np.asarray(self.inner.sim.data.qpos)[self.robot._ref_joint_pos_indexes].copy()

    def step(self, published_action: np.ndarray) -> np.ndarray:
        published = np.asarray(published_action, dtype=np.float64)
        effective = published.copy()
        requested_closure = 0.5 * (float(np.clip(published[-1], -1.0, 1.0)) + 1.0)
        executed_closure = float(np.clip(requested_closure * self.profile.gripper_gain, 0.0, 1.0))
        effective[-1] = closure_to_action(executed_closure)
        self.obs, _, _, _ = self.env.step(effective)
        return effective

    def frame(self) -> np.ndarray:
        # Render the current simulator state directly. Observation images can
        # still contain the frame cached before a reset-state joint change.
        return np.flipud(
            self.inner.sim.render(
                camera_name="agentview",
                width=RESOLUTION,
                height=RESOLUTION,
            )
        ).copy()

    def close(self) -> None:
        self.env.close()


PLAY_PHASES = (
    ("neutral_air", 20),
    ("joint6_single_sweep", 70),
    ("joint7_single_sweep", 70),
    ("dual_wrist_orbit", 90),
    ("pose_a_air_gripper", 56),
    ("pose_b_air_gripper", 56),
    ("pose_c_air_gripper", 56),
    ("joint6_with_gripper", 64),
    ("joint7_with_gripper", 64),
    ("dual_wrist_with_gripper", 80),
)


def play_target(
    base_qpos: np.ndarray, phase: str, index: int, count: int
) -> tuple[np.ndarray, float]:
    target = base_qpos.copy()
    theta = 2.0 * np.pi * index / max(count - 1, 1)
    closure = 0.0
    if phase == "joint6_single_sweep":
        target[5] += math.radians(32.0) * np.sin(theta)
    elif phase == "joint7_single_sweep":
        target[6] += math.radians(42.0) * np.sin(theta)
    elif phase == "dual_wrist_orbit":
        target[5] += math.radians(28.0) * np.sin(theta)
        target[6] += math.radians(35.0) * np.cos(theta)
    elif phase == "joint6_with_gripper":
        target[5] += math.radians(28.0) * np.sin(theta)
        closure = 0.25 * (1.0 - np.cos(2.0 * theta))
    elif phase == "joint7_with_gripper":
        target[6] += math.radians(36.0) * np.sin(theta)
        closure = 0.25 * (1.0 - np.cos(3.0 * theta))
    elif phase == "dual_wrist_with_gripper":
        target[5] += math.radians(24.0) * np.sin(theta)
        target[6] += math.radians(30.0) * np.sin(2.0 * theta)
        closure = 0.25 * (1.0 - np.cos(3.0 * theta))
    elif phase.startswith("pose_"):
        pose_index = {"pose_a_air_gripper": 0, "pose_b_air_gripper": 1, "pose_c_air_gripper": 2}[phase]
        pose_offsets = ((-25.0, 30.0), (20.0, -38.0), (32.0, 18.0))[pose_index]
        target[5] += math.radians(pose_offsets[0])
        target[6] += math.radians(pose_offsets[1])
        segment = index // 14
        closure = (0.0, 0.25, 0.50, 0.0)[min(segment, 3)]
    return target, closure


def joint_action(current_qpos: np.ndarray, target_qpos: np.ndarray, closure: float) -> np.ndarray:
    action = np.zeros(8, dtype=np.float64)
    action[:7] = np.clip((target_qpos - current_qpos) / 0.05, -1.0, 1.0)
    action[-1] = closure_to_action(closure)
    return action


def generate_nominal_play(anchor_offset_deg: np.ndarray) -> dict[str, Any]:
    profile = base.MachineProfile("nominal_play", (), (), (), 1.0, "Nominal")
    env = JointPlayEnv(profile, anchor_offset_deg)
    baseline = env.arm_qpos()
    anchor_eef_xyz = np.asarray(
        env.inner.sim.data.site_xpos[env.robot.eef_site_id], dtype=np.float64
    ).copy()
    frames: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    closures: list[float] = []
    phases: list[str] = []
    qpos: list[np.ndarray] = []
    try:
        for phase, count in PLAY_PHASES:
            for index in range(count):
                target, closure = play_target(baseline, phase, index, count)
                action = joint_action(env.arm_qpos(), target, closure)
                frames.append(env.frame())
                actions.append(action.copy())
                targets.append(target.copy())
                closures.append(closure)
                phases.append(phase)
                qpos.append(env.arm_qpos())
                env.step(action)
    finally:
        env.close()
    return {
        "baseline": baseline,
        "anchor_offset_deg": np.asarray(anchor_offset_deg, dtype=np.float32),
        "anchor_eef_xyz": anchor_eef_xyz.astype(np.float32),
        "frames": frames,
        "actions": np.asarray(actions, dtype=np.float32),
        "targets": np.asarray(targets, dtype=np.float32),
        "closures": np.asarray(closures, dtype=np.float32),
        "phases": phases,
        "qpos": np.asarray(qpos, dtype=np.float32),
    }


def run_wrong_play(
    profile: Any,
    actions: np.ndarray,
    anchor_offset_deg: np.ndarray,
) -> dict[str, Any]:
    env = JointPlayEnv(profile, anchor_offset_deg)
    frames: list[np.ndarray] = []
    qpos: list[np.ndarray] = []
    effective: list[np.ndarray] = []
    try:
        for action in actions:
            frames.append(env.frame())
            qpos.append(env.arm_qpos())
            effective.append(env.step(action))
    finally:
        env.close()
    return {
        "frames": frames,
        "qpos": np.asarray(qpos, dtype=np.float32),
        "effective": np.asarray(effective, dtype=np.float32),
    }


def run_corrected_play(
    profile: Any,
    targets: np.ndarray,
    desired_closures: np.ndarray,
    anchor_offset_deg: np.ndarray,
) -> dict[str, Any]:
    env = JointPlayEnv(profile, anchor_offset_deg)
    frames: list[np.ndarray] = []
    qpos: list[np.ndarray] = []
    published: list[np.ndarray] = []
    effective: list[np.ndarray] = []
    try:
        for target, desired_closure in zip(targets, desired_closures):
            requested_closure = float(
                np.clip(float(desired_closure) / profile.gripper_gain, 0.0, 1.0)
            )
            action = joint_action(env.arm_qpos(), target, requested_closure)
            frames.append(env.frame())
            qpos.append(env.arm_qpos())
            published.append(action.copy())
            effective.append(env.step(action))
    finally:
        env.close()
    return {
        "frames": frames,
        "qpos": np.asarray(qpos, dtype=np.float32),
        "published": np.asarray(published, dtype=np.float32),
        "effective": np.asarray(effective, dtype=np.float32),
    }


def compact_rollout(result: Any) -> dict[str, Any]:
    return {
        "success": bool(result.success),
        "frames": len(result.phases),
        "max_object_lift_m": float(result.max_object_lift_m),
        "final_target_xy_error_m": float(result.final_target_xy_error_m),
        "grasp_true_frames": int(result.grasp_true_frames),
    }


def main() -> None:
    args = parse_args()
    output = args.output.resolve()
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(output)
        shutil.rmtree(output)
    grasp_output = output / "grasp_triples"
    play_output = output / "wrist_play_triples"
    grasp_output.mkdir(parents=True)
    play_output.mkdir(parents=True)

    nominal_profile = base.MachineProfile("nominal", (), (), (), 1.0, "Nominal")
    manifest: dict[str, Any] = {
        "date": "2026-08-13",
        "machine": "hai-machine",
        "scope": (
            "Only joint indices 5 and 6 and absolute gripper closure vary; "
            "joint indices 0 through 4 remain nominal."
        ),
        "offset_range_deg": [0.0, 20.0],
        "profiles": [],
        "grasp_triples": [],
        "play_triples": [],
    }

    for profile, source_xy in zip(PROFILES, GRASP_POSITIONS):
        nominal_actions, nominal_phases, metadata = base.generate_nominal_actions(
            source_plate_xy=source_xy, scene_seed=SEED
        )
        normal = base.run_standard(
            nominal_profile,
            nominal_actions,
            nominal_phases,
            source_plate_xy=source_xy,
            scene_seed=SEED,
        )
        wrong = base.run_standard(
            profile,
            nominal_actions,
            nominal_phases,
            source_plate_xy=source_xy,
            scene_seed=SEED,
        )
        corrected = base.run_repaired(
            profile,
            desired_eef_quat_xyzw=np.asarray(metadata["initial_eef_quat_xyzw"]),
            source_plate_xy=source_xy,
            scene_seed=SEED,
        )
        video = grasp_output / f"{profile.machine_id}_grasp_triple.mp4"
        write_triple(
            video,
            normal.frames_agent,
            wrong.frames_agent,
            corrected.frames_agent,
            [f"PNP | source=({source_xy[0]:+.2f},{source_xy[1]:+.2f})m"],
            (normal.success, wrong.success, corrected.success),
        )
        trace = grasp_output / f"{profile.machine_id}_grasp_trace.npz"
        np.savez_compressed(
            trace,
            nominal_published_action=nominal_actions.astype(np.float32),
            wrong_effective_action=wrong.effective_actions,
            corrected_published_action=corrected.published_actions,
            corrected_effective_action=corrected.effective_actions,
            normal_object_xyz=normal.object_xyz,
            wrong_object_xyz=wrong.object_xyz,
            corrected_object_xyz=corrected.object_xyz,
        )
        manifest["profiles"].append(asdict(profile))
        manifest["grasp_triples"].append(
            {
                "machine_id": profile.machine_id,
                "source_plate_xy_m": source_xy.astype(float).tolist(),
                "normal": compact_rollout(normal),
                "wrong": compact_rollout(wrong),
                "corrected": compact_rollout(corrected),
                "video": str(video),
                "trace": str(trace),
            }
        )
        print(
            f"[grasp][{profile.machine_id}] normal={normal.success} "
            f"wrong={wrong.success} corrected={corrected.success}",
            flush=True,
        )

    for profile, anchor_offset_deg in zip(PROFILES, PLAY_ANCHOR_OFFSETS_DEG):
        nominal_play = generate_nominal_play(anchor_offset_deg)
        wrong = run_wrong_play(
            profile,
            nominal_play["actions"],
            anchor_offset_deg,
        )
        corrected = run_corrected_play(
            profile,
            nominal_play["targets"],
            nominal_play["closures"],
            anchor_offset_deg,
        )
        video = play_output / f"{profile.machine_id}_wrist_play_triple.mp4"
        write_triple(
            video,
            nominal_play["frames"],
            wrong["frames"],
            corrected["frames"],
            nominal_play["phases"],
            (None, None, None),
        )
        wrong_error = np.rad2deg(wrong["qpos"] - nominal_play["qpos"])
        corrected_error = np.rad2deg(corrected["qpos"] - nominal_play["qpos"])
        trace = play_output / f"{profile.machine_id}_wrist_play_trace.npz"
        np.savez_compressed(
            trace,
            nominal_published_action=nominal_play["actions"],
            random_anchor_offset_deg=nominal_play["anchor_offset_deg"],
            nominal_anchor_eef_xyz=nominal_play["anchor_eef_xyz"],
            desired_joint_qpos=nominal_play["targets"],
            desired_gripper_closure=nominal_play["closures"],
            nominal_joint_qpos=nominal_play["qpos"],
            wrong_joint_qpos=wrong["qpos"],
            corrected_joint_qpos=corrected["qpos"],
            wrong_effective_action=wrong["effective"],
            corrected_published_action=corrected["published"],
            corrected_effective_action=corrected["effective"],
        )
        row = {
            "machine_id": profile.machine_id,
            "random_anchor_offset_deg": nominal_play["anchor_offset_deg"].astype(float).tolist(),
            "nominal_anchor_eef_xyz_m": nominal_play["anchor_eef_xyz"].astype(float).tolist(),
            "video": str(video),
            "trace": str(trace),
            "wrong_joint_error_deg_max_abs": np.max(np.abs(wrong_error), axis=0).astype(float).tolist(),
            "corrected_joint_error_deg_max_abs": np.max(np.abs(corrected_error), axis=0).astype(float).tolist(),
        }
        manifest["play_triples"].append(row)
        print(
            f"[play][{profile.machine_id}] wrong_last2_max_deg="
            f"{np.max(np.abs(wrong_error[:, 5:7])):.2f} corrected="
            f"{np.max(np.abs(corrected_error[:, 5:7])):.2f}",
            flush=True,
        )

    manifest_path = output / "last2_joint_gripper_preview_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "complete",
                "output": str(output),
                "grasp_videos": len(PROFILES),
                "play_videos": len(PROFILES),
                "manifest": str(manifest_path),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
