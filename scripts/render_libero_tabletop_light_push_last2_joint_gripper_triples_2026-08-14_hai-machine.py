#!/usr/bin/env python3
"""Render physical tabletop light-push triples under final-two-joint machine variation."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import importlib.util
import json
import math
from pathlib import Path
import sys
import types
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
TRIPLE_SCRIPT = ROOT / "scripts" / "render_libero_last2_joint_gripper_triple_previews_2026-08-13_hai-machine.py"
BDDL = ROOT / "generated_bddl" / "various_machine_dynamics" / "STATIC_TABLETOP_LIGHT_PUSH_2026-08-14_hai-machine.bddl"
DEFAULT_OUTPUT = ROOT / "output" / "various_machine_dynamics" / "last2_joint_gripper_light_push_triples_2026-08-14_hai-machine"
RESOLUTION = 224
SCENE_SEED = 20260814
NOMINAL_PUSH_CLOSURE = 0.50


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


triple = load_module("last2_triple_push_support", TRIPLE_SCRIPT)
base = triple.base


@dataclass(frozen=True)
class PushScene:
    scene_id: str
    block_xy: tuple[float, float]
    push_angle_deg: float

    @property
    def direction(self) -> np.ndarray:
        angle = math.radians(self.push_angle_deg)
        return np.asarray([math.cos(angle), math.sin(angle)], dtype=np.float64)


SCENES = (
    PushScene("push_01_left", (-0.14, -0.12), 16.0),
    PushScene("push_02_left_center", (-0.13, -0.06), 8.0),
    PushScene("push_03_center", (-0.12, 0.00), 0.0),
    PushScene("push_04_right_center", (-0.13, 0.06), -8.0),
    PushScene("push_05_right", (-0.14, 0.12), -16.0),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def closure_to_action(closure: float) -> float:
    return 2.0 * float(np.clip(closure, 0.0, 1.0)) - 1.0


class PushEnv:
    """OSC environment with reset-only block placement and physical contact rollout."""

    def __init__(self, profile: Any, block_xy: np.ndarray, seed: int):
        profile.validate()
        self.profile = profile
        self.env = base.OffScreenRenderEnv(
            bddl_file_name=str(BDDL),
            camera_heights=RESOLUTION,
            camera_widths=RESOLUTION,
        )
        self.env.seed(int(seed))
        self.inner = self.env.env
        self.obs = self.env.reset()
        self.robot = self.inner.robots[0]
        self._install_absolute_gripper()
        self._set_reset_block_xy(block_xy)
        self._apply_response_scales()
        for _ in range(30):
            idle = np.zeros(7, dtype=np.float64)
            idle[-1] = -1.0
            self.obs, _, _, _ = self.env.step(idle)
        if base.object_speed(self.inner, "cream_cheese_1") > 0.01:
            raise RuntimeError("Block did not settle on the table")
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

    def _set_reset_block_xy(self, block_xy: np.ndarray) -> None:
        xy = np.asarray(block_xy, dtype=np.float64)
        if xy.shape != (2,):
            raise ValueError(f"block_xy must have shape (2,), got {xy.shape}")
        payload = self.inner.get_object("cream_cheese_1")
        qpos = np.asarray(
            self.inner.sim.data.get_joint_qpos(payload.joints[-1]), dtype=np.float64
        ).copy()
        qpos[:2] = xy
        self.inner.sim.data.set_joint_qpos(payload.joints[-1], qpos)
        self.inner.sim.data.set_joint_qvel(payload.joints[-1], np.zeros(6, dtype=np.float64))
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

    def arm_qpos(self) -> np.ndarray:
        return np.asarray(self.inner.sim.data.qpos)[self.robot._ref_joint_pos_indexes].copy()

    def step(self, published_action: np.ndarray) -> np.ndarray:
        published = np.asarray(published_action, dtype=np.float64)
        effective = published.copy()
        requested_closure = 0.5 * (float(np.clip(published[-1], -1.0, 1.0)) + 1.0)
        executed_closure = float(
            np.clip(requested_closure * self.profile.gripper_gain, 0.0, 1.0)
        )
        effective[-1] = closure_to_action(executed_closure)
        self.obs, _, _, _ = self.env.step(effective)
        return effective

    def frame(self) -> np.ndarray:
        return np.flipud(
            self.inner.sim.render(
                camera_name="agentview", width=RESOLUTION, height=RESOLUTION
            )
        ).copy()

    def close(self) -> None:
        self.env.close()


def append_segment(
    schedule: list[tuple[str, np.ndarray, float, float, float]],
    phase: str,
    start: np.ndarray,
    end: np.ndarray,
    count: int,
    closure_start: float,
    closure_end: float,
    gain: float,
    max_action: float,
    smooth: bool = True,
) -> None:
    for index in range(count):
        fraction = float(index + 1) / float(count)
        alpha = fraction * fraction * (3.0 - 2.0 * fraction) if smooth else fraction
        target = np.asarray(start) + alpha * (np.asarray(end) - np.asarray(start))
        closure = closure_start + alpha * (closure_end - closure_start)
        schedule.append((phase, target.copy(), float(closure), gain, max_action))


def make_schedule(machine: PushEnv, direction: np.ndarray) -> tuple[list[Any], np.ndarray]:
    payload, _ = base.object_pose(machine.inner, "cream_cheese_1")
    initial_eef = base.eef_position(machine.obs).copy()
    behind_xy = payload[:2] - 0.058 * direction
    push_z = float(payload[2] + 0.012)
    above = np.asarray([behind_xy[0], behind_xy[1], payload[2] + 0.130])
    behind = np.asarray([behind_xy[0], behind_xy[1], push_z])
    push_end = behind.copy()
    push_end[:2] += 0.120 * direction
    lifted = push_end.copy()
    lifted[2] += 0.130
    schedule: list[tuple[str, np.ndarray, float, float, float]] = []
    append_segment(schedule, "approach", initial_eef, above, 36, 0.0, 0.0, 12.0, 0.55)
    append_segment(schedule, "close", above, above, 14, 0.0, NOMINAL_PUSH_CLOSURE, 8.0, 0.25)
    append_segment(schedule, "descend", above, behind, 30, NOMINAL_PUSH_CLOSURE, NOMINAL_PUSH_CLOSURE, 10.0, 0.40)
    append_segment(schedule, "prepush_hold", behind, behind, 8, NOMINAL_PUSH_CLOSURE, NOMINAL_PUSH_CLOSURE, 8.0, 0.20)
    append_segment(schedule, "light_push", behind, push_end, 30, NOMINAL_PUSH_CLOSURE, NOMINAL_PUSH_CLOSURE, 8.0, 0.18, smooth=False)
    append_segment(schedule, "brake_hold", push_end, push_end, 12, NOMINAL_PUSH_CLOSURE, NOMINAL_PUSH_CLOSURE, 8.0, 0.18)
    append_segment(schedule, "open", push_end, push_end, 10, NOMINAL_PUSH_CLOSURE, 0.0, 8.0, 0.18)
    append_segment(schedule, "lift", push_end, lifted, 26, 0.0, 0.0, 10.0, 0.40)
    append_segment(schedule, "settle", lifted, lifted, 14, 0.0, 0.0, 8.0, 0.20)
    return schedule, np.asarray(machine.obs["robot0_eef_quat"], dtype=np.float64).copy()


def rollout_metrics(
    initial_object: np.ndarray,
    object_xyz: np.ndarray,
    direction: np.ndarray,
) -> dict[str, Any]:
    delta = object_xyz[-1, :2] - initial_object[:2]
    along = float(np.dot(delta, direction))
    lateral = float(abs(direction[0] * delta[1] - direction[1] * delta[0]))
    final_height_change = float(object_xyz[-1, 2] - initial_object[2])
    success = bool(0.025 <= along <= 0.160 and lateral <= 0.045 and abs(final_height_change) <= 0.025)
    return {
        "success": success,
        "push_distance_m": along,
        "lateral_drift_m": lateral,
        "final_height_change_m": final_height_change,
        "initial_object_xyz_m": initial_object.astype(float).tolist(),
        "final_object_xyz_m": object_xyz[-1].astype(float).tolist(),
    }


def generate_nominal(scene: PushScene) -> dict[str, Any]:
    profile = base.MachineProfile("nominal_push", (), (), (), 1.0, "Nominal machine")
    machine = PushEnv(profile, np.asarray(scene.block_xy), SCENE_SEED)
    schedule, desired_quat = make_schedule(machine, scene.direction)
    initial_object, _ = base.object_pose(machine.inner, "cream_cheese_1")
    frames: list[np.ndarray] = []
    published: list[np.ndarray] = []
    effective: list[np.ndarray] = []
    phases: list[str] = []
    targets: list[np.ndarray] = []
    closures: list[float] = []
    qpos: list[np.ndarray] = []
    object_xyz: list[np.ndarray] = []
    gains: list[float] = []
    limits: list[float] = []
    try:
        for phase, target, closure, gain, max_action in schedule:
            action = base.cart_action(
                machine.obs,
                target,
                closure_to_action(closure),
                gain=gain,
                max_action=max_action,
                desired_quat_xyzw=desired_quat,
            )
            frames.append(machine.frame())
            phases.append(phase)
            targets.append(target.copy())
            closures.append(closure)
            gains.append(gain)
            limits.append(max_action)
            qpos.append(machine.arm_qpos())
            object_xyz.append(base.object_pose(machine.inner, "cream_cheese_1")[0])
            published.append(action.copy())
            effective.append(machine.step(action))
        object_xyz.append(base.object_pose(machine.inner, "cream_cheese_1")[0])
    finally:
        machine.close()
    object_array = np.asarray(object_xyz, dtype=np.float32)
    return {
        "frames": frames,
        "phases": phases,
        "targets": np.asarray(targets, dtype=np.float32),
        "closures": np.asarray(closures, dtype=np.float32),
        "gains": np.asarray(gains, dtype=np.float32),
        "limits": np.asarray(limits, dtype=np.float32),
        "desired_quat": desired_quat.astype(np.float32),
        "published": np.asarray(published, dtype=np.float32),
        "effective": np.asarray(effective, dtype=np.float32),
        "qpos": np.asarray(qpos, dtype=np.float32),
        "object_xyz": object_array,
        "metrics": rollout_metrics(initial_object, object_array, scene.direction),
    }


def run_wrong(scene: PushScene, profile: Any, nominal: dict[str, Any]) -> dict[str, Any]:
    machine = PushEnv(profile, np.asarray(scene.block_xy), SCENE_SEED)
    initial_object, _ = base.object_pose(machine.inner, "cream_cheese_1")
    frames: list[np.ndarray] = []
    effective: list[np.ndarray] = []
    qpos: list[np.ndarray] = []
    object_xyz: list[np.ndarray] = []
    try:
        for action in nominal["published"]:
            frames.append(machine.frame())
            qpos.append(machine.arm_qpos())
            object_xyz.append(base.object_pose(machine.inner, "cream_cheese_1")[0])
            effective.append(machine.step(action))
        object_xyz.append(base.object_pose(machine.inner, "cream_cheese_1")[0])
    finally:
        machine.close()
    object_array = np.asarray(object_xyz, dtype=np.float32)
    return {
        "frames": frames,
        "effective": np.asarray(effective, dtype=np.float32),
        "qpos": np.asarray(qpos, dtype=np.float32),
        "object_xyz": object_array,
        "metrics": rollout_metrics(initial_object, object_array, scene.direction),
    }


def run_corrected(scene: PushScene, profile: Any, nominal: dict[str, Any]) -> dict[str, Any]:
    machine = PushEnv(profile, np.asarray(scene.block_xy), SCENE_SEED)
    initial_object, _ = base.object_pose(machine.inner, "cream_cheese_1")
    frames: list[np.ndarray] = []
    published: list[np.ndarray] = []
    effective: list[np.ndarray] = []
    qpos: list[np.ndarray] = []
    object_xyz: list[np.ndarray] = []
    try:
        for target, closure, gain, max_action in zip(
            nominal["targets"], nominal["closures"], nominal["gains"], nominal["limits"]
        ):
            requested_closure = float(np.clip(float(closure) / profile.gripper_gain, 0.0, 1.0))
            action = base.cart_action(
                machine.obs,
                target,
                closure_to_action(requested_closure),
                gain=float(gain),
                max_action=float(max_action),
                desired_quat_xyzw=nominal["desired_quat"],
            )
            frames.append(machine.frame())
            qpos.append(machine.arm_qpos())
            object_xyz.append(base.object_pose(machine.inner, "cream_cheese_1")[0])
            published.append(action.copy())
            effective.append(machine.step(action))
        object_xyz.append(base.object_pose(machine.inner, "cream_cheese_1")[0])
    finally:
        machine.close()
    object_array = np.asarray(object_xyz, dtype=np.float32)
    return {
        "frames": frames,
        "published": np.asarray(published, dtype=np.float32),
        "effective": np.asarray(effective, dtype=np.float32),
        "qpos": np.asarray(qpos, dtype=np.float32),
        "object_xyz": object_array,
        "metrics": rollout_metrics(initial_object, object_array, scene.direction),
    }


def main() -> None:
    args = parse_args()
    output = args.output.resolve()
    video_dir = output / "videos"
    trace_dir = output / "traces"
    video_dir.mkdir(parents=True, exist_ok=True)
    trace_dir.mkdir(parents=True, exist_ok=True)
    if not args.overwrite and any(video_dir.glob("*.mp4")):
        raise FileExistsError(f"Preview videos already exist in {video_dir}; pass --overwrite")

    manifest: dict[str, Any] = {
        "date": "2026-08-14",
        "machine": "hai-machine",
        "task": "physical tabletop light push",
        "physics": "reset-only block placement followed by unrestricted MuJoCo contact dynamics",
        "action_format": "relative OSC pose command plus absolute gripper-position command",
        "joint_offset_range_deg": [0.0, 20.0],
        "profiles": [asdict(profile) for profile in base.PROFILES],
        "demos": [],
    }
    for index, (profile, scene) in enumerate(zip(base.PROFILES, SCENES), start=1):
        nominal = generate_nominal(scene)
        wrong = run_wrong(scene, profile, nominal)
        corrected = run_corrected(scene, profile, nominal)
        video = video_dir / f"{index:02d}_{profile.machine_id}_{scene.scene_id}_light_push_triple.mp4"
        triple.write_triple(
            video,
            nominal["frames"],
            wrong["frames"],
            corrected["frames"],
            nominal["phases"],
            (
                bool(nominal["metrics"]["success"]),
                bool(wrong["metrics"]["success"]),
                bool(corrected["metrics"]["success"]),
            ),
        )
        trace = trace_dir / f"{index:02d}_{profile.machine_id}_{scene.scene_id}_light_push_trace.npz"
        np.savez_compressed(
            trace,
            push_direction_xy=scene.direction.astype(np.float32),
            phase=np.asarray(nominal["phases"]),
            desired_eef_xyz=nominal["targets"],
            desired_gripper_closure=nominal["closures"],
            nominal_published_action=nominal["published"],
            nominal_effective_action=nominal["effective"],
            wrong_effective_action=wrong["effective"],
            corrected_published_action=corrected["published"],
            corrected_effective_action=corrected["effective"],
            nominal_joint_qpos=nominal["qpos"],
            wrong_joint_qpos=wrong["qpos"],
            corrected_joint_qpos=corrected["qpos"],
            nominal_object_xyz=nominal["object_xyz"],
            wrong_object_xyz=wrong["object_xyz"],
            corrected_object_xyz=corrected["object_xyz"],
        )
        row = {
            "machine_id": profile.machine_id,
            "scene": asdict(scene),
            "push_direction_xy": scene.direction.astype(float).tolist(),
            "nominal": nominal["metrics"],
            "wrong": wrong["metrics"],
            "corrected": corrected["metrics"],
            "video": str(video),
            "trace": str(trace),
        }
        manifest["demos"].append(row)
        print(
            f"[{profile.machine_id}] distance_cm="
            f"{100.0 * nominal['metrics']['push_distance_m']:.1f}/"
            f"{100.0 * wrong['metrics']['push_distance_m']:.1f}/"
            f"{100.0 * corrected['metrics']['push_distance_m']:.1f} "
            f"success={nominal['metrics']['success']}/"
            f"{wrong['metrics']['success']}/{corrected['metrics']['success']}",
            flush=True,
        )

    manifest_path = output / "light_push_preview_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "complete", "output": str(output), "videos": len(manifest["demos"]), "manifest": str(manifest_path)}, indent=2))


if __name__ == "__main__":
    main()
