#!/usr/bin/env python3
"""Render three four-column cross-machine joint-action PNP demonstrations.

Only arm joint index 6 changes between machines. Each candidate action program
is calibrated on one assumed machine, then replayed open-loop on the actual
machine shown by the grid. Interaction remains unrestricted MuJoCo physics.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import shutil
import sys
import types
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw


REPO = Path(__file__).resolve().parents[1]
TRIPLE_SCRIPT = REPO / "scripts/render_libero_last2_joint_gripper_triple_previews_2026-08-13_hai-machine.py"
CONFIG_PATH = REPO / "configs/various_machine_dynamics/last_joint_joint_position_cross_action_20machine_2026-08-20_hai-machine.json"
OUTPUT_DEFAULT = REPO / "output/various_machine_dynamics/last_joint_joint_position_cross_action_grid_demo_2026-08-20_hai-machine"
FPS = 20
RESOLUTION = 224
HEADER_HEIGHT = 48
JOINT_TRACKING_TOLERANCE_RAD = math.radians(0.75)
MAX_SUBSTEPS_PER_WAYPOINT = 8
MAX_SUBSTEPS_AT_PHASE_ENDPOINT = 120


def load_local_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


triple = load_local_module("last_joint_cross_action_support", TRIPLE_SCRIPT)
base = triple.base


@dataclass(frozen=True)
class LastJointMachine:
    index: int
    machine_id: str
    joint6_initial_offset_deg: float
    joint6_command_response_gain: float

    def validate(self) -> None:
        if abs(self.joint6_initial_offset_deg) > 20.0:
            raise ValueError(f"joint-6 offset outside +/-20 deg: {self}")
        if self.joint6_command_response_gain not in (0.5, 1.0):
            raise ValueError(f"unsupported response gain: {self}")


@dataclass
class ActionProgram:
    source_id: str
    source_machine: LastJointMachine
    published_actions: np.ndarray
    source_qpos: np.ndarray
    phases: list[str]
    source_metrics: dict[str, Any]


def machine_id(offset_deg: float, gain: float) -> str:
    sign = "m" if offset_deg < 0 else "p"
    magnitude = f"{abs(offset_deg):04.1f}".replace(".", "p")
    gain_name = "g100" if gain == 1.0 else "g050"
    return f"j7_{sign}{magnitude}_{gain_name}"


def build_machine_grid(config: dict[str, Any]) -> list[LastJointMachine]:
    machines: list[LastJointMachine] = []
    for offset in config["machine_grid"]["joint6_initial_offset_deg"]:
        for gain in config["machine_grid"]["joint6_command_response_gain"]:
            index = len(machines)
            machine = LastJointMachine(index, machine_id(float(offset), float(gain)), float(offset), float(gain))
            machine.validate()
            machines.append(machine)
    if len(machines) != 20:
        raise RuntimeError(f"Expected 20 machine settings, got {len(machines)}")
    return machines


NOMINAL_MACHINE = LastJointMachine(-1, "nominal_j7_0deg_g100", 0.0, 1.0)


def closure_to_action(closure: float) -> float:
    return 2.0 * float(np.clip(closure, 0.0, 1.0)) - 1.0


class JointPnPEnv:
    """Physical PNP environment with explicit joint-position commands."""

    def __init__(self, machine: LastJointMachine, source_xy: np.ndarray, seed: int):
        machine.validate()
        self.machine = machine
        self.source_xy = np.asarray(source_xy, dtype=np.float64)
        self.env = base.OffScreenRenderEnv(
            bddl_file_name=str(base.BDDL),
            controller="JOINT_POSITION",
            camera_heights=RESOLUTION,
            camera_widths=RESOLUTION,
        )
        self.env.seed(int(seed))
        self.inner = self.env.env
        self.obs = self.env.reset()
        self.robot = self.inner.robots[0]
        if str(self.robot.controller.name) != "JOINT_POSITION":
            raise RuntimeError(f"Expected JOINT_POSITION, got {self.robot.controller.name}")
        if int(self.robot.action_dim) != 8:
            raise RuntimeError(f"Expected 8-D joint action, got {self.robot.action_dim}")
        self._install_absolute_gripper()
        base.recolor_plates(self.inner)
        self._set_source_plate_xy()
        self._place_payload_above_source()
        for _ in range(base.SETTLE_STEPS):
            idle = np.zeros(8, dtype=np.float64)
            idle[-1] = -1.0
            self.obs, _, _, _ = self.env.step(idle)
        if not base.objects_in_contact(self.inner, "cream_cheese_1", "plate_1"):
            raise RuntimeError("Payload did not settle physically on the source plate")
        self._apply_initial_joint_offset()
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

    def _set_source_plate_xy(self) -> None:
        if self.source_xy.shape != (2,):
            raise ValueError(f"source_xy must have shape (2,), got {self.source_xy.shape}")
        plate = self.inner.get_object("plate_1")
        body_id = self.inner.sim.model.body_name2id(plate.root_body)
        self.inner.sim.model.body_pos[body_id, :2] = self.source_xy
        self.inner.sim.forward()

    def _place_payload_above_source(self) -> None:
        source, _ = base.object_pose(self.inner, "plate_1")
        payload = self.inner.get_object("cream_cheese_1")
        qpos = np.asarray(self.inner.sim.data.get_joint_qpos(payload.joints[-1]), dtype=np.float64).copy()
        qpos[:3] = source + np.asarray([0.0, 0.0, 0.10])
        self.inner.sim.data.set_joint_qpos(payload.joints[-1], qpos)
        self.inner.sim.data.set_joint_qvel(payload.joints[-1], np.zeros(6, dtype=np.float64))
        self.inner.sim.forward()

    def _apply_initial_joint_offset(self) -> None:
        qpos_indexes = np.asarray(self.robot._ref_joint_pos_indexes, dtype=np.int64)
        qvel_indexes = np.asarray(self.robot._ref_joint_vel_indexes, dtype=np.int64)
        self.inner.sim.data.qpos[qpos_indexes[6]] += math.radians(self.machine.joint6_initial_offset_deg)
        self.inner.sim.data.qvel[qvel_indexes[6]] = 0.0
        self.inner.sim.forward()
        self.robot.controller.update_initial_joints(self.arm_qpos())
        self.robot.controller.update(force=True)
        self.robot.controller.reset_goal()

    def arm_qpos(self) -> np.ndarray:
        return np.asarray(self.inner.sim.data.qpos, dtype=np.float64)[self.robot._ref_joint_pos_indexes].copy()

    def payload_xyz(self) -> np.ndarray:
        xyz, _ = base.object_pose(self.inner, "cream_cheese_1")
        return np.asarray(xyz, dtype=np.float64)

    def target_xyz(self) -> np.ndarray:
        xyz, _ = base.object_pose(self.inner, "plate_2")
        return np.asarray(xyz, dtype=np.float64)

    def step(self, published_action: np.ndarray) -> np.ndarray:
        published = np.asarray(published_action, dtype=np.float64)
        if published.shape != (8,):
            raise ValueError(f"Expected action shape (8,), got {published.shape}")
        effective = published.copy()
        effective[6] = float(np.clip(effective[6] * self.machine.joint6_command_response_gain, -1.0, 1.0))
        self.obs, _, _, _ = self.env.step(effective)
        return effective

    def frame(self) -> np.ndarray:
        return np.flipud(
            self.inner.sim.render(camera_name="agentview", width=RESOLUTION, height=RESOLUTION)
        ).copy()

    def close(self) -> None:
        self.env.close()


def extract_nominal_joint_targets(source_xy: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, Any]]:
    osc_actions, phases, metadata = base.generate_nominal_actions(source_plate_xy=source_xy, scene_seed=seed)
    nominal_profile = base.MachineProfile("nominal_target_extractor", (), (), (), 1.0, "Nominal")
    env = base.MachineEnv(nominal_profile, seed, source_plate_xy=source_xy)
    dense_targets: list[np.ndarray] = []
    dense_closures: list[float] = []
    try:
        for action in osc_actions:
            env.step(action)
            dense_targets.append(env.arm_qpos())
            dense_closures.append(0.5 * (float(np.clip(action[-1], -1.0, 1.0)) + 1.0))
    finally:
        env.close()
    metadata = dict(metadata)
    metadata["source_osc_frame_count"] = int(len(dense_targets))
    metadata["joint_tracking_tolerance_deg"] = math.degrees(JOINT_TRACKING_TOLERANCE_RAD)
    metadata["max_substeps_per_waypoint"] = MAX_SUBSTEPS_PER_WAYPOINT
    metadata["max_substeps_at_phase_endpoint"] = MAX_SUBSTEPS_AT_PHASE_ENDPOINT
    return (
        np.asarray(dense_targets, dtype=np.float64),
        np.asarray(dense_closures, dtype=np.float64),
        phases,
        metadata,
    )


def joint_delta_action(
    current_qpos: np.ndarray,
    target_qpos: np.ndarray,
    closure: float,
    assumed_response_gain: float,
) -> np.ndarray:
    action = np.zeros(8, dtype=np.float64)
    action[:7] = np.clip((target_qpos - current_qpos) / 0.05, -1.0, 1.0)
    action[6] = float(np.clip(action[6] / assumed_response_gain, -1.0, 1.0))
    action[-1] = closure_to_action(closure)
    return action


def outcome_metrics(env: JointPnPEnv, initial_payload: np.ndarray, max_lift_z: float) -> dict[str, Any]:
    final_payload = env.payload_xyz()
    target = env.target_xyz()
    target_error = float(np.linalg.norm(final_payload[:2] - target[:2]))
    lift = float(max_lift_z - initial_payload[2])
    target_contact = bool(base.objects_in_contact(env.inner, "cream_cheese_1", "plate_2"))
    success = bool(lift >= 0.05 and target_error <= 0.085 and target_contact and base.bddl_success(env.inner))
    return {
        "success": success,
        "max_object_lift_m": lift,
        "final_target_xy_error_m": target_error,
        "target_plate_contact": target_contact,
        "initial_payload_xyz_m": initial_payload.tolist(),
        "final_payload_xyz_m": final_payload.tolist(),
    }


def calibrate_program(
    source_machine: LastJointMachine,
    source_xy: np.ndarray,
    seed: int,
    targets: np.ndarray,
    closures: np.ndarray,
    phases: list[str],
) -> ActionProgram:
    env = JointPnPEnv(source_machine, source_xy, seed)
    actions: list[np.ndarray] = []
    qpos: list[np.ndarray] = []
    expanded_phases: list[str] = []
    initial_payload = env.payload_xyz()
    max_lift_z = float(initial_payload[2])
    try:
        for index, (target, closure, phase) in enumerate(zip(targets, closures, phases, strict=True)):
            phase_endpoint = index + 1 == len(phases) or phases[index + 1] != phase
            fixed_duration = phase in {"close", "release", "settle"}
            max_substeps = 1 if fixed_duration else (
                MAX_SUBSTEPS_AT_PHASE_ENDPOINT if phase_endpoint else MAX_SUBSTEPS_PER_WAYPOINT
            )
            for substep in range(max_substeps):
                current = env.arm_qpos()
                error = float(np.max(np.abs(target - current)))
                if substep > 0 and error <= JOINT_TRACKING_TOLERANCE_RAD:
                    break
                action = joint_delta_action(
                    current,
                    target,
                    float(closure),
                    source_machine.joint6_command_response_gain,
                )
                qpos.append(current)
                actions.append(action)
                expanded_phases.append(phase)
                env.step(action)
                max_lift_z = max(max_lift_z, float(env.payload_xyz()[2]))
        metrics = outcome_metrics(env, initial_payload, max_lift_z)
    finally:
        env.close()
    return ActionProgram(
        source_id=source_machine.machine_id,
        source_machine=source_machine,
        published_actions=np.asarray(actions, dtype=np.float32),
        source_qpos=np.asarray(qpos, dtype=np.float32),
        phases=expanded_phases,
        source_metrics=metrics,
    )


def replay_program(
    actual_machine: LastJointMachine,
    program: ActionProgram,
    source_xy: np.ndarray,
    seed: int,
) -> dict[str, Any]:
    env = JointPnPEnv(actual_machine, source_xy, seed)
    frames: list[np.ndarray] = []
    qpos: list[np.ndarray] = []
    effective: list[np.ndarray] = []
    initial_payload = env.payload_xyz()
    max_lift_z = float(initial_payload[2])
    try:
        for action in program.published_actions:
            frames.append(env.frame())
            qpos.append(env.arm_qpos())
            effective.append(env.step(action))
            max_lift_z = max(max_lift_z, float(env.payload_xyz()[2]))
        metrics = outcome_metrics(env, initial_payload, max_lift_z)
    finally:
        env.close()
    return {
        "frames": frames,
        "qpos": np.asarray(qpos, dtype=np.float32),
        "effective_actions": np.asarray(effective, dtype=np.float32),
        "metrics": metrics,
    }


def labeled_panel(frame: np.ndarray, title: str, subtitle: str, success: bool) -> np.ndarray:
    canvas = Image.new("RGB", (RESOLUTION, RESOLUTION + HEADER_HEIGHT), (16, 16, 16))
    canvas.paste(Image.fromarray(frame), (0, HEADER_HEIGHT))
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 6), title, fill=(80, 220, 110) if success else (245, 90, 80))
    draw.text((6, 25), subtitle, fill=(205, 205, 205))
    return np.asarray(canvas, dtype=np.uint8)


def write_grid_video(
    path: Path,
    actual_machine: LastJointMachine,
    candidate_labels: list[str],
    programs: list[ActionProgram],
    rollouts: list[dict[str, Any]],
) -> None:
    frame_count = max(len(result["frames"]) for result in rollouts)
    writer = imageio.get_writer(
        path,
        fps=FPS,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=16,
        ffmpeg_params=["-crf", "18", "-preset", "medium"],
    )
    try:
        for frame_index in range(frame_count):
            panels = []
            for label, program, result in zip(candidate_labels, programs, rollouts, strict=True):
                frames = result["frames"]
                frame = frames[min(frame_index, len(frames) - 1)]
                phase = program.phases[min(frame_index, len(program.phases) - 1)]
                success = bool(result["metrics"]["success"])
                panels.append(
                    labeled_panel(
                        frame,
                        label,
                        f"src={program.source_id} | {phase}",
                        success,
                    )
                )
            writer.append_data(np.concatenate(panels, axis=1))
    finally:
        writer.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_DEFAULT)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text())
    output = args.output.resolve()
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(output)
        shutil.rmtree(output)
    videos_dir = output / "videos"
    videos_dir.mkdir(parents=True)

    seed = int(config["seed"])
    source_xy = np.asarray(config["source_object_position"]["source_plate_xy_m"], dtype=np.float64)
    machines = build_machine_grid(config)
    targets, closures, phases, nominal_metadata = extract_nominal_joint_targets(source_xy, seed)

    demo_indices = [int(index) for index in config["demo"]["actual_machine_indices"]]
    source_specs = config["demo"]["candidate_action_sources"]
    unique_sources: dict[str, LastJointMachine] = {NOMINAL_MACHINE.machine_id: NOMINAL_MACHINE}
    for actual_index in demo_indices:
        unique_sources[machines[actual_index].machine_id] = machines[actual_index]
        for value in source_specs[str(actual_index)]:
            if isinstance(value, int):
                unique_sources[machines[value].machine_id] = machines[value]

    programs = {
        source_id: calibrate_program(machine, source_xy, seed, targets, closures, phases)
        for source_id, machine in unique_sources.items()
    }

    manifest: dict[str, Any] = {
        "date": "2026-08-20",
        "machine": "hai-machine",
        "physics": "MuJoCo physical grasp; no attachment, qpos object tracking, or collision suppression",
        "controller": "JOINT_POSITION",
        "published_action": "8-D normalized joint-position delta command [joint0..joint6, absolute gripper]",
        "fixed_source_plate_xy_m": source_xy.tolist(),
        "machine_grid": [asdict(machine) for machine in machines],
        "nominal_trajectory": nominal_metadata,
        "calibrated_action_sources": {
            source_id: {
                "source_machine": asdict(program.source_machine),
                "frame_count": int(len(program.published_actions)),
                "source_rollout_metrics": program.source_metrics,
            }
            for source_id, program in programs.items()
        },
        "grid_videos": [],
    }

    for grid_index, actual_index in enumerate(demo_indices, start=1):
        actual = machines[actual_index]
        requested_sources = source_specs[str(actual_index)]
        source_machines: list[LastJointMachine] = []
        labels: list[str] = []
        for value in requested_sources:
            if value == "self":
                source_machines.append(actual)
                labels.append("SELF-CORRECTED")
            elif value == "nominal":
                source_machines.append(NOMINAL_MACHINE)
                labels.append("NOMINAL ACTION")
            else:
                source_machines.append(machines[int(value)])
                labels.append(f"OTHER M{int(value):02d}")
        selected_programs = [programs[machine.machine_id] for machine in source_machines]
        rollouts = [replay_program(actual, program, source_xy, seed) for program in selected_programs]
        path = videos_dir / f"{grid_index:02d}_actual_m{actual.index:02d}_{actual.machine_id}_four_action_grid.mp4"
        write_grid_video(path, actual, labels, selected_programs, rollouts)
        row = {
            "grid_index": grid_index,
            "actual_machine": asdict(actual),
            "video": str(path),
            "columns": [
                {
                    "label": label,
                    "action_source": asdict(source_machine),
                    "metrics": rollout["metrics"],
                }
                for label, source_machine, rollout in zip(labels, source_machines, rollouts, strict=True)
            ],
        }
        manifest["grid_videos"].append(row)
        outcomes = ", ".join(
            f"{label}={'success' if rollout['metrics']['success'] else 'fail'}"
            for label, rollout in zip(labels, rollouts, strict=True)
        )
        print(f"grid {grid_index}/3 actual={actual.machine_id}: {outcomes}", flush=True)

    (output / "demo_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote demo to {output}", flush=True)


if __name__ == "__main__":
    main()
