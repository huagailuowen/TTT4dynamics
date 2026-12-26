#!/usr/bin/env python3
"""Render cross-action PNP grids from randomized last-three-joint starts."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import shutil
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np


REPO = Path(__file__).resolve().parents[1]
BASE_DEMO_SCRIPT = REPO / "scripts/render_libero_last_joint_joint_position_cross_action_grid_demo_2026-08-20_hai-machine.py"
CONFIG_PATH = REPO / "configs/various_machine_dynamics/last_joint_joint_position_cross_action_random_start_20machine_2026-08-20_hai-machine.json"
OUTPUT_DEFAULT = REPO / "output/various_machine_dynamics/last_joint_joint_position_cross_action_random_start_grid_demo_2026-08-20_hai-machine"


def load_local_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


demo = load_local_module("last_joint_cross_action_random_start_support", BASE_DEMO_SCRIPT)
base = demo.base


class RandomStartJointPnPEnv(demo.JointPnPEnv):
    def __init__(
        self,
        machine: demo.LastJointMachine,
        source_xy: np.ndarray,
        seed: int,
        random_start_offsets_deg: np.ndarray,
    ):
        self.random_start_offsets_deg = np.asarray(random_start_offsets_deg, dtype=np.float64)
        if self.random_start_offsets_deg.shape != (3,):
            raise ValueError(
                f"random_start_offsets_deg must have shape (3,), got {self.random_start_offsets_deg.shape}"
            )
        if np.any(np.abs(self.random_start_offsets_deg) > 20.0):
            raise ValueError(f"Random start exceeds +/-20 deg: {self.random_start_offsets_deg}")
        super().__init__(machine, source_xy, seed)
        self._apply_random_start_offsets()
        self.obs = base.refresh_obs(self.inner)

    def _apply_random_start_offsets(self) -> None:
        qpos_indexes = np.asarray(self.robot._ref_joint_pos_indexes, dtype=np.int64)
        qvel_indexes = np.asarray(self.robot._ref_joint_vel_indexes, dtype=np.int64)
        for local_index, offset_deg in zip((4, 5, 6), self.random_start_offsets_deg, strict=True):
            self.inner.sim.data.qpos[qpos_indexes[local_index]] += math.radians(float(offset_deg))
            self.inner.sim.data.qvel[qvel_indexes[local_index]] = 0.0
        self.inner.sim.forward()
        self.robot.controller.update_initial_joints(self.arm_qpos())
        self.robot.controller.update(force=True)
        self.robot.controller.reset_goal()


def calibrate_program(
    source_machine: demo.LastJointMachine,
    source_xy: np.ndarray,
    seed: int,
    random_start_offsets_deg: np.ndarray,
    targets: np.ndarray,
    closures: np.ndarray,
    phases: list[str],
) -> demo.ActionProgram:
    env = RandomStartJointPnPEnv(
        source_machine,
        source_xy,
        seed,
        random_start_offsets_deg,
    )
    actions: list[np.ndarray] = []
    qpos: list[np.ndarray] = []
    expanded_phases: list[str] = []
    initial_payload = env.payload_xyz()
    max_lift_z = float(initial_payload[2])
    try:
        for index, (target, closure, phase) in enumerate(
            zip(targets, closures, phases, strict=True)
        ):
            phase_endpoint = index + 1 == len(phases) or phases[index + 1] != phase
            fixed_duration = phase in {"close", "release", "settle"}
            max_substeps = 1 if fixed_duration else (
                demo.MAX_SUBSTEPS_AT_PHASE_ENDPOINT
                if phase_endpoint
                else demo.MAX_SUBSTEPS_PER_WAYPOINT
            )
            for substep in range(max_substeps):
                current = env.arm_qpos()
                error = float(np.max(np.abs(target - current)))
                if substep > 0 and error <= demo.JOINT_TRACKING_TOLERANCE_RAD:
                    break
                action = demo.joint_delta_action(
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
        metrics = demo.outcome_metrics(env, initial_payload, max_lift_z)
    finally:
        env.close()
    return demo.ActionProgram(
        source_id=source_machine.machine_id,
        source_machine=source_machine,
        published_actions=np.asarray(actions, dtype=np.float32),
        source_qpos=np.asarray(qpos, dtype=np.float32),
        phases=expanded_phases,
        source_metrics=metrics,
    )


def replay_program(
    actual_machine: demo.LastJointMachine,
    program: demo.ActionProgram,
    source_xy: np.ndarray,
    seed: int,
    random_start_offsets_deg: np.ndarray,
) -> dict[str, Any]:
    env = RandomStartJointPnPEnv(
        actual_machine,
        source_xy,
        seed,
        random_start_offsets_deg,
    )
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
        metrics = demo.outcome_metrics(env, initial_payload, max_lift_z)
    finally:
        env.close()
    return {
        "frames": frames,
        "qpos": np.asarray(qpos, dtype=np.float32),
        "effective_actions": np.asarray(effective, dtype=np.float32),
        "metrics": metrics,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_DEFAULT)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text())
    base_config = json.loads((REPO / config["base_config"]).read_text())
    output = args.output.resolve()
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(output)
        shutil.rmtree(output)
    videos_dir = output / "videos"
    videos_dir.mkdir(parents=True)

    seed = int(config["seed"])
    source_xy = np.asarray(config["source_plate_xy_m"], dtype=np.float64)
    machines = demo.build_machine_grid(base_config)
    targets, closures, phases, nominal_metadata = demo.extract_nominal_joint_targets(
        source_xy, seed
    )
    demo_indices = [int(value) for value in config["demo"]["actual_machine_indices"]]
    source_specs = config["demo"]["candidate_action_sources"]
    random_starts = [
        np.asarray(value, dtype=np.float64)
        for value in config["random_initial_pose_scope"][
            "grid_offsets_deg_joint4_joint5_joint6"
        ]
    ]

    manifest: dict[str, Any] = {
        "date": "2026-08-20",
        "machine": "hai-machine",
        "physics": "MuJoCo physical grasp with randomized robot reset posture; no object attachment",
        "controller": "JOINT_POSITION",
        "fixed_source_plate_xy_m": source_xy.tolist(),
        "random_start_joint_indices_zero_based": [4, 5, 6],
        "machine_dynamics_joint_indices_zero_based": [6],
        "machine_grid": [asdict(machine) for machine in machines],
        "nominal_trajectory": nominal_metadata,
        "grid_videos": [],
    }

    for grid_index, (actual_index, random_start) in enumerate(
        zip(demo_indices, random_starts, strict=True), start=1
    ):
        actual = machines[actual_index]
        labels: list[str] = []
        source_machines: list[demo.LastJointMachine] = []
        for value in source_specs[str(actual_index)]:
            if value == "self":
                labels.append("SELF-CORRECTED")
                source_machines.append(actual)
            elif value == "nominal":
                labels.append("NOMINAL ACTION")
                source_machines.append(demo.NOMINAL_MACHINE)
            else:
                labels.append(f"OTHER M{int(value):02d}")
                source_machines.append(machines[int(value)])

        programs = [
            calibrate_program(
                source_machine,
                source_xy,
                seed,
                random_start,
                targets,
                closures,
                phases,
            )
            for source_machine in source_machines
        ]
        rollouts = [
            replay_program(actual, program, source_xy, seed, random_start)
            for program in programs
        ]
        path = videos_dir / (
            f"{grid_index:02d}_actual_m{actual.index:02d}_{actual.machine_id}_"
            f"random_last3_start_four_action_grid.mp4"
        )
        demo.write_grid_video(path, actual, labels, programs, rollouts)
        row = {
            "grid_index": grid_index,
            "actual_machine": asdict(actual),
            "random_start_offsets_deg_joint4_joint5_joint6": random_start.tolist(),
            "video": str(path),
            "columns": [
                {
                    "label": label,
                    "action_source": asdict(source_machine),
                    "action_source_calibration": program.source_metrics,
                    "replay_metrics": rollout["metrics"],
                }
                for label, source_machine, program, rollout in zip(
                    labels, source_machines, programs, rollouts, strict=True
                )
            ],
        }
        manifest["grid_videos"].append(row)
        outcomes = ", ".join(
            f"{label}={'success' if rollout['metrics']['success'] else 'fail'}"
            for label, rollout in zip(labels, rollouts, strict=True)
        )
        print(
            f"grid {grid_index}/3 actual={actual.machine_id} "
            f"random_start_deg={random_start.tolist()}: {outcomes}",
            flush=True,
        )

    (output / "demo_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote random-start demo to {output}", flush=True)


if __name__ == "__main__":
    main()
