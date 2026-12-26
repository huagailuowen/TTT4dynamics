#!/usr/bin/env python3
"""Collect 20 joint-1 gains x 3 positions x 10 source actions as LeRobot."""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np


REPO = Path(__file__).resolve().parents[1]
BASE_COLLECTOR = REPO / "scripts" / (
    "collect_libero_last_joint_source_state_action_bank_20machine_3position_"
    "10source_600eps_lerobot_2026-08-20_hai-machine.py"
)
SUPPORT_SCRIPT = REPO / "scripts" / (
    "render_libero_second_joint_gain_reference_state_action_bank_support_"
    "2026-08-29_hai-machine.py"
)
CONFIG_DEFAULT = REPO / "configs" / "various_machine_dynamics" / (
    "second_joint_gain_source_state_action_bank_20machine_3position_10source_"
    "600eps_lerobot_2026-08-29_hai-machine.json"
)
OUTPUT_DEFAULT = REPO / "data" / "various_machine_dynamics" / (
    "libero_second_joint_gain_source_state_action_bank_20machine_3position_"
    "10source_600eps_lerobot_2026-08-29_hai-machine"
)
TASK_PROMPT = (
    "physically grasp the object from the white plate and place it on the "
    "fixed blue plate"
)
META_DATE = "2026-08-29"


def load_local_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


base = load_local_module("second_joint_gain_base_collector", BASE_COLLECTOR)
support = load_local_module("second_joint_gain_collection_support", SUPPORT_SCRIPT)
base.preview = support
base.TASK_PROMPT = TASK_PROMPT
base_dataset_features = base.dataset_features


def machine_id(gain: float) -> str:
    return f"j2_g{int(round(gain * 1000.0)):04d}"


def machine_dict(machine: Any) -> dict[str, Any]:
    return {
        "index": int(machine.index),
        "machine_id": str(machine.machine_id),
        "affected_joint_index_zero_based": 1,
        "joint1_initial_offset_deg": 0.0,
        "joint1_command_response_gain": float(
            machine.joint1_command_response_gain
        ),
    }


def machine_vector(machine: Any) -> np.ndarray:
    return np.asarray(
        [0.0, machine.joint1_command_response_gain], dtype=np.float32
    )


def build_machine_grid(config: dict[str, Any]) -> list[Any]:
    machines = []
    for index, gain in enumerate(config["machine_grid"]["command_response_gain"]):
        machine = support.SecondJointGainMachine(
            index=index,
            machine_id=machine_id(float(gain)),
            joint1_command_response_gain=float(gain),
        )
        machine.validate()
        machines.append(machine)
    if len(machines) != 20:
        raise RuntimeError(f"Expected 20 gain settings, got {len(machines)}")
    return machines


def nominal_machine() -> Any:
    return support.SecondJointGainMachine(
        index=-1,
        machine_id="nominal_j2_g1000",
        joint1_command_response_gain=1.0,
    )


def candidate_sources(target: Any, machines: list[Any]) -> list[Any]:
    anchor_indices = [0, 3, 4, 7, 10, 13, 16, 19]
    chosen = [target, nominal_machine()]
    used = {int(target.index)}
    for index in anchor_indices:
        if index not in used:
            chosen.append(machines[index])
            used.add(index)
        if len(chosen) == 10:
            return chosen
    remaining = [machine for machine in machines if int(machine.index) not in used]
    remaining.sort(
        key=lambda machine: abs(
            machine.joint1_command_response_gain
            - target.joint1_command_response_gain
        ),
        reverse=True,
    )
    chosen.extend(remaining[: 10 - len(chosen)])
    if len(chosen) != 10 or len({item.machine_id for item in chosen}) != 10:
        raise RuntimeError(f"Invalid candidate source set for {target.machine_id}")
    return chosen


def dataset_features() -> dict[str, dict[str, Any]]:
    features = base_dataset_features()
    features["target_machine_parameters"]["names"] = [
        "joint1_initial_offset_deg",
        "joint1_response_gain",
    ]
    features["source_machine_parameters"]["names"] = [
        "joint1_initial_offset_deg",
        "joint1_response_gain",
    ]
    return features


base.machine_dict = machine_dict
base.machine_vector = machine_vector


def save_collection_plan(
    output: Path,
    config: dict[str, Any],
    target_machines: list[Any],
    machine_grid: list[Any],
    perturbations: np.ndarray,
) -> None:
    meta = output / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    plan = {
        "config": config,
        "target_machines": [machine_dict(machine) for machine in target_machines],
        "machine_grid": [machine_dict(machine) for machine in machine_grid],
        "candidate_source_machine_ids": {
            str(machine.index): [
                source.machine_id
                for source in candidate_sources(machine, machine_grid)
            ]
            for machine in target_machines
        },
        "initial_command_perturbations_deg_target_position_candidate_joint4_5_6": (
            perturbations
        ),
        "episode_order": (
            "target joint-1 gain, white-plate grasp position, candidate source action"
        ),
        "reproduction": (
            "Use zero machine offsets and the stored episode reset perturbation. "
            "Place the white plate at the stored grasp position and apply the "
            "stored source absolute action sequence open-loop while scaling only "
            "controller joint index 1 by the target response gain."
        ),
    }
    (meta / f"collection_plan_{META_DATE}_hai-machine.json").write_text(
        json.dumps(base.jsonable(plan), indent=2) + "\n", encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIG_DEFAULT)
    parser.add_argument("--output", type=Path, default=OUTPUT_DEFAULT)
    parser.add_argument("--video-crf", type=int, default=18)
    parser.add_argument("--target-start", type=int, default=0)
    parser.add_argument("--target-stop", type=int, default=20)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    seed = int(config["seed"])
    grasp_positions = config["grasp_positions"]
    if len(grasp_positions) != 3:
        raise ValueError("Exactly three white-plate grasp positions are required")
    target_xy = np.asarray(config["target_plate_xy_m"], dtype=np.float64)
    machine_grid = build_machine_grid(config)
    target_count = int(config["episode_layout"]["target_machine_count"])
    target_start = max(0, int(args.target_start))
    target_stop = min(target_count, int(args.target_stop))
    if target_start >= target_stop:
        raise ValueError(f"Invalid target range [{target_start}, {target_stop})")
    machines = machine_grid[target_start:target_stop]
    position_count = len(grasp_positions)
    candidate_count = 10
    perturbations = base.latin_hypercube_episode_starts(
        seed, target_count, position_count, candidate_count
    )
    expected_episodes = len(machines) * position_count * candidate_count

    if args.output.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"Output exists: {args.output}; pass --overwrite to replace it"
            )
        shutil.rmtree(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    support.install_bddl_override()
    base.install_high_quality_video_encoder(args.video_crf)
    nominal_trajectories = []
    nominal_metadata: dict[str, Any] = {}
    for position_index, position in enumerate(grasp_positions):
        source_xy = np.asarray(position["source_plate_xy_m"], dtype=np.float64)
        targets, closures, phases, position_metadata = (
            support.bank.demo.extract_nominal_joint_targets(
                source_xy, seed + position_index
            )
        )
        nominal_trajectories.append((targets, closures, phases))
        nominal_metadata[str(position["label"])] = position_metadata

    dataset = base.LeRobotDataset.create(
        repo_id=(
            "local/libero_second_joint_gain_source_state_action_bank_"
            f"targets_{target_start:02d}_{target_stop - 1:02d}_hai_machine"
        ),
        root=args.output,
        fps=base.FPS,
        features=dataset_features(),
        use_videos=True,
    )
    save_collection_plan(
        args.output, config, machines, machine_grid, perturbations
    )
    meta = args.output / "meta"
    (meta / f"nominal_trajectory_metadata_{META_DATE}_hai-machine.json").write_text(
        json.dumps(base.jsonable(nominal_metadata), indent=2) + "\n",
        encoding="utf-8",
    )
    banks_dir = meta / "source_action_banks"
    banks_dir.mkdir(parents=True, exist_ok=True)
    records_path = meta / f"episode_configs_and_outcomes_{META_DATE}_hai-machine.jsonl"
    progress_path = meta / f"collection_progress_{META_DATE}_hai-machine.json"

    completed_episodes = 0
    for target_machine in machines:
        target_index = int(target_machine.index)
        sources = candidate_sources(target_machine, machine_grid)
        for position_index, position in enumerate(grasp_positions):
            source_xy = np.asarray(position["source_plate_xy_m"], dtype=np.float64)
            position_label = str(position["label"])
            targets, closures, phases = nominal_trajectories[position_index]
            for candidate_index, source in enumerate(sources):
                global_episode_index = (
                    target_index * position_count * candidate_count
                    + position_index * candidate_count
                    + candidate_index
                )
                perturbation = perturbations[
                    target_index, position_index, candidate_index
                ]
                scene_seed = (
                    seed
                    + target_index * 1000
                    + position_index * 100
                    + candidate_index
                )
                program = support.calibrate_reference_state_program(
                    source,
                    source_xy,
                    scene_seed,
                    perturbation,
                    targets,
                    closures,
                    phases,
                )
                np.savez_compressed(
                    banks_dir / f"episode_{global_episode_index:06d}.npz",
                    actions=program.published_actions.astype(np.float32),
                    phases=np.asarray(
                        [base.PHASE_NAMES.index(phase) for phase in program.phases],
                        dtype=np.int64,
                    ),
                    target_machine_parameters=machine_vector(target_machine),
                    source_machine_parameters=machine_vector(source),
                    source_plate_xy_m=source_xy.astype(np.float32),
                    target_plate_xy_m=target_xy.astype(np.float32),
                    initial_command_perturbation_deg=perturbation.astype(np.float32),
                )
                metrics = base.collect_episode(
                    dataset,
                    target_machine,
                    source,
                    program,
                    source_xy,
                    target_xy,
                    scene_seed,
                    perturbation,
                    target_index,
                    position_index,
                    position_label,
                    candidate_index,
                    global_episode_index,
                )
                with records_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(metrics) + "\n")
                completed_episodes += 1
                progress = {
                    "completed_episodes": completed_episodes,
                    "expected_episodes": expected_episodes,
                    "target_start": target_start,
                    "target_stop": target_stop,
                    "global_episode_index": global_episode_index,
                    "last_target_machine_id": target_machine.machine_id,
                    "last_grasp_position_index": position_index,
                    "last_grasp_position_label": position_label,
                    "last_candidate_index": candidate_index,
                    "last_target_success": metrics["target_rollout_metrics"]["success"],
                }
                progress_path.write_text(
                    json.dumps(progress, indent=2) + "\n", encoding="utf-8"
                )
                print(
                    f"[{completed_episodes:03d}/{expected_episodes:03d}] "
                    f"global_episode={global_episode_index:03d} "
                    f"target={target_machine.machine_id} "
                    f"position={position_label} source={source.machine_id} "
                    f"success={metrics['target_rollout_metrics']['success']}",
                    flush=True,
                )

    print(
        f"Completed {completed_episodes} episodes for targets "
        f"[{target_start}, {target_stop}): {args.output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
