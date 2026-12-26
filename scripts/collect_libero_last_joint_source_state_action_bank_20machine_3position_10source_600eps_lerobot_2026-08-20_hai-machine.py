#!/usr/bin/env python3
"""Collect 20 dynamics x 3 grasp positions x 10 actions as LeRobot."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Iterable

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
from PIL import Image


REPO = Path(__file__).resolve().parents[1]
CONFIG_DEFAULT = REPO / "configs" / "various_machine_dynamics" / (
    "last_joint_source_state_action_bank_20machine_3position_10source_600eps_"
    "lerobot_2026-08-20_hai-machine.json"
)
OUTPUT_DEFAULT = REPO / "data" / "various_machine_dynamics" / (
    "libero_last_joint_source_state_action_bank_20machine_3position_10source_"
    "600eps_lerobot_2026-08-20_hai-machine"
)
PREVIEW_SCRIPT = REPO / "scripts" / (
    "render_libero_last_joint_reference_state_action_bank_grid_demo_"
    "2026-08-20_hai-machine.py"
)
FPS = 20
RESOLUTION = 224
TASK_PROMPT = (
    "physically grasp the object from the white plate and place it on the "
    "fixed blue plate"
)
PHASE_NAMES = [
    "approach",
    "descend",
    "close",
    "lift",
    "transfer",
    "lower",
    "release",
    "settle",
]
ACTION_NAMES = [
    "source_joint_0_target_rad",
    "source_joint_1_target_rad",
    "source_joint_2_target_rad",
    "source_joint_3_target_rad",
    "source_joint_4_target_rad",
    "source_joint_5_target_rad",
    "source_joint_6_target_rad",
    "gripper_absolute_command",
]


def load_local_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


preview = load_local_module("ttt4d_last_joint_action_bank_preview", PREVIEW_SCRIPT)
from lerobot.datasets.lerobot_dataset import LeRobotDataset
import lerobot.datasets.lerobot_dataset as lerobot_dataset_module
import lerobot.datasets.video_utils as lerobot_video_utils


def install_high_quality_video_encoder(crf: int) -> None:
    original = lerobot_video_utils.encode_video_frames

    def encode_with_crf(*args, **kwargs):
        kwargs["vcodec"] = "h264"
        kwargs["crf"] = int(crf)
        return original(*args, **kwargs)

    lerobot_dataset_module.encode_video_frames = encode_with_crf


def jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def normalize_quat_xyzw(quat: Iterable[float]) -> np.ndarray:
    value = np.asarray(quat, dtype=np.float64)
    norm = float(np.linalg.norm(value))
    if norm < 1e-10:
        return np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return value / norm


def quat_to_continuous_rotvec(quat: Iterable[float]) -> np.ndarray:
    value = normalize_quat_xyzw(quat)
    vector = value[:3]
    vector_norm = float(np.linalg.norm(vector))
    if vector_norm < 1e-10:
        return np.zeros(3, dtype=np.float64)
    angle = 2.0 * math.atan2(vector_norm, float(value[3]))
    return vector / vector_norm * angle


def nested_attribute(root: Any, name: str) -> Any:
    pending = [root]
    visited: set[int] = set()
    while pending:
        item = pending.pop()
        if id(item) in visited:
            continue
        visited.add(id(item))
        if hasattr(item, name):
            return getattr(item, name)
        for child_name in ("bank", "demo", "base", "triple"):
            child = getattr(item, child_name, None)
            if child is not None:
                pending.append(child)
    raise AttributeError(f"Could not find {name} in the local module graph")


frame_images = nested_attribute(preview, "frame_images")


def machine_dict(machine: Any) -> dict[str, Any]:
    return {
        "index": int(machine.index),
        "machine_id": str(machine.machine_id),
        "joint6_initial_offset_deg": float(machine.joint6_initial_offset_deg),
        "joint6_command_response_gain": float(
            machine.joint6_command_response_gain
        ),
    }


def machine_vector(machine: Any) -> np.ndarray:
    return np.asarray(
        [
            machine.joint6_initial_offset_deg,
            machine.joint6_command_response_gain,
        ],
        dtype=np.float32,
    )


def machine_id(offset_deg: float, gain: float) -> str:
    sign = "m" if offset_deg < 0.0 else "p"
    magnitude = f"{abs(offset_deg):04.1f}".replace(".", "p")
    gain_code = int(round(gain * 100.0))
    return f"j7_{sign}{magnitude}_g{gain_code:03d}"


def build_machine_grid(config: dict[str, Any]) -> list[Any]:
    offsets = config["machine_grid"]["initial_offset_deg"]
    gains = config["machine_grid"]["command_response_gain"]
    machines: list[Any] = []
    for offset in offsets:
        for gain in gains:
            index = len(machines)
            machines.append(
                preview.bank.demo.LastJointMachine(
                    index=index,
                    machine_id=machine_id(float(offset), float(gain)),
                    joint6_initial_offset_deg=float(offset),
                    joint6_command_response_gain=float(gain),
                )
            )
    return machines


def nominal_machine() -> Any:
    return preview.bank.demo.LastJointMachine(
        index=-1,
        machine_id="nominal_j7_p00p0_g100",
        joint6_initial_offset_deg=0.0,
        joint6_command_response_gain=1.0,
    )


def candidate_sources(target: Any, machines: list[Any]) -> list[Any]:
    anchor_indices = [0, 3, 4, 7, 10, 13, 16, 19]
    chosen: list[Any] = [target, nominal_machine()]
    used = {int(target.index)}
    for index in anchor_indices:
        if index not in used:
            chosen.append(machines[index])
            used.add(index)
        if len(chosen) == 10:
            return chosen

    remaining = [machine for machine in machines if int(machine.index) not in used]
    remaining.sort(
        key=lambda machine: (
            abs(machine.joint6_initial_offset_deg - target.joint6_initial_offset_deg)
            / 40.0
            + abs(
                machine.joint6_command_response_gain
                - target.joint6_command_response_gain
            )
            / 0.5
        ),
        reverse=True,
    )
    chosen.extend(remaining[: 10 - len(chosen)])
    if len(chosen) != 10 or len({item.machine_id for item in chosen}) != 10:
        raise RuntimeError(f"Invalid candidate source set for {target.machine_id}")
    return chosen


def latin_hypercube_episode_starts(
    seed: int,
    target_count: int,
    position_count: int,
    candidate_count: int,
) -> np.ndarray:
    count = target_count * position_count * candidate_count
    rng = np.random.default_rng(seed + 1701)
    columns: list[np.ndarray] = []
    for _ in range(3):
        bins = (np.arange(count, dtype=np.float64) + rng.random(count)) / count
        columns.append(-20.0 + 40.0 * bins[rng.permutation(count)])
    return np.stack(columns, axis=1).reshape(
        target_count,
        position_count,
        candidate_count,
        3,
    )


def dataset_features() -> dict[str, dict[str, Any]]:
    return {
        "observation.images.image": {
            "dtype": "video",
            "shape": (3, RESOLUTION, RESOLUTION),
            "names": ["channel", "height", "width"],
        },
        "observation.images.wrist_image": {
            "dtype": "video",
            "shape": (3, RESOLUTION, RESOLUTION),
            "names": ["channel", "height", "width"],
        },
        "observation.state": {
            "dtype": "float32",
            "shape": (9,),
            "names": [
                "joint_0",
                "joint_1",
                "joint_2",
                "joint_3",
                "joint_4",
                "joint_5",
                "joint_6",
                "gripper_qpos_0",
                "gripper_qpos_1",
            ],
        },
        "observation.eef_state": {
            "dtype": "float32",
            "shape": (8,),
            "names": [
                "eef_x_m",
                "eef_y_m",
                "eef_z_m",
                "eef_axis_x_rad",
                "eef_axis_y_rad",
                "eef_axis_z_rad",
                "gripper_qpos_0",
                "gripper_qpos_1",
            ],
        },
        "observation.object_state": {
            "dtype": "float32",
            "shape": (24,),
            "names": [
                "payload_x",
                "payload_y",
                "payload_z",
                "payload_qx",
                "payload_qy",
                "payload_qz",
                "payload_qw",
                "source_x",
                "source_y",
                "source_z",
                "source_qx",
                "source_qy",
                "source_qz",
                "source_qw",
                "target_x",
                "target_y",
                "target_z",
                "target_qx",
                "target_qy",
                "target_qz",
                "target_qw",
                "payload_present",
                "source_present",
                "target_present",
            ],
        },
        "reference_joint_state": {
            "dtype": "float32",
            "shape": (7,),
            "names": [f"reference_joint_{index}" for index in range(7)],
        },
        "source_native_initial_joint_state": {
            "dtype": "float32",
            "shape": (7,),
            "names": [f"source_initial_joint_{index}" for index in range(7)],
        },
        "target_initial_joint_state": {
            "dtype": "float32",
            "shape": (7,),
            "names": [f"target_initial_joint_{index}" for index in range(7)],
        },
        "target_machine_parameters": {
            "dtype": "float32",
            "shape": (2,),
            "names": ["joint6_initial_offset_deg", "joint6_response_gain"],
        },
        "source_machine_parameters": {
            "dtype": "float32",
            "shape": (2,),
            "names": ["joint6_initial_offset_deg", "joint6_response_gain"],
        },
        "initial_command_perturbation_deg": {
            "dtype": "float32",
            "shape": (3,),
            "names": ["joint4_deg", "joint5_deg", "joint6_deg"],
        },
        "target_machine_index": {
            "dtype": "int64",
            "shape": (1,),
            "names": ["target_machine_index"],
        },
        "source_machine_index": {
            "dtype": "int64",
            "shape": (1,),
            "names": ["source_machine_index"],
        },
        "candidate_action_index": {
            "dtype": "int64",
            "shape": (1,),
            "names": ["candidate_action_index"],
        },
        "grasp_position_index": {
            "dtype": "int64",
            "shape": (1,),
            "names": ["grasp_position_index"],
        },
        "source_plate_xy_m": {
            "dtype": "float32",
            "shape": (2,),
            "names": ["source_plate_x_m", "source_plate_y_m"],
        },
        "target_plate_xy_m": {
            "dtype": "float32",
            "shape": (2,),
            "names": ["target_plate_x_m", "target_plate_y_m"],
        },
        "phase_index": {
            "dtype": "int64",
            "shape": (1,),
            "names": ["phase_index"],
        },
        "effective_controller_action": {
            "dtype": "float32",
            "shape": (8,),
            "names": [f"effective_{name}" for name in ACTION_NAMES],
        },
        "action": {
            "dtype": "float32",
            "shape": (8,),
            "names": ACTION_NAMES,
        },
    }


def refresh_observation(env: Any) -> None:
    try:
        env.obs = env.inner._get_observations(force_update=True)
    except TypeError:
        env.obs = env.inner._get_observations()


def body_pose_xyzw(env: Any, object_name: str) -> np.ndarray:
    obj = env.inner.get_object(object_name)
    body_id = env.inner.sim.model.body_name2id(obj.root_body)
    xyz = np.asarray(env.inner.sim.data.body_xpos[body_id], dtype=np.float64)
    wxyz = np.asarray(env.inner.sim.data.body_xquat[body_id], dtype=np.float64)
    return np.r_[xyz, wxyz[[1, 2, 3, 0]]]


def object_state(env: Any) -> np.ndarray:
    return np.r_[
        body_pose_xyzw(env, "cream_cheese_1"),
        body_pose_xyzw(env, "plate_1"),
        body_pose_xyzw(env, "plate_2"),
        np.ones(3, dtype=np.float64),
    ].astype(np.float32)


def robot_states(env: Any) -> tuple[np.ndarray, np.ndarray]:
    obs = env.obs
    quat = np.asarray(obs["robot0_eef_quat"], dtype=np.float64)
    rotvec = quat_to_continuous_rotvec(quat)
    gripper = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float64)[:2]
    eef = np.r_[
        np.asarray(obs["robot0_eef_pos"], dtype=np.float64),
        rotvec,
        gripper,
    ].astype(np.float32)
    joints = np.r_[env.joint_qpos(), gripper].astype(np.float32)
    return joints, eef


def collect_episode(
    dataset: Any,
    target_machine: Any,
    source_machine: Any,
    program: Any,
    source_xy: np.ndarray,
    target_xy: np.ndarray,
    scene_seed: int,
    perturbation_deg: np.ndarray,
    target_index: int,
    grasp_position_index: int,
    grasp_position_label: str,
    candidate_index: int,
    episode_index: int,
) -> dict[str, Any]:
    env_class = preview.SourceNativeAbsoluteJointEnv
    env_class.replay_initial_joint6_shift_deg = -float(
        source_machine.joint6_initial_offset_deg
    )
    try:
        env = env_class(target_machine, source_xy, scene_seed, perturbation_deg)
    finally:
        env_class.replay_initial_joint6_shift_deg = 0.0

    try:
        refresh_observation(env)
        target_initial_qpos = env.joint_qpos().copy()
        reference_qpos = np.asarray(
            program.source_metrics["reference_physical_joint_qpos_rad"],
            dtype=np.float32,
        )
        source_initial_qpos = np.asarray(
            program.source_metrics["source_native_initial_joint_state_rad"],
            dtype=np.float32,
        )
        initial_payload = env.payload_xyz().copy()
        max_lift_z = float(initial_payload[2])

        for frame_index, (action, phase) in enumerate(
            zip(program.published_actions, program.phases, strict=True)
        ):
            agent_image, wrist_image = frame_images(env.obs)
            joint_state, eef_state = robot_states(env)
            objects = object_state(env)
            effective_action = env.step(np.asarray(action, dtype=np.float64))
            max_lift_z = max(max_lift_z, float(env.payload_xyz()[2]))

            frame = {
                "observation.images.image": Image.fromarray(
                    np.asarray(agent_image, dtype=np.uint8)
                ),
                "observation.images.wrist_image": Image.fromarray(
                    np.asarray(wrist_image, dtype=np.uint8)
                ),
                "observation.state": joint_state,
                "observation.eef_state": eef_state,
                "observation.object_state": objects,
                "reference_joint_state": reference_qpos,
                "source_native_initial_joint_state": source_initial_qpos,
                "target_initial_joint_state": target_initial_qpos.astype(np.float32),
                "target_machine_parameters": machine_vector(target_machine),
                "source_machine_parameters": machine_vector(source_machine),
                "initial_command_perturbation_deg": perturbation_deg.astype(
                    np.float32
                ),
                "target_machine_index": np.asarray(
                    [target_machine.index], dtype=np.int64
                ),
                "source_machine_index": np.asarray(
                    [source_machine.index], dtype=np.int64
                ),
                "candidate_action_index": np.asarray(
                    [candidate_index], dtype=np.int64
                ),
                "grasp_position_index": np.asarray(
                    [grasp_position_index], dtype=np.int64
                ),
                "source_plate_xy_m": source_xy.astype(np.float32),
                "target_plate_xy_m": target_xy.astype(np.float32),
                "phase_index": np.asarray(
                    [PHASE_NAMES.index(phase)], dtype=np.int64
                ),
                "effective_controller_action": np.asarray(
                    effective_action, dtype=np.float32
                ),
                "action": np.asarray(action, dtype=np.float32),
            }
            dataset.add_frame(
                frame,
                task=TASK_PROMPT,
                timestamp=frame_index / FPS,
            )

        target_metrics = preview.bank.demo.outcome_metrics(
            env, initial_payload, max_lift_z
        )
        final_payload = env.payload_xyz().copy()
    finally:
        env.close()

    dataset.save_episode()
    return jsonable(
        {
            "episode_index": episode_index,
            "target_machine": machine_dict(target_machine),
            "source_machine": machine_dict(source_machine),
            "target_index": target_index,
            "grasp_position_index": grasp_position_index,
            "grasp_position_label": grasp_position_label,
            "source_plate_xy_m": source_xy,
            "target_plate_xy_m": target_xy,
            "candidate_action_index": candidate_index,
            "scene_seed": scene_seed,
            "initial_command_perturbation_deg_joint4_5_6": perturbation_deg,
            "reference_physical_joint_qpos_rad": reference_qpos,
            "source_native_initial_joint_state_rad": source_initial_qpos,
            "target_initial_joint_state_rad": target_initial_qpos,
            "source_program_metrics": program.source_metrics,
            "target_rollout_metrics": target_metrics,
            "initial_payload_xyz_m": initial_payload,
            "final_payload_xyz_m": final_payload,
            "frame_count": len(program.published_actions),
        }
    )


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
            "target machine, white-plate grasp position, candidate source action"
        ),
        "reproduction": (
            "Place the white plate at the stored grasp position and the blue plate "
            "at the fixed target position. Build the nominal reference state from "
            "the episode-specific perturbation, map it into the stored source "
            "dynamics, then interpret that source-native initial state and absolute "
            "action sequence with the target dynamics."
        ),
    }
    (meta / "collection_plan_2026-08-20_hai-machine.json").write_text(
        json.dumps(jsonable(plan), indent=2) + "\n", encoding="utf-8"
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
    config = json.loads(args.config.read_text())
    seed = int(config["seed"])
    grasp_positions = config["grasp_positions"]
    if len(grasp_positions) != 3:
        raise ValueError("Exactly three white-plate grasp positions are required")
    target_xy = np.asarray(
        config["target_plate_xy_m"], dtype=np.float64
    )
    machine_grid = build_machine_grid(config)
    target_count = int(config["episode_layout"]["target_machine_count"])
    target_start = max(0, int(args.target_start))
    target_stop = min(target_count, int(args.target_stop))
    if target_start >= target_stop:
        raise ValueError(
            f"Invalid target range [{target_start}, {target_stop})"
        )
    machines = machine_grid[target_start:target_stop]
    position_count = len(grasp_positions)
    candidate_count = 10
    perturbations = latin_hypercube_episode_starts(
        seed,
        target_count,
        position_count,
        candidate_count,
    )
    expected_episodes = len(machines) * position_count * candidate_count

    if args.output.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"Output exists: {args.output}; pass --overwrite to replace it"
            )
        shutil.rmtree(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    preview.install_bddl_override()
    install_high_quality_video_encoder(args.video_crf)
    nominal_trajectories: list[tuple[Any, Any, Any]] = []
    nominal_metadata: dict[str, Any] = {}
    for grasp_position_index, position in enumerate(grasp_positions):
        source_xy = np.asarray(position["source_plate_xy_m"], dtype=np.float64)
        targets, closures, phases, position_metadata = (
            preview.bank.demo.extract_nominal_joint_targets(
                source_xy,
                seed + grasp_position_index,
            )
        )
        nominal_trajectories.append((targets, closures, phases))
        nominal_metadata[str(position["label"])] = position_metadata
    dataset = LeRobotDataset.create(
        repo_id=(
            "local/libero_last_joint_source_state_action_bank_"
            f"targets_{target_start:02d}_{target_stop - 1:02d}_hai_machine"
        ),
        root=args.output,
        fps=FPS,
        features=dataset_features(),
        use_videos=True,
    )
    save_collection_plan(
        args.output,
        config,
        machines,
        machine_grid,
        perturbations,
    )
    meta = args.output / "meta"
    (meta / "nominal_trajectory_metadata_2026-08-20_hai-machine.json").write_text(
        json.dumps(jsonable(nominal_metadata), indent=2) + "\n",
        encoding="utf-8",
    )
    banks_dir = meta / "source_action_banks"
    banks_dir.mkdir(parents=True, exist_ok=True)
    records_path = meta / "episode_configs_and_outcomes_2026-08-20_hai-machine.jsonl"
    progress_path = meta / "collection_progress_2026-08-20_hai-machine.json"

    completed_episodes = 0
    for target_machine in machines:
        target_index = int(target_machine.index)
        sources = candidate_sources(target_machine, machine_grid)
        for grasp_position_index, position in enumerate(grasp_positions):
            source_xy = np.asarray(
                position["source_plate_xy_m"], dtype=np.float64
            )
            position_label = str(position["label"])
            targets, closures, phases = nominal_trajectories[grasp_position_index]
            for candidate_index, source in enumerate(sources):
                global_episode_index = (
                    target_index * position_count * candidate_count
                    + grasp_position_index * candidate_count
                    + candidate_index
                )
                perturbation = perturbations[
                    target_index,
                    grasp_position_index,
                    candidate_index,
                ]
                scene_seed = (
                    seed
                    + target_index * 1000
                    + grasp_position_index * 100
                    + candidate_index
                )
                program = preview.calibrate_reference_state_program(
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
                        [PHASE_NAMES.index(phase) for phase in program.phases],
                        dtype=np.int64,
                    ),
                    target_machine_parameters=machine_vector(target_machine),
                    source_machine_parameters=machine_vector(source),
                    source_plate_xy_m=source_xy.astype(np.float32),
                    target_plate_xy_m=target_xy.astype(np.float32),
                    initial_command_perturbation_deg=perturbation.astype(
                        np.float32
                    ),
                )
                metrics = collect_episode(
                    dataset,
                    target_machine,
                    source,
                    program,
                    source_xy,
                    target_xy,
                    scene_seed,
                    perturbation,
                    target_index,
                    grasp_position_index,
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
                    "last_grasp_position_index": grasp_position_index,
                    "last_grasp_position_label": position_label,
                    "last_candidate_index": candidate_index,
                    "last_target_success": metrics["target_rollout_metrics"][
                        "success"
                    ],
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
