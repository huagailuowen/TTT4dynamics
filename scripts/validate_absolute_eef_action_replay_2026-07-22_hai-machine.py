#!/usr/bin/env python3
"""Validate the derived absolute-EEF-action dataset offline and in LIBERO."""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation


os.environ.setdefault("MUJOCO_GL", "egl")

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DATASET = (
    REPO_ROOT
    / "data/various_actions"
    / "libero_push_box_dense_play_mu0004_0025_0070_0130_50each_200eps_lerobot_2026-07-20_hai-machine"
)
ABSOLUTE_DATASET = (
    REPO_ROOT
    / "data/various_actions"
    / "libero_push_box_dense_play_mu0004_0025_0070_0130_50each_200eps_absolute_eef_action_lerobot_2026-07-20_hai-machine"
)
CONFIG_PATH = (
    REPO_ROOT
    / "configs/libero_push_box_dense_play_4friction_50each_200eps_lerobot_2026-07-20_hai-machine.json"
)
COLLECTOR_PATH = (
    REPO_ROOT
    / "scripts/collect_libero_push_box_dense_play_4friction_50each_200eps_lerobot_2026-07-20_hai-machine.py"
)
DEFAULT_REPORT = (
    REPO_ROOT
    / "outputs/pushbox/validation/absolute_eef_action_replay_2026-07-22_hai-machine.json"
)

ACTION_NAMES = [
    "target_eef_x_m",
    "target_eef_y_m",
    "target_eef_z_m",
    "target_eef_axis_x_rad",
    "target_eef_axis_y_rad",
    "target_eef_axis_z_rad",
    "gripper_open",
]
TRANSLATION_SCALE_M = 0.5
ROTATION_SCALE_RAD = 0.5
OFFLINE_TOLERANCE = 2e-6
REPLAY_EEF_POSITION_TOLERANCE_M = 2e-4
REPLAY_EEF_ORIENTATION_TOLERANCE_RAD = 2e-4
REPLAY_BOX_POSITION_TOLERANCE_M = 2e-4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE_DATASET)
    parser.add_argument("--absolute", type=Path, default=ABSOLUTE_DATASET)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--episodes", type=int, nargs="*")
    return parser.parse_args()


def load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def json_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def episode_path(root: Path, episode_index: int) -> Path:
    chunk = int(episode_index) // 1000
    return root / f"data/chunk-{chunk:03d}/episode_{int(episode_index):06d}.parquet"


def fixed_list_numpy(table: Any, column: str, dtype: Any = np.float64) -> np.ndarray:
    return np.asarray(table[column].to_pylist(), dtype=dtype)


def vector_stats(values: np.ndarray) -> dict[str, np.ndarray | int]:
    numeric = np.asarray(values, dtype=np.float64)
    return {
        "min": numeric.min(axis=0),
        "max": numeric.max(axis=0),
        "mean": numeric.mean(axis=0),
        "std": numeric.std(axis=0),
        "count": int(numeric.shape[0]),
    }


def select_stress_episodes(metadata: list[dict[str, Any]]) -> list[int]:
    selected: list[int] = []
    frictions = sorted({float(row["friction_mu"]) for row in metadata})
    for friction in frictions:
        candidates = [row for row in metadata if np.isclose(float(row["friction_mu"]), friction)]

        def score(row: dict[str, Any]) -> tuple[float, float]:
            metrics = row.get("metrics", {})
            return (
                float(metrics.get("max_single_impulse_displacement_m", 0.0)),
                float(metrics.get("max_box_planar_speed_mps", 0.0)),
            )

        selected.append(int(max(candidates, key=score)["episode_index"]))
    return selected


def offline_validation(source: Path, absolute: Path) -> dict[str, Any]:
    source_parquets = sorted((source / "data").rglob("*.parquet"))
    absolute_parquets = sorted((absolute / "data").rglob("*.parquet"))
    if len(source_parquets) != len(absolute_parquets):
        raise RuntimeError("Source and absolute datasets have different episode counts")

    stats_rows = {
        int(row["episode_index"]): row["stats"]["action"]
        for row in json_rows(absolute / "meta/episodes_stats.jsonl")
    }
    info = json.loads((absolute / "meta/info.json").read_text(encoding="utf-8"))

    max_translation_formula_error = 0.0
    max_orientation_formula_error = 0.0
    max_gripper_error = 0.0
    max_stats_error = 0.0
    max_rotation_delta = 0.0
    non_action_column_mismatches: list[dict[str, Any]] = []
    total_frames = 0

    for ordinal, (source_path, absolute_path) in enumerate(zip(source_parquets, absolute_parquets), start=1):
        source_table = pq.read_table(source_path)
        absolute_table = pq.read_table(absolute_path)
        if source_table.num_rows != absolute_table.num_rows:
            raise RuntimeError(f"Frame-count mismatch: {source_path.name}")

        for column in source_table.column_names:
            if column != "action" and not source_table[column].equals(absolute_table[column]):
                non_action_column_mismatches.append({"episode_file": source_path.name, "column": column})

        states = fixed_list_numpy(source_table, "observation.state")
        relative = fixed_list_numpy(source_table, "action")
        targets = fixed_list_numpy(absolute_table, "action")
        total_frames += int(source_table.num_rows)

        expected_xyz = states[:, :3] + np.clip(relative[:, :3], -1.0, 1.0) * TRANSLATION_SCALE_M
        max_translation_formula_error = max(
            max_translation_formula_error,
            float(np.max(np.abs(targets[:, :3] - expected_xyz))),
        )

        max_rotation_delta = max(max_rotation_delta, float(np.max(np.abs(relative[:, 3:6]))))
        expected_orientation = np.repeat(states[:1, 3:6], repeats=states.shape[0], axis=0)
        max_orientation_formula_error = max(
            max_orientation_formula_error,
            float(np.max(np.abs(targets[:, 3:6] - expected_orientation))),
        )
        max_gripper_error = max(
            max_gripper_error,
            float(np.max(np.abs(targets[:, 6] - relative[:, 6]))),
        )

        episode_index = int(fixed_list_numpy(source_table, "episode_index").reshape(-1)[0])
        computed_stats = vector_stats(targets)
        stored_stats = stats_rows[episode_index]
        for key in ("min", "max", "mean", "std"):
            max_stats_error = max(
                max_stats_error,
                float(np.max(np.abs(np.asarray(stored_stats[key], dtype=np.float64) - computed_stats[key]))),
            )
        if int(stored_stats["count"][0]) != int(computed_stats["count"]):
            raise RuntimeError(f"Action stats count mismatch in episode {episode_index}")
        if ordinal % 50 == 0:
            print(f"offline validation {ordinal}/{len(source_parquets)}")

    source_videos = sorted((source / "videos").rglob("*.mp4"))
    same_inode_videos = 0
    missing_video_pairs: list[str] = []
    for source_video in source_videos:
        relative_path = source_video.relative_to(source)
        absolute_video = absolute / relative_path
        if not absolute_video.is_file():
            missing_video_pairs.append(str(relative_path))
        elif os.stat(source_video).st_ino == os.stat(absolute_video).st_ino:
            same_inode_videos += 1

    checks = {
        "episode_count": len(source_parquets),
        "total_frames": total_frames,
        "action_feature_names": info["features"]["action"]["names"],
        "action_feature_names_correct": info["features"]["action"]["names"] == ACTION_NAMES,
        "max_translation_formula_error_m": max_translation_formula_error,
        "max_orientation_formula_error_rad": max_orientation_formula_error,
        "max_source_rotation_delta": max_rotation_delta,
        "max_gripper_error": max_gripper_error,
        "max_episode_stats_error": max_stats_error,
        "non_action_column_mismatches": non_action_column_mismatches,
        "source_video_count": len(source_videos),
        "same_inode_video_count": same_inode_videos,
        "missing_video_pairs": missing_video_pairs,
    }
    checks["passed"] = bool(
        checks["action_feature_names_correct"]
        and max_translation_formula_error <= OFFLINE_TOLERANCE
        and max_orientation_formula_error <= OFFLINE_TOLERANCE
        and max_rotation_delta <= OFFLINE_TOLERANCE
        and max_gripper_error <= OFFLINE_TOLERANCE
        and max_stats_error <= OFFLINE_TOLERANCE
        and not non_action_column_mismatches
        and same_inode_videos == len(source_videos)
        and not missing_video_pairs
    )
    return checks


def dataset_state(module: Any, observation: dict[str, Any]) -> np.ndarray:
    return np.asarray(module.source.base._obs_to_state(observation), dtype=np.float64)


def dataset_gripper_to_env(gripper_open: float) -> float:
    return float(np.clip(1.0 - 2.0 * float(gripper_open), -1.0, 1.0))


def absolute_target_to_env_action(target: np.ndarray, current_state: np.ndarray) -> np.ndarray:
    action = np.zeros(7, dtype=np.float64)
    action[:3] = (np.asarray(target[:3]) - np.asarray(current_state[:3])) / TRANSLATION_SCALE_M
    target_orientation = Rotation.from_rotvec(np.asarray(target[3:6], dtype=np.float64)).as_matrix()
    current_orientation = Rotation.from_rotvec(np.asarray(current_state[3:6], dtype=np.float64)).as_matrix()
    rotation_error = target_orientation @ current_orientation.T
    action[3:6] = Rotation.from_matrix(rotation_error).as_rotvec() / ROTATION_SCALE_RAD
    action[:6] = np.clip(action[:6], -1.0, 1.0)
    action[6] = dataset_gripper_to_env(float(target[6]))
    return action


def make_env(module: Any, *, friction: float, seed: int, bddl_file: Path) -> Any:
    for dependency in (module.play.base, module.source.demo):
        dependency.FRICTION_MU = float(friction)
    case = module.play.base.build_demo_case(str(bddl_file))
    return module.play.base.LiberoPushBoxEnv(case, repo_root=REPO_ROOT, seed=int(seed))


def replay(
    module: Any,
    *,
    actions: np.ndarray,
    mode: str,
    friction: float,
    seed: int,
    bddl_file: Path,
    source_relative_actions: np.ndarray,
) -> dict[str, np.ndarray]:
    env = make_env(module, friction=friction, seed=seed, bddl_file=bddl_file)
    states: list[np.ndarray] = []
    boxes: list[np.ndarray] = []
    issued_env_actions: list[np.ndarray] = []
    try:
        observation = env.reset()
        for frame_index in range(actions.shape[0]):
            current_state = dataset_state(module, observation)
            states.append(current_state)
            boxes.append(np.asarray(env.box_pose()[0], dtype=np.float64))
            if frame_index == actions.shape[0] - 1:
                break
            if mode == "relative":
                env_action = np.asarray(actions[frame_index], dtype=np.float64).copy()
                env_action[6] = dataset_gripper_to_env(float(env_action[6]))
            elif mode == "absolute":
                env_action = absolute_target_to_env_action(actions[frame_index], current_state)
            else:
                raise ValueError(f"Unknown replay mode: {mode}")
            issued_env_actions.append(env_action.copy())
            observation, _, _, _ = env.step(env_action)
    finally:
        env.close()
    return {
        "states": np.asarray(states),
        "boxes": np.asarray(boxes),
        "issued_env_actions": np.asarray(issued_env_actions),
        "source_relative_actions": source_relative_actions[:-1],
    }


def rotation_distance_batch(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    distances: list[float] = []
    for left_vector, right_vector in zip(left, right):
        left_rotation = Rotation.from_rotvec(left_vector)
        right_rotation = Rotation.from_rotvec(right_vector)
        distances.append(float((left_rotation * right_rotation.inv()).magnitude()))
    return np.asarray(distances)


def replay_validation(
    source: Path,
    absolute: Path,
    metadata: list[dict[str, Any]],
    episode_indices: list[int],
) -> dict[str, Any]:
    module = load_module(COLLECTOR_PATH, "dense_play_absolute_eef_replay_validator_hai_machine")
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    module.configure_scene(config)
    bddl_files = sorted((source / "bddl").glob("*.bddl"))
    if len(bddl_files) != 1:
        raise RuntimeError(f"Expected one source BDDL, found {len(bddl_files)}")
    bddl_file = bddl_files[0]
    metadata_by_episode = {int(row["episode_index"]): row for row in metadata}

    results: list[dict[str, Any]] = []
    for ordinal, episode_index in enumerate(episode_indices, start=1):
        row = metadata_by_episode[int(episode_index)]
        source_table = pq.read_table(episode_path(source, episode_index))
        absolute_table = pq.read_table(episode_path(absolute, episode_index))
        recorded_states = fixed_list_numpy(source_table, "observation.state")
        relative_actions = fixed_list_numpy(source_table, "action")
        absolute_actions = fixed_list_numpy(absolute_table, "action")
        friction = float(row["friction_mu"])
        seed = int(row["accepted_seed"])

        print(
            f"replay {ordinal}/{len(episode_indices)} episode={episode_index} "
            f"mu={friction:.3f} frames={len(relative_actions)}"
        )
        relative_replay = replay(
            module,
            actions=relative_actions,
            mode="relative",
            friction=friction,
            seed=seed,
            bddl_file=bddl_file,
            source_relative_actions=relative_actions,
        )
        absolute_replay = replay(
            module,
            actions=absolute_actions,
            mode="absolute",
            friction=friction,
            seed=seed,
            bddl_file=bddl_file,
            source_relative_actions=relative_actions,
        )

        relative_states = relative_replay["states"]
        absolute_states = absolute_replay["states"]
        relative_boxes = relative_replay["boxes"]
        absolute_boxes = absolute_replay["boxes"]

        relative_recorded_position_error = np.linalg.norm(relative_states[:, :3] - recorded_states[:, :3], axis=1)
        absolute_recorded_position_error = np.linalg.norm(absolute_states[:, :3] - recorded_states[:, :3], axis=1)
        replay_position_difference = np.linalg.norm(relative_states[:, :3] - absolute_states[:, :3], axis=1)
        relative_recorded_orientation_error = rotation_distance_batch(relative_states[:, 3:6], recorded_states[:, 3:6])
        absolute_recorded_orientation_error = rotation_distance_batch(absolute_states[:, 3:6], recorded_states[:, 3:6])
        replay_orientation_difference = rotation_distance_batch(relative_states[:, 3:6], absolute_states[:, 3:6])
        box_difference = np.linalg.norm(relative_boxes - absolute_boxes, axis=1)

        action_norms = np.linalg.norm(relative_actions[:-1, :3], axis=1)
        probe_index = int(np.argmax(action_norms))
        probe = {
            "frame_index": probe_index,
            "recorded_state_eef_xyz_m": recorded_states[probe_index, :3],
            "absolute_target_eef_xyz_m": absolute_actions[probe_index, :3],
            "target_minus_state_m": absolute_actions[probe_index, :3] - recorded_states[probe_index, :3],
            "source_relative_action_xyz": relative_actions[probe_index, :3],
            "absolute_adapter_env_action_xyz": absolute_replay["issued_env_actions"][probe_index, :3],
            "recorded_next_eef_xyz_m": recorded_states[probe_index + 1, :3],
            "realized_next_step_delta_m": recorded_states[probe_index + 1, :3] - recorded_states[probe_index, :3],
            "target_error_after_one_step_m": float(
                np.linalg.norm(absolute_actions[probe_index, :3] - recorded_states[probe_index + 1, :3])
            ),
        }

        result = {
            "episode_index": episode_index,
            "friction_mu": friction,
            "family": row.get("family"),
            "accepted_seed": seed,
            "frame_count": len(relative_actions),
            "max_relative_replay_vs_recorded_eef_position_error_m": float(relative_recorded_position_error.max()),
            "max_absolute_replay_vs_recorded_eef_position_error_m": float(absolute_recorded_position_error.max()),
            "max_relative_vs_absolute_replay_eef_position_difference_m": float(replay_position_difference.max()),
            "max_relative_replay_vs_recorded_eef_orientation_error_rad": float(relative_recorded_orientation_error.max()),
            "max_absolute_replay_vs_recorded_eef_orientation_error_rad": float(absolute_recorded_orientation_error.max()),
            "max_relative_vs_absolute_replay_eef_orientation_difference_rad": float(replay_orientation_difference.max()),
            "max_relative_vs_absolute_replay_box_position_difference_m": float(box_difference.max()),
            "final_relative_vs_absolute_replay_box_position_difference_m": float(box_difference[-1]),
            "max_absolute_adapter_vs_source_relative_translation_action_difference": float(
                np.max(
                    np.abs(
                        absolute_replay["issued_env_actions"][:, :3]
                        - relative_replay["source_relative_actions"][:, :3]
                    )
                )
            ),
            "probe_at_max_translation_action": probe,
        }
        result["passed"] = bool(
            result["max_absolute_replay_vs_recorded_eef_position_error_m"]
            <= REPLAY_EEF_POSITION_TOLERANCE_M
            and result["max_relative_vs_absolute_replay_eef_position_difference_m"]
            <= REPLAY_EEF_POSITION_TOLERANCE_M
            and result["max_absolute_replay_vs_recorded_eef_orientation_error_rad"]
            <= REPLAY_EEF_ORIENTATION_TOLERANCE_RAD
            and result["max_relative_vs_absolute_replay_eef_orientation_difference_rad"]
            <= REPLAY_EEF_ORIENTATION_TOLERANCE_RAD
            and result["max_relative_vs_absolute_replay_box_position_difference_m"]
            <= REPLAY_BOX_POSITION_TOLERANCE_M
        )
        results.append(result)

    return {
        "sampled_episode_indices": episode_indices,
        "thresholds": {
            "eef_position_m": REPLAY_EEF_POSITION_TOLERANCE_M,
            "eef_orientation_rad": REPLAY_EEF_ORIENTATION_TOLERANCE_RAD,
            "box_position_m": REPLAY_BOX_POSITION_TOLERANCE_M,
        },
        "episodes": results,
        "passed": all(result["passed"] for result in results),
    }


def main() -> None:
    args = parse_args()
    source = args.source.expanduser().resolve()
    absolute = args.absolute.expanduser().resolve()
    report_path = args.report.expanduser().resolve()
    metadata = json_rows(absolute / "meta/push_box_episode_metadata.jsonl")
    episode_indices = args.episodes if args.episodes else select_stress_episodes(metadata)

    print("running full offline validation")
    offline = offline_validation(source, absolute)
    print(f"offline_passed={offline['passed']}")
    print(f"selected_replay_episodes={episode_indices}")
    simulation = replay_validation(source, absolute, metadata, [int(index) for index in episode_indices])

    report = {
        "created_at": dt.datetime.now().isoformat(),
        "source_dataset": str(source),
        "absolute_dataset": str(absolute),
        "action_definition": (
            "absolute commanded OSC EEF target at observation_t; never observation.state[t+1]"
        ),
        "offline_validation": offline,
        "simulation_replay_validation": simulation,
        "passed": bool(offline["passed"] and simulation["passed"]),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(to_jsonable(report), indent=2) + "\n", encoding="utf-8")
    print(f"report={report_path}")
    print(f"passed={report['passed']}")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
