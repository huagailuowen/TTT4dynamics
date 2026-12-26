#!/usr/bin/env python3
"""Derive an absolute commanded-EEF-action LeRobot dataset without rerolling video.

The source dataset stores normalized LIBERO OSC_POSE delta commands. This
converter reconstructs the absolute controller goal issued at observation_t;
it never substitutes the realized EEF state at observation_t+1 for an action.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import shutil
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation


REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DATASET = (
    REPO_ROOT
    / "data/various_actions"
    / "libero_push_box_dense_play_mu0004_0025_0070_0130_50each_200eps_lerobot_2026-07-20_hai-machine"
)
OUTPUT_DATASET = (
    REPO_ROOT
    / "data/various_actions"
    / "libero_push_box_dense_play_mu0004_0025_0070_0130_50each_200eps_absolute_eef_action_lerobot_2026-07-20_hai-machine"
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

# Exact controller path used for this rollout:
# OSC_POSE output_max[:3] = 0.05 m, then LiberoPushBoxEnv's push-phase
# controller scale is 10.0 from the first control step (ramp_steps=1).
OSC_TRANSLATION_OUTPUT_M = 0.05
PUSH_PHASE_CONTROLLER_SCALE = 10.0
OSC_ROTATION_OUTPUT_RAD = 0.5
TRANSLATION_DELTA_M = OSC_TRANSLATION_OUTPUT_M * PUSH_PHASE_CONTROLLER_SCALE


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE_DATASET)
    parser.add_argument("--output", type=Path, default=OUTPUT_DATASET)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def reconstruct_absolute_actions(table: pa.Table) -> np.ndarray:
    states = np.asarray(table["observation.state"].to_pylist(), dtype=np.float64)
    relative = np.asarray(table["action"].to_pylist(), dtype=np.float64)
    if states.ndim != 2 or states.shape[1] < 6:
        raise ValueError(f"Expected observation.state shape [N, >=6], got {states.shape}")
    if relative.ndim != 2 or relative.shape[1] != 7:
        raise ValueError(f"Expected action shape [N, 7], got {relative.shape}")

    clipped = np.clip(relative[:, :6], -1.0, 1.0)
    absolute = np.empty((relative.shape[0], 7), dtype=np.float64)

    # OSC computes this goal from the measured EEF pose at command time. It is
    # a commanded target, not the subsequently realized observation.state[t+1].
    absolute[:, :3] = states[:, :3] + clipped[:, :3] * TRANSLATION_DELTA_M

    # The controller initializes goal_ori from the episode's initial EEF
    # orientation. A zero rotation command leaves that goal unchanged. For a
    # non-zero command, robosuite left-multiplies the current orientation by
    # the scaled axis-angle error.
    goal_orientation = Rotation.from_rotvec(states[0, 3:6]).as_matrix()
    for frame_index in range(relative.shape[0]):
        scaled_rotation = clipped[frame_index, 3:6] * OSC_ROTATION_OUTPUT_RAD
        if not np.allclose(scaled_rotation, 0.0, atol=1e-12, rtol=0.0):
            current_orientation = Rotation.from_rotvec(states[frame_index, 3:6]).as_matrix()
            rotation_error = Rotation.from_rotvec(scaled_rotation).as_matrix()
            goal_orientation = rotation_error @ current_orientation
        absolute[frame_index, 3:6] = Rotation.from_matrix(goal_orientation).as_rotvec()

    # The source already uses the FastWAM / LeRobot convention: 1=open,
    # 0=closed. This remains a command, not measured gripper qpos.
    absolute[:, 6] = relative[:, 6]
    return absolute.astype(np.float32)


def replace_action_column(table: pa.Table, actions: np.ndarray) -> pa.Table:
    flat = pa.array(actions.reshape(-1), type=pa.float32())
    action_array = pa.FixedSizeListArray.from_arrays(flat, list_size=7)
    column_index = table.schema.get_field_index("action")
    if column_index < 0:
        raise KeyError("Parquet table has no action column")
    return table.set_column(column_index, table.schema.field(column_index), action_array)


def vector_stats(values: np.ndarray) -> dict[str, Any]:
    numeric = np.asarray(values, dtype=np.float64)
    return {
        "min": numeric.min(axis=0).astype(np.float32).tolist(),
        "max": numeric.max(axis=0).astype(np.float32).tolist(),
        "mean": numeric.mean(axis=0).astype(np.float32).tolist(),
        "std": numeric.std(axis=0).astype(np.float32).tolist(),
        "count": [int(numeric.shape[0])],
    }


def conversion_record(source: Path, output: Path, *, created_at: str) -> dict[str, Any]:
    return {
        "created_at": created_at,
        "source_dataset": str(source),
        "output_dataset": str(output),
        "action_representation": "absolute commanded EEF target pose plus gripper command",
        "action_names": ACTION_NAMES,
        "action_units": ["m", "m", "m", "rad", "rad", "rad", "unitless_open_fraction"],
        "transition_alignment": "observation_t + absolute_target_action_t -> observation_tp1",
        "important_distinction": (
            "action_t is the OSC target commanded from observation_t; it is not the measured "
            "EEF state in observation_t or observation_tp1"
        ),
        "translation_reconstruction": {
            "formula": "target_eef_xyz_t = observation_eef_xyz_t + clip(relative_action_xyz_t, -1, 1) * 0.05 m * 10.0",
            "osc_translation_output_m": OSC_TRANSLATION_OUTPUT_M,
            "push_phase_controller_scale": PUSH_PHASE_CONTROLLER_SCALE,
            "effective_normalized_action_scale_m": TRANSLATION_DELTA_M,
            "position_limits": None,
        },
        "orientation_reconstruction": {
            "representation": "absolute axis-angle rotation vector in radians",
            "osc_normalized_action_scale_rad": OSC_ROTATION_OUTPUT_RAD,
            "zero_delta_behavior": (
                "hold the controller goal orientation initialized from the episode's first EEF orientation"
            ),
            "nonzero_delta_formula": "R_target_t = R_error(clip(drot_t,-1,1)*0.5) @ R_observed_t",
        },
        "gripper_semantics": "unchanged LeRobot command convention: 1=open, 0=closed",
        "terminal_frame_policy": (
            "the final row remains a non-executed padding action; xyz is a zero-delta target at "
            "the terminal observation and orientation keeps the prior controller goal"
        ),
        "video_policy": "reuse source MP4 files byte-for-byte; prefer hard links and copy only if linking fails",
        "simulation_rerun": False,
    }


def update_metadata(
    source: Path,
    temporary: Path,
    output: Path,
    *,
    action_stats: dict[int, dict[str, Any]],
    record: dict[str, Any],
) -> None:
    info = read_json(source / "meta/info.json")
    info["features"]["action"]["names"] = ACTION_NAMES
    write_json(temporary / "meta/info.json", info)

    with (source / "meta/episodes_stats.jsonl").open("r", encoding="utf-8") as source_file:
        with (temporary / "meta/episodes_stats.jsonl").open("w", encoding="utf-8") as output_file:
            for line in source_file:
                row = json.loads(line)
                episode_index = int(row["episode_index"])
                row["stats"]["action"] = action_stats[episode_index]
                output_file.write(json.dumps(row) + "\n")

    collection_state = read_json(source / "collection_state.json")
    collection_state["dataset_type"] = "libero_push_box_dense_play_4friction_200eps_absolute_eef_action"
    collection_state["output"] = str(output)
    collection_state["updated_at"] = record["created_at"]
    collection_state["derived_from_dataset"] = str(source)
    collection_state["derivation"] = record
    collection_state["config_role"] = "source rollout generation config; observations and videos are unchanged"
    write_json(temporary / "collection_state.json", collection_state)

    collection_summary = read_json(source / "collection_summary.json")
    collection_summary["output"] = str(output)
    collection_summary["derived_from_dataset"] = str(source)
    collection_summary["action_representation"] = record["action_representation"]
    collection_summary["simulation_rerun"] = False
    write_json(temporary / "collection_summary.json", collection_summary)

    generation = read_json(source / "push_box_generation_metadata.json")
    generation["dataset_type"] = "libero_push_box_dense_play_4friction_200eps_absolute_eef_action"
    generation["derived_from_dataset"] = str(source)
    generation["action_semantics"] = {
        "representation": record["action_representation"],
        "names": ACTION_NAMES,
        "units": record["action_units"],
        "state_is_not_action": record["important_distinction"],
        "translation_reconstruction": record["translation_reconstruction"],
        "orientation_reconstruction": record["orientation_reconstruction"],
        "gripper_semantics": record["gripper_semantics"],
    }
    generation["alignment"] = record["transition_alignment"]
    generation["derivation"] = record
    generation["config_role"] = "source rollout generation config; observations and videos are unchanged"
    write_json(temporary / "push_box_generation_metadata.json", generation)
    write_json(temporary / "absolute_eef_action_conversion_metadata.json", record)


def copy_unchanged_files(source: Path, temporary: Path) -> tuple[int, int]:
    excluded = {
        Path("meta/info.json"),
        Path("meta/episodes_stats.jsonl"),
        Path("collection_state.json"),
        Path("collection_summary.json"),
        Path("push_box_generation_metadata.json"),
    }
    hardlinked_videos = 0
    copied_videos = 0
    for source_path in source.rglob("*"):
        relative = source_path.relative_to(source)
        output_path = temporary / relative
        if source_path.is_dir():
            output_path.mkdir(parents=True, exist_ok=True)
            continue
        if relative in excluded or (relative.parts[0] == "data" and source_path.suffix == ".parquet"):
            continue
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if relative.parts[0] == "videos" and source_path.suffix == ".mp4":
            try:
                os.link(source_path, output_path)
                hardlinked_videos += 1
            except OSError:
                shutil.copy2(source_path, output_path)
                copied_videos += 1
        else:
            shutil.copy2(source_path, output_path)
    return hardlinked_videos, copied_videos


def main() -> None:
    args = parse_args()
    source = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"Source dataset does not exist: {source}")
    if source == output:
        raise ValueError("Source and output datasets must be different")
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output exists; pass --overwrite to replace it: {output}")
        shutil.rmtree(output)

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.building-{os.getpid()}")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)

    created_at = dt.datetime.now().isoformat()
    action_stats: dict[int, dict[str, Any]] = {}
    total_frames = 0
    parquet_paths = sorted((source / "data").rglob("*.parquet"))
    if not parquet_paths:
        raise RuntimeError(f"No episode parquet files found under {source / 'data'}")

    try:
        hardlinked_videos, copied_videos = copy_unchanged_files(source, temporary)
        for ordinal, source_parquet in enumerate(parquet_paths, start=1):
            table = pq.read_table(source_parquet)
            absolute_actions = reconstruct_absolute_actions(table)
            episode_indices = np.asarray(table["episode_index"].to_pylist(), dtype=np.int64)
            unique_episode_indices = np.unique(episode_indices)
            if unique_episode_indices.size != 1:
                raise ValueError(f"Expected one episode per parquet: {source_parquet}")
            episode_index = int(unique_episode_indices[0])
            action_stats[episode_index] = vector_stats(absolute_actions)
            total_frames += int(table.num_rows)

            converted = replace_action_column(table, absolute_actions)
            destination = temporary / source_parquet.relative_to(source)
            destination.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(converted, destination, compression="snappy")
            if ordinal % 25 == 0 or ordinal == len(parquet_paths):
                print(f"converted {ordinal}/{len(parquet_paths)} episodes")

        record = conversion_record(source, output, created_at=created_at)
        record["episode_count"] = len(parquet_paths)
        record["total_frames"] = total_frames
        record["video_files_hardlinked"] = hardlinked_videos
        record["video_files_copied"] = copied_videos
        update_metadata(
            source,
            temporary,
            output,
            action_stats=action_stats,
            record=record,
        )
        temporary.replace(output)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise

    print(f"output={output}")
    print(f"episodes={len(parquet_paths)} frames={total_frames}")
    print(f"videos_hardlinked={hardlinked_videos} videos_copied={copied_videos}")


if __name__ == "__main__":
    main()
