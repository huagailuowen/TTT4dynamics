#!/usr/bin/env python3
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


REPO_ROOT = Path(__file__).resolve().parents[1]
FASTWAM_SRC = REPO_ROOT.parent / "FastWAM" / "src"
if str(FASTWAM_SRC) not in sys.path:
    sys.path.insert(0, str(FASTWAM_SRC))

from fastwam.datasets.lerobot.lerobot.datasets.compute_stats import (  # noqa: E402
    compute_episode_stats,
)
from fastwam.datasets.lerobot.lerobot.datasets.utils import (  # noqa: E402
    serialize_dict,
)
from fastwam.datasets.lerobot.lerobot.lerobot_dataset import (  # noqa: E402
    LeRobotDataset,
)


DEFAULT_CONFIG = (
    REPO_ROOT
    / "configs"
    / "crop_libero_plus_push_box_segmented40_3env_to_160frames_2026-07-27_hai-machine.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Crop an existing LeRobot v2.1 dataset to a fixed frame count "
            "without rerunning simulation."
        )
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resolve_repo_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (REPO_ROOT / path).resolve()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")


def replace_column(
    table: pa.Table,
    name: str,
    values: np.ndarray,
) -> pa.Table:
    index = table.schema.get_field_index(name)
    if index < 0:
        raise KeyError(f"Required LeRobot column is missing: {name}")
    field = table.schema.field(index)
    return table.set_column(index, field, pa.array(values, type=field.type))


def table_to_episode_data(
    table: pa.Table,
    features: dict[str, Any],
) -> dict[str, np.ndarray]:
    data: dict[str, np.ndarray] = {}
    for name in table.column_names:
        if name not in features:
            continue
        column = table[name].combine_chunks()
        if pa.types.is_fixed_size_list(column.type) or pa.types.is_list(column.type):
            data[name] = np.asarray(column.to_pylist())
        else:
            data[name] = np.asarray(column.to_numpy(zero_copy_only=False))
    return data


def crop_episode_parquet(
    *,
    source: Path,
    destination: Path,
    episode_index: int,
    frame_count: int,
    fps: int,
    features: dict[str, Any],
) -> dict[str, Any]:
    table = pq.read_table(source)
    if table.num_rows < frame_count:
        raise ValueError(
            f"{source} has {table.num_rows} rows, fewer than requested {frame_count}"
        )
    table = table.slice(0, frame_count)
    frames = np.arange(frame_count, dtype=np.int64)
    table = replace_column(table, "frame_index", frames)
    table = replace_column(
        table,
        "episode_index",
        np.full(frame_count, episode_index, dtype=np.int64),
    )
    table = replace_column(
        table,
        "index",
        frames + episode_index * frame_count,
    )
    table = replace_column(
        table,
        "timestamp",
        frames.astype(np.float32) / float(fps),
    )

    destination.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        table,
        destination,
        compression="snappy",
        use_dictionary=True,
    )
    episode_data = table_to_episode_data(table, features)
    stats = compute_episode_stats(
        episode_data,
        features,
        is_compute_episode_stats_image=False,
    )
    return serialize_dict(stats)


def trim_video(
    source: Path,
    destination: Path,
    frame_count: int,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        "-i",
        str(source),
        "-map",
        "0:v:0",
        "-frames:v",
        str(frame_count),
        "-c:v",
        "copy",
        "-an",
        "-movflags",
        "+faststart",
        str(destination),
    ]
    result = subprocess.run(
        command,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed for {source}: {result.stderr.strip()}"
        )


def crop_custom_episode_row(
    row: dict[str, Any],
    *,
    frame_count: int,
    fps: int,
    destination_outer: Path,
) -> dict[str, Any]:
    cropped = copy.deepcopy(row)
    source_metrics = cropped.pop("metrics", {})
    source_phase_counts = dict(source_metrics.get("phase_counts", {}))
    non_stop_counts = {
        key: int(value)
        for key, value in source_phase_counts.items()
        if key != "event_stop"
    }
    non_stop_frames = sum(non_stop_counts.values())
    phase_counts = dict(non_stop_counts)
    phase_counts["event_stop"] = max(0, frame_count - non_stop_frames)

    cropped["metrics"] = {
        "steps": frame_count,
        "duration_seconds": frame_count / fps,
        "last_frame_timestamp_seconds": (frame_count - 1) / fps,
        "phase_counts": phase_counts,
        "contact_frame": source_metrics.get("contact_frame"),
        "contact_local": source_metrics.get("contact_local"),
        "forced_stop_frame": source_metrics.get("forced_stop_frame"),
        "event_stop_frames": phase_counts["event_stop"],
        "final_object_metrics_recomputed": False,
        "note": (
            "The source dataset does not store numeric box state in LeRobot "
            "Parquet. Full-rollout final object metrics are preserved separately."
        ),
    }
    cropped["source_full_rollout_metrics"] = source_metrics
    cropped["crop"] = {
        "policy": "first_n_frames_from_existing_episode",
        "frame_count": frame_count,
        "fps": fps,
        "video_duration_seconds": frame_count / fps,
        "simulation_rerun": False,
    }
    if "bddl_file" in cropped:
        cropped["bddl_file"] = str(
            destination_outer / "bddl" / Path(cropped["bddl_file"]).name
        )
    return cropped


def annotate_collection(
    payload: dict[str, Any],
    *,
    source_outer: Path,
    destination_outer: Path,
    frame_count: int,
    fps: int,
    config_path: Path,
) -> dict[str, Any]:
    annotated = copy.deepcopy(payload)
    annotated.update(
        {
            "source_dataset_root": str(source_outer),
            "crop_policy": "first_n_frames_from_existing_episode",
            "crop_frame_count": frame_count,
            "episode_video_duration_seconds": frame_count / fps,
            "last_frame_timestamp_seconds": (frame_count - 1) / fps,
            "simulation_rerun": False,
            "crop_config": str(config_path),
        }
    )
    if "hidden_straight_lerobot" in annotated:
        annotated["hidden_straight_lerobot"] = str(
            destination_outer / "hidden_straight_lerobot"
        )
    return annotated


def validate_with_lerobot(
    *,
    outer_root: Path,
    dataset_root: Path,
    episode_count: int,
    frame_count: int,
    video_keys: list[str],
) -> dict[str, Any]:
    dataset = LeRobotDataset(
        repo_id="local/libero_plus_push_box_segmented40_3env_cropped160",
        root=dataset_root,
        video_backend="pyav",
    )
    expected_frames = episode_count * frame_count
    if dataset.num_episodes != episode_count:
        raise RuntimeError(
            f"LeRobot loaded {dataset.num_episodes} episodes, expected {episode_count}"
        )
    if len(dataset) != expected_frames:
        raise RuntimeError(
            f"LeRobot loaded {len(dataset)} frames, expected {expected_frames}"
        )
    bad_lengths = [
        index
        for index, episode in dataset.meta.episodes.items()
        if int(episode["length"]) != frame_count
    ]
    if bad_lengths:
        raise RuntimeError(
            f"LeRobot metadata has non-{frame_count} episodes: {bad_lengths[:10]}"
        )

    sample_indices = sorted(
        {
            0,
            frame_count - 1,
            frame_count,
            expected_frames // 2,
            expected_frames - 1,
        }
    )
    samples: list[dict[str, Any]] = []
    for index in sample_indices:
        item = dataset[index]
        image_shapes = {
            key: list(item[key].shape)
            for key in video_keys
        }
        samples.append(
            {
                "global_index": index,
                "episode_index": int(item["episode_index"]),
                "frame_index": int(item["frame_index"]),
                "timestamp": float(item["timestamp"]),
                "video_shapes": image_shapes,
            }
        )

    validation = {
        "status": "passed",
        "loader": (
            "fastwam.datasets.lerobot.lerobot.lerobot_dataset.LeRobotDataset"
        ),
        "outer_root": str(outer_root),
        "dataset_root": str(dataset_root),
        "episodes": dataset.num_episodes,
        "frames": len(dataset),
        "frames_per_episode": frame_count,
        "fps": dataset.fps,
        "video_keys": video_keys,
        "sample_reads": samples,
    }
    return validation


def crop(config: dict[str, Any], *, config_path: Path, overwrite: bool) -> Path:
    source_outer = resolve_repo_path(str(config["source_dataset_root"]))
    destination_outer = resolve_repo_path(str(config["output_dataset_root"]))
    dataset_subdir = str(config["lerobot_subdirectory"])
    source_dataset = source_outer / dataset_subdir
    frame_count = int(config["frame_count"])
    fps = int(config["fps"])
    workers = int(config["video_workers"])

    if source_outer == destination_outer:
        raise ValueError("Source and destination datasets must be different")
    if not source_dataset.is_dir():
        raise FileNotFoundError(f"Source LeRobot dataset is missing: {source_dataset}")

    working_outer = destination_outer.with_name(
        f"{destination_outer.name}.incomplete"
    )
    for path in (destination_outer, working_outer):
        if path.exists():
            if not overwrite:
                raise FileExistsError(f"{path} exists; pass --overwrite")
            shutil.rmtree(path)

    source_meta = source_dataset / "meta"
    working_dataset = working_outer / dataset_subdir
    working_meta = working_dataset / "meta"
    working_meta.mkdir(parents=True)

    info = read_json(source_meta / "info.json")
    episode_count = int(info["total_episodes"])
    source_episodes = read_jsonl(source_meta / "episodes.jsonl")
    source_custom_rows = read_jsonl(
        source_meta / "push_box_episode_metadata.jsonl"
    )
    if len(source_episodes) != episode_count:
        raise RuntimeError("Source episodes.jsonl count does not match info.json")
    if len(source_custom_rows) != episode_count:
        raise RuntimeError("Source custom metadata count does not match info.json")
    if min(int(row["length"]) for row in source_episodes) < frame_count:
        raise ValueError("At least one source episode is shorter than the crop")

    video_keys = [
        key
        for key, feature in info["features"].items()
        if feature["dtype"] == "video"
    ]
    info["total_frames"] = episode_count * frame_count
    write_json(working_meta / "info.json", info)
    shutil.copy2(source_meta / "tasks.jsonl", working_meta / "tasks.jsonl")

    cropped_episode_rows = []
    episode_stats_rows = []
    for episode_index, episode in enumerate(source_episodes):
        episode = dict(episode)
        episode["length"] = frame_count
        cropped_episode_rows.append(episode)

        chunk = episode_index // int(info["chunks_size"])
        relative = Path(
            info["data_path"].format(
                episode_chunk=chunk,
                episode_index=episode_index,
            )
        )
        stats = crop_episode_parquet(
            source=source_dataset / relative,
            destination=working_dataset / relative,
            episode_index=episode_index,
            frame_count=frame_count,
            fps=fps,
            features=info["features"],
        )
        episode_stats_rows.append(
            {"episode_index": episode_index, "stats": stats}
        )
        if (episode_index + 1) % 50 == 0 or episode_index + 1 == episode_count:
            print(
                f"parquet {episode_index + 1:04d}/{episode_count:04d}",
                flush=True,
            )

    write_jsonl(working_meta / "episodes.jsonl", cropped_episode_rows)
    write_jsonl(working_meta / "episodes_stats.jsonl", episode_stats_rows)

    cropped_custom_rows = [
        crop_custom_episode_row(
            row,
            frame_count=frame_count,
            fps=fps,
            destination_outer=destination_outer,
        )
        for row in source_custom_rows
    ]
    write_jsonl(
        working_meta / "push_box_episode_metadata.jsonl",
        cropped_custom_rows,
    )

    jobs: list[tuple[Path, Path]] = []
    for episode_index in range(episode_count):
        chunk = episode_index // int(info["chunks_size"])
        for video_key in video_keys:
            relative = Path(
                info["video_path"].format(
                    episode_chunk=chunk,
                    video_key=video_key,
                    episode_index=episode_index,
                )
            )
            jobs.append((source_dataset / relative, working_dataset / relative))

    completed = 0
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(trim_video, source, destination, frame_count): source
            for source, destination in jobs
        }
        for future in as_completed(futures):
            future.result()
            completed += 1
            if completed % 100 == 0 or completed == len(jobs):
                print(f"video {completed:04d}/{len(jobs):04d}", flush=True)

    if (source_outer / "bddl").is_dir():
        shutil.copytree(source_outer / "bddl", working_outer / "bddl")

    generation = read_json(
        source_dataset / "push_box_generation_metadata.json"
    )
    generation["episodes"] = cropped_custom_rows
    generation = annotate_collection(
        generation,
        source_outer=source_outer,
        destination_outer=destination_outer,
        frame_count=frame_count,
        fps=fps,
        config_path=config_path,
    )
    write_json(
        working_dataset / "push_box_generation_metadata.json",
        generation,
    )

    manifest = read_json(source_outer / "manifest.json")
    manifest["episodes"] = cropped_custom_rows
    manifest = annotate_collection(
        manifest,
        source_outer=source_outer,
        destination_outer=destination_outer,
        frame_count=frame_count,
        fps=fps,
        config_path=config_path,
    )
    write_json(working_outer / "manifest.json", manifest)

    summary = annotate_collection(
        read_json(source_outer / "summary.json"),
        source_outer=source_outer,
        destination_outer=destination_outer,
        frame_count=frame_count,
        fps=fps,
        config_path=config_path,
    )
    write_json(working_outer / "summary.json", summary)

    validation = validate_with_lerobot(
        outer_root=destination_outer,
        dataset_root=working_dataset,
        episode_count=episode_count,
        frame_count=frame_count,
        video_keys=video_keys,
    )
    write_json(working_outer / "crop_validation.json", validation)
    working_outer.rename(destination_outer)
    print(json.dumps(validation, indent=2), flush=True)
    return destination_outer


def main() -> None:
    args = parse_args()
    config_path = args.config.expanduser().resolve()
    config = read_json(config_path)
    if args.workers is not None:
        config["video_workers"] = int(args.workers)
    output = crop(
        config,
        config_path=config_path,
        overwrite=bool(args.overwrite),
    )
    print(f"cropped_dataset={output}", flush=True)


if __name__ == "__main__":
    main()
