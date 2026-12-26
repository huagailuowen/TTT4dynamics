#!/usr/bin/env python3
"""Merge the eight parallel action-bank shards into one LeRobot v2.1 dataset."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from lerobot.datasets.lerobot_dataset import LeRobotDataset


REPO = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO / "data" / "various_machine_dynamics"
BASE_NAME = (
    "libero_last_joint_source_state_action_bank_20machine_3position_10source_"
    "600eps_lerobot_2026-08-20_hai-machine"
)
FINAL_ROOT = DATA_ROOT / BASE_NAME
TEMP_ROOT = DATA_ROOT / f"{BASE_NAME}_merging_tmp"
CONFIG_PATH = REPO / "configs" / "various_machine_dynamics" / (
    "last_joint_source_state_action_bank_20machine_3position_10source_600eps_"
    "lerobot_2026-08-20_hai-machine.json"
)
SHARD_RANGES = [
    (0, 3),
    (3, 5),
    (5, 8),
    (8, 10),
    (10, 13),
    (13, 15),
    (15, 18),
    (18, 20),
]
RECORDS_NAME = "episode_configs_and_outcomes_2026-08-20_hai-machine.jsonl"
PLAN_NAME = "collection_plan_2026-08-20_hai-machine.json"
NOMINAL_NAME = "nominal_trajectory_metadata_2026-08-20_hai-machine.json"
PROGRESS_NAME = "collection_progress_2026-08-20_hai-machine.json"
AUDIT_NAME = "merge_and_integrity_audit_2026-08-20_hai-machine.json"
EXPECTED_EPISODES = 600
POSITIONS_PER_TARGET = 3
ACTIONS_PER_POSITION = 10


def json_lines(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_json_lines(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def shard_path(start: int, stop: int) -> Path:
    return DATA_ROOT / (
        f"{BASE_NAME}_shard_targets{start:02d}_{stop - 1:02d}"
    )


def expected_shard_episodes(start: int, stop: int) -> int:
    return (stop - start) * POSITIONS_PER_TARGET * ACTIONS_PER_POSITION


def shard_ready(root: Path, expected: int) -> bool:
    records_path = root / "meta" / RECORDS_NAME
    if not records_path.is_file():
        return False
    record_count = sum(
        bool(line.strip())
        for line in records_path.read_text(encoding="utf-8").splitlines()
    )
    if record_count != expected:
        return False
    return (
        len(list(root.glob("data/**/*.parquet"))) == expected
        and len(list(root.glob("videos/**/*.mp4"))) == expected * 2
        and len(json_lines(root / "meta" / "episodes.jsonl")) == expected
        and len(json_lines(root / "meta" / "episodes_stats.jsonl")) == expected
    )


def wait_for_shards(timeout_minutes: float, poll_seconds: float) -> list[Path]:
    deadline = time.monotonic() + timeout_minutes * 60.0
    roots = [shard_path(start, stop) for start, stop in SHARD_RANGES]
    while True:
        ready = [
            shard_ready(root, expected_shard_episodes(start, stop))
            for root, (start, stop) in zip(roots, SHARD_RANGES, strict=True)
        ]
        if all(ready):
            return roots
        if time.monotonic() >= deadline:
            missing = [str(root) for root, state in zip(roots, ready) if not state]
            raise TimeoutError(f"Shards did not finish: {missing}")
        print(
            f"Waiting for shards: {sum(ready)}/{len(ready)} complete",
            flush=True,
        )
        time.sleep(poll_seconds)


def replace_int64_column(
    table: pa.Table,
    name: str,
    values: np.ndarray,
) -> pa.Table:
    column_index = table.schema.get_field_index(name)
    if column_index < 0:
        raise KeyError(f"Missing parquet column: {name}")
    field = table.schema.field(column_index)
    return table.set_column(
        column_index,
        field,
        pa.array(values, type=pa.int64()),
    )


def link_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def update_episode_stats(
    row: dict[str, Any],
    global_episode: int,
    global_frame_start: int,
    length: int,
) -> dict[str, Any]:
    result = json.loads(json.dumps(row))
    result["episode_index"] = global_episode
    episode_stats = result["stats"]["episode_index"]
    episode_stats["min"] = [global_episode]
    episode_stats["max"] = [global_episode]
    episode_stats["mean"] = [float(global_episode)]
    episode_stats["std"] = [0.0]
    episode_stats["count"] = [length]
    index_stats = result["stats"]["index"]
    global_frame_stop = global_frame_start + length - 1
    index_stats["min"] = [global_frame_start]
    index_stats["max"] = [global_frame_stop]
    index_stats["mean"] = [
        (global_frame_start + global_frame_stop) / 2.0
    ]
    index_stats["count"] = [length]
    return result


def load_shard_entries(
    roots: list[Path],
    canonical_config: dict[str, Any],
) -> tuple[dict[int, dict[str, Any]], list[dict[str, Any]]]:
    entries: dict[int, dict[str, Any]] = {}
    plans: list[dict[str, Any]] = []
    for root in roots:
        records = json_lines(root / "meta" / RECORDS_NAME)
        episodes = json_lines(root / "meta" / "episodes.jsonl")
        episode_stats = json_lines(root / "meta" / "episodes_stats.jsonl")
        plan = json.loads((root / "meta" / PLAN_NAME).read_text(encoding="utf-8"))
        if plan["config"] != canonical_config:
            raise RuntimeError(f"Config mismatch in {root}")
        plans.append(plan)
        if not (len(records) == len(episodes) == len(episode_stats)):
            raise RuntimeError(f"Metadata count mismatch in {root}")
        for local_episode, (record, episode, stats) in enumerate(
            zip(records, episodes, episode_stats, strict=True)
        ):
            global_episode = int(record["episode_index"])
            target = int(record["target_index"])
            position = int(record["grasp_position_index"])
            candidate = int(record["candidate_action_index"])
            expected_global = (
                target * POSITIONS_PER_TARGET * ACTIONS_PER_POSITION
                + position * ACTIONS_PER_POSITION
                + candidate
            )
            if global_episode != expected_global:
                raise RuntimeError(
                    f"Invalid global episode mapping in {root}: "
                    f"{global_episode} != {expected_global}"
                )
            if global_episode in entries:
                raise RuntimeError(f"Duplicate global episode {global_episode}")
            parquet = (
                root
                / "data"
                / f"chunk-{local_episode // 1000:03d}"
                / f"episode_{local_episode:06d}.parquet"
            )
            videos = {
                key: (
                    root
                    / "videos"
                    / f"chunk-{local_episode // 1000:03d}"
                    / key
                    / f"episode_{local_episode:06d}.mp4"
                )
                for key in (
                    "observation.images.image",
                    "observation.images.wrist_image",
                )
            }
            bank = (
                root
                / "meta"
                / "source_action_banks"
                / f"episode_{global_episode:06d}.npz"
            )
            required = [parquet, bank, *videos.values()]
            missing = [str(path) for path in required if not path.is_file()]
            if missing:
                raise FileNotFoundError(f"Missing episode files: {missing}")
            if int(episode["episode_index"]) != local_episode:
                raise RuntimeError(f"Bad local episode metadata in {root}")
            if int(stats["episode_index"]) != local_episode:
                raise RuntimeError(f"Bad local episode stats in {root}")
            entries[global_episode] = {
                "root": root,
                "local_episode": local_episode,
                "record": record,
                "episode": episode,
                "stats": stats,
                "parquet": parquet,
                "videos": videos,
                "bank": bank,
            }
    expected = set(range(EXPECTED_EPISODES))
    actual = set(entries)
    if actual != expected:
        raise RuntimeError(
            f"Global coverage mismatch: missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}"
        )
    return entries, plans


def merged_plan(
    plans: list[dict[str, Any]],
    canonical_config: dict[str, Any],
) -> dict[str, Any]:
    machines: dict[int, dict[str, Any]] = {}
    candidate_sources: dict[str, list[str]] = {}
    for plan in plans:
        for machine in plan.get("machine_grid", []):
            machines[int(machine["index"])] = machine
        for machine in plan.get("target_machines", []):
            machines[int(machine["index"])] = machine
        candidate_sources.update(plan["candidate_source_machine_ids"])
    reference = plans[0]
    return {
        "config": canonical_config,
        "target_machines": [machines[index] for index in range(20)],
        "machine_grid": [machines[index] for index in range(20)],
        "candidate_source_machine_ids": {
            str(index): candidate_sources[str(index)] for index in range(20)
        },
        "initial_command_perturbations_deg_target_position_candidate_joint4_5_6": (
            reference[
                "initial_command_perturbations_deg_target_position_candidate_joint4_5_6"
            ]
        ),
        "episode_order": (
            "target machine, white-plate grasp position, candidate source action"
        ),
        "parallel_collection": {
            "shard_ranges_half_open": [list(item) for item in SHARD_RANGES],
            "content_equivalence": (
                "Only the target-machine ownership was sharded. All workers used "
                "the same canonical configuration and global sampling tables."
            ),
        },
        "reproduction": reference["reproduction"],
    }


def merge(roots: list[Path], delete_shards: bool) -> None:
    canonical_config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    entries, plans = load_shard_entries(roots, canonical_config)
    template_info = json.loads(
        (roots[0] / "meta" / "info.json").read_text(encoding="utf-8")
    )
    template_tasks = (roots[0] / "meta" / "tasks.jsonl").read_text(
        encoding="utf-8"
    )
    nominal = json.loads(
        (roots[0] / "meta" / NOMINAL_NAME).read_text(encoding="utf-8")
    )
    for root in roots[1:]:
        other_info = json.loads(
            (root / "meta" / "info.json").read_text(encoding="utf-8")
        )
        if other_info["features"] != template_info["features"]:
            raise RuntimeError(f"Feature schema mismatch in {root}")
        if other_info["fps"] != template_info["fps"]:
            raise RuntimeError(f"FPS mismatch in {root}")
        other_nominal = json.loads(
            (root / "meta" / NOMINAL_NAME).read_text(encoding="utf-8")
        )
        if other_nominal != nominal:
            raise RuntimeError(f"Nominal trajectory mismatch in {root}")

    if FINAL_ROOT.exists():
        raise FileExistsError(f"Final output already exists: {FINAL_ROOT}")
    if TEMP_ROOT.exists():
        shutil.rmtree(TEMP_ROOT)
    try:
        (TEMP_ROOT / "meta" / "source_action_banks").mkdir(
            parents=True, exist_ok=True
        )
        merged_episodes: list[dict[str, Any]] = []
        merged_stats: list[dict[str, Any]] = []
        merged_records: list[dict[str, Any]] = []
        global_frame_start = 0
        for global_episode in range(EXPECTED_EPISODES):
            entry = entries[global_episode]
            table = pq.read_table(entry["parquet"])
            length = table.num_rows
            if length != int(entry["episode"]["length"]):
                raise RuntimeError(f"Length mismatch in episode {global_episode}")
            local_episode = int(entry["local_episode"])
            if set(table["episode_index"].to_pylist()) != {local_episode}:
                raise RuntimeError(
                    f"Parquet local episode mismatch in {global_episode}"
                )
            table = replace_int64_column(
                table,
                "episode_index",
                np.full(length, global_episode, dtype=np.int64),
            )
            table = replace_int64_column(
                table,
                "index",
                np.arange(
                    global_frame_start,
                    global_frame_start + length,
                    dtype=np.int64,
                ),
            )
            chunk = global_episode // int(template_info["chunks_size"])
            parquet_out = (
                TEMP_ROOT
                / "data"
                / f"chunk-{chunk:03d}"
                / f"episode_{global_episode:06d}.parquet"
            )
            parquet_out.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(table, parquet_out, compression="snappy")
            for key, source_video in entry["videos"].items():
                video_out = (
                    TEMP_ROOT
                    / "videos"
                    / f"chunk-{chunk:03d}"
                    / key
                    / f"episode_{global_episode:06d}.mp4"
                )
                link_or_copy(source_video, video_out)
            link_or_copy(
                entry["bank"],
                TEMP_ROOT
                / "meta"
                / "source_action_banks"
                / f"episode_{global_episode:06d}.npz",
            )
            episode = dict(entry["episode"])
            episode["episode_index"] = global_episode
            merged_episodes.append(episode)
            merged_stats.append(
                update_episode_stats(
                    entry["stats"],
                    global_episode,
                    global_frame_start,
                    length,
                )
            )
            merged_records.append(entry["record"])
            global_frame_start += length
            if (global_episode + 1) % 50 == 0:
                print(
                    f"Merged {global_episode + 1}/{EXPECTED_EPISODES}",
                    flush=True,
                )

        info = dict(template_info)
        info["total_episodes"] = EXPECTED_EPISODES
        info["total_frames"] = global_frame_start
        info["total_tasks"] = 1
        info["total_videos"] = EXPECTED_EPISODES * 2
        info["total_chunks"] = (
            EXPECTED_EPISODES + int(info["chunks_size"]) - 1
        ) // int(info["chunks_size"])
        info["splits"] = {"train": f"0:{EXPECTED_EPISODES}"}
        meta = TEMP_ROOT / "meta"
        (meta / "info.json").write_text(
            json.dumps(info, indent=4) + "\n", encoding="utf-8"
        )
        (meta / "tasks.jsonl").write_text(template_tasks, encoding="utf-8")
        write_json_lines(meta / "episodes.jsonl", merged_episodes)
        write_json_lines(meta / "episodes_stats.jsonl", merged_stats)
        write_json_lines(meta / RECORDS_NAME, merged_records)
        (meta / PLAN_NAME).write_text(
            json.dumps(merged_plan(plans, canonical_config), indent=2) + "\n",
            encoding="utf-8",
        )
        (meta / NOMINAL_NAME).write_text(
            json.dumps(nominal, indent=2) + "\n", encoding="utf-8"
        )
        progress = {
            "completed_episodes": EXPECTED_EPISODES,
            "expected_episodes": EXPECTED_EPISODES,
            "status": "complete",
            "merged_from_shards": len(roots),
        }
        (meta / PROGRESS_NAME).write_text(
            json.dumps(progress, indent=2) + "\n", encoding="utf-8"
        )
        audit = {
            "status": "passed",
            "canonical_config": str(CONFIG_PATH.relative_to(REPO)),
            "episode_count": EXPECTED_EPISODES,
            "frame_count": global_frame_start,
            "parquet_count": len(list(TEMP_ROOT.glob("data/**/*.parquet"))),
            "video_count": len(list(TEMP_ROOT.glob("videos/**/*.mp4"))),
            "action_bank_count": len(
                list((meta / "source_action_banks").glob("*.npz"))
            ),
            "global_episode_indices": [0, EXPECTED_EPISODES - 1],
            "video_operation": "hard-link without re-encoding; copy fallback",
            "shards": [str(root) for root in roots],
        }
        if (
            audit["parquet_count"] != EXPECTED_EPISODES
            or audit["video_count"] != EXPECTED_EPISODES * 2
            or audit["action_bank_count"] != EXPECTED_EPISODES
        ):
            raise RuntimeError(f"Merged file-count audit failed: {audit}")
        (meta / AUDIT_NAME).write_text(
            json.dumps(audit, indent=2) + "\n", encoding="utf-8"
        )
        TEMP_ROOT.rename(FINAL_ROOT)
        dataset = LeRobotDataset(
            repo_id=(
                "local/libero_last_joint_source_state_action_bank_"
                "20machine_3position_10source_600eps_hai_machine"
            ),
            root=FINAL_ROOT,
        )
        if len(dataset) != global_frame_start:
            raise RuntimeError(
                f"LeRobot load length mismatch: {len(dataset)} != "
                f"{global_frame_start}"
            )
        audit_path = FINAL_ROOT / "meta" / AUDIT_NAME
        audit["lerobot_load_test"] = "passed"
        audit["lerobot_loaded_frames"] = len(dataset)
        audit_path.write_text(
            json.dumps(audit, indent=2) + "\n", encoding="utf-8"
        )
        if delete_shards:
            for root in roots:
                shutil.rmtree(root)
        print(
            f"Merged and validated {EXPECTED_EPISODES} episodes at {FINAL_ROOT}",
            flush=True,
        )
    except Exception:
        if TEMP_ROOT.exists():
            shutil.rmtree(TEMP_ROOT)
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait-timeout-minutes", type=float, default=30.0)
    parser.add_argument("--poll-seconds", type=float, default=2.0)
    parser.add_argument("--keep-shards", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    roots = wait_for_shards(args.wait_timeout_minutes, args.poll_seconds)
    merge(roots, delete_shards=not args.keep_shards)


if __name__ == "__main__":
    main()
