#!/usr/bin/env python3
"""Four independent collectors and explicit one-shot status/merge commands; no monitor."""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time
import traceback

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "configs/libero_event80_main120_mjpeg_parallel4_2026-11-08_hai-machine.json"
CAMERA = "observation.images.image"


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def collector(parallel):
    spec = importlib.util.spec_from_file_location("event80_parallel_original", REPO / parallel["collector"])
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def launch(parallel, settings, root):
    plan_path = root / "parallel_plan.json"
    if plan_path.exists():
        raise FileExistsError("A parallel collection plan already exists")
    # Snapshot only episodes that passed every original collector check before stopping it.
    rows = read(root / "episodes.json")
    if not rows or [r["episode_index"] for r in rows] != list(range(len(rows))):
        raise RuntimeError("The completed baseline is not a contiguous verified prefix")
    subprocess.run(["tmux", "kill-session", "-t", parallel["previous_tmux_session"]], check=True)
    baseline = root / "worker_shards/baseline"
    baseline.mkdir(parents=True)
    (root / "main_camera_lerobot").rename(baseline / "main_camera_lerobot")
    staging = baseline / "main_camera_lerobot/images"
    if staging.is_dir():
        shutil.rmtree(staging)
    write(baseline / "episodes.json", rows)
    write(baseline / "prefix_reference.json", read(root / "prefix_reference.json"))
    remaining = list(range(len(rows), settings["expected_episodes"]))
    plan = {"baseline_episodes": len(rows), "baseline_root": str(baseline),
            "started_at": time.time(), "expected": settings["expected_episodes"], "workers": []}
    for wid in range(parallel["workers"]):
        worker_root = root / f"worker_shards/worker_{wid}"
        jobs = remaining[wid::parallel["workers"]]
        plan["workers"].append({"worker_id": wid, "root": str(worker_root), "jobs": jobs,
                                "session": parallel["worker_tmux_prefix"] + str(wid),
                                "log": str(root / f"worker_{wid}.log")})
    write(plan_path, plan)
    for item in plan["workers"]:
        command = shlex.join([str(REPO / ".venv/bin/python"), "-u", str(Path(__file__).resolve()),
                              "--worker", str(item["worker_id"])]) + " > " + shlex.quote(item["log"]) + " 2>&1"
        command = "env MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0 " + command
        command = "LIBERO_CONFIG_PATH=" + shlex.quote(str(REPO / "configs/libero_runtime_2026-07-18_hai-machine")) + " " + command
        subprocess.run(["tmux", "new-session", "-d", "-s", item["session"], "-c", str(REPO), command], check=True)
    status(root)


def status(root):
    plan = read(root / "parallel_plan.json")
    workers = []
    total = plan["baseline_episodes"]
    for item in plan["workers"]:
        path = Path(item["root"])
        progress = read(path / "progress.json") if (path / "progress.json").is_file() else {"stage": "starting", "episodes": 0}
        state = {"worker_id": item["worker_id"], "expected": len(item["jobs"]), **progress}
        if (path / "failure.json").is_file():
            state["failure"] = read(path / "failure.json")
        state["tmux_live"] = subprocess.run(["tmux", "has-session", "-t", item["session"]], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
        total += progress.get("episodes", 0)
        workers.append(state)
    failed = any(w.get("failure") or w["stage"] == "failed" for w in workers)
    done = all(w["stage"] == "complete" for w in workers)
    result = {"stage": "failed" if failed else "ready_to_merge" if done else "collecting_parallel",
              "episodes": total, "expected": plan["expected"], "baseline_episodes": plan["baseline_episodes"],
              "worker_count": len(workers), "workers": workers, "elapsed_seconds": time.time()-plan["started_at"],
              "monitor_process": False, "formal_collection_authorized": True}
    write(root / "progress.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


def worker(parallel, settings, root, wid):
    plan = read(root / "parallel_plan.json")
    item = next(w for w in plan["workers"] if w["worker_id"] == wid)
    output = Path(item["root"])
    output.mkdir(parents=True, exist_ok=False)
    settings = dict(settings, parallel_worker_id=wid, global_episode_indices=item["jobs"])
    write(output / "config_used.json", settings)
    module = collector(parallel)

    class Worker(module.Collection):
        def progress(self, stage):
            count, elapsed = len(self.rows), time.time()-self.started
            write(self.root / "progress.json", {"stage": stage, "episodes": count, "expected": len(item["jobs"]),
                  "elapsed_seconds": elapsed, "video_bytes": sum(row["video_bytes"] for row in self.rows),
                  "last_global_episode": item["jobs"][count-1] if count else None,
                  "all_completed_frame65_checks_passed": True})

        def run(self):
            for global_index in item["jobs"]:
                if shutil.disk_usage(self.root).free < 512*1024**2:
                    raise RuntimeError("Free disk space is below the reserve")
                self.run_episode(self.frictions[global_index//10], self.templates[global_index%10])
                self.rows[-1]["global_episode_index"] = global_index
                write(self.root / "episodes.json", self.rows)
            write(self.root / "summary.json", {"episodes": len(self.rows), "expected": len(item["jobs"]),
                  "global_episode_indices": item["jobs"], "all_frame65_checks_passed": True})
            self.progress("complete")
            print("WORKER_COMPLETE", wid, len(self.rows), flush=True)

    try:
        Worker(settings, output).run()
    except BaseException as error:
        write(output / "failure.json", {"error": str(error), "traceback": traceback.format_exc()})
        write(output / "progress.json", {"stage": "failed", "error": str(error)})
        staging = output / "main_camera_lerobot/images"
        if staging.is_dir():
            shutil.rmtree(staging)
        raise


def json_lines(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def merge(parallel, settings, root):
    import hashlib
    import av
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    plan = read(root / "parallel_plan.json")
    baseline = Path(plan["baseline_root"])
    reference = read(baseline / "prefix_reference.json")
    sources = [(baseline, list(range(plan["baseline_episodes"])))]
    for item in plan["workers"]:
        source = Path(item["root"])
        if read(source / "progress.json")["stage"] != "complete":
            raise RuntimeError("A worker is not complete")
        if read(source / "prefix_reference.json") != reference:
            raise RuntimeError("Raw/encoded prefix or decoded frame65 differs between workers")
        sources.append((source, item["jobs"]))
    target = root / "main_camera_lerobot"
    temporary = root / "main_camera_lerobot_merging"
    if target.exists() or temporary.exists():
        raise FileExistsError("Refusing to overwrite an existing merge destination")
    (temporary / "meta").mkdir(parents=True)
    canonical_tasks = json_lines(baseline / "main_camera_lerobot/meta/tasks.jsonl")
    task_indices = {row["task"]: row["task_index"] for row in canonical_tasks}
    info = read(baseline / "main_camera_lerobot/meta/info.json")
    rows, episode_meta, episode_stats, action_hashes = {}, {}, {}, {}
    task_columns = ("coarse_task_index", "task_index", "coarse_quality_index", "quality_index")
    total_video_bytes = 0
    for source, global_indices in sources:
        ds = source / "main_camera_lerobot"
        source_rows = read(source / "episodes.json")
        meta = {row["episode_index"]: row for row in json_lines(ds / "meta/episodes.jsonl")}
        stats = {row["episode_index"]: row["stats"] for row in json_lines(ds / "meta/episodes_stats.jsonl")}
        task_map = {row["task_index"]: task_indices[row["task"]] for row in json_lines(ds / "meta/tasks.jsonl")}
        if len(source_rows) != len(global_indices):
            raise RuntimeError("A source shard has the wrong number of committed episodes")
        for local, global_index in enumerate(global_indices):
            row = copy.deepcopy(source_rows[local])
            if row["mu"] != settings["frictions"][global_index//10] or row["action_id"] != global_index%10 or global_index in rows:
                raise RuntimeError("Incorrect global environment/action mapping")
            table = pq.read_table(ds / f"data/chunk-000/episode_{local:06d}.parquet")
            if table.num_rows != 120:
                raise RuntimeError("Unexpected episode length")
            actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
            digest = hashlib.sha256(np.ascontiguousarray(actions).tobytes()).hexdigest()
            if digest != row["recorded_action_sha256"]:
                raise RuntimeError("Stored actions changed")
            aid = row["action_id"]
            if aid in action_hashes and action_hashes[aid] != digest:
                raise RuntimeError("An action leaks environment identity")
            action_hashes[aid] = digest
            changes = {"episode_index": [global_index]*120, "index": list(range(global_index*120, (global_index+1)*120))}
            for column in task_columns:
                changes[column] = [task_map[int(v)] for v in table[column].to_pylist()]
            for column, values in changes.items():
                table = table.set_column(table.schema.get_field_index(column), column, pa.array(values, type=table[column].type))
            data_path = temporary / f"data/chunk-000/episode_{global_index:06d}.parquet"
            data_path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(table, data_path)
            video_path = Path(f"videos/chunk-000/{CAMERA}/episode_{global_index:06d}.mkv")
            video = ds / f"videos/chunk-000/{CAMERA}/episode_{local:06d}.mkv"
            packet_count = 0
            with av.open(str(video)) as container:
                stream = container.streams.video[0]
                if stream.codec_context.name != "mjpeg" or (stream.width, stream.height) != (224, 224):
                    raise RuntimeError("Unexpected video format")
                for packet in container.demux(video=0):
                    if not packet.size:
                        continue
                    if not packet.is_keyframe:
                        raise RuntimeError("A frame is not an independent keyframe")
                    if packet_count <= 65 and hashlib.sha256(bytes(packet)).hexdigest() != reference["jpeg_packet_sha256"][packet_count]:
                        raise RuntimeError("The compressed prefix differs across environments/actions")
                    if packet_count == 65:
                        decoder = av.CodecContext.create("mjpeg", "r")
                        decoded = decoder.decode(av.Packet(bytes(packet)))
                        if len(decoded) != 1 or hashlib.sha256(decoded[0].to_ndarray(format="rgb24").tobytes()).hexdigest() != reference["decoded_frame65_sha256"]:
                            raise RuntimeError("Independently decoded frame65 differs")
                    packet_count += 1
            if packet_count != 120:
                raise RuntimeError("A video does not contain 120 frames")
            (temporary / video_path).parent.mkdir(parents=True, exist_ok=True)
            os.link(video, temporary / video_path)
            total_video_bytes += video.stat().st_size
            row.update(episode_index=global_index, global_episode_index=global_index,
                       videos={CAMERA: str(target / video_path)})
            rows[global_index] = row
            ep = copy.deepcopy(meta[local])
            ep.update(episode_index=global_index, friction=row["mu"], mu=row["mu"], action_id=aid, A=row["A"],
                      recorded_action_sha256=digest, raw_frame65_sha256=row["raw_frame65_sha256"],
                      jpeg_frame65_sha256=row["jpeg_frame65_sha256"], decoded_frame65_sha256=row["decoded_frame65_sha256"])
            episode_meta[global_index] = ep
            stat = copy.deepcopy(stats[local])
            for column, values in changes.items():
                array = np.asarray(values, dtype=np.float64)
                stat[column] = {"min": [float(array.min())], "max": [float(array.max())],
                                "mean": [float(array.mean())], "std": [float(array.std())], "count": [120]}
            episode_stats[global_index] = {"episode_index": global_index, "stats": stat}
            if source != baseline:
                diagnostic = root / f"diagnostics/episode_{global_index:06d}.json"
                diagnostic.unlink(missing_ok=True)
                os.link(source / f"diagnostics/episode_{local:06d}.json", diagnostic)
    if set(rows) != set(range(800)) or len(action_hashes) != 10:
        raise RuntimeError("The merged dataset does not cover all 800 cases")
    ordered = [rows[i] for i in range(800)]
    info.update(total_episodes=800, total_frames=96000, total_videos=800, total_chunks=1, total_tasks=len(canonical_tasks), splits={"train": "0:800"})
    write(temporary / "meta/info.json", info)
    for name, values in (("tasks.jsonl", canonical_tasks), ("episodes.jsonl", [episode_meta[i] for i in range(800)]),
                         ("episodes_stats.jsonl", [episode_stats[i] for i in range(800)])):
        with (temporary / "meta" / name).open("w") as stream:
            for value in values:
                stream.write(json.dumps(value) + "\n")
    module = collector(parallel)
    base = module.driver.load(REPO / settings["source_collector"]).base
    base.write_dataset_metadata(temporary, {"dataset_type": settings["dataset_type"], "config": settings,
                                "parallel_workers": parallel["workers"], "episodes": ordered}, ordered)
    reader = base.LeRobotDataset(repo_id=settings["dataset_name"], root=temporary, video_backend="pyav", is_compute_episode_stats_image=False)
    for index in (0, 65, 105, 120*399+65, 120*799+65, 95999):
        item = reader[index]
        if tuple(item[CAMERA].shape) != (3, 224, 224):
            raise RuntimeError("Merged LeRobot reader returned the wrong image shape")
        if index%120 == 65:
            rgb = np.rint(item[CAMERA].numpy().transpose(1, 2, 0)*255).astype(np.uint8)
            if hashlib.sha256(rgb.tobytes()).hexdigest() != reference["decoded_frame65_sha256"]:
                raise RuntimeError("Merged dataset reader frame65 differs")
    temporary.rename(target)
    write(root / "episodes.json", ordered)
    summary = {"episodes": 800, "friction_count": 80, "action_count": 10, "camera_count": 1,
               "frames_per_episode": 120, "total_frames": 96000, "codec": "mjpeg", "jpeg_quality": 90,
               "raw_images_retained": False, "all_actions_fixed_across_environments": True,
               "all_raw_prefixes_through65_identical": True, "all_encoded_prefixes_through65_identical": True,
               "all_decoded_frame65_identical": True, "all_800_videos_individually_audited": True,
               "all_frames_independently_encoded": True, "installed_lerobot_reader_verified": True,
               "video_bytes": total_video_bytes, "parallel_workers": parallel["workers"],
               "elapsed_parallel_seconds": time.time()-plan["started_at"], "dataset_root": str(target)}
    write(root / "summary.json", summary)
    if parallel["cleanup_owned_shards_after_verified_merge"]:
        shutil.rmtree(root / "worker_shards")
    (root / "failure.json").unlink(missing_ok=True)
    write(root / "progress.json", dict(summary, stage="complete", expected=800))
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--launch", action="store_true")
    action.add_argument("--status", action="store_true")
    action.add_argument("--merge", action="store_true")
    action.add_argument("--worker", type=int)
    args = parser.parse_args()
    parallel = read(CONFIG)
    settings = read(REPO / parallel["base_config"])
    root = REPO / settings["output_root"]
    if args.launch:
        launch(parallel, settings, root)
    elif args.status:
        status(root)
    elif args.merge:
        merge(parallel, settings, root)
    else:
        worker(parallel, settings, root, args.worker)


if __name__ == "__main__":
    main()
