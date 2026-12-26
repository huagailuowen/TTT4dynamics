#!/usr/bin/env python3
"""Collect the approved 15 gravity/friction environments with shared fric80 actions."""
from __future__ import annotations

import argparse
import csv
import html
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import traceback
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import av
import numpy as np
import pyarrow.parquet as pq
from PIL import Image


REPO = Path(__file__).resolve().parents[1]
STEM = "libero_push_box_gravity_equivalent_15env_10action_noleak"
SUFFIX = "2026-11-06_hai-machine"
DEFAULT_CONFIG = REPO / "configs" / f"{STEM}_{SUFFIX}.json"
DEFAULT_DATASET = REPO / "data/pushbox" / f"{STEM}_lerobot_{SUFFIX}"
DEFAULT_ARTIFACTS = REPO / "outputs/pushbox" / f"gravity_equivalent_15env_10action_{SUFFIX}"
SOURCE = REPO / "scripts/collect_libero_single_push_gravity_equivalence_20pairs_lerobot_2026-11-06_hai-machine.py"


def load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


shared = load(SOURCE, "gravity15_shared_controls")
gravity = shared.source
write_json = gravity.write_json


class DatasetExperiment(shared.SharedControlsExperiment):
    def __init__(self, settings: dict[str, Any], dataset_root: Path, artifacts: Path):
        self.settings, self.output = settings, artifacts
        self.shared_reference = REPO / settings["shared_action_reference_root"]
        self.canonical_mu = float(settings["canonical_reference_mu"])
        self.source = load(REPO / settings["source_script"], "gravity15_fric80")
        self.base = self.source.base
        self.io = load(gravity.IO_SCRIPT, "gravity15_noleak_io")
        self.base.TASK = self.base.prompt_for_case("observation", "straight")
        self.io.install_framewise_io(self.base)
        configured = [(a["action_id"], a["A"], a["push_steps"]) for a in settings["actions"]]
        original = [(a["action_id"], a["A"], a["push_steps"]) for a in self.source.MID_DENSE_ACTIONS]
        if configured != original:
            raise RuntimeError("Configured actions differ from the original fric80 templates")
        self.config = self.source.configure_current_dataset(self.base.load_config(self.source.CONFIG_PATH))
        self.config["camera_resolution"] = int(settings["camera_resolution"])
        self.bddl = self.base.write_hidden_bddl(self.config, bddl_dir=artifacts / "bddl", geometry_id="single_push_gravity_equivalent_friction")
        self.snapshot = None
        self.reference_images = None
        self.reference_state = None
        self.reference_model_hash = None
        self.canonical_report: dict[str, Any] = {}
        self.actions: dict[int, dict[str, Any]] = {}
        self.metadata: dict[str, list[dict[str, Any]]] = {"push": [], "rest": []}
        self.decoded_first_hashes: dict[str, str] = {}
        self.groups = self.build_environments()
        self.group_by_id = {g["group_id"]: g for g in self.groups}
        self.datasets = {}
        for kind, root in (("push", dataset_root), ("rest", artifacts / "rest_checks_lerobot")):
            self.datasets[kind] = self.base.LeRobotDataset.create(
                repo_id=f"{STEM}_{kind}_hai_machine", root=root,
                fps=int(settings["fps"]), features=self.base.build_features(int(settings["camera_resolution"])),
                use_videos=True, video_codec="h264", is_compute_episode_stats_image=False,
            )

    def build_environments(self) -> list[dict[str, Any]]:
        result = []
        g = float(self.settings["gravity_magnitude_mps2"])
        for block in self.settings["environment_blocks"]:
            mu = float(block["base_friction_mu"])
            for target in block["equivalent_frictions"]:
                target = float(target)
                theta = math.atan(mu) - math.asin(target / math.sqrt(1.0 + mu * mu))
                equivalent = mu * math.cos(theta) - math.sin(theta)
                ratio = abs(math.tan(theta)) / mu
                if not 0.0 < target <= 0.2 or ratio >= 1.0 or not math.isclose(equivalent, target, abs_tol=1e-12):
                    raise RuntimeError("Invalid equivalent-friction target or unstable static slope")
                condition = {"name": "tilted_gravity", "friction_mu": mu, "gravity_vector_mps2": [g * math.sin(theta), 0.0, -g * math.cos(theta)]}
                result.append({
                    "group_id": len(result), "environment_id": len(result), "base_mu": mu,
                    "base_friction_mu": mu, "theta_deg": math.degrees(theta),
                    "tilt_angle_deg": math.degrees(theta), "equivalent_mu": equivalent,
                    "equivalent_friction_mu": equivalent, "target_equivalent_friction_mu": target,
                    "gravity_vector_mps2": condition["gravity_vector_mps2"],
                    "static_threshold_deg": math.degrees(math.atan(mu)),
                    "static_load_ratio": ratio, "conditions": [condition],
                })
        if len(result) != int(self.settings["expected_environment_count"]):
            raise RuntimeError("Unexpected environment count")
        return result

    def reference_action(self, action: dict[str, Any]) -> dict[str, Any]:
        path = self.shared_reference / f"action_{int(action['action_id']):02d}_template.json"
        if path.is_file():
            return super().reference_action(action)
        return gravity.Experiment.reference_action(self, action)

    def progress(self, stage: str, **extra: Any) -> None:
        write_json(self.output / "progress.json", {
            "stage": stage, "completed_episodes": len(self.metadata["push"]),
            "expected_episodes": int(self.settings["expected_episode_count"]),
            "completed_rest_checks": len(self.metadata["rest"]),
            "dataset_root": str(self.datasets["push"].root), **extra,
        })

    def check_saved_push(self, dataset: Any, index: int, row: dict[str, Any]) -> dict[str, Any]:
        decoded_hashes = {}
        for short, key in (("image", "observation.images.image"), ("wrist_image", "observation.images.wrist_image")):
            png = dataset.root / "raw_frames" / key / f"episode_{index:06d}/frame_000000.png"
            with Image.open(png) as image:
                raw = np.asarray(image.convert("RGB"))
            if gravity.digest(raw) != row["first_frame_check"]["raw_first_frame_hashes"][short]:
                raise RuntimeError("Saved raw first frame differs from the canonical first frame")
            video = dataset.root / dataset.meta.get_video_file_path(index, key)
            with av.open(str(video)) as source:
                first = next(source.decode(video=0)).to_ndarray(format="rgb24")
            current = gravity.digest(first)
            if key in self.decoded_first_hashes and self.decoded_first_hashes[key] != current:
                raise RuntimeError("Decoded first frame differs across environments or actions")
            self.decoded_first_hashes[key] = current
            decoded_hashes[key] = current
        files = list(dataset.root.glob(f"data/**/episode_{index:06d}.parquet"))
        if len(files) != 1:
            raise RuntimeError(f"Expected one recorded Parquet episode, got {files}")
        recorded = np.asarray(pq.read_table(files[0], columns=["action"])["action"].to_pylist(), dtype=np.float32)
        packet = self.actions[int(row["action_id"])]
        expected = np.asarray([self.base._env_action_to_fastwam_action(command.astype(np.float32)) for command in packet["commands"]])
        if not np.array_equal(recorded, expected):
            raise RuntimeError("Saved actions do not exactly match the common action template")
        return {"decoded_first_frame_hashes": decoded_hashes, "recorded_action_sha256": gravity.digest(recorded), "recorded_actions_match_template": True}

    def save(self, key: str, frames: list[dict[str, Any]], row: dict[str, Any]) -> dict[str, Any]:
        dataset = self.datasets[key]
        index = self.base.save_lerobot_episode(dataset, frames, fps=int(self.settings["fps"]), jpeg_quality=95)
        group = self.group_by_id[int(row["group_id"])]
        row.update({
            "episode_index": index, "environment_id": group["environment_id"],
            "base_friction_mu": group["base_friction_mu"], "friction_mu": group["base_friction_mu"],
            "tilt_angle_deg": group["tilt_angle_deg"],
            "equivalent_friction_mu": group["equivalent_friction_mu"],
            "target_equivalent_friction_mu": group["target_equivalent_friction_mu"],
            "gravity_vector_mps2": group["gravity_vector_mps2"],
            "equivalent_friction_direction": "+x", "static_load_ratio": group["static_load_ratio"],
        })
        if key == "push":
            row.update(self.check_saved_push(dataset, index, row))
            row["video_paths"] = {k: str(dataset.meta.get_video_file_path(index, k)) for k in dataset.meta.video_keys}
            row["length"] = len(frames)
        self.metadata[key].append(row)
        self.base.write_dataset_metadata(dataset.root, {
            "dataset_type": STEM, "formal_dataset_started": key == "push",
            "config": self.settings, "encoding": self.io.ENCODING_OPTIONS,
            "action_source": self.settings["source_script"],
            "environment_count": len(self.groups), "purpose": key,
            "episodes": self.metadata[key],
        }, self.metadata[key])
        write_json(self.output / f"{key}_episodes.json", self.metadata[key])
        if key == "push":
            self.write_video_index()
        self.progress("collecting" if key == "push" else "static_checks", last_environment_id=group["environment_id"], last_action_id=row["action_id"])
        return row

    def write_video_index(self) -> None:
        root = self.datasets["push"].root
        rows = []
        for episode in self.metadata["push"]:
            rows.append({
                "episode_index": episode["episode_index"], "environment_id": episode["environment_id"],
                "base_friction_mu": episode["base_friction_mu"], "tilt_angle_deg": episode["tilt_angle_deg"],
                "equivalent_friction_mu": episode["equivalent_friction_mu"],
                "action_id": episode["action_id"], "A": episode["A"],
                "agent_video": str(root / episode["video_paths"]["observation.images.image"]),
                "wrist_video": str(root / episode["video_paths"]["observation.images.wrist_image"]),
            })
        write_json(self.output / "interaction_videos.json", rows)
        if rows:
            with (self.output / "interaction_videos.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        parts = ["<!doctype html><html lang='en'><meta charset='utf-8'><title>Gravity/friction interactions</title>",
                 "<style>body{font-family:Georgia,serif;background:#f4f1e9;color:#20302b;margin:30px}section{margin:28px 0}article{display:inline-block;vertical-align:top;margin:8px;padding:10px;background:white}video{width:224px;height:224px}p{margin:8px 0}</style>",
                 f"<h1>15 environments / 10 shared actions</h1><p>{len(rows)} / 150 episodes available. Camera videos: 224 x 224, 20 FPS.</p>"]
        for group in self.groups:
            parts.append(f"<section><h2>Environment {group['environment_id']:02d}: mu={group['base_mu']:.3f}, theta={group['theta_deg']:+.4f} deg, equivalent mu={group['equivalent_mu']:.3f}</h2>")
            for row in rows:
                if row["environment_id"] != group["environment_id"]:
                    continue
                agent = html.escape(os.path.relpath(row["agent_video"], self.output), quote=True)
                wrist = html.escape(os.path.relpath(row["wrist_video"], self.output), quote=True)
                parts.append(f"<article><p>Action {row['action_id']:02d}, A={row['A']:.3f}</p><video controls preload='none' src='{agent}'></video><p><a href='{agent}'>Agent video</a> / <a href='{wrist}'>Wrist video</a></p></article>")
            parts.append("</section>")
        parts.append("</html>")
        (self.output / "index.html").write_text("\n".join(parts), encoding="utf-8")

    def run(self) -> None:
        write_json(self.output / "environments.json", self.groups)
        write_json(self.datasets["push"].root / "meta/environments.json", self.groups)
        self.progress("canonical_initialization")
        self.prepare_canonical()
        write_json(self.datasets["push"].root / "meta/canonical_initial_state.json", self.canonical_report)
        self.progress("encoding_check")
        encoding = self.io.validate_encoding(self.output, None)
        for action in self.settings["actions"]:
            self.progress("action_templates", current_action_id=action["action_id"])
            packet = self.reference_action(action)
            self.actions[int(action["action_id"])] = packet
            print(f"TEMPLATE_READY action={action['action_id']} A={action['A']:.3f} contact={packet['first_contact_frame']} release={packet['stop_frame']}", flush=True)
        for group in self.groups:
            row = self.rollout("rest", group, group["conditions"][0], next(iter(self.actions.values())))
            if not row["metrics"]["static_pass"]:
                raise RuntimeError(f"Static stability test failed for environment {group['environment_id']}")
        for group in self.groups:
            for action in self.settings["actions"]:
                row = self.rollout("push", group, group["conditions"][0], self.actions[int(action["action_id"])])
                print(f"COLLECT {len(self.metadata['push']):03d}/{self.settings['expected_episode_count']} env={group['environment_id']:02d} mu={group['base_mu']:.3f} theta={group['theta_deg']:+.4f} mu_eff={group['equivalent_mu']:.3f} action={action['action_id']:02d} A={action['A']:.3f} episode={row['episode_index']}", flush=True)
        if len(self.metadata["push"]) != int(self.settings["expected_episode_count"]):
            raise RuntimeError("Incomplete formal collection")
        summary = {
            "episode_count": len(self.metadata["push"]), "environment_count": len(self.groups),
            "action_count": len(self.actions), "frames_per_episode": self.settings["recorded_push_frames"],
            "fps": self.settings["fps"], "camera_resolution": self.settings["camera_resolution"],
            "dataset_root": str(self.datasets["push"].root), "artifact_root": str(self.output),
            "all_static_tests_pass": True, "all_raw_first_frames_identical": True,
            "all_decoded_first_frames_identical": True, "same_action_commands_identical_across_all_environments": True,
            "all_saved_action_arrays_match_templates": True, "decoded_first_frame_hashes": self.decoded_first_hashes,
            "encoding_validation": encoding, "environments": self.groups,
            "edge_censored_episode_count": sum(r["metrics"]["left_safe_table_frame"] is not None for r in self.metadata["push"]),
            "distance_metric_policy": "Table-edge exits are flagged, not interpreted as stopping distances; original complete interaction videos are preserved",
        }
        write_json(self.output / "summary.json", summary)
        write_json(self.datasets["push"].root / "summary.json", summary)
        self.progress("complete")
        print("COMPLETE " + json.dumps(summary), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--artifact-root", type=Path, default=DEFAULT_ARTIFACTS)
    args = parser.parse_args()
    settings = json.loads(args.config.read_text())
    dataset, artifacts = args.output_root.resolve(), args.artifact_root.resolve()
    for root in (dataset, artifacts):
        if root.exists():
            raise FileExistsError(f"Refusing to overwrite existing data: {root}")
    artifacts.mkdir(parents=True)
    write_json(artifacts / "config_used.json", settings)
    experiment = None
    try:
        experiment = DatasetExperiment(settings, dataset, artifacts)
        write_json(dataset / "meta/gravity_collection_config.json", settings)
        experiment.run()
    except BaseException as error:
        failure = {"status": "failed", "error": str(error), "traceback": traceback.format_exc()}
        write_json(artifacts / "failure.json", failure)
        if experiment is not None:
            experiment.progress("failed", error=str(error))
        raise


if __name__ == "__main__":
    main()
