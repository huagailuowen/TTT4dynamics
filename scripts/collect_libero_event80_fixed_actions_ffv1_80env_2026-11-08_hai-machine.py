#!/usr/bin/env python3
"""Collect the approved 80-friction x 10-action fixed-action FFV1 dataset."""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

REPO = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO / "configs/libero_event80_fixed_actions_ffv1_80env_2026-11-08_hai-machine.json"
DRIVER = REPO / "scripts/collect_libero_event80_fixed_actions_ffv1_preview_2026-11-08_hai-machine.py"
spec = importlib.util.spec_from_file_location("event80_fixed_ffv1_driver", DRIVER)
driver = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = driver
spec.loader.exec_module(driver)


class FormalCollection(driver.Preview):
    def __init__(self, settings, root):
        self.started = time.time()
        self.frictions = settings["frictions"]
        super().__init__(settings, root)
        if self.frictions != self.config["frictions"]:
            raise RuntimeError("Formal frictions must exactly match the original event80 schedule")
        approved = {item["action_id"]: item for item in settings["action_templates"]}
        if len(self.frictions) != 80 or len(self.templates) != 10 or len(approved) != 10:
            raise RuntimeError("Expected exactly 80 environments and 10 action templates")
        for packet in self.templates:
            reference = approved[packet["action_id"]]
            if (packet["recorded_action_sha256"] != reference["recorded_action_sha256"]
                    or packet["source_episode_index"] != reference["source_episode_index"]
                    or packet["action"]["A"] != reference["A"]
                    or packet["source_friction"] != settings["reference_friction"]):
                raise RuntimeError("Action template differs from the approved and tested program")
        self.dataset.meta.info["dataset_name"] = settings["dataset_name"]
        self.dataset.meta.info["dataset_type"] = settings["dataset_type"]
        self.dataset.meta.info["action_control"] = "fixed_full_7d_open_loop_per_action_id"
        self.dataset.meta.info["formal_collection_authorized"] = True
        driver.write(self.dataset.root / "meta/info.json", self.dataset.meta.info)
        original_metadata_writer = self.base.write_dataset_metadata

        def formal_metadata_writer(dataset_root, manifest, episodes):
            manifest = dict(manifest)
            manifest.update(dataset_type=settings["dataset_type"], settings=settings,
                            config=self.config, formal_collection_authorized=True,
                            expected_episode_count=settings["expected_formal_episode_count"])
            return original_metadata_writer(dataset_root, manifest, episodes)

        self.base.write_dataset_metadata = formal_metadata_writer
        self.progress("collecting")

    def progress(self, stage, **extra):
        elapsed = time.time() - self.started
        count = len(self.rows)
        total = self.settings["expected_formal_episode_count"]
        report = {"stage": stage, "episodes": count, "expected": total,
                  "formal_collection_authorized": True, "friction_count": len(self.frictions),
                  "action_count": len(self.templates), "elapsed_seconds": elapsed,
                  "estimated_remaining_seconds": elapsed * (total-count) / count if count else None,
                  "dataset_root": str(self.dataset.root), "raw_images_retained": False}
        if self.rows:
            last = self.rows[-1]
            report["last_episode"] = {key: last[key] for key in ("episode_index", "mu", "action_id", "A")}
        report.update(extra)
        driver.write(self.root / "progress.json", report)

    def write_comparison(self):
        fields = ("episode_index", "mu", "action_id", "A", "fixed_stop_offset", "old_stop_offset",
                  "old_final_forward_m", "final_forward_m", "final_forward_delta_m",
                  "old_final_xy_inside_safe_table", "left_safe_table_frame", "new_stop_observed_on_table",
                  "safe_table_forward_m", "forward_at_frame105_m", "peak_vx_mps", "first_contact_frame",
                  "recorded_action_sha256")
        with (self.root / "old_vs_fixed_final_distances.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows({key: row[key] for key in fields} for row in self.rows)
        parts = ["<!doctype html><meta charset='utf-8'><title>Fixed event80 dataset</title>",
                 "<h1>80 frictions x 10 fixed action programs</h1>",
                 "<p>224x224, 20 FPS, lossless independent FFV1/MKV frames; no retained images. "
                 "Open video links with VLC or ffplay. Final distances after a table exit are not stopping distances.</p>",
                 "<table border='1'><tr><th>episode</th><th>friction</th><th>A</th><th>old cm</th>"
                 "<th>fixed cm</th><th>table exit</th><th>videos</th></tr>"]
        for row in self.rows:
            links = " / ".join(f"<a href='{os.path.relpath(path, self.root)}'>{key}</a>"
                               for key, path in row["videos"].items())
            parts.append(f"<tr><td>{row['episode_index']}</td><td>{row['mu']:.6f}</td>"
                         f"<td>{row['A']:.2f}</td><td>{100*row['old_final_forward_m']:.4f}</td>"
                         f"<td>{100*row['final_forward_m']:.4f}</td>"
                         f"<td>{row['left_safe_table_frame']}</td><td>{links}</td></tr>")
        parts.append("</table>")
        (self.root / "index.html").write_text("\n".join(parts), encoding="utf-8")
        self.progress("collecting")
        print("FORMAL_PROGRESS " + json.dumps({"episodes": len(self.rows), "expected": 800,
              "mu": self.rows[-1]["mu"], "A": self.rows[-1]["A"]}), flush=True)

    def run(self):
        minimum = int(self.settings["minimum_free_space_gib_during_collection"] * 1024**3)
        for mu in self.frictions:
            for packet in self.templates:
                if shutil.disk_usage(self.root).free < minimum:
                    raise RuntimeError("Less than the configured free-space reserve remains; no existing data was deleted")
                self.run_episode(mu, packet)
        hashes = {}
        for packet in self.templates:
            subset = [row for row in self.rows if row["action_id"] == packet["action_id"]]
            unique = {row["recorded_action_sha256"] for row in subset}
            if len(subset) != 80 or unique != {packet["recorded_action_sha256"]}:
                raise RuntimeError("A fixed action is missing or differs across environments")
            hashes[str(packet["action_id"])] = packet["recorded_action_sha256"]
        if len(self.rows) != self.settings["expected_formal_episode_count"]:
            raise RuntimeError("Unexpected final episode count")
        if any(self.dataset.root.rglob("*.png")) or any(self.dataset.root.rglob("*.jpg")):
            raise RuntimeError("Raw staging images remain")
        video_bytes = sum(path.stat().st_size for path in self.dataset.root.rglob("*.mkv"))
        summary = {"episodes": len(self.rows), "friction_count": 80, "action_count": 10,
                   "frictions": self.frictions, "action_sha256": hashes,
                   "all_fixed_actions_identical_across_frictions": True,
                   "all_first_frames_identical_across_environments": True,
                   "all_video_frames_lossless_and_keyframes": True,
                   "raw_images_retained": False, "online_event_control": False,
                   "codec": "ffv1", "container": "matroska", "video_bytes": video_bytes,
                   "formal_collection_authorized": True, "dataset_root": str(self.dataset.root),
                   "elapsed_seconds": time.time()-self.started}
        driver.write(self.root / "summary.json", summary)
        self.progress("complete", video_bytes=video_bytes)
        print("FORMAL_COMPLETE " + json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    settings = json.loads(args.config.read_text())
    if not settings.get("formal_collection_authorized"):
        raise RuntimeError("Formal collection is not authorized in this config")
    root = (args.output_root or REPO / settings["output_root"]).resolve()
    if root.exists():
        raise FileExistsError(f"Refusing to overwrite any existing output: {root}")
    if shutil.disk_usage(REPO).free < settings["minimum_free_space_gib_at_start"] * 1024**3:
        raise RuntimeError("Insufficient free space for the formal FFV1 dataset")
    root.mkdir(parents=True)
    driver.write(root / "config_used.json", settings)
    driver.write(root / "progress.json", {"stage": "initializing", "episodes": 0, "expected": 800,
                                         "formal_collection_authorized": True})
    try:
        FormalCollection(settings, root).run()
    except BaseException as error:
        driver.write(root / "failure.json", {"error": str(error), "traceback": traceback.format_exc()})
        driver.write(root / "progress.json", {"stage": "failed", "error": str(error),
                                             "formal_collection_authorized": True})
        staged = root / "fixed_actions_lerobot/images"
        if staged.is_dir():
            shutil.rmtree(staged)
        raise


if __name__ == "__main__":
    main()
