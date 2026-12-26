#!/usr/bin/env python3
"""Decode all accepted gravity replicas and compare directly with old event80."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import av
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = REPO / "outputs/pushbox/gravity_event80_exact_15env_2026-11-07_hai-machine"
CAMERAS = ("observation.images.image", "observation.images.wrist_image")


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def frames(path):
    result = []
    with av.open(str(path)) as source:
        for frame in source.decode(video=0):
            result.append(frame.to_ndarray(format="rgb24"))
            if len(result) == 66:
                break
    if len(result) != 66:
        raise RuntimeError(f"Incomplete first 66 frames: {path}")
    return result


def state_actions(root, index):
    paths = list(root.glob(f"data/**/episode_{index:06d}.parquet"))
    if len(paths) != 1:
        raise RuntimeError("Missing unique Parquet episode")
    data = pq.read_table(paths[0], columns=["observation.state", "action"])
    return [np.asarray(data[key].to_pylist(), dtype=np.float64)[:66] for key in ("observation.state", "action")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    root = args.root
    while True:
        path = root / "progress.json"
        progress = json.loads(path.read_text()) if path.exists() else {}
        stage = progress.get("stage")
        if stage == "complete":
            break
        if stage in ("failed", "failed_acceptance"):
            print("COLLECTION_FAILED " + json.dumps(progress), flush=True)
            return 1
        if not args.wait:
            raise RuntimeError("Collection is not complete")
        time.sleep(30)
    config = json.loads((root / "config_used.json").read_text())
    original_root = REPO / config["original_dataset"]
    original = json.loads((original_root / "manifest.json").read_text())
    old_dataset = original_root / "hidden_straight_lerobot"
    dataset = Path(progress["dataset_root"])
    episodes = [json.loads(line) for line in (dataset / "meta/push_box_episode_metadata.jsonl").read_text().splitlines() if line.strip()]
    comparisons = json.loads((root / "comparisons.json").read_text())
    if len(episodes) != 150 or len(comparisons) != 150 or not all(c["passed"] for c in comparisons):
        raise RuntimeError("Cannot finalize an incomplete or failed collection")
    anchors = {}
    for action_id in range(10):
        row = min((r for r in original["episodes"] if r["action_id"] == action_id), key=lambda r: abs(r["mu"] - .08))
        index = row["episode_index"]
        anchors[action_id] = {"episode_index": index, "mu": row["mu"], "state_actions": state_actions(old_dataset, index),
                              "images": {k: frames(old_dataset / f"videos/chunk-000/{k}/episode_{index:06d}.mp4") for k in CAMERAS}}
    results, worst_images, worst_mae = [], None, -1.0
    gates = config["gates"]
    for row in episodes:
        anchor = anchors[row["action_id"]]
        old_state, old_action = anchor["state_actions"]
        new_state, new_action = state_actions(dataset, row["episode_index"])
        position = float(np.max(np.linalg.norm(old_state[:, :3] - new_state[:, :3], axis=1)))
        angle = float(np.max((Rotation.from_rotvec(old_state[:, 3:6]).inv() * Rotation.from_rotvec(new_state[:, 3:6])).magnitude()) * 180 / np.pi)
        result = {"episode_index": row["episode_index"], "environment_id": row["environment_id"], "action_id": row["action_id"],
                  "old_prefix_anchor_episode": anchor["episode_index"], "old_prefix_anchor_mu": anchor["mu"],
                  "eef_position_error_max_m": position, "eef_rotation_error_max_deg": angle,
                  "prefix_action_max_abs_error": float(np.max(np.abs(old_action - new_action))), "cameras": {}}
        for key in CAMERAS:
            images = frames(Path(row["video_paths"][key]))
            errors = []
            for i, (left, right) in enumerate(zip(anchor["images"][key], images)):
                difference = left.astype(np.float32) - right.astype(np.float32)
                mse = float(np.mean(difference * difference))
                mae = float(np.mean(np.abs(difference)))
                errors.append({"frame": i, "mae": mae, "psnr_db": 99.0 if mse == 0 else float(10 * np.log10(255**2 / mse))})
                if mae > worst_mae:
                    worst_mae = mae
                    worst_images = (left.copy(), right.copy(), i, row["episode_index"], key)
            result["cameras"][key] = {"max_frame_mae": max(e["mae"] for e in errors),
                                      "min_frame_psnr_db": min(e["psnr_db"] for e in errors), "frames": errors}
        result["passed"] = (position <= gates["prefix_eef_error_max_m"] and angle <= gates["prefix_rotation_error_max_deg"]
                            and all(v["max_frame_mae"] <= gates["prefix_frame_mae_max"] and v["min_frame_psnr_db"] >= gates["prefix_frame_psnr_min_db"] for v in result["cameras"].values()))
        results.append(result)
        print(f"DIRECT_OLD_PREFIX {len(results)}/150 episode={row['episode_index']} passed={result['passed']}", flush=True)
    report = {"episode_count": len(results), "all_passed": all(r["passed"] for r in results),
              "scope": "Every decoded frame 0..65, both cameras, compared directly against recorded event80. Old mu=0.08 anchors are used only for the common pre-push prefix, never as equivalent-friction dynamics references.",
              "worst_eef_position_error_m": max(r["eef_position_error_max_m"] for r in results),
              "worst_eef_rotation_error_deg": max(r["eef_rotation_error_max_deg"] for r in results),
              "worst_decoded_frame_mae": worst_mae,
              "minimum_decoded_prefix_psnr_db": min(v["min_frame_psnr_db"] for r in results for v in r["cameras"].values()),
              "all_equivalent_friction_dynamics_checks_passed": all(c["passed"] for c in comparisons),
              "results": results}
    write(root / "direct_original_prefix_validation.json", report)
    write(dataset / "meta/event80_prefix_validation.json", report)
    if worst_images:
        left, right, i, index, camera = worst_images
        difference = np.clip(np.abs(left.astype(np.int16) - right.astype(np.int16)) * 8, 0, 255).astype(np.uint8)
        canvas = Image.new("RGB", (672, 258), "white")
        draw = ImageDraw.Draw(canvas)
        for column, (name, image) in enumerate(zip(("OLD EVENT80", "GRAVITY REPLICA", "ABS DIFFERENCE x8"), (left, right, difference))):
            draw.text((224 * column + 5, 4), name, fill="black")
            canvas.paste(Image.fromarray(image), (224 * column, 30))
        canvas.save(root / "worst_decoded_prefix_comparison.png")
        report["worst_case"] = {"episode_index": index, "frame_index": i, "camera": camera}
        write(root / "direct_original_prefix_validation.json", report)
    if not report["all_passed"]:
        write(root / "final_acceptance.json", {"passed": False, "reason": "Direct comparison against recorded old event80 failed"})
        return 1
    write(root / "final_acceptance.json", {"passed": True, "episode_count": 150, "direct_original_prefix_passed": True,
                                           "equivalent_friction_dynamics_passed": True, "dataset_root": str(dataset)})
    print("FINAL_ACCEPTANCE " + json.dumps({k: v for k, v in report.items() if k != "results"}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
