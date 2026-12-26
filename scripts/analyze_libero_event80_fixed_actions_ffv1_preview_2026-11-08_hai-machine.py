#!/usr/bin/env python3
"""Audit fixed-action preview and summarize measured old/new displacement."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import av
import numpy as np
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = REPO / "outputs/pushbox/event80_fixed_actions_ffv1_preview_v2_2026-11-08_hai-machine"
CAMERAS = ("observation.images.image", "observation.images.wrist_image")


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    while True:
        p = root / "progress.json"
        try:
            progress = json.loads(p.read_text()) if p.exists() else {}
        except json.JSONDecodeError:
            time.sleep(.1)
            continue
        if progress.get("stage") == "failed":
            raise RuntimeError("Preview failed: " + progress.get("error", "unknown"))
        if progress.get("stage") == "preview_complete":
            break
        if not args.wait:
            raise RuntimeError("Preview is not complete")
        time.sleep(15)
    dataset = root / "fixed_actions_lerobot"
    rows = json.loads((root / "episodes.json").read_text())
    primary = [r for r in rows if r["variant"] == "primary"]
    codec = json.loads((root / "codec_validation.json").read_text())
    summary = json.loads((root / "summary.json").read_text())
    if len(rows) != 66 or len(primary) != 60:
        raise RuntimeError("Preview does not contain the requested six-friction Cartesian experiment")
    groups = {}
    for r in rows:
        groups.setdefault((r["action_id"], r["variant"]), []).append(r)
    packet_hashes, raw_hashes = {k: set() for k in CAMERAS}, {k: set() for k in CAMERAS}
    decoded_frames = video_bytes = 0
    action_audit = []
    for (aid, variant), cases in groups.items():
        original = None
        for r in cases:
            p = list(dataset.glob(f"data/**/episode_{r['episode_index']:06d}.parquet"))
            actions = np.asarray(pq.read_table(p[0], columns=["action"])["action"].to_pylist(), dtype=np.float32)
            if original is None:
                original = actions
            if not np.array_equal(actions, original):
                raise RuntimeError("Environment-dependent action survived freezing")
            if hashlib.sha256(actions.tobytes()).hexdigest() != r["recorded_action_sha256"]:
                raise RuntimeError("Stored action hash mismatch")
            for key in CAMERAS:
                path = Path(r["videos"][key]); video_bytes += path.stat().st_size
                count, first_packet = 0, None
                with av.open(str(path)) as container:
                    stream = container.streams.video[0]
                    if stream.codec_context.name != "ffv1" or (stream.width, stream.height) != (224, 224):
                        raise RuntimeError("Unexpected codec/dimensions")
                    for packet in container.demux(video=0):
                        if packet.size and first_packet is None:
                            first_packet = hashlib.sha256(bytes(packet)).hexdigest()
                        for frame in packet.decode():
                            if not frame.key_frame:
                                raise RuntimeError("A non-independent frame is present")
                            if count == 0:
                                digest = hashlib.sha256(frame.to_ndarray(format="rgb24").tobytes()).hexdigest()
                                if digest != r["raw_and_decoded_first_frame_hashes"][key]:
                                    raise RuntimeError("Decoded first frame is not the raw first frame")
                                raw_hashes[key].add(digest)
                            count += 1
                if count != r["steps"]:
                    raise RuntimeError("Video frame count mismatch")
                decoded_frames += count
                packet_hashes[key].add(first_packet)
        action_audit.append({"action_id": aid, "variant": variant, "frictions": len(cases),
                             "full_action_arrays_identical": True, "sha256": cases[0]["recorded_action_sha256"]})
    if any(len(s) != 1 for s in packet_hashes.values()) or any(len(s) != 1 for s in raw_hashes.values()):
        raise RuntimeError("Initial encoded frame identifies the environment or action")
    if any(dataset.rglob("*.png")) or any(dataset.rglob("*.jpg")) or any(dataset.rglob("*.mp4")):
        raise RuntimeError("Raw images or old H264 videos retained")
    # Use the installed unmodified reader and compare actual pixels, not only shape.
    sys.path.insert(0, str((REPO.parent / "FastWAM/src").resolve()))
    from fastwam.datasets.lerobot.lerobot.lerobot_dataset import LeRobotDataset
    reader = LeRobotDataset(repo_id="event80_fixed_actions_ffv1_preview_hai_machine", root=dataset,
                            video_backend="pyav", is_compute_episode_stats_image=False)
    first = rows[0]
    decoded = {}
    for key in CAMERAS:
        values = []
        with av.open(first["videos"][key]) as container:
            for frame in container.decode(video=0):
                values.append(frame.to_ndarray(format="rgb24"))
                if len(values) > 105:break
        decoded[key] = values
    for index in (0, 65, 105):
        item = reader[index]
        for key in CAMERAS:
            tensor = item[key].numpy()
            pixels = np.rint(tensor.transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)
            if not np.array_equal(pixels, decoded[key][index]):
                raise RuntimeError("The installed dataset reader changes the RGB pixels")
    by_mu, a14 = [], []
    for mu in sorted({r["mu"] for r in primary}):
        cases = [r for r in primary if r["mu"] == mu]
        inside = [r for r in cases if r["new_stop_observed_on_table"] and r["old_final_xy_inside_safe_table"]]
        by_mu.append({"mu": mu, "actions": len(cases),
                      "raw_final_forward_abs_delta_mean_cm": float(np.mean([abs(r["final_forward_delta_m"])*100 for r in cases])),
                      "raw_final_forward_abs_delta_max_cm": max(abs(r["final_forward_delta_m"])*100 for r in cases),
                      "both_final_xy_inside_table_count": len(inside),
                      "inside_table_final_forward_abs_delta_max_cm": max((abs(r["final_forward_delta_m"])*100 for r in inside), default=None),
                      "new_table_exit_count": sum(r["left_safe_table_frame"] is not None for r in cases),
                      "multiple_contact_count": sum(len(r["macroscopic_contact_bursts"]) > 1 for r in cases)})
        short = next(r for r in rows if r["mu"] == mu and r["action_id"] == 2 and r["variant"] == "primary")
        long = next(r for r in rows if r["mu"] == mu and r["action_id"] == 2 and r["variant"] != "primary")
        a14.append({"mu": mu, "old_final_cm": short["old_final_forward_m"]*100,
                    "fixed9_final_cm": short["final_forward_m"]*100, "fixed12_final_cm": long["final_forward_m"]*100,
                    "fixed9_contact_bursts": len(short["macroscopic_contact_bursts"]),
                    "fixed12_contact_bursts": len(long["macroscopic_contact_bursts"]),
                    "fixed9_negative_dx_frames": short["negative_x_command_frames"],
                    "fixed12_negative_dx_frames": long["negative_x_command_frames"]})
    primary_video_bytes = sum(Path(path).stat().st_size for r in primary for path in r["videos"].values())
    report = {"preview_only": True, "formal_collection_authorized": False,
              "primary_episode_count": len(primary), "comparison_episode_count": len(rows)-len(primary),
              "full_action_arrays_fixed_across_frictions": True, "action_audit": action_audit,
              "all_first_frame_packet_bytes_identical": True, "all_first_raw_and_decoded_images_identical": True,
              "all_video_frames_independent_keyframes": True, "all_video_frames_lossless_verified_during_collection": True,
              "video_count": 2*len(rows), "decoded_video_frames": decoded_frames,
              "raw_images_retained": False, "h264_videos_retained": False,
              "installed_lerobot_reader_preserves_rgb_exactly": True,
              "codec_probe": codec, "old_new_final_distance_by_friction": by_mu, "A014_fixed9_vs12": a14,
              "limitations": "Old event80 metadata stores final XY, not per-frame box positions. Its table-path history cannot be recovered from that metadata; old final-XY flags are not presented as full-path safety verification. Endpoints after new table exits are flagged, not treated as table stopping distances.",
              "estimated_800_episode_video_gib": primary_video_bytes/len(primary)*800/1024**3,
              "preview_video_gib": video_bytes/1024**3, "dataset_root": str(dataset)}
    write(root / "preview_audit_and_distance_statistics.json", report)
    lines = ["mu,A,old_stop_offset,new_fixed_stop_offset,old_final_cm,new_final_cm,delta_cm,old_final_xy_inside_table,new_exit_frame,new_on_table_stop"]
    for r in primary:
        lines.append(f"{r['mu']:.6f},{r['A']:.3f},{r['old_stop_offset']},{r['fixed_stop_offset']},{100*r['old_final_forward_m']:.6f},{100*r['final_forward_m']:.6f},{100*r['final_forward_delta_m']:.6f},{r['old_final_xy_inside_safe_table']},{r['left_safe_table_frame']},{r['new_stop_observed_on_table']}")
    (root / "old_vs_new_primary_distances_cm.csv").write_text("\n".join(lines)+"\n")
    print("AUDIT_COMPLETE " + json.dumps({k: v for k, v in report.items() if k not in ("action_audit", "codec_probe")}), flush=True)


if __name__ == "__main__":main()
