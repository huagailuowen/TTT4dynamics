#!/usr/bin/env python3
"""Independent on-disk audit of all actions, frames and metadata in the replica."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import av
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = REPO / "outputs/pushbox/gravity_event80_matched_actions_15env_2026-11-07_hai-machine"
CAMERAS = ("observation.images.image", "observation.images.wrist_image")


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def read_episode(root, index):
    files = list(root.glob(f"data/**/episode_{index:06d}.parquet"))
    if len(files) != 1:
        raise RuntimeError(f"Missing unique Parquet episode {index}")
    table = pq.read_table(files[0], columns=["action", "observation.state", "timestamp"])
    return {key: np.asarray(table[key].to_pylist()) for key in table.column_names}


def audit_video(path, expected_count, expected_encoder):
    count, parameters, keyframes = 0, {}, []
    with av.open(str(path)) as source:
        stream = source.streams.video[0]
        if stream.codec_context.name != "h264" or (stream.width, stream.height) != (224, 224) or float(stream.average_rate) != 20.0:
            raise RuntimeError(f"Wrong codec, resolution, or rate: {path}")
        for packet in source.demux(video=0):
            data = bytes(packet)
            offset = data.find(b"x264 - core")
            if offset >= 0:
                text = data[offset:].split(b"\0", 1)[0].decode("ascii", errors="replace")
                parameters = dict(re.findall(r"(?:^|\s)([a-zA-Z0-9_]+)=([^\s]+)", text))
            for frame in packet.decode():
                if frame.key_frame:
                    keyframes.append(count)
                if frame.width != 224 or frame.height != 224:
                    raise RuntimeError("Resolution changed within a video")
                count += 1
    if count != expected_count:
        raise RuntimeError(f"Incomplete video: {path}: {count} != {expected_count}")
    for key in ("keyint", "bframes", "rc", "crf", "mbtree", "rc_lookahead"):
        if parameters.get(key) != expected_encoder.get(key):
            raise RuntimeError(f"Old encoder parameter mismatch {key}: {path}")
    if not keyframes or keyframes[0] != 0 or (len(keyframes) > 1 and max(np.diff(keyframes)) > 2):
        raise RuntimeError(f"Legacy GOP2 structure is missing: {path}")
    return {"path": str(path), "decoded_frame_count": count, "encoder": parameters, "keyframe_count": len(keyframes)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    while True:
        p = root / "progress.json"
        progress = json.loads(p.read_text()) if p.exists() else {}
        stage = progress.get("stage")
        if stage in ("failed", "failed_acceptance"):
            print("COLLECTION_FAILED " + json.dumps(progress), flush=True)
            return 1
        acceptance = root / "final_acceptance.json"
        if stage == "complete" and acceptance.exists():
            if not json.loads(acceptance.read_text())["passed"]:
                raise RuntimeError("Direct original-prefix audit failed")
            break
        if not args.wait:
            raise RuntimeError("Collection or direct-prefix audit is not complete")
        time.sleep(30)
    dataset = Path(progress["dataset_root"])
    reference = root / "flat_equivalent_reference_lerobot"
    rows = read_rows(dataset / "meta/push_box_episode_metadata.jsonl")
    refs = read_rows(reference / "meta/push_box_episode_metadata.jsonl")
    comparisons = json.loads((root / "comparisons.json").read_text())
    config = json.loads((root / "config_used.json").read_text())
    fidelity = json.loads((root / "legacy_fidelity_report.json").read_text())
    prefix = json.loads((root / "direct_original_prefix_validation.json").read_text())
    if len(rows) != 150 or len(refs) != 150 or len(comparisons) != 150:
        raise RuntimeError("The full 15 x 10 scope is not present")
    keys = {(r["environment_id"], r["action_id"]) for r in rows}
    if keys != {(e, a) for e in range(15) for a in range(10)}:
        raise RuntimeError("Missing or duplicate environment/action combination")
    ref_by_key = {(r["environment_id"], r["action_id"]): r for r in refs}
    environments = json.loads((dataset / "meta/gravity_environments.json").read_text())
    expected = []
    for block in config["environment_blocks"]:
        expected.extend((block["base_mu"], x) for x in block["effective_mu"])
    if len(environments) != 15:
        raise RuntimeError("Wrong environment metadata count")
    for e, (mu, effective) in zip(environments, expected):
        if e["base_friction_mu"] != mu or e["equivalent_friction_mu"] != effective:
            raise RuntimeError("Environment differs from the approved friction schedule")
    checked, total_frames, initial_pose_errors = [], 0, []
    for row in rows:
        index = row["episode_index"]
        old = ref_by_key[row["environment_id"], row["action_id"]]
        data = read_episode(dataset, index)
        original = read_episode(reference, old["episode_index"])
        action = np.asarray(data["action"], dtype=np.float32)
        expected_action = np.asarray(original["action"], dtype=np.float32)
        if not np.array_equal(action, expected_action):
            raise RuntimeError(f"Recorded action differs from old equivalent-friction reference: {index}")
        digest = hashlib.sha256(np.ascontiguousarray(action).tobytes()).hexdigest()
        if digest != row["recorded_action_sha256"] or digest != old["recorded_action_sha256"]:
            raise RuntimeError("Action metadata hash does not match actual Parquet values")
        if data["observation.state"].shape != (len(action), 8) or action.shape[1:] != (7,):
            raise RuntimeError("Old observation/action representation changed")
        if not np.allclose(data["timestamp"], np.arange(len(action)) / 20.0, atol=1e-6, rtol=0):
            raise RuntimeError("Episode timebase is not the old 20Hz timebase")
        if len(action) != row["length"] or len(action) != old["length"] or row["stop_frame"] != old["stop_frame"]:
            raise RuntimeError("Old action-dependent duration or event stop was not retained")
        if row["control_policy"] != "equivalent_event80_reference_actions" or row["gravity_application_scope"] != "pushed_object_only" or row["gravity_activation_frame"] != 0:
            raise RuntimeError("Unexpected control or gravity application policy")
        env = environments[row["environment_id"]]
        for k in ("base_friction_mu", "equivalent_friction_mu", "tilt_angle_deg"):
            if row[k] != env[k]:
                raise RuntimeError("Episode metadata does not match its environment")
        actual_pose = np.asarray(row["initial_object_qpos"])
        reference_pose = np.asarray(old["initial_object_qpos"])
        initial_position_error = float(np.linalg.norm(actual_pose[:3] - reference_pose[:3]))
        actual_rotation = Rotation.from_quat(actual_pose[[4, 5, 6, 3]])
        reference_rotation = Rotation.from_quat(reference_pose[[4, 5, 6, 3]])
        initial_rotation_error = float((actual_rotation.inv() * reference_rotation).magnitude() * 180.0 / np.pi)
        # Different friction values produce picometre-scale solver roundoff during
        # the original reset. Do not confuse float64 bit equality with the old pose.
        if initial_position_error > 1e-10 or initial_rotation_error > 1e-8:
            raise RuntimeError("Object initial pose differs from untouched old initialization")
        initial_pose_errors.append({"episode_index": index, "position_error_m": initial_position_error,
                                    "rotation_error_deg": initial_rotation_error})
        if row["friction_mu"] != env["base_friction_mu"] or not np.array_equal(row["gravity_vector_mps2"], env["gravity_vector_mps2"]):
            raise RuntimeError("Actual friction/gravity metadata is inconsistent")
        if row["validation_status"] != "pass":
            raise RuntimeError("An unaccepted episode entered the final dataset")
        videos = [audit_video(Path(row["video_paths"][key]), len(action), fidelity["cameras"][key]["old_encoder"]) for key in CAMERAS]
        checked.append({"episode_index": index, "environment_id": row["environment_id"], "action_id": row["action_id"],
                        "action_sha256": digest, "actions_exactly_equal": True, "frame_count": len(action), "videos": videos})
        total_frames += len(action)
        print(f"DISK_AUDIT {len(checked)}/150 episode={index} frames={len(action)}", flush=True)
    if total_frames != 36120:
        raise RuntimeError("The old action-dependent total frame count was not reproduced")
    if not fidelity["passed"] or not prefix["all_passed"] or not all(c["passed"] for c in comparisons):
        raise RuntimeError("A required baseline, prefix, or trajectory acceptance gate failed")
    aggregate = {
        "prefix_eef_error_max_m": max(c["prefix_eef_max_error_m"] for c in comparisons),
        "chunk_eef_error_max_m": max(c["chunk_eef_max_error_m"] for c in comparisons),
        "chunk_rotation_error_max_deg": max(c["chunk_rotation_max_error_deg"] for c in comparisons),
        "wrist_camera_chunk_position_error_max_m": max(c["camera_trajectories"]["robot0_eye_in_hand"]["chunk_position_error_max_m"] for c in comparisons),
        "wrist_camera_chunk_rotation_error_max_deg": max(c["camera_trajectories"]["robot0_eye_in_hand"]["chunk_rotation_error_max_deg"] for c in comparisons),
        "visible_object_x_error_max_m": max(c["visible_object_x_max_error_m"] for c in comparisons),
        "visible_object_x_error_mean_m": float(np.mean([c["visible_object_x_max_error_m"] for c in comparisons])),
        "visible_velocity_rmse_max_mps": max(c["visible_velocity_rmse_mps"] for c in comparisons),
        "stop_frame_error_max": max(c["stop_frame_error"] for c in comparisons),
        "contact_frame_error_max": max(c["contact_frame_error"] for c in comparisons),
        "direct_old_prefix_frame_mae_max": prefix["worst_decoded_frame_mae"],
        "direct_old_prefix_psnr_min_db": prefix["minimum_decoded_prefix_psnr_db"],
    }
    report = {"passed": True, "episode_count": 150, "environment_count": 15, "action_count": 10,
              "video_count": 300, "total_lerobot_frames": total_frames, "total_decoded_video_frames": 2 * total_frames,
              "all_full_action_arrays_identical_to_old_equivalent_references": True,
              "all_legacy_encoder_parameters_and_video_lengths_verified": True,
              "all_environment_metadata_verified": True, "all_old_initial_object_poses_retained": True,
              "initial_pose_comparison": {"position_tolerance_m": 1e-10, "rotation_tolerance_deg": 1e-8,
                                           "maximum_position_error_m": max(v["position_error_m"] for v in initial_pose_errors),
                                           "maximum_rotation_error_deg": max(v["rotation_error_deg"] for v in initial_pose_errors)},
              "baseline_original_event80_reproduction_passed": True, "direct_original_decoded_prefix_passed": True,
              "gravity_scope": "Constant equivalent gravity applied to pushed object only; unchanged robot gravity and original compensation",
              "object_dynamics_policy": "Real physics retained; user prioritized exact old actions and close robot trajectories, accepting individually reported 4-5cm displacement differences",
              "aggregate": aggregate, "dataset_root": str(dataset), "episodes": checked}
    write(root / "full_disk_audit.json", report)
    write(dataset / "meta/full_disk_audit.json", report)
    write(root / "final_acceptance.json", {"passed": True, "full_disk_audit_passed": True, "episode_count": 150,
                                           "dataset_root": str(dataset), "aggregate": aggregate})
    print("FULL_AUDIT_COMPLETE " + json.dumps({k: v for k, v in report.items() if k != "episodes"}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
