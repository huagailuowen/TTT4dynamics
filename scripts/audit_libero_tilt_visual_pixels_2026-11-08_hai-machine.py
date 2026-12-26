#!/usr/bin/env python3
"""Measure target-center projection errors using the actual static main camera."""
from __future__ import annotations

import csv
import importlib.util
import json
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("LIBERO_CONFIG_PATH", str(REPO / "configs/libero_runtime_2026-07-18_hai-machine"))

import numpy as np


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2) + "\n")


def main():
    settings = read(REPO / "configs/libero_tilt_visual_pixels_2026-11-08_hai-machine.json")
    root = REPO / settings["output_root"]
    root.mkdir(parents=True, exist_ok=True)
    fixed_path = REPO / "scripts/collect_libero_event80_fixed_actions_main120_mjpeg_2026-11-08_hai-machine.py"
    spec = importlib.util.spec_from_file_location("pixel_fixed_collector", fixed_path)
    fixed = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = fixed
    spec.loader.exec_module(fixed)
    base_settings = read(REPO / settings["base_config"])
    source = fixed.driver.load(REPO / base_settings["source_collector"])
    source_config = read(REPO / base_settings["source_dataset"] / "manifest.json")["config"]
    bddl = source.base.write_hidden_bddl(source_config, bddl_dir=root / "bddl", geometry_id="tilt_pixel_audit")
    action = next(a for a in source_config["actions"] if a["action_id"] == 9)
    case = source.base.build_fixed_case(source_config, mu=0.08, action_cfg=action,
                                       case_id="pixel_calibration", bddl_file=bddl,
                                       camera_resolution=settings["image_size"])
    env = source.base.LiberoPushBoxEnv(case, repo_root=REPO, seed=base_settings["seed"])
    try:
        env.reset()
        from robosuite.utils.camera_utils import get_camera_intrinsic_matrix, get_camera_extrinsic_matrix
        sim = env.inner_env.sim
        size = settings["image_size"]
        intrinsic = get_camera_intrinsic_matrix(sim, settings["camera_name"], size, size)
        camera_to_world = get_camera_extrinsic_matrix(sim, settings["camera_name"])
        world_to_camera = np.linalg.inv(camera_to_world)
        camera_id = sim.model.camera_name2id(settings["camera_name"])
        calibration = {"camera_name": settings["camera_name"], "image_width": size, "image_height": size,
                       "fovy_degrees": float(sim.model.cam_fovy[camera_id]), "intrinsic": intrinsic.tolist(),
                       "world_to_cv_camera": world_to_camera.tolist(),
                       "image_flip_note": "Pixel-distance norms are invariant to the common observation image flips."}
    finally:
        env.close()
    write(root / "camera_calibration.json", calibration)

    def project(xyz):
        homogeneous = np.column_stack((xyz, np.ones(len(xyz))))
        camera = homogeneous @ world_to_camera.T
        projected = camera[:, :3] @ intrinsic.T
        return projected[:, :2] / projected[:, 2:3], camera[:, 2]

    def video_positions(records):
        # Stored RGB is the pre-action observation; diagnostics are post-action.
        post = np.asarray([row["box_xyz"] for row in records], dtype=float)
        return np.concatenate((post[:1], post[:-1]), axis=0)

    frames = np.arange(settings["first_video_frame"], settings["end_video_frame_exclusive"])

    def measure(actual_records, reference_records):
        actual, reference = video_positions(actual_records), video_positions(reference_records)
        ap, az = project(actual)
        rp, rz = project(reference)
        initial = actual[0]
        valid = np.ones(len(actual), dtype=bool)
        for xyz, pix, depth in ((actual, ap, az), (reference, rp, rz)):
            valid &= (xyz[:, 0] > -0.45) & (xyz[:, 0] < 0.45)
            valid &= np.abs(xyz[:, 2] - initial[2]) < 0.02
            valid &= xyz[:, 0] - initial[0] <= settings["forward_visibility_limit_m"]
            valid &= (pix[:, 0] >= 0) & (pix[:, 0] < size) & (pix[:, 1] >= 0) & (pix[:, 1] < size)
            valid &= depth > 0
        selected = frames[valid[frames]]
        if not len(selected):
            raise RuntimeError("No common visible frame")
        errors = np.linalg.norm(ap[selected] - rp[selected], axis=1)
        k = int(np.argmax(errors))
        return {"max_center_error_px": float(errors[k]), "mean_center_error_px": float(np.mean(errors)),
                "p95_frame_error_px": float(np.percentile(errors, 95)), "max_error_video_frame": int(selected[k]),
                "common_visible_frames": len(selected), "frame65_center_error_px": float(np.linalg.norm(ap[65] - rp[65])),
                "center_error_at_max_xy_px": (ap[selected[k]] - rp[selected[k]]).tolist(),
                "actual_center_at_max_cv_px": ap[selected[k]].tolist(),
                "reference_center_at_max_cv_px": rp[selected[k]].tolist()}

    actual_root = REPO / settings["tilt_dataset"]
    audit_root = REPO / settings["equivalence_audit"]
    actual_rows = read(actual_root / "episodes.json")
    comparisons = read(audit_root / "comparisons.json")
    lookup = read(audit_root / "plan.json")["lookup"]
    worker_rows = {i: read(audit_root / f"worker_{i}/episodes.json") for i in range(4)}
    cache = {}

    def diagnostic(path):
        key = str(path)
        if key not in cache:
            cache[key] = read(path)
        return cache[key]

    rows = []
    for comparison in comparisons:
        index = comparison["episode_index"]
        aid = comparison["action_id"]
        mu = comparison["equivalent_mu"]
        ref = lookup[f"{mu:.12g}_a{aid:02d}"]
        if ref["kind"] == "existing_zero_tilt":
            reference = diagnostic(actual_root / f"diagnostics/episode_{ref['episode_index']:06d}.json")
        else:
            worker = ref["reference_id"] % 4
            reference_episode = next(r["episode_index"] for r in worker_rows[worker] if r["reference_id"] == ref["reference_id"])
            reference = diagnostic(audit_root / f"worker_{worker}/diagnostics/episode_{reference_episode:06d}.json")
        actual = diagnostic(actual_root / f"diagnostics/episode_{index:06d}.json")
        row = {k: comparison[k] for k in ("episode_index", "environment_id", "action_id", "A", "base_mu", "equivalent_mu", "tilt_deg", "strict_pass")}
        row.update(measure(actual, reference))
        rows.append(row)

    contact_root = REPO / settings["contact_experiment"]
    contact_cases = read(REPO / "configs/libero_tilt_contact_consistency_2026-11-08_hai-machine.json")["cases"]
    corrected = []
    for case in contact_cases:
        stem = f"env{case['environment_id']:02d}_a{case['action_id']:02d}"
        reference = read(contact_root / "rollouts" / f"{stem}_flat_reference.json")["records"]
        native = read(contact_root / "rollouts" / f"{stem}_native_tilt.json")
        shared = read(contact_root / "rollouts" / f"{stem}_matched_contact_then_tilt.json")["records"]
        corrected.append({**case, "A": native["A"], "native_tilt": measure(native["records"], reference),
                          "matched_contact_then_tilt": measure(shared, reference)})

    def describe(values):
        a = np.asarray(values)
        edges = [0, 0.5, 1, 2, 5, 10, 20, 1e9]
        return {"count": len(a), "median_px": float(np.median(a)), "p90_px": float(np.percentile(a, 90)),
                "p95_px": float(np.percentile(a, 95)), "max_px": float(a.max()),
                "bins_px": ["<0.5", "0.5-1", "1-2", "2-5", "5-10", "10-20", ">=20"],
                "bin_counts": np.histogram(a, edges)[0].tolist()}

    nonzero = [row for row in rows if abs(row["tilt_deg"]) > 1e-10]
    failed = [row for row in nonzero if not row["strict_pass"]]
    summaries = {"metric": settings["metric"], "image_size": [size, size], "video_frame_range": [int(frames[0]), int(frames[-1])],
                 "nonzero_tilt": describe([r["max_center_error_px"] for r in nonzero]),
                 "previously_failed_23": describe([r["max_center_error_px"] for r in failed]),
                 "worst_cases": sorted(nonzero, key=lambda r: r["max_center_error_px"], reverse=True)[:10],
                 "corrected_contact_cases": corrected,
                 "all_projected_frame65_identical": all(r["frame65_center_error_px"] == 0 for r in rows),
                 "all_existing_frame65_raw_hashes_identical": len({r["raw_frame65_sha256"] for r in actual_rows}) == 1,
                 "all_existing_frame65_decoded_hashes_identical": len({r["decoded_frame65_sha256"] for r in actual_rows}) == 1,
                 "limitation": "Calibrated body-center projection, not RGB pixel MAE. Center can be occluded by robot; visibility gate uses table/50cm/image bounds, not segmentation."}
    write(root / "summary.json", summaries)
    write(root / "projected_comparisons.json", rows)
    write(root / "contact_protocol_pixel_comparisons.json", corrected)
    with (root / "projected_comparisons.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == "__main__":
    main()
