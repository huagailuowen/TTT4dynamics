#!/usr/bin/env python3
"""Collect fixed-height 30-mass data with independently randomized reset seeds."""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import math
import shutil
import sys
from collections import Counter
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_IMPLEMENTATION = (
    REPO_ROOT
    / "scripts/collect_libero_two_box_mass_linear_theory_30mass_noleak_lerobot_2026-08-27_hai-machine.py"
)
DEFAULT_CONFIG = (
    REPO_ROOT
    / "configs/libero_two_box_mass_linear_theory_30mass_fixedheight_randomseed_2026-08-27_hai-machine.json"
)
DEFAULT_OUTPUT_ROOT = (
    REPO_ROOT
    / "data/mass/linear_theory_distance_9speed_30mass_fixedheight_randomseed_2026-08-27_hai-machine"
)
DATASET_NAME = (
    "libero_two_box_collision_9speed_30mass_linear_theory_fixedheight_randomseed_"
    "270eps_lerobot_2026-08-27_hai-machine"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit or collect fixed-height random-seed mass data.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--video-codec", choices=("h264", "hevc", "libsvtav1", "h264_nvenc"), default="h264")
    parser.add_argument("--video-crf", type=int, default=0)
    parser.add_argument("--jpeg-quality", type=int, default=100)
    return parser.parse_args()


def load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_resolved_config(path: Path) -> dict[str, Any]:
    overlay = json.loads(path.read_text(encoding="utf-8"))
    base_path = REPO_ROOT / str(overlay.pop("base_config_path"))
    config = json.loads(base_path.read_text(encoding="utf-8"))
    config.update(overlay)
    return config


def correlation(left: list[float], right: list[float]) -> float:
    left_mean = fmean(left)
    right_mean = fmean(right)
    numerator = sum((x - left_mean) * (y - right_mean) for x, y in zip(left, right))
    denominator = math.sqrt(
        sum((x - left_mean) ** 2 for x in left)
        * sum((y - right_mean) ** 2 for y in right)
    )
    return numerator / denominator if denominator > 0.0 else 0.0


def install_strict_action_start_gate(
    implementation: Any,
    collector: Any,
    demo: Any,
    pose_state: dict[str, float],
    config: dict[str, Any],
) -> None:
    original_place = collector.place_objects_at_exact_initial_poses
    expected_quat = np.asarray(config["canonical_object_quat_wxyz"], dtype=np.float64)
    policy = config["visual_no_leak_policy"]
    pose_tolerance = float(policy["physical_pose_tolerance_m"])
    quat_tolerance = float(policy["physical_quaternion_tolerance"])
    velocity_tolerance = float(policy["physical_velocity_tolerance_mps"])

    def strict_place(demo_arg: Any, env: Any) -> dict[str, float]:
        result = original_place(demo_arg, env)
        expected_z = float(pose_state["object_center_z_m"])
        for name in (demo_arg.PROJECTILE_NAME, demo_arg.TARGET_NAME):
            xyz, quat, velocity = demo_arg.object_state(env, name)
            if abs(float(xyz[2]) - expected_z) > pose_tolerance:
                raise RuntimeError(
                    f"Strict action-start z gate failed for {name}: "
                    f"actual={xyz[2]}, expected={expected_z}"
                )
            if float(np.max(np.abs(np.asarray(quat) - expected_quat))) > quat_tolerance:
                raise RuntimeError(f"Strict action-start quaternion gate failed for {name}")
            if float(np.max(np.abs(np.asarray(velocity)))) > velocity_tolerance:
                raise RuntimeError(f"Strict action-start velocity gate failed for {name}")
        return result

    collector.place_objects_at_exact_initial_poses = strict_place


def build_background_seed_schedule(
    implementation: Any,
    config: dict[str, Any],
    mass_levels: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    actions = [int(row["action_id"]) for row in config["actions"]]
    cells = [
        (action_id, int(mass["mass_index_short_to_long"]))
        for action_id in actions
        for mass in mass_levels
    ]
    rng = np.random.default_rng(
        int(config["visual_no_leak_policy"]["formal_background_seed_rng_seed"])
    )
    best: tuple[float, list[int], dict[str, float]] | None = None
    for _ in range(10000):
        values: set[int] = set()
        while len(values) < len(cells):
            values.add(int(rng.integers(1, 2_147_483_647)))
        seeds = list(values)
        rng.shuffle(seeds)
        seed_ranks = implementation.average_ranks([float(value) for value in seeds])
        action_values = [float(cell[0]) for cell in cells]
        mass_values = [float(cell[1]) for cell in cells]
        action_pearson = correlation(action_values, [float(value) for value in seeds])
        mass_pearson = correlation(mass_values, [float(value) for value in seeds])
        action_spearman = correlation(implementation.average_ranks(action_values), seed_ranks)
        mass_spearman = correlation(implementation.average_ranks(mass_values), seed_ranks)
        metrics = {
            "action_seed_pearson": action_pearson,
            "mass_seed_pearson": mass_pearson,
            "action_seed_spearman": action_spearman,
            "mass_seed_spearman": mass_spearman,
        }
        score = max(abs(value) for value in metrics.values())
        if best is None or score < best[0]:
            best = (score, seeds, metrics)
        if score <= 0.01:
            break
    if best is None:
        raise RuntimeError("Failed to create a background seed schedule")
    _, seeds, metrics = best
    rows = []
    for episode_order, ((action_id, mass_index), seed) in enumerate(zip(cells, seeds)):
        rows.append(
            {
                "episode_order": episode_order,
                "action_id": action_id,
                "mass_index_short_to_long": mass_index,
                "background_seed": seed,
                "selected_before_rollout": True,
            }
        )
    return rows, metrics


def run_controlled_audit(
    implementation: Any,
    collector: Any,
    demo: Any,
    pose_state: dict[str, float],
    config: dict[str, Any],
    mass_levels: list[dict[str, Any]],
    output_root: Path,
) -> dict[str, Any]:
    compatibility_config = dict(config)
    compatibility_config["visual_no_leak_policy"] = {
        "initialization_seed": int(config["visual_no_leak_policy"]["controlled_audit_seed"]),
        "mass_height_pearson_required_abs_max": 1e-12,
        "mass_height_spearman_required_abs_max": 1e-12,
    }
    audit = implementation.run_visual_audit(
        collector,
        demo,
        pose_state,
        compatibility_config,
        mass_levels,
        output_root,
    )
    unique_agent = len({str(row["agent_sha256"]) for row in audit["rows"]})
    unique_wrist = len({str(row["wrist_sha256"]) for row in audit["rows"]})
    audit["controlled_global_unique_agent_first_frame_hashes"] = unique_agent
    audit["controlled_global_unique_wrist_first_frame_hashes"] = unique_wrist
    audit["strict_global_mass_and_action_visual_independence"] = (
        unique_agent
        == int(
            config["visual_no_leak_policy"][
                "global_controlled_agent_first_frame_unique_hash_count_required"
            ]
        )
        and unique_wrist
        == int(
            config["visual_no_leak_policy"][
                "global_controlled_wrist_first_frame_unique_hash_count_required"
            ]
        )
    )
    audit["passed"] = bool(
        audit["passed"] and audit["strict_global_mass_and_action_visual_independence"]
    )
    audit["definition"] = (
        "With one controlled seed and one fixed physical height, every one of the "
        "30 mass x 9 action initial agent/wrist frames must be globally bit-identical."
    )
    implementation.write_json(output_root / "controlled_visual_leak_audit.json", audit)
    if not audit["passed"]:
        raise RuntimeError(
            f"Controlled global visual audit failed: agent_hashes={unique_agent}, "
            f"wrist_hashes={unique_wrist}"
        )
    return audit


def collect_dataset(
    implementation: Any,
    collector: Any,
    demo: Any,
    pose_state: dict[str, float],
    config: dict[str, Any],
    mass_levels: list[dict[str, Any]],
    seed_schedule: list[dict[str, Any]],
    seed_metrics: dict[str, float],
    output_root: Path,
    args: argparse.Namespace,
) -> None:
    audit = json.loads(
        (output_root / "controlled_visual_leak_audit.json").read_text(encoding="utf-8")
    )
    if not audit.get("passed"):
        raise RuntimeError("Formal collection requires a passed controlled visual audit")
    dataset_root = output_root / DATASET_NAME
    if dataset_root.exists():
        if not args.overwrite:
            raise FileExistsError(f"Dataset already exists: {dataset_root}")
        shutil.rmtree(dataset_root)

    bddl_file = demo.write_two_box_bddl(output_root)
    collector.patch_lerobot_video_crf(int(args.video_crf))
    dataset_config = dict(config)
    dataset_config["target_masses_kg"] = [float(row["target_mass_kg"]) for row in mass_levels]
    dataset = collector.create_dataset(dataset_root, dataset_config, str(args.video_codec))
    schedule_by_cell = {
        (int(row["action_id"]), int(row["mass_index_short_to_long"])): row
        for row in seed_schedule
    }
    metadata: dict[str, Any] = {
        "created_at": dt.datetime.now().isoformat(),
        "dataset_type": config["dataset_type"],
        "episode_count_expected": 270,
        "mass_levels": mass_levels,
        "actions": config["actions"],
        "canonical_object_center_z_m": float(config["canonical_object_center_z_m"]),
        "visual_no_leak_policy": config["visual_no_leak_policy"],
        "controlled_visual_leak_audit_file": str(
            output_root / "controlled_visual_leak_audit.json"
        ),
        "background_seed_schedule_file": str(output_root / "background_seed_schedule.json"),
        "background_seed_label_correlations": seed_metrics,
        "sampling_policy": config["sampling_policy"],
        "video_codec": str(args.video_codec),
        "video_crf": int(args.video_crf),
        "jpeg_quality": int(args.jpeg_quality),
        "episodes": [],
    }
    rows: list[dict[str, Any]] = []
    manifest: dict[str, Any] = {
        "created_at": dt.datetime.now().isoformat(),
        "dataset_type": config["dataset_type"],
        "lerobot_root": str(dataset_root),
        "config_path": str(args.config.resolve()),
        "episodes": [],
    }
    action_hashes: dict[int, str] = {}
    canonical_z = float(config["canonical_object_center_z_m"])
    pose_state["object_center_z_m"] = canonical_z

    def autosave() -> None:
        implementation.write_json(output_root / "manifest.json", manifest)
        with (output_root / "episodes.jsonl").open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(collector.to_jsonable(row)) + "\n")
        collector.write_dataset_metadata(dataset_root, metadata, rows)

    count = 0
    for action_cfg in config["actions"]:
        action_id = int(action_cfg["action_id"])
        for mass_level in mass_levels:
            mass_index = int(mass_level["mass_index_short_to_long"])
            schedule_row = schedule_by_cell[(action_id, mass_index)]
            background_seed = int(schedule_row["background_seed"])
            records, diagnostics, actions = collector.rollout_episode(
                demo,
                bddl_file=str(bddl_file),
                target_mass_kg=float(mass_level["target_mass_kg"]),
                action_cfg=action_cfg,
                recorded_steps=int(config["recorded_steps"]),
                seed=background_seed,
            )
            expected_z = canonical_z
            target_z = float(diagnostics["initial_target_xyz"][2])
            projectile_z = float(diagnostics["initial_projectile_xyz"][2])
            tolerance = float(config["visual_no_leak_policy"]["physical_pose_tolerance_m"])
            if abs(target_z - expected_z) > tolerance or abs(projectile_z - expected_z) > tolerance:
                raise RuntimeError("Physical action-start height changed after strict placement gate")
            agent, wrist = collector._obs_to_images(records[0]["obs"])
            action_hash = collector.hash_actions(actions)
            if action_id in action_hashes and action_hashes[action_id] != action_hash:
                raise RuntimeError(f"Action hash changed for action={action_id}")
            action_hashes[action_id] = action_hash
            episode_index = collector.save_lerobot_episode(
                dataset,
                records,
                fps=int(config["fps"]),
                jpeg_quality=int(args.jpeg_quality),
            )
            case_id = f"a{action_id:02d}_m{mass_index:02d}"
            diagnostics_file = output_root / "diagnostics" / f"episode_{episode_index:06d}_{case_id}.json"
            implementation.write_json(diagnostics_file, collector.diagnostics_rows(records))
            row = {
                "episode_index": int(episode_index),
                "case_id": case_id,
                "action_id": action_id,
                "A": float(action_cfg["A"]),
                "push_steps": int(action_cfg["push_steps"]),
                "action_sha256": action_hash,
                "mass_index_short_to_long": mass_index,
                "target_mass_kg": float(mass_level["target_mass_kg"]),
                "target_mass_g": float(mass_level["target_mass_g"]),
                "mass_source": str(mass_level["source"]),
                "background_seed": background_seed,
                "assigned_object_center_z_m": canonical_z,
                "initial_target_z_m": target_z,
                "initial_projectile_z_m": projectile_z,
                "raw_first_frame_agent_sha256": implementation.array_sha256(agent),
                "raw_first_frame_wrist_sha256": implementation.array_sha256(wrist),
                "strict_physical_action_start_gate_passed": True,
                "diagnostics_file": str(diagnostics_file),
                "metrics": diagnostics,
            }
            rows.append(row)
            metadata["episodes"].append(row)
            manifest["episodes"].append(row)
            count += 1
            print(
                f"collect {count:03d}/270 action={action_id} "
                f"mass={mass_level['target_mass_kg']:.9f}kg seed={background_seed} "
                f"z={canonical_z:.9f}m physical_gate=pass",
                flush=True,
            )
            autosave()

    heights = [float(row["assigned_object_center_z_m"]) for row in rows]
    summary = {
        "episode_count": len(rows),
        "expected_episode_count": 270,
        "mass_count": len(mass_levels),
        "count_by_action": dict(Counter(int(row["action_id"]) for row in rows)),
        "controlled_visual_leak_audit_passed": True,
        "controlled_global_unique_agent_first_frame_hashes": audit[
            "controlled_global_unique_agent_first_frame_hashes"
        ],
        "controlled_global_unique_wrist_first_frame_hashes": audit[
            "controlled_global_unique_wrist_first_frame_hashes"
        ],
        "formal_initial_height_unique_count": len(set(heights)),
        "formal_initial_height_min_m": min(heights),
        "formal_initial_height_max_m": max(heights),
        "all_physical_action_start_gates_passed": all(
            row["strict_physical_action_start_gate_passed"] for row in rows
        ),
        "background_seed_label_correlations": seed_metrics,
        "outcome_conditioned_selection": False,
        "replacement_or_resampling_count": 0,
        "action_sha256_by_action": {
            str(key): value for key, value in sorted(action_hashes.items())
        },
        "lerobot_root": str(dataset_root),
    }
    implementation.write_json(output_root / "summary.json", summary)
    implementation.write_json(output_root / "config_used.json", dataset_config)
    autosave()
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    args = parse_args()
    config = load_resolved_config(args.config)
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    implementation = load_module(BASE_IMPLEMENTATION, "mass_linear_30_fixedheight_implementation")
    mass_levels = implementation.build_mass_levels(config)
    implementation.write_json(output_root / "selected_mass_levels.json", mass_levels)
    seed_schedule, seed_metrics = build_background_seed_schedule(
        implementation, config, mass_levels
    )
    implementation.write_json(output_root / "background_seed_schedule.json", seed_schedule)
    implementation.write_json(output_root / "background_seed_schedule_metrics.json", seed_metrics)
    collector, demo, pose_state = implementation.prepare_runtime(config)
    pose_state["object_center_z_m"] = float(config["canonical_object_center_z_m"])
    install_strict_action_start_gate(implementation, collector, demo, pose_state, config)

    audit_file = output_root / "controlled_visual_leak_audit.json"
    if args.audit_only or not audit_file.exists():
        audit = run_controlled_audit(
            implementation,
            collector,
            demo,
            pose_state,
            config,
            mass_levels,
            output_root,
        )
        print(
            f"CONTROLLED_VISUAL_AUDIT_PASS={audit['passed']} "
            f"global_agent_hashes={audit['controlled_global_unique_agent_first_frame_hashes']} "
            f"global_wrist_hashes={audit['controlled_global_unique_wrist_first_frame_hashes']}",
            flush=True,
        )
    if args.audit_only:
        return
    collect_dataset(
        implementation,
        collector,
        demo,
        pose_state,
        config,
        mass_levels,
        seed_schedule,
        seed_metrics,
        output_root,
        args,
    )


if __name__ == "__main__":
    main()
