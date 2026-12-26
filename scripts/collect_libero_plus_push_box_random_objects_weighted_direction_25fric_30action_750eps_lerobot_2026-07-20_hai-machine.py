#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = (
    REPO_ROOT
    / "configs"
    / "libero_plus_push_box_random_objects_weighted_direction_25fric_30action_750eps_2026-07-20_hai-machine.json"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "data"
    / "pushbox"
    / "libero_plus_push_box_random_objects_weighted_direction_25fric_30action_750eps_lerobot_2026-07-20_hai-machine"
)
OFFICIAL_ASSET_COLLECTOR = (
    REPO_ROOT
    / "scripts"
    / "collect_libero_plus_push_box_official_assets_full_trajectory_preview_lerobot_2026-07-18_hai-machine.py"
)
LEROBOT_SUBDIR = "hidden_multidirection_lerobot"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Collect a 25-friction x 30-action formal LIBERO-plus PushBox "
            "LeRobot dataset with weighted random directions and objects."
        )
    )
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def sample_action_templates(sampling: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = np.random.default_rng(int(sampling["action_seed"]))
    direction_cfg = sampling["direction_sampling"]
    outward_count = int(direction_cfg["outward_direction_count"])
    inward_count = int(direction_cfg["inward_direction_count"])
    if (outward_count, inward_count) != (8, 2):
        raise ValueError("The formal 80/20 schedule requires 8 outward and 2 inward direction groups")

    outward_min, outward_max = [float(value) for value in direction_cfg["outward_angle_range_deg"]]
    outward_edges = np.linspace(outward_min, outward_max, outward_count + 1)
    directions: list[dict[str, Any]] = []
    for index in range(outward_count):
        directions.append(
            {
                "direction_group_id": int(index),
                "direction_region": "outward",
                "angle_deg": float(rng.uniform(outward_edges[index], outward_edges[index + 1])),
                "angle_bin_deg": [float(outward_edges[index]), float(outward_edges[index + 1])],
            }
        )

    inward_ranges = list(direction_cfg["inward_angle_ranges_deg"])
    if len(inward_ranges) != inward_count:
        raise ValueError("Each inward direction group requires one configured angular range")
    for offset, bounds in enumerate(inward_ranges):
        lower, upper = [float(value) for value in bounds]
        directions.append(
            {
                "direction_group_id": int(outward_count + offset),
                "direction_region": "inward",
                "angle_deg": float(rng.uniform(lower, upper)),
                "angle_bin_deg": [lower, upper],
            }
        )

    strength_bands = list(sampling["strength_bands"])
    if [str(item["name"]) for item in strength_bands] != ["low", "medium", "high"]:
        raise ValueError("strength_bands must be ordered low, medium, high")

    actions: list[dict[str, Any]] = []
    for direction in directions:
        for strength_index, band in enumerate(strength_bands):
            lower, upper = [float(value) for value in band["A_range"]]
            action_id = len(actions)
            actions.append(
                {
                    "action_id": int(action_id),
                    "kind": f"{direction['direction_region']}_{band['name']}",
                    "angle_deg": float(direction["angle_deg"]),
                    "A": float(rng.uniform(lower, upper)),
                    "contact_lateral_offset_m": 0.0,
                    "direction_group_id": int(direction["direction_group_id"]),
                    "direction_region": str(direction["direction_region"]),
                    "angle_bin_deg": list(direction["angle_bin_deg"]),
                    "strength_band": str(band["name"]),
                    "strength_band_index": int(strength_index),
                }
            )

    expected_count = int(sampling["actions_per_friction"])
    if len(actions) != expected_count:
        raise RuntimeError(f"Generated {len(actions)} actions, expected {expected_count}")
    outward_actions = sum(action["direction_region"] == "outward" for action in actions)
    inward_actions = sum(action["direction_region"] == "inward" for action in actions)
    if (outward_actions, inward_actions) != (24, 6):
        raise RuntimeError(f"Direction weighting is {outward_actions}/{inward_actions}, expected 24/6")
    return actions, directions


def sample_cases(
    sampling: dict[str, Any],
    actions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    frictions = [float(value) for value in sampling["friction_levels"]]
    object_ids = [int(value) for value in sampling["target_object_ids"]]
    if len(frictions) != 25:
        raise ValueError(f"Expected 25 friction levels, got {len(frictions)}")
    if len(object_ids) != 2:
        raise ValueError("Exactly two validated target objects are required")

    actions_per_friction = int(sampling["actions_per_friction"])
    if actions_per_friction != len(actions) or actions_per_friction % len(object_ids) != 0:
        raise ValueError("Action count must divide evenly across target objects")
    per_object = actions_per_friction // len(object_ids)
    case_seed_base = int(sampling["case_seed_base"])
    cases: list[dict[str, Any]] = []
    for friction_index, friction_mu in enumerate(frictions):
        assignment_rng = np.random.default_rng(case_seed_base + friction_index)
        assignments = np.asarray(
            [object_id for object_id in object_ids for _ in range(per_object)],
            dtype=np.int64,
        )
        assignment_rng.shuffle(assignments)
        for action_id, object_id in enumerate(assignments.tolist()):
            cases.append(
                {
                    "action_id": int(action_id),
                    "object_id": int(object_id),
                    "friction_mu": float(friction_mu),
                    "seed": int(case_seed_base + friction_index * 100 + action_id),
                    "friction_index": int(friction_index),
                }
            )
    return cases


def build_effective_config(config: dict[str, Any]) -> dict[str, Any]:
    effective = copy.deepcopy(config)
    sampling = effective["formal_sampling"]
    actions, directions = sample_action_templates(sampling)
    cases = sample_cases(sampling, actions)
    expected = len(sampling["friction_levels"]) * int(sampling["actions_per_friction"])
    if len(cases) != expected:
        raise RuntimeError(f"Generated {len(cases)} cases, expected {expected}")
    effective["actions"] = actions
    effective["preview_cases"] = cases
    effective["expected_preview_episode_count"] = int(expected)
    effective["formal_collection_started"] = True
    effective["formal_sampling_resolved"] = {
        "directions": directions,
        "outward_action_count_per_friction": 24,
        "inward_action_count_per_friction": 6,
        "target_count_per_object_per_friction": 15,
        "episode_count": int(expected),
    }
    return effective


def formalize_output(output_root: Path, config: dict[str, Any], effective_path: Path) -> None:
    dataset_type = str(config["dataset_type"])
    purpose = str(config["purpose"])
    candidate_paths = [
        output_root / "manifest.json",
        output_root / "summary.json",
        output_root / LEROBOT_SUBDIR / "push_box_generation_metadata.json",
    ]
    for path in candidate_paths:
        if not path.exists():
            continue
        value = json.loads(path.read_text(encoding="utf-8"))
        value["dataset_type"] = dataset_type
        value["purpose"] = purpose
        value["formal_collection_started"] = True
        value["formal_sampling"] = config["formal_sampling"]
        write_json(path, value)
    shutil.copy2(effective_path, output_root / "effective_config.json")


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    output_root = args.output_root.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    effective = build_effective_config(config)
    effective_path = Path("/tmp") / f"{output_root.name}_effective_config.json"
    write_json(effective_path, effective)

    command = [
        sys.executable,
        str(OFFICIAL_ASSET_COLLECTOR),
        "--config",
        str(effective_path),
        "--output-root",
        str(output_root),
    ]
    if args.overwrite:
        command.append("--overwrite")
    subprocess.run(command, cwd=REPO_ROOT, check=True)
    formalize_output(output_root, effective, effective_path)
    print(
        json.dumps(
            {
                "dataset_type": effective["dataset_type"],
                "episode_count": effective["expected_preview_episode_count"],
                "friction_count": len(effective["formal_sampling"]["friction_levels"]),
                "actions_per_friction": effective["formal_sampling"]["actions_per_friction"],
                "outward_actions_per_friction": 24,
                "inward_actions_per_friction": 6,
                "output_root": str(output_root),
                "lerobot_root": str(output_root / LEROBOT_SUBDIR),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
