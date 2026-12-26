#!/usr/bin/env python3
"""Collect a 16-episode LeRobot pilot comparing impulse and sustained pushes."""

from __future__ import annotations

import argparse
from dataclasses import replace
import datetime as dt
import importlib.util
import json
from pathlib import Path
import shutil
import sys
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_SCRIPT = (
    REPO_ROOT
    / "scripts/collect_libero_push_box_formal_6fric_50pair_35_35_direct_lerobot_hai-machine.py"
)
DEFAULT_CONFIG = (
    REPO_ROOT
    / "configs/libero_push_box_4friction_impulse_position_16pilot_2026-07-20_hai-machine.json"
)


def load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


base = load_module(BASE_SCRIPT, "push_box_4friction_impulse_position_pilot_base")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resolve_path(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else REPO_ROOT / value


def mu_key(mu: float) -> str:
    return f"{float(mu):.3f}"


def build_case(
    config: dict[str, Any],
    spec: dict[str, Any],
    *,
    mu: float,
    case_id: str,
    bddl_root: Path,
) -> Any:
    target_xy = (float(base.INIT_XY[0]) + float(base.DUMMY_TARGET_DISTANCE), float(base.INIT_XY[1]))
    bddl_file = base.write_geometry_bddl(
        repo_root=REPO_ROOT,
        bddl_dir=bddl_root,
        geometry_id=case_id,
        init_xy=base.INIT_XY,
        target_xy=target_xy,
        init_half_size=0.002,
        target_radius=base.TARGET_RADIUS,
        target_rgba=(0.0, 0.8, 0.2, 0.0),
    )
    if spec["control_type"] == "impulse":
        plan = {
            "mu": float(mu),
            "mode": str(spec["mode"]),
            "sampler_bucket": str(spec["label"]),
            "A": float(spec["A"]),
            "hold": int(spec["hold"]),
        }
        case = base.build_push_case(
            plan,
            case_id=case_id,
            bddl_file=bddl_file,
            target_xy=target_xy,
            camera_resolution=int(config["camera_resolution"]),
        )
        return replace(case, pusher_push_angle_deg=0.0)

    push_steps = int(spec["push_steps"])
    plan = {
        "mu": float(mu),
        "mode": "fixed_fast",
        "sampler_bucket": str(spec["label"]),
        "A": float(spec["max_action"]),
        "hold": 0,
    }
    case = base.build_push_case(
        plan,
        case_id=case_id,
        bddl_file=bddl_file,
        target_xy=target_xy,
        camera_resolution=int(config["camera_resolution"]),
    )
    return replace(
        case,
        max_steps=35 + 35 + push_steps + 60 + 100,
        pusher_push_mode="position",
        pusher_push_steps=push_steps,
        pusher_push_distance_x=float(spec["distance_m"]),
        pusher_push_profile=str(config["position_push"]["profile"]),
        pusher_push_action_start=0.04,
        pusher_push_action_end=float(spec["max_action"]),
        pusher_max_pos_action=float(spec["max_action"]),
        pusher_position_gain=10.0,
        pusher_push_action_delta=0.10,
        pusher_push_angle_deg=0.0,
    )


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    output = args.output.resolve() if args.output is not None else resolve_path(config["output"]).resolve()
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output exists; pass --overwrite: {output}")
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)

    base.patch_lerobot_video_crf(int(config["video_crf"]))
    dataset_root = output / "hidden_lerobot"
    dataset = base.create_dataset(dataset_root, repo_id=str(config["repo_id"]))
    rows: list[dict[str, Any]] = []
    specs: list[tuple[float, dict[str, Any]]] = []
    for mu in config["frictions"]:
        for impulse in config["impulse"]["cases"][mu_key(float(mu))]:
            specs.append((float(mu), {"control_type": "impulse", **impulse}))
        for position in config["position_push"]["cases_per_friction"]:
            specs.append((float(mu), {"control_type": "position_push", **position}))

    if len(specs) != int(config["episode_count"]):
        raise RuntimeError(f"Pilot has {len(specs)} specs, expected {config['episode_count']}")

    metadata = {
        "created_at": dt.datetime.now().isoformat(),
        "dataset_type": config["name"],
        "target_visible": False,
        "camera_resolution": int(config["camera_resolution"]),
        "fps": int(config["fps"]),
        "controller": config["controller"],
        "control_type_policy": "impulse and position_push are explicitly separated in every episode row",
        "config": config,
        "episodes": rows,
    }

    def autosave() -> None:
        base.write_json(output / "manifest.json", {"config": config, "episodes": rows})
        base.write_dataset_metadata(dataset_root, metadata, rows)

    autosave()
    for collection_index, (mu, spec) in enumerate(specs):
        control_type = str(spec["control_type"])
        label = str(spec["label"])
        case_id = f"pilot4_m{int(round(mu * 1000)):03d}_{control_type}_{label}"
        case = build_case(
            config,
            spec,
            mu=mu,
            case_id=case_id,
            bddl_root=output / "bddl",
        )
        episode_index, metrics = base.dataset_rollout(
            case,
            dataset=dataset,
            domain="observation",
            jitter_xy=(0.0, 0.0),
        )
        row = {
            "episode_index": int(episode_index),
            "collection_index": collection_index,
            "case_id": case_id,
            "friction_mu": mu,
            "control_type": control_type,
            "distance_label": label,
            "profile_kind": str(spec.get("mode", config["position_push"]["profile"])),
            "A": float(spec.get("A", spec.get("max_action", 0.0))),
            "hold_after_contact": int(spec.get("hold", 0)),
            "commanded_position_distance_m": spec.get("distance_m"),
            "push_steps": int(case.pusher_push_steps),
            "push_controller_scale": float(case.pusher_push_controller_scale),
            "metrics": metrics,
        }
        rows.append(row)
        print(
            f"[{collection_index + 1:02d}/{len(specs):02d}] mu={mu:.3f} "
            f"type={control_type} label={label} A={row['A']:.3f} "
            f"distance={metrics['final_displacement_m'] * 100.0:.1f}cm "
            f"contact_step={metrics['first_contact_any_local']}",
            flush=True,
        )
        autosave()

    summary = {
        "episode_count": len(rows),
        "expected_episode_count": int(config["episode_count"]),
        "output": str(output),
        "dataset_root": str(dataset_root),
        "results": rows,
    }
    base.write_json(output / "summary.json", summary)
    autosave()
    print(json.dumps(base.to_jsonable(summary), indent=2), flush=True)


if __name__ == "__main__":
    main()
