#!/usr/bin/env python3
"""Collect a resumable 400-episode dataset with explicit impulse/position modes."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import datetime as dt
import importlib.util
import json
import math
from pathlib import Path
import shutil
import sys
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
PILOT_SCRIPT = (
    REPO_ROOT
    / "scripts/collect_libero_push_box_4friction_impulse_position_16pilot_lerobot_2026-07-20_hai-machine.py"
)
DEFAULT_CONFIG = (
    REPO_ROOT
    / "configs/libero_push_box_4friction_impulse70_position30_400eps_lerobot_2026-07-20_hai-machine.json"
)


def load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


pilot = load_module(PILOT_SCRIPT, "push_box_4friction_formal_pilot_base")
base = pilot.base


def directional_impulse_action(self: Any, eef: np.ndarray, target: np.ndarray) -> np.ndarray:
    action = np.zeros(7, dtype=np.float64)
    kind = str(getattr(self.case, "hai_profile_kind", "fixed_fast"))
    push_start = int(self.case.pusher_approach_steps) + int(self.case.pusher_descend_steps)
    local = max(0, int(self.step_count) - push_start)
    amp = float(self.case.pusher_push_action_end)
    if kind == "event_hold":
        if not hasattr(self, "_event_contact_seen"):
            self._event_contact_seen = False
            self._event_hold_remaining = int(getattr(self.case, "hai_hold_after_contact", 3))
            self._event_first_contact_local = None
            self._event_stop_local = None
        box_xyz, _ = self.box_pose()
        qvel = self.box_velocity()
        moved = bool(
            self._initial_box_xyz is not None
            and np.linalg.norm(np.asarray(box_xyz[:2]) - np.asarray(self._initial_box_xyz[:2])) > base.CONTACT_MOVE_M
        )
        fast = float(np.linalg.norm(qvel[:2])) > base.CONTACT_SPEED_MPS
        if not self._event_contact_seen and (moved or fast):
            self._event_contact_seen = True
            self._event_first_contact_local = int(local)
            self._event_hold_remaining = int(getattr(self.case, "hai_hold_after_contact", 3))
        if local == 0:
            scalar = 0.5 * amp
        elif not self._event_contact_seen:
            scalar = amp
        elif self._event_hold_remaining > 0:
            scalar = amp
            self._event_hold_remaining -= 1
        else:
            scalar = 0.0
            if self._event_stop_local is None:
                self._event_stop_local = int(local)
    else:
        scalar = amp * (float(base.FAST_PROFILE[local]) if local < len(base.FAST_PROFILE) else 0.0)

    direction = self._push_direction_xy()
    lateral = np.asarray([-direction[1], direction[0]], dtype=np.float64)
    target_delta = np.asarray(target[:2]) - np.asarray(eef[:2])
    lateral_correction = float(np.clip(2.0 * np.dot(target_delta, lateral), -0.12, 0.12))
    action[:2] = scalar * direction + lateral_correction * lateral
    action[2] = float(
        np.clip(
            float(self.case.pusher_push_yz_hold_gain) * (float(target[2]) - float(eef[2])),
            -float(self.case.pusher_push_yz_max_action),
            float(self.case.pusher_push_yz_max_action),
        )
    )
    action[:3] = np.clip(
        action[:3],
        -float(self.case.pusher_max_pos_action),
        float(self.case.pusher_max_pos_action),
    )
    action[-1] = float(self.case.pusher_gripper)
    return action


base.LiberoPushBoxEnv._impulse_push_action = directional_impulse_action


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-episodes", type=int)
    return parser.parse_args()


def resolve_path(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else REPO_ROOT / value


def mu_key(mu: float) -> str:
    return f"{float(mu):.3f}"


def build_plan(config: dict[str, Any]) -> list[dict[str, Any]]:
    plan: list[dict[str, Any]] = []
    seed = int(config["seed"])
    counts = config["family_counts_per_friction"]
    if sum(int(value) for value in counts.values()) != int(config["episodes_per_friction"]):
        raise RuntimeError("Per-friction family counts do not sum to 100")
    for mu_index, mu in enumerate(config["frictions"]):
        for family_index, (family, count) in enumerate(counts.items()):
            for repetition in range(int(count)):
                plan.append(
                    {
                        "friction_mu": float(mu),
                        "mu_index": mu_index,
                        "family": family,
                        "family_repetition": repetition,
                        "parameter_seed": seed + mu_index * 10_000_000 + family_index * 100_000 + repetition,
                    }
                )
    rng = np.random.default_rng(seed)
    rng.shuffle(plan)
    for index, item in enumerate(plan):
        item["collection_index"] = index
    if len(plan) != int(config["episode_count"]):
        raise RuntimeError(f"Plan has {len(plan)} episodes")
    return plan


def sample_spec(config: dict[str, Any], item: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    family = str(item["family"])
    mu = float(item["friction_mu"])
    if family.startswith("impulse_"):
        sampler = config["impulse_samplers"][mu_key(mu)][family]
        spec = {
            "control_type": "impulse",
            "label": family.removeprefix("impulse_"),
            "mode": str(sampler["mode"]),
            "A": float(rng.uniform(*sampler["A"])),
            "hold": int(rng.choice(sampler["hold"])),
        }
        nominal_travel = float(np.mean(config["actual_displacement_buckets_m"][family]))
    else:
        sampler = config["position_samplers"][family]
        spec = {
            "control_type": "position_push",
            "label": family.removeprefix("position_"),
            "distance_m": float(rng.uniform(*sampler["distance_m"])),
            "push_steps": int(rng.integers(int(sampler["push_steps"][0]), int(sampler["push_steps"][1]) + 1)),
            "max_action": float(rng.uniform(*sampler["max_action"])),
        }
        nominal_travel = float(np.mean(config["actual_displacement_buckets_m"][family]))

    direction_bins = int(config["sampling"]["direction_bins"])
    direction_bin = int(rng.integers(0, direction_bins))
    angle_deg = 360.0 * float(direction_bin) / float(direction_bins)
    angle = math.radians(angle_deg)
    direction = np.asarray([math.cos(angle), math.sin(angle)], dtype=np.float64)
    nominal_initial = np.asarray(base.INIT_XY, dtype=np.float64)
    predicted = nominal_initial + direction * nominal_travel
    behind = nominal_initial - direction * abs(float(base.PREPARE_CONFIG["contact_offset_x"]))
    box_x = config["sampling"]["box_x_bounds_m"]
    box_y = config["sampling"]["box_y_bounds_m"]
    if not (
        float(box_x[0]) <= predicted[0] <= float(box_x[1])
        and float(box_y[0]) <= predicted[1] <= float(box_y[1])
        and -0.46 <= behind[0] <= 0.36
        and -0.30 <= behind[1] <= 0.30
    ):
        raise ValueError("sampled direction is outside nominal workspace")
    spec["direction_bin"] = direction_bin
    spec["angle_deg"] = angle_deg
    spec["direction_xy"] = direction.tolist()
    return spec


def make_case(
    config: dict[str, Any],
    item: dict[str, Any],
    spec: dict[str, Any],
    *,
    camera_resolution: int,
    bddl_root: Path,
) -> Any:
    case_id = f"formal4_i{int(item['collection_index']):03d}_m{int(round(float(item['friction_mu']) * 1000)):03d}"
    case = pilot.build_case(
        {**config, "position_push": {"profile": "smootherstep"}},
        spec,
        mu=float(item["friction_mu"]),
        case_id=case_id,
        bddl_root=bddl_root,
    )
    push_steps = int(case.pusher_push_steps)
    return replace(
        case,
        camera_resolution=int(camera_resolution),
        pusher_push_angle_deg=float(spec["angle_deg"]),
        max_steps=35 + 35 + push_steps + 60 + 100,
    )


def enrich_metrics(metrics: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    direction = np.asarray(spec["direction_xy"], dtype=np.float64)
    lateral = np.asarray([-direction[1], direction[0]], dtype=np.float64)
    initial = np.asarray(metrics["initial_xy"], dtype=np.float64)
    final = np.asarray(metrics["final_xy"], dtype=np.float64)
    delta = final - initial
    result = dict(metrics)
    result.update(
        {
            "direction_xy": direction.tolist(),
            "forward_along_command_m": float(np.dot(delta, direction)),
            "lateral_to_command_m": float(np.dot(delta, lateral)),
        }
    )
    return result


def accepted(config: dict[str, Any], item: dict[str, Any], metrics: dict[str, Any]) -> tuple[bool, str]:
    lo, hi = config["actual_displacement_buckets_m"][str(item["family"])]
    distance = float(metrics["final_displacement_m"])
    if not (float(lo) <= distance < float(hi)):
        return False, f"distance={distance:.3f} outside [{lo},{hi})"
    if float(metrics["forward_along_command_m"]) <= 0.0:
        return False, "non-positive forward displacement"
    if abs(float(metrics["lateral_to_command_m"])) > float(config["sampling"]["max_abs_lateral_error_m"]):
        return False, "excess lateral displacement"
    final = np.asarray(metrics["final_xy"], dtype=np.float64)
    x_bounds = config["sampling"]["box_x_bounds_m"]
    y_bounds = config["sampling"]["box_y_bounds_m"]
    if not (float(x_bounds[0]) <= final[0] <= float(x_bounds[1]) and float(y_bounds[0]) <= final[1] <= float(y_bounds[1])):
        return False, "final box pose outside visible bounds"
    if str(item["family"]).startswith("impulse_") and metrics["first_contact_any_local"] is None:
        return False, "impulse never produced observable contact/motion"
    return True, "accepted"


def open_dataset(output: Path, repo_id: str, overwrite: bool) -> tuple[Any, bool]:
    dataset_root = output / "hidden_lerobot"
    if output.exists() and overwrite:
        shutil.rmtree(output)
    if output.exists() and not (dataset_root / "meta/tasks.jsonl").exists():
        parquet = list((dataset_root / "data").glob("**/*.parquet")) if (dataset_root / "data").exists() else []
        if parquet:
            raise RuntimeError(f"Incomplete metadata with existing parquet; refusing deletion: {dataset_root}")
        shutil.rmtree(output)
    base.patch_lerobot_video_crf(18)
    if output.exists():
        dataset = base.LeRobotDataset(
            repo_id=repo_id,
            root=dataset_root,
            download_videos=False,
            video_codec="h264",
        )
        return dataset, True
    output.mkdir(parents=True, exist_ok=True)
    return base.create_dataset(dataset_root, repo_id=repo_id), False


def write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(base.to_jsonable(value), indent=2), encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    output = args.output.resolve() if args.output is not None else resolve_path(config["output"]).resolve()
    plan = build_plan(config)
    dataset, resumed = open_dataset(output, str(config["repo_id"]), args.overwrite)
    existing = int(dataset.num_episodes)
    if existing > len(plan):
        raise RuntimeError(f"Dataset has {existing} episodes, plan has {len(plan)}")

    state_path = output / "collection_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    rows = list(state.get("episodes", []))[:existing]
    while len(rows) < existing:
        rows.append({"episode_index": len(rows), **plan[len(rows)], "recovered_without_runtime_metadata": True})
    state = {
        "created_at": state.get("created_at", dt.datetime.now().isoformat()),
        "updated_at": dt.datetime.now().isoformat(),
        "dataset_type": config["name"],
        "output": str(output),
        "resumed": resumed,
        "config": config,
        "episodes": rows,
    }

    def autosave() -> None:
        state["updated_at"] = dt.datetime.now().isoformat()
        write_json_atomic(state_path, state)
        base.write_dataset_metadata(
            output / "hidden_lerobot",
            {
                "dataset_type": config["name"],
                "target_visible": False,
                "frictions": config["frictions"],
                "mode_ratio": {"impulse": 0.70, "position_push": 0.30},
                "acceptance": "probe actual rollout into labeled distance bucket before recording",
                "controller": config["controller"],
                "config": config,
                "episodes": rows,
            },
            rows,
        )

    autosave()
    stop_index = len(plan) if args.max_episodes is None else min(len(plan), existing + int(args.max_episodes))
    for index in range(existing, stop_index):
        item = plan[index]
        attempt = 0
        while True:
            attempt_seed = int(item["parameter_seed"]) + attempt * 10_000_019
            rng = np.random.default_rng(attempt_seed)
            try:
                spec = sample_spec(config, item, rng)
            except ValueError as error:
                attempt += 1
                continue
            jitter = (
                float(rng.uniform(*config["sampling"]["jitter_x_m"])),
                float(rng.uniform(*config["sampling"]["jitter_y_m"])),
            )
            probe_case = make_case(
                config,
                item,
                spec,
                camera_resolution=int(config["probe_resolution"]),
                bddl_root=output / "bddl",
            )
            try:
                probe_metrics = enrich_metrics(base.probe_rollout(probe_case, jitter_xy=jitter), spec)
                ok, reason = accepted(config, item, probe_metrics)
            except (ValueError, RuntimeError) as error:
                ok, reason = False, str(error)
            if ok:
                break
            attempt += 1
            if attempt == 1 or attempt % 10 == 0:
                print(
                    f"[probe-retry] index={index:03d} mu={float(item['friction_mu']):.3f} "
                    f"family={item['family']} attempt={attempt} reason={reason}",
                    flush=True,
                )

        data_case = make_case(
            config,
            item,
            spec,
            camera_resolution=int(config["camera_resolution"]),
            bddl_root=output / "bddl",
        )
        episode_index, data_metrics_raw = base.dataset_rollout(
            data_case,
            dataset=dataset,
            domain="observation",
            jitter_xy=jitter,
        )
        data_metrics = enrich_metrics(data_metrics_raw, spec)
        row = {
            "episode_index": int(episode_index),
            **item,
            "accepted_attempt": attempt,
            "accepted_seed": attempt_seed,
            "control_type": spec["control_type"],
            "distance_label": spec["label"],
            "profile_kind": spec.get("mode", "smootherstep"),
            "direction_bin": spec["direction_bin"],
            "angle_deg": spec["angle_deg"],
            "jitter_xy": jitter,
            "parameters": spec,
            "probe_metrics": probe_metrics,
            "metrics": data_metrics,
        }
        rows.append(row)
        print(
            f"[{index + 1:03d}/{len(plan):03d}] ep={episode_index:03d} "
            f"mu={float(item['friction_mu']):.3f} family={item['family']} "
            f"mode={spec['control_type']} distance={data_metrics['final_displacement_m'] * 100.0:.1f}cm "
            f"A={float(spec.get('A', spec.get('max_action', 0.0))):.3f} "
            f"push_steps={int(data_case.pusher_push_steps)} probe_retry={attempt}",
            flush=True,
        )
        autosave()

    completed = len(rows) == len(plan)
    summary = {
        "completed": completed,
        "completed_at": dt.datetime.now().isoformat() if completed else None,
        "episode_count": len(rows),
        "expected_episode_count": len(plan),
        "count_by_friction": dict(Counter(f"{float(row['friction_mu']):.3f}" for row in rows)),
        "count_by_family": dict(Counter(row["family"] for row in rows)),
        "count_by_control_type": dict(Counter(row.get("control_type", "unknown") for row in rows)),
        "episodes_with_probe_retries": int(sum(int(row.get("accepted_attempt", 0)) > 0 for row in rows)),
        "output": str(output),
    }
    write_json_atomic(output / "collection_summary.json", summary)
    autosave()
    print(json.dumps(base.to_jsonable(summary), indent=2), flush=True)


if __name__ == "__main__":
    main()
