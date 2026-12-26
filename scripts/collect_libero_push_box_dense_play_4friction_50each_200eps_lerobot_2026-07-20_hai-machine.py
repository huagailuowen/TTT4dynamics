#!/usr/bin/env python3
"""Collect a resumable dense-play 200-episode LIBERO push-box LeRobot dataset."""

from __future__ import annotations

import argparse
from collections import Counter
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
SOURCE_COLLECTOR = (
    REPO_ROOT
    / "scripts/collect_libero_various_actions_200eps_lerobot_2026-07-15_hai-machine.py"
)
PLAY_SCRIPT = (
    REPO_ROOT
    / "scripts/render_libero_push_box_play_20demos_2026-07-19_hai-machine.py"
)
DEFAULT_CONFIG = (
    REPO_ROOT
    / "configs/libero_push_box_dense_play_4friction_50each_200eps_lerobot_2026-07-20_hai-machine.json"
)


def load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


source = load_module(SOURCE_COLLECTOR, "dense_play_lerobot_source_hai_machine")
play = load_module(PLAY_SCRIPT, "dense_play_policy_source_hai_machine")
base = source.base


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument("--pilot-per-friction", type=int)
    return parser.parse_args()


def resolve_path(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else REPO_ROOT / value


def write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(base.to_jsonable(value), indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


def mu_key(mu: float) -> str:
    return f"{float(mu):.3f}"


def configure_scene(config: dict[str, Any]) -> None:
    scene = config["scene"]
    for module in (play.base, source.demo):
        module.FPS = int(scene["fps"])
        module.CAMERA_RESOLUTION = int(scene["camera_resolution"])
        module.VIDEO_CRF = int(scene["video_crf"])
        module.CONTROLLER_SCALE = float(scene["controller_scale"])
        module.CONTACT_Z = float(scene["contact_z_m"])


def build_plan(config: dict[str, Any]) -> list[dict[str, Any]]:
    counts = config["family_counts_per_friction"]
    per_friction = sum(int(value) for value in counts.values())
    if per_friction != int(config["episodes_per_friction"]):
        raise RuntimeError(
            f"Per-friction family counts sum to {per_friction}, "
            f"expected {config['episodes_per_friction']}"
        )
    plan: list[dict[str, Any]] = []
    seed = int(config["seed"])
    for mu_index, mu in enumerate(config["frictions"]):
        for family_index, (family, count) in enumerate(counts.items()):
            for repetition in range(int(count)):
                plan.append(
                    {
                        "friction_mu": float(mu),
                        "friction_index": int(mu_index),
                        "family": str(family),
                        "family_repetition": int(repetition),
                        "parameter_seed": int(
                            seed
                            + mu_index * 10_000_000
                            + family_index * 100_000
                            + repetition
                        ),
                    }
                )
    rng = np.random.default_rng(seed)
    rng.shuffle(plan)
    for index, item in enumerate(plan):
        item["collection_index"] = int(index)
    if len(plan) != int(config["episode_count"]):
        raise RuntimeError(f"Plan has {len(plan)} episodes, expected {config['episode_count']}")
    return plan


def sample_angle(config: dict[str, Any], rng: np.random.Generator) -> float:
    sampling = config["sampling"]
    bins = int(sampling["direction_bins"])
    direction_bin = int(rng.integers(0, bins))
    return float(
        360.0 * direction_bin / bins
        + rng.uniform(-float(sampling["direction_jitter_deg"]), float(sampling["direction_jitter_deg"]))
    )


def sample_segment(
    token: str,
    mu: float,
    config: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, Any]:
    sampling = config["sampling"]
    profile = str(rng.choice(sampling["speed_profiles"]))
    angle_deg = sample_angle(config, rng)
    lateral_offset = float(rng.uniform(*sampling["off_center_contact_m"]))

    if token == "intentional_miss":
        sign = -1.0 if rng.random() < 0.5 else 1.0
        return {
            "token": token,
            "kind": "pulse",
            "band": "short",
            "angle_deg": angle_deg,
            "profile": profile,
            "peak": float(rng.uniform(*config["peak_action_ranges"][mu_key(mu)]["short"])),
            "approach_offset_m": float(rng.uniform(*sampling["pulse_approach_offset_m"])),
            "lateral_offset_m": sign * float(rng.uniform(*sampling["intentional_miss_lateral_m"])),
            "max_precontact_steps": 10,
            "post_contact_steps": 0,
            "expected_box_travel_m": 0.01,
            "allow_no_contact": True,
        }

    if token == "touch" or token.startswith("impulse_"):
        band = "weak" if token == "touch" else token.removeprefix("impulse_")
        approach_range = (
            sampling["touch_approach_offset_m"]
            if band == "weak"
            else sampling["pulse_approach_offset_m"]
        )
        if mu_key(mu) == mu_key(min(float(value) for value in config["frictions"])):
            if band == "weak":
                approach_range = sampling["low_friction_touch_approach_offset_m"]
            elif band in {"short", "medium"}:
                approach_range = sampling["low_friction_pulse_approach_offset_m"]
        post_lo, post_hi = sampling["pulse_post_contact_steps"][band]
        expected = {"weak": 0.025, "short": 0.07, "medium": 0.14, "long": 0.40}[band]
        if band == "long":
            profile = str(rng.choice(["trapezoid", "sudden_accel", "fast_slow_fast"]))
            lateral_offset = 0.0
        return {
            "token": token,
            "kind": "pulse",
            "band": band,
            "angle_deg": angle_deg,
            "profile": profile,
            "peak": float(rng.uniform(*config["peak_action_ranges"][mu_key(mu)][band])),
            "approach_offset_m": float(rng.uniform(*approach_range)),
            "lateral_offset_m": lateral_offset,
            "max_precontact_steps": int(
                sampling.get("pulse_max_precontact_steps_by_friction", {})
                .get(mu_key(mu), sampling["pulse_max_precontact_steps"])[band]
            ),
            "post_contact_steps": int(rng.integers(int(post_lo), int(post_hi) + 1)),
            "expected_box_travel_m": expected,
            "allow_no_contact": False,
            "minimum_expected_displacement_m": (
                float(config["quality_gate"]["min_long_segment_displacement_m"])
                if band == "long"
                else 0.0
            ),
        }

    curved = token.startswith("curve_")
    if token.startswith("path_") or curved:
        band = token.split("_", 1)[1]
        distance = float(rng.uniform(*sampling["path_distance_m"][band]))
        step_lo, step_hi = sampling["path_steps"][band]
        curve = 0.0
        if curved:
            sign = -1.0 if rng.random() < 0.5 else 1.0
            curve = sign * float(rng.uniform(*sampling["curve_m"][band]))
        expected = {"short": 0.07, "medium": 0.13, "long": 0.22}[band]
        return {
            "token": token,
            "kind": "path",
            "band": band,
            "angle_deg": angle_deg,
            "profile": profile,
            "distance_m": distance,
            "steps": int(rng.integers(int(step_lo), int(step_hi) + 1)),
            "curve_m": curve,
            "max_action": float(
                rng.uniform(*config["position_max_action_ranges"][mu_key(mu)][band])
            ),
            "approach_offset_m": float(
                rng.uniform(
                    *(
                        sampling["low_friction_path_approach_offset_m"]
                        if mu_key(mu)
                        == mu_key(min(float(value) for value in config["frictions"]))
                        else sampling["path_approach_offset_m"]
                    )
                )
            ),
            "lateral_offset_m": lateral_offset,
            "expected_box_travel_m": expected,
            "allow_no_contact": False,
            "minimum_expected_displacement_m": (
                float(config["quality_gate"]["min_long_segment_displacement_m"])
                if band == "long"
                else 0.0
            ),
        }
    raise ValueError(f"Unknown segment token: {token}")


def sample_episode_spec(
    config: dict[str, Any],
    item: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, Any]:
    family = str(item["family"])
    tokens = list(config["family_segment_templates"][family])
    kept_long = next(token for token in tokens if token == "impulse_long")
    replacement_tokens = iter(["impulse_medium", "path_short"])
    kept = False
    rewritten: list[str] = []
    for token in tokens:
        if token.endswith("_long"):
            if token == kept_long and not kept:
                kept = True
                continue
            rewritten.append(next(replacement_tokens, "impulse_medium"))
        else:
            rewritten.append(token)
    intentional = [token for token in rewritten if token == "intentional_miss"]
    ordinary = [token for token in rewritten if token != "intentional_miss"]
    if math.isclose(
        float(item["friction_mu"]),
        min(float(mu) for mu in config["frictions"]),
        abs_tol=1e-9,
    ):
        low_friction_replacements = {
            "impulse_medium": "impulse_short",
            "path_medium": "path_short",
            "curve_medium": "curve_short",
        }
        ordinary = [low_friction_replacements.get(token, token) for token in ordinary]
    tokens = [*intentional, *ordinary, kept_long]
    segments = [
        sample_segment(token, float(item["friction_mu"]), config, rng)
        for token in tokens
    ]
    return {
        "family": family,
        "friction_mu": float(item["friction_mu"]),
        "segment_count": len(segments),
        "segments": segments,
    }


def current_eef(recorder: Any) -> np.ndarray:
    return np.asarray(recorder.obs["robot0_eef_pos"], dtype=np.float64).copy()


def current_box(recorder: Any) -> np.ndarray:
    xyz, _ = recorder.env.box_pose()
    return np.asarray(xyz, dtype=np.float64).copy()


def adaptive_move(
    recorder: Any,
    target_xyz: np.ndarray,
    *,
    max_steps: int,
    gripper: float,
    phase: str,
    gain: float,
    max_action: float,
    tolerance_m: float,
) -> dict[str, Any]:
    target = np.asarray(target_xyz, dtype=np.float64)
    start = current_eef(recorder)
    used = 0
    for local_step in range(int(max_steps)):
        eef = current_eef(recorder)
        error = target - eef
        if local_step >= 2 and float(np.linalg.norm(error)) <= float(tolerance_m):
            break
        action = np.zeros(7, dtype=np.float64)
        action[:3] = np.clip(float(gain) * error, -float(max_action), float(max_action))
        action[-1] = float(gripper)
        recorder.step(action, phase)
        used += 1
    achieved = current_eef(recorder)
    return {
        "phase": phase,
        "start_xyz_m": start,
        "target_xyz_m": target,
        "achieved_xyz_m": achieved,
        "target_error_m": float(np.linalg.norm(achieved - target)),
        "steps": int(used),
    }


def effective_direction(
    recorder: Any,
    segment: dict[str, Any],
    planner: dict[str, Any],
) -> np.ndarray:
    box_xy = current_box(recorder)[:2]
    requested = play.direction_from_angle(float(segment["angle_deg"]))
    if str(segment.get("band")) == "long":
        hard_x = (float(planner["hard_box_x_m"][0]) + 0.03, float(planner["hard_box_x_m"][1]) - 0.03)
        center_x = (hard_x[0] + hard_x[1]) / 2.0
        return np.asarray([1.0, 0.0], dtype=np.float64) if box_xy[0] <= center_x else np.asarray([-1.0, 0.0], dtype=np.float64)
    x_lo, x_hi = (float(value) for value in planner["safe_box_x_m"])
    y_lo, y_hi = (float(value) for value in planner["safe_box_y_m"])
    if not (x_lo <= box_xy[0] <= x_hi and y_lo <= box_xy[1] <= y_hi):
        center = np.asarray([(x_lo + x_hi) / 2.0, (y_lo + y_hi) / 2.0], dtype=np.float64)
        delta = center - box_xy
        if float(np.linalg.norm(delta)) > 1e-6:
            return play.base.normalized(delta)
    return play.effective_direction(
        requested,
        box_xy,
        float(segment["expected_box_travel_m"]),
        planner,
    )


def approach_current_box(
    recorder: Any,
    direction: np.ndarray,
    segment: dict[str, Any],
    planner: dict[str, Any],
    *,
    phase: str,
) -> dict[str, Any]:
    box_xyz = current_box(recorder)
    lateral = np.asarray([-direction[1], direction[0]], dtype=np.float64)
    lateral_offset = float(segment.get("lateral_offset_m", 0.0))
    behind_xy = (
        box_xyz[:2]
        - direction * float(segment["approach_offset_m"])
        + lateral * lateral_offset
    )
    behind_xy[0] = float(np.clip(behind_xy[0], *planner["eef_x_m"]))
    behind_xy[1] = float(np.clip(behind_xy[1], *planner["eef_y_m"]))
    tolerance = float(planner["target_tolerance_m"])
    approach = adaptive_move(
        recorder,
        np.asarray([behind_xy[0], behind_xy[1], planner["low_clearance_z_m"]]),
        max_steps=int(planner["approach_max_steps"]),
        gripper=1.0,
        phase=f"{phase}_low_approach",
        gain=2.8,
        max_action=0.12,
        tolerance_m=tolerance,
    )
    descend = adaptive_move(
        recorder,
        np.asarray([behind_xy[0], behind_xy[1], planner["contact_z_m"]]),
        max_steps=int(planner["descend_max_steps"]),
        gripper=1.0,
        phase=f"{phase}_descend",
        gain=2.8,
        max_action=0.09,
        tolerance_m=tolerance,
    )
    return {
        "box_before_approach_xyz_m": box_xyz,
        "behind_xy_m": behind_xy,
        "line_xy_m": box_xyz[:2] + lateral * lateral_offset,
        "approach": approach,
        "descend": descend,
    }


def pulse_event(row: dict[str, Any], box_before: np.ndarray) -> bool:
    displacement = float(
        np.linalg.norm(np.asarray(row["box_xyz_tp1"][:2]) - np.asarray(box_before[:2]))
    )
    speed = float(np.linalg.norm(np.asarray(row["box_qvel_tp1"][:2])))
    return bool(row["robot_box_contact"] or displacement > 0.0008 or speed > 0.03)


def execute_pulse(
    recorder: Any,
    direction: np.ndarray,
    line_xy: np.ndarray,
    segment: dict[str, Any],
    rng: np.random.Generator,
    *,
    phase: str,
) -> dict[str, Any]:
    peak = float(segment["peak"])
    box_before = current_box(recorder)
    contact_seen = False
    first_contact_local_step: int | None = None
    precontact_steps = 0
    for local_step in range(int(segment["max_precontact_steps"])):
        amplitude = 0.5 * peak if local_step == 0 else peak
        recorder.directional_pulse(
            direction,
            amplitude,
            line_xy=line_xy,
            contact_z=float(play.base.CONTACT_Z),
            phase=f"{phase}_accelerate",
        )
        precontact_steps += 1
        if pulse_event(recorder.rows[-1], box_before):
            contact_seen = True
            first_contact_local_step = int(local_step)
            break

    post_steps = int(segment["post_contact_steps"]) if contact_seen else 0
    if post_steps > 0:
        factors = play.speed_factors(str(segment["profile"]), max(6, post_steps), rng)[:post_steps]
        for factor in factors:
            recorder.directional_pulse(
                direction,
                peak * float(factor),
                line_xy=line_xy,
                contact_z=float(play.base.CONTACT_Z),
                phase=f"{phase}_contact_envelope",
            )
    recorder.directional_pulse(
        direction,
        0.5 * peak,
        line_xy=line_xy,
        contact_z=float(play.base.CONTACT_Z),
        phase=f"{phase}_brake",
    )
    recorder.directional_pulse(
        direction,
        0.0,
        line_xy=line_xy,
        contact_z=float(play.base.CONTACT_Z),
        phase=f"{phase}_brake",
    )
    return {
        "contact_seen": bool(contact_seen),
        "first_contact_local_step": first_contact_local_step,
        "precontact_steps": int(precontact_steps),
        "post_contact_steps": int(post_steps),
    }


def execute_path(
    recorder: Any,
    direction: np.ndarray,
    segment: dict[str, Any],
    planner: dict[str, Any],
    rng: np.random.Generator,
    *,
    phase: str,
) -> dict[str, Any]:
    start = current_eef(recorder)
    box_before = current_box(recorder)
    lateral = np.asarray([-direction[1], direction[0]], dtype=np.float64)
    progress = play.profile_progress(str(segment["profile"]), int(segment["steps"]), rng)
    for value in progress:
        target = start.copy()
        target[:2] += direction * float(segment["distance_m"]) * float(value)
        target[:2] += lateral * float(segment["curve_m"]) * math.sin(math.pi * float(value))
        target[0] = float(np.clip(target[0], *planner["eef_x_m"]))
        target[1] = float(np.clip(target[1], *planner["eef_y_m"]))
        target[2] = float(planner["contact_z_m"])
        eef = current_eef(recorder)
        action = np.zeros(7, dtype=np.float64)
        action[:3] = np.clip(
            3.2 * (target - eef),
            -float(segment["max_action"]),
            float(segment["max_action"]),
        )
        action[-1] = 1.0
        recorder.step(action, f"{phase}_track")
    recorder.directional_pulse(
        direction,
        0.0,
        line_xy=current_box(recorder)[:2],
        contact_z=float(play.base.CONTACT_Z),
        phase=f"{phase}_brake",
    )
    rows = recorder.rows[-(len(progress) + 1) :]
    return {
        "contact_seen": bool(
            any(bool(row["robot_box_contact"]) for row in rows)
            or np.linalg.norm(current_box(recorder)[:2] - box_before[:2]) > 0.0008
        ),
        "commanded_start_xyz_m": start,
        "commanded_distance_m": float(segment["distance_m"]),
        "commanded_steps": int(segment["steps"]),
    }


def settle(
    recorder: Any,
    planner: dict[str, Any],
    rng: np.random.Generator,
    phase: str,
    *,
    long_impulse: bool,
) -> int:
    key = "long_impulse_settle_steps" if long_impulse else "inter_segment_settle_steps"
    lo, hi = planner[key]
    steps = int(rng.integers(int(lo), int(hi) + 1))
    recorder.hold(steps, gripper=1.0, phase=phase)
    return steps


def lift_low(recorder: Any, planner: dict[str, Any], *, phase: str) -> dict[str, Any]:
    eef = current_eef(recorder)
    target = eef.copy()
    target[2] = float(planner["low_clearance_z_m"])
    return adaptive_move(
        recorder,
        target,
        max_steps=int(planner["lift_max_steps"]),
        gripper=1.0,
        phase=phase,
        gain=2.8,
        max_action=0.10,
        tolerance_m=float(planner["target_tolerance_m"]),
    )


def run_segment_once(
    recorder: Any,
    segment: dict[str, Any],
    planner: dict[str, Any],
    rng: np.random.Generator,
    *,
    segment_index: int,
    attempt_label: str,
) -> dict[str, Any]:
    before = current_box(recorder)
    direction = effective_direction(recorder, segment, planner)
    effective_angle = math.degrees(math.atan2(float(direction[1]), float(direction[0])))
    phase = f"segment_{segment_index:02d}_{segment['token']}_{attempt_label}"
    approach = approach_current_box(
        recorder,
        direction,
        segment,
        planner,
        phase=phase,
    )
    push_row_start = len(recorder.rows)
    if segment["kind"] == "pulse":
        execution = execute_pulse(
            recorder,
            direction,
            np.asarray(approach["line_xy_m"]),
            segment,
            rng,
            phase=f"{phase}_push",
        )
    elif segment["kind"] == "path":
        execution = execute_path(
            recorder,
            direction,
            segment,
            planner,
            rng,
            phase=f"{phase}_push",
        )
    else:
        raise ValueError(f"Unknown segment kind: {segment['kind']}")
    settle_steps = settle(
        recorder,
        planner,
        rng,
        f"{phase}_observe_motion",
        long_impulse=bool(segment["kind"] == "pulse" and segment.get("band") == "long"),
    )
    after = current_box(recorder)
    push_rows = recorder.rows[push_row_start:]
    contact_steps = int(sum(bool(row["robot_box_contact"]) for row in push_rows))
    moved = float(np.linalg.norm(after[:2] - before[:2]))
    return {
        "attempt_label": attempt_label,
        "requested_angle_deg": float(segment["angle_deg"]),
        "effective_angle_deg": float(effective_angle),
        "effective_direction_xy": direction,
        "approach": approach,
        "execution": execution,
        "settle_steps": int(settle_steps),
        "box_before_xyz_m": before,
        "box_after_xyz_m": after,
        "box_displacement_m": moved,
        "contact_steps": contact_steps,
        "contact_seen": bool(execution["contact_seen"] or contact_steps > 0 or moved > 0.0008),
        "transition_count": int(len(push_rows)),
    }


def run_segment(
    recorder: Any,
    segment: dict[str, Any],
    planner: dict[str, Any],
    rng: np.random.Generator,
    *,
    segment_index: int,
) -> dict[str, Any]:
    first = run_segment_once(
        recorder,
        segment,
        planner,
        rng,
        segment_index=segment_index,
        attempt_label="primary",
    )
    return {
        "segment_index": int(segment_index),
        "spec": segment,
        "attempts": [first],
        "recovery_used": False,
        "contact_seen": bool(first["contact_seen"]),
        "contact_steps": int(first["contact_steps"]),
        "max_attempt_displacement_m": float(first["box_displacement_m"]),
        "box_displacement_m": float(first["box_displacement_m"]),
    }


def run_episode(
    recorder: Any,
    episode_spec: dict[str, Any],
    planner: dict[str, Any],
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    recorder.hold(
        int(planner["initial_observation_steps"]),
        gripper=1.0,
        phase="initial_observation",
    )
    results: list[dict[str, Any]] = []
    segments = list(episode_spec["segments"])
    for segment_index, segment in enumerate(segments):
        result = run_segment(
            recorder,
            segment,
            planner,
            rng,
            segment_index=segment_index,
        )
        results.append(result)
        if segment_index + 1 < len(segments):
            result["low_lift_after"] = lift_low(
                recorder,
                planner,
                phase=f"segment_{segment_index:02d}_low_lift_for_next_action",
            )
    return results


def episode_metrics(
    recorder: Any,
    segment_results: list[dict[str, Any]],
    config: dict[str, Any],
) -> dict[str, Any]:
    summary = recorder.summary()
    actions = np.asarray([row["action_env"] for row in recorder.rows], dtype=np.float64)
    eef = np.asarray([row["eef_xyz_t"] for row in recorder.rows], dtype=np.float64)
    box = np.asarray([row["box_xyz_t"] for row in recorder.rows] + [current_box(recorder)], dtype=np.float64)
    translation_norm = np.linalg.norm(actions[:, :3], axis=1)
    idle = translation_norm <= 0.005
    high_idle = np.logical_and(idle, eef[:, 2] > 1.03)
    box_steps = np.linalg.norm(np.diff(box[:, :2], axis=0), axis=1)
    eef_target_records: list[dict[str, Any]] = []

    def collect_eef_target_errors(value: Any) -> None:
        if isinstance(value, dict):
            if "target_error_m" in value:
                eef_target_records.append(
                    {
                        "phase": str(value.get("phase", "unknown")),
                        "error_m": float(value["target_error_m"]),
                        "target_xyz_m": value.get("target_xyz_m", [0.0, 0.0, 0.0]),
                        "achieved_xyz_m": value.get("achieved_xyz_m", [0.0, 0.0, 0.0]),
                    }
                )
            for nested in value.values():
                collect_eef_target_errors(nested)
        elif isinstance(value, list):
            for nested in value:
                collect_eef_target_errors(nested)

    collect_eef_target_errors(segment_results)
    worst_eef_target = max(
        eef_target_records,
        key=lambda row: float(row["error_m"]),
        default={
            "phase": "none",
            "error_m": 0.0,
            "target_xyz_m": [0.0, 0.0, 0.0],
            "achieved_xyz_m": [0.0, 0.0, 0.0],
        },
    )
    gate = config["quality_gate"]
    long_results = [
        row for row in segment_results if str(row["spec"].get("band")) == "long"
    ]
    long_impulses = [
        row for row in long_results if str(row["spec"].get("kind")) == "pulse"
    ]
    intentional_misses = [
        row for row in segment_results if str(row["spec"].get("token")) == "intentional_miss"
    ]
    ordinary_segments = [
        row for row in segment_results if str(row["spec"].get("token")) != "intentional_miss"
    ]
    summary.update(
        {
            "effective_action_fraction": float(np.mean(translation_norm > 0.005)),
            "idle_action_fraction": float(np.mean(idle)),
            "high_idle_fraction": float(np.mean(high_idle)),
            "eef_target_count": int(len(eef_target_records)),
            "max_eef_target_error_m": float(worst_eef_target["error_m"]),
            "max_eef_target_error_phase": str(worst_eef_target["phase"]),
            "max_eef_target_xyz_m": worst_eef_target["target_xyz_m"],
            "max_eef_achieved_xyz_m": worst_eef_target["achieved_xyz_m"],
            "mean_eef_target_error_m": float(
                np.mean([float(row["error_m"]) for row in eef_target_records])
            )
            if eef_target_records
            else 0.0,
            "box_planar_path_length_m": float(np.sum(box_steps)),
            "contact_segment_count": int(sum(bool(row["contact_seen"]) for row in segment_results)),
            "recovery_segment_count": int(sum(bool(row["recovery_used"]) for row in segment_results)),
            "intentional_miss_target_count": len(intentional_misses),
            "intentional_miss_observed_count": int(
                sum(not bool(row["contact_seen"]) for row in intentional_misses)
            ),
            "unintentional_miss_segment_count": int(
                sum(not bool(row["contact_seen"]) for row in ordinary_segments)
            ),
            "unintentional_miss_tokens": [
                str(row["spec"].get("token"))
                for row in ordinary_segments
                if not bool(row["contact_seen"])
            ],
            "long_candidate_segment_count": len(long_results),
            "long_displacement_segment_count": int(
                sum(
                    float(row["max_attempt_displacement_m"])
                    >= float(gate["min_long_segment_displacement_m"])
                    and float(row["max_attempt_displacement_m"])
                    <= float(gate["max_long_segment_displacement_m"])
                    for row in long_results
                )
            ),
            "long_impulse_segment_count": int(
                sum(
                    float(row["max_attempt_displacement_m"])
                    >= float(gate["min_impulse_displacement_m"])
                    and float(row["max_attempt_displacement_m"])
                    <= float(gate["max_long_segment_displacement_m"])
                    for row in long_impulses
                )
            ),
            "long_overshoot_segment_count": int(
                sum(
                    float(row["max_attempt_displacement_m"])
                    > float(gate["max_long_segment_displacement_m"])
                    for row in long_results
                )
            ),
            "max_single_impulse_displacement_m": float(
                max(
                    [float(row["max_attempt_displacement_m"]) for row in long_impulses],
                    default=0.0,
                )
            ),
            "eef_xyz_min_m": np.min(eef, axis=0),
            "eef_xyz_max_m": np.max(eef, axis=0),
            "box_xyz_min_m": np.min(box, axis=0),
            "box_xyz_max_m": np.max(box, axis=0),
        }
    )
    return summary


def quality_gate(
    metrics: dict[str, Any],
    config: dict[str, Any],
) -> tuple[bool, list[str]]:
    gate = config["quality_gate"]
    planner = config["planner"]
    reasons: list[str] = []
    frames = int(metrics["frames_in_lerobot_episode"])
    if frames < int(gate["min_frames_per_episode"]):
        reasons.append(f"frames {frames} below minimum")
    if frames > int(gate["max_frames_per_episode"]):
        reasons.append(f"frames {frames} above maximum")
    if int(metrics["contact_segment_count"]) < int(gate["min_contact_segments"]):
        reasons.append("too few contact-bearing segments")
    if float(metrics["box_planar_path_length_m"]) < float(gate["min_box_path_length_m"]):
        reasons.append("box path length too small")
    if int(metrics["unintentional_miss_segment_count"]) > int(gate["max_unintentional_miss_segments"]):
        reasons.append("one or more ordinary action segments missed the box")
    if int(metrics["intentional_miss_observed_count"]) != int(metrics["intentional_miss_target_count"]):
        reasons.append("an intentional miss accidentally contacted the box")
    friction_key = mu_key(float(metrics["friction_mu"]))
    required_long = int(
        gate["min_long_displacement_segments_by_friction"].get(
            friction_key,
            gate["min_long_displacement_segments"],
        )
    )
    if int(metrics["long_displacement_segment_count"]) < required_long:
        reasons.append("too few single actions moved the box at least 28cm")
    if int(metrics["long_impulse_segment_count"]) < int(gate["min_long_impulse_segments"]):
        reasons.append("no single impulse moved the box at least 32cm")
    if int(metrics["long_overshoot_segment_count"]) > 0:
        reasons.append("one or more long actions exceeded the configured upper distance")
    if float(metrics["effective_action_fraction"]) < float(gate["min_effective_action_fraction"]):
        reasons.append("effective action fraction too small")
    if float(metrics["idle_action_fraction"]) > float(gate["max_idle_action_fraction"]):
        reasons.append("idle action fraction too large")
    if float(metrics["high_idle_fraction"]) > float(gate["max_high_idle_fraction"]):
        reasons.append("high idle fraction too large")
    if float(metrics["max_eef_target_error_m"]) > float(gate["max_eef_target_error_m"]):
        reasons.append("one or more EEF moves did not reach the commanded target")
    box_min = np.asarray(metrics["box_xyz_min_m"], dtype=np.float64)
    box_max = np.asarray(metrics["box_xyz_max_m"], dtype=np.float64)
    if not (
        float(planner["hard_box_x_m"][0]) <= box_min[0]
        and box_max[0] <= float(planner["hard_box_x_m"][1])
        and float(planner["hard_box_y_m"][0]) <= box_min[1]
        and box_max[1] <= float(planner["hard_box_y_m"][1])
    ):
        reasons.append("box left the recorded workspace")
    numeric = np.asarray(
        [
            metrics["effective_action_fraction"],
            metrics["idle_action_fraction"],
            metrics["box_planar_path_length_m"],
            *metrics["eef_xyz_min_m"],
            *metrics["eef_xyz_max_m"],
        ],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(numeric)):
        reasons.append("non-finite rollout metric")
    return not reasons, reasons


def open_dataset(
    output: Path,
    repo_id: str,
    *,
    overwrite: bool,
    video_crf: int,
) -> tuple[Any, bool]:
    if output.exists() and overwrite:
        shutil.rmtree(output)
    base.patch_lerobot_video_crf(int(video_crf))
    if output.exists():
        if not (output / "meta/tasks.jsonl").exists():
            parquet = (
                list((output / "data").glob("**/*.parquet"))
                if (output / "data").exists()
                else []
            )
            if parquet:
                raise RuntimeError(
                    f"Existing output has parquet but incomplete metadata; "
                    f"refusing deletion: {output}"
                )
            shutil.rmtree(output)
            return base.create_dataset(output, repo_id=repo_id), False
        dataset = base.LeRobotDataset(
            repo_id=repo_id,
            root=output,
            download_videos=False,
            video_codec="h264",
        )
        return dataset, True
    output.parent.mkdir(parents=True, exist_ok=True)
    return base.create_dataset(output, repo_id=repo_id), False


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    output = (
        args.output.resolve()
        if args.output is not None
        else resolve_path(config["output"]).resolve()
    )
    configure_scene(config)
    plan = build_plan(config)
    if args.pilot_per_friction is not None:
        wanted = int(args.pilot_per_friction)
        selected: list[dict[str, Any]] = []
        selected_counts: Counter[str] = Counter()
        for item in plan:
            key = mu_key(float(item["friction_mu"]))
            if selected_counts[key] < wanted:
                selected.append(dict(item))
                selected_counts[key] += 1
        plan = selected
        for index, item in enumerate(plan):
            item["collection_index"] = int(index)
    dataset, resumed = open_dataset(
        output,
        str(config["repo_id"]),
        overwrite=args.overwrite,
        video_crf=int(config["scene"]["video_crf"]),
    )
    existing = int(dataset.num_episodes)
    if existing > len(plan):
        raise RuntimeError(f"Dataset has {existing} episodes but plan has {len(plan)}")

    bddl_file = play.base.write_geometry_bddl(
        repo_root=REPO_ROOT,
        bddl_dir=output / "bddl",
        geometry_id="push_box_dense_play_4friction_hidden_2026-07-20_hai-machine",
        init_xy=play.base.INIT_XY,
        target_xy=play.base.TARGET_XY,
        init_half_size=0.002,
        target_radius=0.025,
        target_rgba=(0.0, 0.8, 0.2, 0.0),
    )
    state_path = output / "collection_state.json"
    previous = (
        json.loads(state_path.read_text(encoding="utf-8"))
        if state_path.exists()
        else {}
    )
    rows = list(previous.get("episodes", []))[:existing]
    while len(rows) < existing:
        rows.append(
            {
                "episode_index": len(rows),
                **plan[len(rows)],
                "recovered_without_runtime_metadata": True,
            }
        )
    created_at = previous.get("created_at", dt.datetime.now().isoformat())
    state: dict[str, Any] = {
        "created_at": created_at,
        "updated_at": dt.datetime.now().isoformat(),
        "dataset_type": config["name"],
        "output": str(output),
        "resumed": resumed,
        "config_path": str(config_path),
        "config": config,
        "episodes": rows,
    }

    def autosave() -> None:
        state["updated_at"] = dt.datetime.now().isoformat()
        write_json_atomic(state_path, state)
        base.write_dataset_metadata(
            output,
            base.to_jsonable({
                "dataset_type": config["name"],
                "purpose": config["purpose"],
                "target_visible": False,
                "frictions": config["frictions"],
                "episodes_per_friction": config["episodes_per_friction"],
                "family_counts_per_friction": config["family_counts_per_friction"],
                "collision_policy": config["scene"]["physics_collision_policy"],
                "action_semantics": "7D normalized LIBERO OSC_POSE relative command; LeRobot gripper is converted to open=1 closed=0",
                "alignment": config["recording"]["transition_alignment"],
                "quality_gate": config["quality_gate"],
                "config": config,
                "episodes": rows,
            }),
            base.to_jsonable(rows),
        )

    autosave()
    stop_index = len(plan)
    if args.max_episodes is not None:
        stop_index = min(stop_index, existing + int(args.max_episodes))

    prompts = [
        "play continuously with the box using varied light touches, pushes, and brief impulses",
        "interact with the box repeatedly from different directions using mixed contact dynamics",
        "perform a dense sequence of short, curved, sustained, and impulsive box interactions",
        "move around the box at low clearance and demonstrate varied continuous physical play",
    ]

    for collection_index in range(existing, stop_index):
        item = plan[collection_index]
        episode_attempt = 0
        while True:
            attempt_seed = int(item["parameter_seed"]) + episode_attempt * 10_000_019
            rng = np.random.default_rng(attempt_seed)
            episode_spec = sample_episode_spec(config, item, rng)
            mu = float(item["friction_mu"])
            for module in (play.base, source.demo):
                module.FRICTION_MU = mu
            case = play.base.build_demo_case(str(bddl_file))
            source.TASK_PROMPT = prompts
            env = play.base.LiberoPushBoxEnv(
                case,
                repo_root=REPO_ROOT,
                seed=attempt_seed,
            )
            recorder = None
            segment_results: list[dict[str, Any]] = []
            metrics: dict[str, Any] = {}
            reasons: list[str] = []
            try:
                recorder = source.LeRobotEpisodeRecorder(env=env, dataset=dataset)
                segment_results = run_episode(
                    recorder,
                    episode_spec,
                    config["planner"],
                    rng,
                )
                recorder.add_terminal_observation()
                metrics = episode_metrics(recorder, segment_results, config)
                metrics["friction_mu"] = mu
                ok, reasons = quality_gate(metrics, config)
            except Exception as error:
                ok = False
                reasons = [f"{type(error).__name__}: {error}"]
            finally:
                env.close()

            if not ok:
                dataset.clear_episode_buffer()
                base.remove_current_episode_images(dataset)
                episode_attempt += 1
                if episode_attempt == 1 or episode_attempt % 5 == 0:
                    detail = ""
                    if metrics:
                        box_min = np.asarray(metrics.get("box_xyz_min_m", [0.0, 0.0, 0.0]))
                        box_max = np.asarray(metrics.get("box_xyz_max_m", [0.0, 0.0, 0.0]))
                        detail = (
                            f" long28={metrics.get('long_displacement_segment_count', 0)}"
                            f" impulse32={metrics.get('long_impulse_segment_count', 0)}"
                            f" max_impulse={100.0 * float(metrics.get('max_single_impulse_displacement_m', 0.0)):.1f}cm"
                            f" eef_error={100.0 * float(metrics.get('max_eef_target_error_m', 0.0)):.2f}cm"
                            f" eef_phase={metrics.get('max_eef_target_error_phase', 'none')}"
                            f" bad_miss={metrics.get('unintentional_miss_segment_count', 0)}"
                            f" bad_tokens={','.join(metrics.get('unintentional_miss_tokens', [])) or 'none'}"
                            f" box_x=[{box_min[0]:.3f},{box_max[0]:.3f}]"
                            f" box_y=[{box_min[1]:.3f},{box_max[1]:.3f}]"
                        )
                    print(
                        f"[resample] index={collection_index:03d} mu={mu:.3f} "
                        f"family={item['family']} attempt={episode_attempt} "
                        f"reason={' | '.join(reasons)}{detail}",
                        flush=True,
                    )
                continue

            episode_index = int(dataset.meta.total_episodes)
            dataset.save_episode()
            row = {
                "episode_index": episode_index,
                **item,
                "accepted_attempt": int(episode_attempt),
                "accepted_seed": int(attempt_seed),
                "target_visible": False,
                "controller": config["scene"]["controller"],
                "controller_scale": float(config["scene"]["controller_scale"]),
                "episode_spec": episode_spec,
                "segment_results": segment_results,
                "metrics": metrics,
            }
            rows.append(row)
            print(
                f"[{collection_index + 1:03d}/{len(plan):03d}] ep={episode_index:03d} "
                f"mu={mu:.3f} family={item['family']} segments={len(segment_results)} "
                f"frames={metrics['frames_in_lerobot_episode']} "
                f"active={metrics['effective_action_fraction']:.2f} "
                f"idle={metrics['idle_action_fraction']:.2f} "
                f"contact_segments={metrics['contact_segment_count']} "
                f"miss={metrics['intentional_miss_observed_count']}/"
                f"{metrics['intentional_miss_target_count']}+"
                f"{metrics['unintentional_miss_segment_count']}bad "
                f"long28={metrics['long_displacement_segment_count']} "
                f"impulse32={metrics['long_impulse_segment_count']} "
                f"max_impulse={metrics['max_single_impulse_displacement_m'] * 100.0:.1f}cm "
                f"eef_error={metrics['max_eef_target_error_m'] * 100.0:.2f}cm "
                f"box_path={metrics['box_planar_path_length_m'] * 100.0:.1f}cm "
                f"retries={episode_attempt}",
                flush=True,
            )
            autosave()
            break

    completed = len(rows) == len(plan)
    summary = {
        "completed": completed,
        "completed_at": dt.datetime.now().isoformat() if completed else None,
        "output": str(output),
        "episode_count": len(rows),
        "expected_episode_count": len(plan),
        "count_by_friction": dict(
            Counter(f"{float(row['friction_mu']):.3f}" for row in rows)
        ),
        "count_by_family": dict(Counter(str(row["family"]) for row in rows)),
        "total_lerobot_frames": int(
            sum(int(row.get("metrics", {}).get("frames_in_lerobot_episode", 0)) for row in rows)
        ),
        "mean_effective_action_fraction": float(
            np.mean(
                [
                    float(row.get("metrics", {}).get("effective_action_fraction", 0.0))
                    for row in rows
                ]
            )
        )
        if rows
        else 0.0,
        "mean_idle_action_fraction": float(
            np.mean(
                [
                    float(row.get("metrics", {}).get("idle_action_fraction", 0.0))
                    for row in rows
                ]
            )
        )
        if rows
        else 0.0,
        "episodes_requiring_resample": int(
            sum(int(row.get("accepted_attempt", 0)) > 0 for row in rows)
        ),
    }
    write_json_atomic(output / "collection_summary.json", summary)
    autosave()
    print(json.dumps(base.to_jsonable(summary), indent=2), flush=True)


if __name__ == "__main__":
    main()
