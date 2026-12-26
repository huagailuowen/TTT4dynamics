#!/usr/bin/env python3
"""Collect a resumable 300-episode three-friction push-play LeRobot dataset."""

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
SCRIPTS_DIR = REPO_ROOT / "scripts"
LIBERO_REPO = REPO_ROOT.parent / "LIBERO"
FASTWAM_ROOT = REPO_ROOT.parent / "FastWAM-TTT"
for path in (REPO_ROOT, SCRIPTS_DIR, LIBERO_REPO, FASTWAM_ROOT, FASTWAM_ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

RICH_SCRIPT = (
    SCRIPTS_DIR
    / "collect_libero_workspace_rich_eef_300eps_lerobot_2026-07-16_hai-machine.py"
)
DEFAULT_CONFIG = (
    REPO_ROOT
    / "configs/libero_push_box_play_3friction_300eps_lerobot_2026-07-20_hai-machine.json"
)


class RetryableEpisodeError(RuntimeError):
    """A rollout-quality failure that should resample only the current episode."""


def load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


rich = load_module(RICH_SCRIPT, "push_box_play_3friction_rich_base_hai_machine")
source = rich.source
base = rich.base
demo = rich.demo


TASK_PROMPTS = {
    "gentle_impulse": [
        "Give the box one very gentle short tap and observe the result.",
        "Touch the box with a low-speed impulse and stop cleanly.",
        "Apply a small dynamic push to the box.",
        "Approach slowly, tap the box lightly, and let it move freely.",
    ],
    "medium_impulse": [
        "Strike the box once with a medium impulse.",
        "Use one clear medium-speed tap to move the box.",
        "Apply a brief moderate dynamic push and release.",
        "Send the box with one controlled medium impact.",
    ],
    "strong_impulse": [
        "Hit the box once with a strong short impulse.",
        "Approach at speed and deliver one strong collision.",
        "Use a high-speed tap and then let the box slide freely.",
        "Apply one forceful dynamic push without sustained contact.",
    ],
    "maximum_impulse": [
        "Use a near-maximum short impulse to send the box a long distance.",
        "Strike the box quickly with the strongest selected action.",
        "Deliver one maximum-speed controlled impact and brake.",
        "Launch the box with a brief high-speed push and observe the slide.",
    ],
    "multi_impulse_play": [
        "Play with the box using several pushes from different directions.",
        "Apply a sequence of light and strong taps around the box.",
        "Move the box through multiple short dynamic interactions.",
        "Use several varied impulses with pauses and re-approaches.",
    ],
    "position_push": [
        "Push the box steadily along a controlled path.",
        "Maintain contact and move the box with a smooth position push.",
        "Approach behind the box and push it continuously.",
        "Move the box using a slow or medium sustained push.",
    ],
    "profiled_push": [
        "Push the box using a shaped speed profile.",
        "Vary the pushing speed smoothly during contact.",
        "Move the box with a sine, trapezoid, or fast-slow-fast action.",
        "Execute a non-constant-speed controlled push.",
    ],
    "glancing_impulse": [
        "Strike the box off center to combine translation and rotation.",
        "Give the box a glancing corner impulse.",
        "Hit one side of the box with a brief angled push.",
        "Apply an off-center dynamic contact and observe the rotation.",
    ],
    "near_miss": [
        "Move quickly past the box without making contact.",
        "Attempt a push that narrowly misses the object.",
        "Execute a failed off-center push beside the box.",
        "Approach and thrust near the box while leaving it unmoved.",
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-episodes", type=int)
    return parser.parse_args()


def mu_tag(mu: float) -> str:
    return f"{float(mu):.3f}"


def resolve_path(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else REPO_ROOT / value


def write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(base.to_jsonable(value), indent=2), encoding="utf-8")
    temporary.replace(path)


def build_plan(config: dict[str, Any]) -> list[dict[str, Any]]:
    plan: list[dict[str, Any]] = []
    base_seed = int(config["seed"])
    for mu_index, mu in enumerate(config["frictions"]):
        counts = config["family_counts_by_friction"][mu_tag(float(mu))]
        if sum(int(value) for value in counts.values()) != int(config["episodes_per_friction"]):
            raise RuntimeError(f"Family counts for mu={mu} do not sum to 100")
        for family_index, (family, count) in enumerate(counts.items()):
            for repetition in range(int(count)):
                plan.append(
                    {
                        "friction_mu": float(mu),
                        "mu_index": mu_index,
                        "family": family,
                        "family_repetition": repetition,
                        "parameter_seed": (
                            base_seed
                            + mu_index * 10_000_000
                            + family_index * 100_000
                            + repetition
                        ),
                    }
                )
    rng = np.random.default_rng(base_seed)
    rng.shuffle(plan)
    for collection_index, item in enumerate(plan):
        item["collection_index"] = collection_index
    if len(plan) != int(config["episode_count"]):
        raise RuntimeError(f"Plan has {len(plan)} episodes, expected {config['episode_count']}")
    return plan


def current_box(recorder: Any) -> np.ndarray:
    return rich.current_box(recorder)


def current_eef(recorder: Any) -> np.ndarray:
    return rich.current_eef(recorder)


def pulse_step(
    recorder: Any,
    direction: np.ndarray,
    amplitude: float,
    line_xy: np.ndarray,
    phase: str,
) -> None:
    direction = demo.normalized(direction)
    lateral = np.asarray([-direction[1], direction[0]], dtype=np.float64)
    eef = current_eef(recorder)
    lateral_error = float(np.dot(np.asarray(line_xy) - eef[:2], lateral))
    action = np.zeros(7, dtype=np.float64)
    action[:2] = float(amplitude) * direction
    action[:2] += float(np.clip(3.0 * lateral_error, -0.10, 0.10)) * lateral
    action[2] = float(np.clip(3.0 * (float(demo.CONTACT_Z) - eef[2]), -0.12, 0.12))
    action[-1] = 1.0
    recorder.step(action, phase)


def expected_travel(mu: float, peak: float) -> float:
    low = np.interp(float(peak), [0.06, 0.50], [0.03, 0.58])
    medium = np.interp(float(peak), [0.06, 0.50], [0.01, 0.29])
    high = np.interp(float(peak), [0.06, 0.50], [0.005, 0.19])
    if mu <= 0.03:
        return float(low)
    if mu <= 0.10:
        return float(medium)
    return float(high)


def choose_direction(
    recorder: Any,
    rng: np.random.Generator,
    config: dict[str, Any],
    *,
    requested_bin: int,
    offset_m: float,
    travel_m: float,
    allow_edge_exit: bool = False,
) -> dict[str, Any]:
    planner = config["planner"]
    box = current_box(recorder)
    bin_count = int(planner["direction_bins"])
    candidates = list(range(bin_count))
    candidates = candidates[requested_bin % bin_count :] + candidates[: requested_bin % bin_count]
    if len(candidates) > 1:
        tail = candidates[1:]
        rng.shuffle(tail)
        candidates = [candidates[0], *tail]
    margin = 0.07 if allow_edge_exit else 0.0
    for candidate_rank, direction_bin in enumerate(candidates):
        angle = 2.0 * math.pi * float(direction_bin) / float(bin_count)
        direction = np.asarray([math.cos(angle), math.sin(angle)], dtype=np.float64)
        behind = box[:2] - direction * float(offset_m)
        predicted = box[:2] + direction * float(travel_m)
        eef_ok = (
            float(planner["eef_x_m"][0]) <= behind[0] <= float(planner["eef_x_m"][1])
            and float(planner["eef_y_m"][0]) <= behind[1] <= float(planner["eef_y_m"][1])
        )
        box_ok = (
            float(planner["box_x_m"][0]) - margin <= predicted[0] <= float(planner["box_x_m"][1]) + margin
            and float(planner["box_y_m"][0]) - margin <= predicted[1] <= float(planner["box_y_m"][1]) + margin
        )
        if eef_ok and box_ok:
            return {
                "requested_direction_bin": int(requested_bin % bin_count),
                "selected_direction_bin": int(direction_bin),
                "direction_resampled": bool(candidate_rank > 0),
                "direction_xy": direction,
                "angle_deg": math.degrees(angle),
                "predicted_box_xy_m": predicted,
            }
    raise RetryableEpisodeError("No feasible push direction for current box pose")


def approach_box(
    recorder: Any,
    direction: np.ndarray,
    offset_m: float,
    lateral_offset_m: float,
    config: dict[str, Any],
    rng: np.random.Generator,
    phase: str,
) -> dict[str, Any]:
    box = current_box(recorder)
    direction = demo.normalized(direction)
    lateral = np.asarray([-direction[1], direction[0]], dtype=np.float64)
    behind = box[:2] - direction * float(offset_m) + lateral * float(lateral_offset_m)
    line_xy = box[:2] + lateral * float(lateral_offset_m)
    planner = config["planner"]
    above = np.asarray([behind[0], behind[1], float(planner["approach_z_m"])])
    contact = np.asarray([behind[0], behind[1], float(demo.CONTACT_Z)])
    first = rich.move_and_measure(
        recorder,
        above,
        gripper=1.0,
        phase=f"{phase}_approach_above",
        rng=rng,
        max_action=0.20,
        steps=int(planner["approach_steps"]),
        free_space=False,
    )
    second = rich.move_and_measure(
        recorder,
        contact,
        gripper=1.0,
        phase=f"{phase}_descend",
        rng=rng,
        max_action=0.15,
        steps=int(planner["descend_steps"]),
        free_space=False,
    )
    return {
        "box_before_xyz_m": box,
        "behind_xy_m": behind,
        "line_xy_m": line_xy,
        "lateral_offset_m": lateral_offset_m,
        "approach_move": first,
        "descend_move": second,
    }


def lift_clear(recorder: Any, config: dict[str, Any], rng: np.random.Generator, phase: str) -> None:
    eef = current_eef(recorder)
    rich.move_and_measure(
        recorder,
        (float(eef[0]), float(eef[1]), float(config["planner"]["approach_z_m"])),
        gripper=1.0,
        phase=phase,
        rng=rng,
        max_action=0.17,
        steps=int(config["planner"]["lift_steps"]),
        free_space=False,
    )


def event_impulse_segment(
    recorder: Any,
    config: dict[str, Any],
    rng: np.random.Generator,
    *,
    mu: float,
    peak: float,
    requested_bin: int,
    phase: str,
    hold_after_contact: int,
    lateral_offset_m: float = 0.0,
    observe_steps: int | None = None,
    allow_edge_exit: bool = False,
) -> dict[str, Any]:
    offset = float(np.interp(peak, [0.06, 0.50], [0.090, 0.160]))
    travel = expected_travel(mu, peak)
    direction_info = choose_direction(
        recorder,
        rng,
        config,
        requested_bin=requested_bin,
        offset_m=offset,
        travel_m=travel,
        allow_edge_exit=allow_edge_exit,
    )
    direction = np.asarray(direction_info["direction_xy"], dtype=np.float64)
    approach = approach_box(
        recorder,
        direction,
        offset,
        lateral_offset_m,
        config,
        rng,
        phase,
    )
    box_before = current_box(recorder)
    row_start = len(recorder.rows)
    max_precontact = int(np.interp(peak, [0.06, 0.50], [46, 18]))
    contact_seen = False
    trigger_kind: str | None = None
    trigger_local_step: int | None = None
    hold_remaining = int(hold_after_contact)
    for local_step in range(max_precontact + int(hold_after_contact) + 1):
        amplitude = 0.5 * peak if local_step == 0 else peak
        pulse_step(recorder, direction, amplitude, approach["line_xy_m"], phase)
        row = recorder.rows[-1]
        displacement = float(np.linalg.norm(np.asarray(row["box_xyz_tp1"][:2]) - box_before[:2]))
        speed = float(np.linalg.norm(np.asarray(row["box_qvel_tp1"][:2])))
        sampled_contact = bool(row["robot_box_contact"])
        if not contact_seen and (sampled_contact or displacement > 0.001 or speed > 0.03):
            contact_seen = True
            trigger_local_step = local_step
            trigger_kind = (
                "sampled_contact" if sampled_contact else "box_displacement" if displacement > 0.001 else "box_speed"
            )
        elif contact_seen:
            hold_remaining -= 1
            if hold_remaining <= 0:
                break
    pulse_step(recorder, direction, 0.5 * peak, approach["line_xy_m"], f"{phase}_brake")
    pulse_step(recorder, direction, 0.0, approach["line_xy_m"], f"{phase}_brake")
    backoff = float(np.interp(peak, [0.06, 0.50], [0.04, 0.10]))
    for amplitude in (-backoff, -0.5 * backoff, 0.0):
        pulse_step(recorder, direction, amplitude, approach["line_xy_m"], f"{phase}_gentle_clear")
    if observe_steps is None:
        observe_steps = int(22 + (18 if mu <= 0.03 else 8) * (peak / 0.50))
    recorder.hold(int(observe_steps), gripper=1.0, phase=f"{phase}_free_motion")
    lift_clear(recorder, config, rng, f"{phase}_lift")

    rows = recorder.rows[row_start:]
    box_after = current_box(recorder)
    max_box_speed = max(
        (float(np.linalg.norm(np.asarray(row["box_qvel_tp1"][:2]))) for row in rows),
        default=0.0,
    )
    return {
        **direction_info,
        "peak_action": peak,
        "offset_m": offset,
        "hold_after_contact": int(hold_after_contact),
        "max_precontact_steps": max_precontact,
        "contact_or_motion_seen": contact_seen,
        "trigger_kind": trigger_kind,
        "trigger_local_step": trigger_local_step,
        "sampled_contact_steps": int(sum(bool(row["robot_box_contact"]) for row in rows)),
        "box_before_xyz_m": box_before,
        "box_after_xyz_m": box_after,
        "box_displacement_m": float(np.linalg.norm(box_after[:2] - box_before[:2])),
        "max_box_speed_mps": max_box_speed,
        "observe_steps": int(observe_steps),
        "approach": approach,
    }


def run_single_impulse(
    recorder: Any,
    config: dict[str, Any],
    item: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, Any]:
    family = str(item["family"])
    peak = float(rng.uniform(*config["action_bins"][family]))
    hold_ranges = {
        "gentle_impulse": (1, 2),
        "medium_impulse": (2, 3),
        "strong_impulse": (2, 3),
        "maximum_impulse": (2, 4),
    }
    hold_lo, hold_hi = hold_ranges[family]
    result = event_impulse_segment(
        recorder,
        config,
        rng,
        mu=float(item["friction_mu"]),
        peak=peak,
        requested_bin=int(item["family_repetition"]),
        phase=family,
        hold_after_contact=int(rng.integers(hold_lo, hold_hi + 1)),
        allow_edge_exit=bool(family == "maximum_impulse" and float(item["friction_mu"]) <= 0.03 and rng.random() < 0.30),
    )
    if not result["contact_or_motion_seen"]:
        raise RetryableEpisodeError(f"No observable interaction for {family}")
    quality = config["quality"]
    if family == "strong_impulse" and result["max_box_speed_mps"] < float(quality["strong_min_box_speed_mps"]):
        raise RetryableEpisodeError(f"Strong impulse too slow: {result['max_box_speed_mps']:.3f}m/s")
    if family == "maximum_impulse" and result["max_box_speed_mps"] < float(quality["maximum_min_box_speed_mps"]):
        raise RetryableEpisodeError(f"Maximum impulse too slow: {result['max_box_speed_mps']:.3f}m/s")
    if (
        family == "maximum_impulse"
        and float(item["friction_mu"]) <= 0.03
        and result["box_displacement_m"] < float(quality["low_friction_maximum_min_displacement_m"])
    ):
        raise RetryableEpisodeError(f"Low-friction maximum impulse too short: {result['box_displacement_m']:.3f}m")
    return result


def run_multi_impulse_play(
    recorder: Any,
    config: dict[str, Any],
    item: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, Any]:
    count = int(rng.integers(2, 4))
    bins = ["gentle_impulse", "medium_impulse", "strong_impulse", "maximum_impulse"]
    selected = [str(rng.choice(bins[:3])) for _ in range(max(1, count - 1))]
    selected.append(str(rng.choice(bins[2:])))
    segments = []
    for index, action_bin in enumerate(selected):
        peak = float(rng.uniform(*config["action_bins"][action_bin]))
        segments.append(
            event_impulse_segment(
                recorder,
                config,
                rng,
                mu=float(item["friction_mu"]),
                peak=peak,
                requested_bin=int(item["family_repetition"] * 3 + index * 5),
                phase=f"multi_{index:02d}_{action_bin}",
                hold_after_contact=int(rng.integers(1, 4)),
                observe_steps=14 if index < count - 1 else None,
            )
        )
    if not all(segment["contact_or_motion_seen"] for segment in segments):
        raise RetryableEpisodeError("A multi-play intended contact missed")
    return {"segment_count": count, "action_bins": selected, "segments": segments}


def follow_profiled_path(
    recorder: Any,
    config: dict[str, Any],
    item: dict[str, Any],
    rng: np.random.Generator,
    *,
    profiled: bool,
) -> dict[str, Any]:
    mu = float(item["friction_mu"])
    distance = float(rng.uniform(0.13, 0.25))
    direction_info = choose_direction(
        recorder,
        rng,
        config,
        requested_bin=int(item["family_repetition"] * 3),
        offset_m=0.115,
        travel_m=min(distance, expected_travel(mu, 0.35)),
    )
    direction = np.asarray(direction_info["direction_xy"], dtype=np.float64)
    approach = approach_box(recorder, direction, 0.110, 0.0, config, rng, str(item["family"]))
    start = current_eef(recorder)
    steps = int(rng.integers(30, 49))
    profile = "constant"
    if profiled:
        profile = str(rng.choice(["sine", "trapezoid", "fast_slow_fast"]))
    t = (np.arange(steps, dtype=np.float64) + 1.0) / float(steps)
    if profile == "sine":
        factors = np.sin(np.pi * (np.arange(steps) + 0.5) / float(steps))
    elif profile == "trapezoid":
        factors = np.ones(steps)
        ramp = max(3, steps // 5)
        factors[:ramp] = np.linspace(0.2, 1.0, ramp)
        factors[-ramp:] = np.linspace(1.0, 0.2, ramp)
    elif profile == "fast_slow_fast":
        factors = np.ones(steps)
        factors[steps // 3 : 2 * steps // 3] = 0.38
    else:
        factors = np.ones(steps)
    progress = np.cumsum(factors)
    progress /= progress[-1]
    curve = float(rng.uniform(-0.035, 0.035) if profiled else 0.0)
    lateral = np.asarray([-direction[1], direction[0]], dtype=np.float64)
    row_start = len(recorder.rows)
    max_action = float(rng.uniform(0.08, 0.15))
    for index, value in enumerate(progress):
        target = start.copy()
        target[:2] += direction * distance * float(value)
        target[:2] += lateral * curve * math.sin(math.pi * float(value))
        target[2] = float(demo.CONTACT_Z)
        eef = current_eef(recorder)
        action = np.zeros(7, dtype=np.float64)
        action[:3] = np.clip(3.0 * (target - eef), -max_action, max_action)
        action[-1] = 1.0
        recorder.step(action, f"{item['family']}_{profile}_{index:03d}")
    recorder.hold(22, gripper=1.0, phase=f"{item['family']}_observe")
    lift_clear(recorder, config, rng, f"{item['family']}_lift")
    rows = recorder.rows[row_start:]
    moved = float(np.linalg.norm(current_box(recorder)[:2] - approach["box_before_xyz_m"][:2]))
    observable = bool(
        any(bool(row["robot_box_contact"]) for row in rows)
        or any(float(np.linalg.norm(np.asarray(row["box_qvel_tp1"][:2]))) > 0.03 for row in rows)
        or moved > 0.001
    )
    if not observable:
        raise RetryableEpisodeError(f"{item['family']} did not interact with the box")
    return {
        **direction_info,
        "profile": profile,
        "distance_m": distance,
        "steps": steps,
        "max_action": max_action,
        "curve_m": curve,
        "box_displacement_m": moved,
        "approach": approach,
    }


def run_glancing_impulse(
    recorder: Any,
    config: dict[str, Any],
    item: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, Any]:
    peak = float(rng.uniform(0.28, 0.46))
    result = event_impulse_segment(
        recorder,
        config,
        rng,
        mu=float(item["friction_mu"]),
        peak=peak,
        requested_bin=int(item["family_repetition"] * 5),
        phase="glancing_impulse",
        hold_after_contact=int(rng.integers(2, 4)),
        lateral_offset_m=float(rng.choice([-1.0, 1.0]) * rng.uniform(0.020, 0.035)),
    )
    if not result["contact_or_motion_seen"]:
        raise RetryableEpisodeError("Glancing impulse missed completely")
    return result


def run_near_miss(
    recorder: Any,
    config: dict[str, Any],
    item: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, Any]:
    peak = float(rng.uniform(0.20, 0.48))
    offset = float(np.interp(peak, [0.20, 0.48], [0.11, 0.16]))
    direction_info = choose_direction(
        recorder,
        rng,
        config,
        requested_bin=int(item["family_repetition"] * 3),
        offset_m=offset,
        travel_m=0.18,
    )
    direction = np.asarray(direction_info["direction_xy"], dtype=np.float64)
    lateral_offset = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.085, 0.105))
    approach = approach_box(recorder, direction, offset, lateral_offset, config, rng, "near_miss")
    box_before = current_box(recorder)
    for local_step in range(int(rng.integers(10, 17))):
        amplitude = 0.5 * peak if local_step == 0 else peak
        pulse_step(recorder, direction, amplitude, approach["line_xy_m"], "near_miss_thrust")
    pulse_step(recorder, direction, 0.0, approach["line_xy_m"], "near_miss_brake")
    recorder.hold(18, gripper=1.0, phase="near_miss_observe")
    lift_clear(recorder, config, rng, "near_miss_lift")
    displacement = float(np.linalg.norm(current_box(recorder)[:2] - box_before[:2]))
    if displacement > float(config["quality"]["near_miss_max_displacement_m"]):
        raise RetryableEpisodeError(f"Near miss accidentally moved box {displacement:.4f}m")
    return {
        **direction_info,
        "peak_action": peak,
        "offset_m": offset,
        "lateral_offset_m": lateral_offset,
        "box_displacement_m": displacement,
        "intended_failure": True,
        "approach": approach,
    }


def run_family(
    recorder: Any,
    config: dict[str, Any],
    item: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, Any]:
    family = str(item["family"])
    recorder.hold(5, gripper=1.0, phase="initial_observation")
    if family in config["action_bins"]:
        return run_single_impulse(recorder, config, item, rng)
    if family == "multi_impulse_play":
        return run_multi_impulse_play(recorder, config, item, rng)
    if family == "position_push":
        return follow_profiled_path(recorder, config, item, rng, profiled=False)
    if family == "profiled_push":
        return follow_profiled_path(recorder, config, item, rng, profiled=True)
    if family == "glancing_impulse":
        return run_glancing_impulse(recorder, config, item, rng)
    if family == "near_miss":
        return run_near_miss(recorder, config, item, rng)
    raise KeyError(family)


def episode_metrics(recorder: Any) -> dict[str, Any]:
    metrics = rich.extended_summary(recorder)
    box_speeds = [float(np.linalg.norm(np.asarray(row["box_qvel_tp1"][:2]))) for row in recorder.rows]
    actions = np.asarray([row["action_env"] for row in recorder.rows], dtype=np.float64)
    metrics.update(
        {
            "max_box_planar_speed_mps": max(box_speeds, default=0.0),
            "max_abs_translation_action": float(np.max(np.abs(actions[:, :3]))) if len(actions) else 0.0,
            "max_abs_rotation_action": float(np.max(np.abs(actions[:, 3:6]))) if len(actions) else 0.0,
        }
    )
    return metrics


def open_dataset(output: Path, repo_id: str, overwrite: bool) -> tuple[Any, bool]:
    if output.exists() and overwrite:
        shutil.rmtree(output)
    if output.exists() and not (output / "meta/tasks.jsonl").exists():
        data_files = list((output / "data").glob("**/*.parquet")) if (output / "data").exists() else []
        if data_files:
            raise RuntimeError(
                f"Dataset has parquet data but no meta/tasks.jsonl; refusing to delete: {output}"
            )
        shutil.rmtree(output)
    base.patch_lerobot_video_crf(demo.VIDEO_CRF)
    if output.exists():
        from fastwam.datasets.lerobot.lerobot.lerobot_dataset import LeRobotDataset

        dataset = LeRobotDataset(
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
    output = args.output.resolve() if args.output is not None else resolve_path(config["output"]).resolve()

    demo.CAMERA_RESOLUTION = int(config["scene"]["camera_resolution"])
    demo.FPS = int(config["scene"]["fps"])
    demo.VIDEO_CRF = int(config["scene"]["video_crf"])
    demo.CONTROLLER_SCALE = float(config["scene"]["controller_scale"])
    demo.CONTACT_Z = float(config["scene"]["contact_z_m"])

    plan = build_plan(config)
    dataset, resumed = open_dataset(output, str(config["repo_id"]), args.overwrite)
    existing = int(dataset.num_episodes)
    if existing > len(plan):
        raise RuntimeError(f"Dataset has {existing} episodes but plan only has {len(plan)}")

    bddl_file = demo.write_geometry_bddl(
        repo_root=REPO_ROOT,
        bddl_dir=output / "bddl",
        geometry_id="push_box_play_3friction_300eps_hidden_2026-07-20_hai-machine",
        init_xy=demo.INIT_XY,
        target_xy=demo.TARGET_XY,
        init_half_size=0.002,
        target_radius=0.025,
        target_rgba=(0.0, 0.8, 0.2, 0.0),
    )
    cases: dict[str, Any] = {}
    for mu in config["frictions"]:
        demo.FRICTION_MU = float(mu)
        cases[mu_tag(float(mu))] = demo.build_demo_case(bddl_file)

    state_path = output / "collection_state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        episode_rows = list(state.get("episodes", []))
    else:
        episode_rows = []
    if len(episode_rows) > existing:
        episode_rows = episode_rows[:existing]
    while len(episode_rows) < existing:
        static = plan[len(episode_rows)]
        episode_rows.append(
            {
                "episode_index": len(episode_rows),
                **static,
                "recovered_without_runtime_metadata": True,
            }
        )

    created_at = state.get("created_at", dt.datetime.now().isoformat()) if state_path.exists() else dt.datetime.now().isoformat()
    state = {
        "created_at": created_at,
        "updated_at": dt.datetime.now().isoformat(),
        "dataset_type": config["name"],
        "output": str(output),
        "expected_episodes": len(plan),
        "existing_episodes_at_start": existing,
        "resumed": resumed,
        "config": config,
        "episodes": episode_rows,
    }

    def autosave() -> None:
        state["updated_at"] = dt.datetime.now().isoformat()
        write_json_atomic(state_path, state)
        metadata = {
            "dataset_type": config["name"],
            "purpose": "action-conditioned world-model training with overlapping actions across low, medium, and high friction",
            "episode_count_expected": len(plan),
            "frictions": config["frictions"],
            "episodes_per_friction": config["episodes_per_friction"],
            "target_visible": False,
            "controller": "OSC_POSE",
            "action_semantics": config["data"]["action_semantics"],
            "alignment": config["data"]["alignment"],
            "physics_collision_policy": config["scene"]["physics_collision_policy"],
            "event_trigger_policy": "contact/motion only schedules action braking; collision is never disabled",
            "config": config,
            "episodes": episode_rows,
        }
        base.write_dataset_metadata(output, base.to_jsonable(metadata), base.to_jsonable(episode_rows))

    autosave()
    stop_index = len(plan)
    if args.max_episodes is not None:
        stop_index = min(stop_index, existing + int(args.max_episodes))

    for collection_index in range(existing, stop_index):
        item = plan[collection_index]
        family = str(item["family"])
        mu = float(item["friction_mu"])
        attempt = 0
        while True:
            attempt_seed = int(item["parameter_seed"]) + attempt * 10_000_019
            sim_seed = int(attempt_seed % (2**32 - 1))
            rng = np.random.default_rng(attempt_seed)
            source.TASK_PROMPT = TASK_PROMPTS[family]
            env = demo.LiberoPushBoxEnv(
                cases[mu_tag(mu)],
                repo_root=REPO_ROOT,
                seed=sim_seed,
            )
            try:
                recorder = source.LeRobotEpisodeRecorder(env=env, dataset=dataset)
                parameters = run_family(recorder, config, item, rng)
                if len(recorder.rows) > int(config["planner"]["maximum_episode_frames"]):
                    raise RetryableEpisodeError(f"Episode too long: {len(recorder.rows)} frames")
                recorder.add_terminal_observation()
                metrics = episode_metrics(recorder)
                if metrics["max_abs_rotation_action"] > 1e-8:
                    raise RetryableEpisodeError("Push-only dataset produced a nonzero rotation action")
                episode_index = int(dataset.meta.total_episodes)
                dataset.save_episode()
                break
            except (RetryableEpisodeError, ValueError) as error:
                dataset.clear_episode_buffer()
                attempt += 1
                print(
                    f"[retry] index={collection_index:03d} mu={mu:.3f} family={family} "
                    f"attempt={attempt} next_seed={int(item['parameter_seed']) + attempt * 10_000_019} "
                    f"reason={error}",
                    flush=True,
                )
            finally:
                env.close()

        row = {
            "episode_index": episode_index,
            **item,
            "accepted_attempt": attempt,
            "accepted_seed": attempt_seed,
            "accepted_sim_seed_uint32": sim_seed,
            "language_instructions": TASK_PROMPTS[family],
            "target_visible": False,
            "parameters": parameters,
            "metrics": metrics,
        }
        episode_rows.append(row)
        print(
            f"[{collection_index + 1:03d}/{len(plan):03d}] ep={episode_index:03d} "
            f"mu={mu:.3f} family={family} frames={metrics['frames_in_lerobot_episode']} "
            f"box={metrics['final_box_displacement_m'] * 100.0:.1f}cm "
            f"v_box={metrics['max_box_planar_speed_mps']:.2f}m/s "
            f"contact={metrics['robot_box_contact_steps']} retry={attempt}",
            flush=True,
        )
        autosave()

    completed = len(episode_rows) == len(plan)
    summary = {
        "completed_at": dt.datetime.now().isoformat() if completed else None,
        "episode_count": len(episode_rows),
        "expected_episode_count": len(plan),
        "completed": completed,
        "count_by_friction": dict(Counter(f"{row['friction_mu']:.3f}" for row in episode_rows)),
        "count_by_family": dict(Counter(row["family"] for row in episode_rows)),
        "total_lerobot_frames": int(sum(row.get("metrics", {}).get("frames_in_lerobot_episode", 0) for row in episode_rows)),
        "episodes_retried": int(sum(int(row.get("accepted_attempt", 0)) > 0 for row in episode_rows)),
        "output": str(output),
    }
    write_json_atomic(output / "collection_summary.json", summary)
    autosave()
    print(json.dumps(base.to_jsonable(summary), indent=2), flush=True)


if __name__ == "__main__":
    main()
