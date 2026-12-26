#!/usr/bin/env python3
"""Compare velocity decay on common moving windows without time warping."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


REPO = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = REPO / "outputs/pushbox/gravity_equivalence_low_high_20pairs_2026-11-06_hai-machine"
DT = 0.05


def stats(values: list[float | None]) -> dict:
    values = [float(value) for value in values if value is not None and np.isfinite(value)]
    if not values:
        return {"count": 0, "mean": None, "median": None, "max": None}
    return {"count": len(values), "mean": float(np.mean(values)), "median": float(np.median(values)), "max": float(np.max(values))}


def prepare(sequence: list[dict], initial_x: float, initial_v: float, end: int | None, release_frame: int) -> dict:
    if release_frame:
        start = release_frame - 1
        x = np.asarray([row["box_xyz"][0] for row in sequence[start:]], dtype=float)
        raw_v = np.asarray([row["box_velocity"][0] for row in sequence[start:]], dtype=float)
        time = np.arange(len(x)) * DT
        valid_count = max(1, (end if end is not None else len(sequence)) - start)
    else:
        x = np.r_[initial_x, [row["box_xyz"][0] for row in sequence]]
        raw_v = np.r_[initial_v, [row["box_velocity"][0] for row in sequence]]
        time = np.arange(len(x)) * DT
        valid_count = 1 + (end if end is not None else len(sequence))
    x, raw_v, time = x[:valid_count], raw_v[:valid_count], time[:valid_count]
    interval_v = np.diff(x) / DT
    mid_time = (time[:-1] + time[1:]) * 0.5
    return {"x": x, "raw_v": raw_v, "time": time, "interval_v": interval_v, "mid_time": mid_time, "v0": float(raw_v[0]), "table_censored": end is not None}


def first_crossing(time: np.ndarray, velocity: np.ndarray, target: float) -> float | None:
    positions = np.flatnonzero(velocity <= target)
    if not len(positions):
        return None
    index = int(positions[0])
    if index == 0:
        return float(time[0])
    left, right = float(velocity[index - 1]), float(velocity[index])
    if right == left:
        return float(time[index])
    fraction = (left - target) / (left - right)
    return float(time[index - 1] + fraction * (time[index] - time[index - 1]))


def stop_time(data: dict) -> float | None:
    v = np.abs(data["interval_v"])
    for index in range(len(v) - 2):
        if np.all(v[index:index + 3] < 0.005):
            return float(data["time"][index + 1])
    return None


def decay_fit(data: dict, count: int, known_drag: float) -> dict:
    t = data["mid_time"][:count]
    v = data["interval_v"][:count]
    selected = (v > max(0.02, 0.2 * data["v0"]))
    if np.count_nonzero(selected) < 4:
        return {"sample_count": int(np.count_nonzero(selected)), "reason": "Too few moving samples at 20 Hz for a decay-shape fit"}
    t, v = t[selected], v[selected]
    design = np.column_stack([np.ones(len(t)), t])
    intercept, slope = np.linalg.lstsq(design, v, rcond=None)[0]
    predicted = intercept + slope * t
    residual = v - predicted
    variance = float(np.sum((v - v.mean()) ** 2))
    interval_start, interval_end = t - DT * 0.5, t + DT * 0.5
    exposure = (np.exp(-known_drag * interval_start) - np.exp(-known_drag * interval_end)) / (known_drag * DT)
    force_basis = (exposure - 1.0) / known_drag
    a_fit = float(np.dot(force_basis, v - data["v0"] * exposure) / np.dot(force_basis, force_basis))
    return {"sample_count": len(t), "window_start_s": float(t[0]), "window_end_s": float(t[-1]), "linear_deceleration_mps2": float(-slope), "linear_shape_r2": 1.0 - float(np.dot(residual, residual)) / variance if variance > 0 else None, "linear_shape_velocity_rmse_mps": float(np.sqrt(np.mean(residual ** 2))), "known_drag_coulomb_acceleration_fit_mps2": a_fit}


def compare(left: dict, right: dict, drag: float) -> dict:
    count = min(len(left["interval_v"]), len(right["interval_v"]))
    vt, vf = left["interval_v"][:count], right["interval_v"][:count]
    reference_v0 = 0.5 * (left["v0"] + right["v0"])
    active = np.maximum(vt, vf) > max(0.01, 0.05 * reference_v0)
    if not np.any(active):
        raise RuntimeError("No common moving samples")
    active_indices = np.flatnonzero(active)
    last = int(active_indices[-1]) + 1
    interval_error = vt[active] - vf[active]
    raw_count = min(len(left["raw_v"]), len(right["raw_v"]), last + 1)
    raw_t, raw_f = left["raw_v"][:raw_count], right["raw_v"][:raw_count]
    raw_active = np.maximum(raw_t, raw_f) > max(0.01, 0.05 * reference_v0)
    raw_error = raw_t[raw_active] - raw_f[raw_active]
    denominator = float(np.sum((vf[active] - np.mean(vf[active])) ** 2))
    stop_left, stop_right = stop_time(left), stop_time(right)
    half_left = first_crossing(np.r_[0.0, left["mid_time"]], np.r_[left["v0"], left["interval_v"]], 0.5 * left["v0"])
    half_right = first_crossing(np.r_[0.0, right["mid_time"]], np.r_[right["v0"], right["interval_v"]], 0.5 * right["v0"])
    fit_left, fit_right = decay_fit(left, count, drag), decay_fit(right, count, drag)
    slope_error = None
    if "linear_deceleration_mps2" in fit_left and "linear_deceleration_mps2" in fit_right:
        slope_error = 100 * abs(fit_left["linear_deceleration_mps2"] - fit_right["linear_deceleration_mps2"]) / max(abs(fit_right["linear_deceleration_mps2"]), 1e-12)
    return {"common_on_table_interval_count": count, "moving_interval_count": int(active.sum()), "moving_window_duration_s": float(last * DT), "interval_velocity_rmse_mps": float(np.sqrt(np.mean(interval_error ** 2))), "interval_velocity_max_abs_error_mps": float(np.max(np.abs(interval_error))), "interval_velocity_relative_rmse_percent_v0": float(100 * np.sqrt(np.mean(interval_error ** 2)) / reference_v0), "interval_velocity_agreement_r2": 1.0 - float(np.sum(interval_error ** 2)) / denominator if denominator > 0 else None, "instantaneous_velocity_rmse_mps_moving_only": float(np.sqrt(np.mean(raw_error ** 2))), "instantaneous_velocity_max_abs_error_mps_moving_only": float(np.max(np.abs(raw_error))), "stop_time_tilt_s": stop_left, "stop_time_flat_s": stop_right, "stop_time_absolute_difference_ms": 1000 * abs(stop_left - stop_right) if stop_left is not None and stop_right is not None else None, "half_velocity_time_tilt_s": half_left, "half_velocity_time_flat_s": half_right, "half_velocity_time_absolute_difference_ms": 1000 * abs(half_left - half_right) if half_left is not None and half_right is not None else None, "linear_deceleration_relative_difference_percent": slope_error, "decay_fit_tilt": fit_left, "decay_fit_flat": fit_right}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    root = args.root.resolve()
    output = root / "velocity_decay_analysis"
    output.mkdir(parents=True, exist_ok=True)
    batch = json.loads((root / "batch_config.json").read_text())
    children = json.loads((root / "collection_complete.json").read_text())["children"]
    reference = REPO / batch["shared_action_reference_root"]
    rows, cache = [], {}
    for child in children:
        directory = Path(child["root"])
        comparisons = json.loads((directory / "comparisons.json").read_text())
        initial_x = float(json.loads((directory / "canonical_state.json").read_text())["object_qpos"][0])
        for comparison in comparisons:
            action_id = int(comparison["action_id"])
            template = json.loads((reference / f"action_{action_id:02d}_template.json").read_text())
            prepared = {}
            drag = None
            for kind, key in (("push", "push_pair"), ("free_slide", "matched_velocity_free_slide_pair")):
                pair = comparison[key]
                data = []
                for item in pair:
                    sequence = json.loads((directory / "diagnostics" / f"{kind}_{int(item['episode_index']):03d}.json").read_text())
                    data.append(prepare(sequence, initial_x, float(template["release_vx_mps"]), item["metrics"]["left_safe_table_frame"], int(item["release_frame"])))
                    drag = float(item["linear_dof_damping"]) / float(item["mass_kg"])
                prepared[kind] = data
            row = {"sample_id": len(rows), "base_mu": float(child["base_friction_mu"]), "theta_deg": comparison["theta_deg"], "effective_mu": comparison["equivalent_mu"], "A": comparison["A"], "action_id": action_id, "drag_rate_per_s": drag, "coulomb_deceleration_theory_mps2": 9.81 * float(comparison["equivalent_mu"]), "same_action_after_release": compare(*prepared["push"], drag), "matched_initial_velocity": compare(*prepared["free_slide"], drag)}
            rows.append(row)
            cache[(row["base_mu"], row["A"], row["theta_deg"])] = prepared

    def aggregate(selected: list[dict], kind: str) -> dict:
        keys = ("interval_velocity_rmse_mps", "interval_velocity_max_abs_error_mps", "interval_velocity_relative_rmse_percent_v0", "instantaneous_velocity_rmse_mps_moving_only", "instantaneous_velocity_max_abs_error_mps_moving_only", "stop_time_absolute_difference_ms", "half_velocity_time_absolute_difference_ms", "linear_deceleration_relative_difference_percent")
        result = {key: stats([row[kind][key] for row in selected]) for key in keys}
        r2 = [row[kind]["interval_velocity_agreement_r2"] for row in selected if row[kind]["interval_velocity_agreement_r2"] is not None]
        result["interval_velocity_agreement_r2_min"] = min(r2) if r2 else None
        shape = [row[kind][key]["linear_shape_r2"] for row in selected for key in ("decay_fit_tilt", "decay_fit_flat") if row[kind][key].get("linear_shape_r2") is not None]
        result["linear_decay_shape_fit_count"] = len(shape)
        result["linear_decay_shape_r2_min"] = min(shape) if shape else None
        return result

    summary = {"pair_count": len(rows), "sampling_rate_hz": 20, "velocity_definitions": {"instantaneous": "MuJoCo qvel sampled at the end of each control interval", "interval": "True simulator position difference divided by 0.05 s; no image estimation or smoothing"}, "moving_window": "Union of both moving signals above max(0.01 m/s, 5% initial speed); common on-table window only; static tails excluded", "time_alignment": "Physical release time only; no fitted shifts or time warping", "stop_definition": "Three consecutive 50 ms intervals with speed below 0.005 m/s; stop times are resolved at 50 ms", "known_drag_rate_per_s": rows[0]["drag_rate_per_s"], "same_action_after_release": aggregate(rows, "same_action_after_release"), "matched_initial_velocity": aggregate(rows, "matched_initial_velocity"), "by_base_mu": {str(mu): {kind: aggregate([row for row in rows if row["base_mu"] == mu], kind) for kind in ("same_action_after_release", "matched_initial_velocity")} for mu in batch["base_frictions"]}, "rows": rows}
    (output / "report.json").write_text(json.dumps(summary, indent=2))
    flat_rows = []
    for row in rows:
        value = {key: row[key] for key in ("sample_id", "base_mu", "theta_deg", "effective_mu", "A", "drag_rate_per_s", "coulomb_deceleration_theory_mps2")}
        for kind in ("same_action_after_release", "matched_initial_velocity"):
            value.update({f"{kind}.{key}": item for key, item in row[kind].items() if not isinstance(item, dict)})
        flat_rows.append(value)
    with (output / "velocity_decay_20pairs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat_rows[0]))
        writer.writeheader()
        writer.writerows(flat_rows)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    colors = ["#146C94", "#3B8D66", "#777777", "#D77A24", "#BE3A43"]
    for kind in ("push", "free_slide"):
        fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
        for i, mu in enumerate(batch["base_frictions"]):
            for j, amplitude in enumerate((0.17, 0.32)):
                axis = axes[i, j]
                selected = sorted([row for row in rows if row["base_mu"] == mu and row["A"] == amplitude], key=lambda row: row["theta_deg"])
                handles = []
                for color, row in zip(colors, selected):
                    data = cache[(mu, amplitude, row["theta_deg"])][kind]
                    count = min(len(item["interval_v"]) for item in data)
                    moving = np.maximum(data[0]["interval_v"][:count], data[1]["interval_v"][:count]) > 0.005
                    last = min(count, int(np.flatnonzero(moving)[-1]) + 4) if np.any(moving) else count
                    for condition, item in enumerate(data):
                        axis.plot(np.r_[0, item["mid_time"][:last]], np.r_[item["v0"], item["interval_v"][:last]], color=color, linestyle="-" if condition == 0 else "--", linewidth=1.8, alpha=0.9)
                    handles.append(Line2D([0], [0], color=color, label=f"theta={row['theta_deg']:+.3f} deg; mu_eff={row['effective_mu']:.4f}"))
                axis.set_title(f"Base mu={mu:.2f}, A={amplitude:.2f}")
                axis.set_xlabel("Time after release (s)")
                axis.set_ylabel("50 ms average forward velocity (m/s)")
                axis.set_ylim(bottom=-0.015)
                axis.grid(alpha=0.2)
                axis.legend(handles=handles, fontsize=7, loc="upper right")
        label = "Same commanded push" if kind == "push" else "Matched release speed"
        fig.suptitle(label + ": solid = tilted gravity, dashed = flat equivalent friction\nCommon on-table windows; no time warping", fontsize=13)
        fig.savefig(output / f"{kind}_velocity_decay_overlay.png", dpi=180)
        plt.close(fig)
    print(json.dumps({key: value for key, value in summary.items() if key not in ("rows", "by_base_mu")}, indent=2))


if __name__ == "__main__":
    main()
