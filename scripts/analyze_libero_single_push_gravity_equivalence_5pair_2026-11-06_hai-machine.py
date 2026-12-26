#!/usr/bin/env python3
"""Report paired finite-table rollouts without treating table exit as a stop."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import av
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


REPO = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = REPO / "outputs/pushbox/gravity_tilt_equivalent_friction_5pair_mu008_2026-11-06_hai-machine"


def records(root: Path, kind: str, index: int) -> list[dict]:
    return json.loads((root / "diagnostics" / f"{kind}_{index:03d}.json").read_text())


def pair_errors(left: list[dict], right: list[dict], left_end: int | None, right_end: int | None, start: int) -> dict:
    end = min(left_end or len(left), right_end or len(right), len(left), len(right))
    xyz_l = np.asarray([row["box_xyz"] for row in left])
    xyz_r = np.asarray([row["box_xyz"] for row in right])
    vx_l = np.asarray([row["box_velocity"][0] for row in left])
    vx_r = np.asarray([row["box_velocity"][0] for row in right])
    delta = xyz_l[:end, 0] - xyz_r[:end, 0]
    valid = slice(min(start, end - 1), end)
    return {"common_safe_frame_count": end, "maximum_abs_x_difference_mm": float(np.max(np.abs(delta[valid])) * 1000), "velocity_rmse_mps": float(np.sqrt(np.mean((vx_l[valid] - vx_r[valid]) ** 2))), "all_positions_bitwise_equal": bool(np.array_equal(xyz_l[:end], xyz_r[:end]))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    root = args.root.resolve()
    summary = json.loads((root / "summary.json").read_text())
    settings = json.loads((root / "config_used.json").read_text())
    rest = json.loads((root / "rest_episodes.json").read_text())
    fps = float(settings["fps"])
    rows = []
    cached = {}
    first_hashes = []
    for comparison in summary["comparisons"]:
        left, right = comparison["push_pair"]
        free_left, free_right = comparison["matched_velocity_free_slide_pair"]
        primary = [records(root, "push", row["episode_index"]) for row in (left, right)]
        free = [records(root, "free_slide", row["episode_index"]) for row in (free_left, free_right)]
        primary_error = pair_errors(*primary, left["metrics"]["left_safe_table_frame"], right["metrics"]["left_safe_table_frame"], int(left["release_frame"]))
        free_error = pair_errors(*free, free_left["metrics"]["left_safe_table_frame"], free_right["metrics"]["left_safe_table_frame"], 0)
        row = {"group_id": comparison["group_id"], "theta_deg": comparison["theta_deg"], "mu_effective": comparison["equivalent_mu"], "action_id": comparison["action_id"], "A": comparison["A"], "tilt_distance_cm": 100 * left["metrics"]["safe_table_forward_displacement_m"], "flat_distance_cm": 100 * right["metrics"]["safe_table_forward_displacement_m"], "distance_difference_cm": 100 * (left["metrics"]["safe_table_forward_displacement_m"] - right["metrics"]["safe_table_forward_displacement_m"]), "both_pushes_stopped_on_table": all(row["metrics"]["left_safe_table_frame"] is None and row["metrics"]["final_speed_mps"] < 0.001 for row in (left, right)), "tilt_release_vx_mps": left["metrics"]["release_vx_mps"], "flat_release_vx_mps": right["metrics"]["release_vx_mps"], "tilt_fit_mu": left["metrics"]["fitted_mu_effective_mean"], "flat_fit_mu": right["metrics"]["fitted_mu_effective_mean"], "matched_free_tilt_distance_cm": 100 * free_left["metrics"]["safe_table_forward_displacement_m"], "matched_free_flat_distance_cm": 100 * free_right["metrics"]["safe_table_forward_displacement_m"], "matched_free_distance_difference_mm": 1000 * (free_left["metrics"]["safe_table_forward_displacement_m"] - free_right["metrics"]["safe_table_forward_displacement_m"]), "push_common_window_max_x_error_mm": primary_error["maximum_abs_x_difference_mm"], "matched_free_common_window_max_x_error_mm": free_error["maximum_abs_x_difference_mm"], "matched_free_velocity_rmse_mps": free_error["velocity_rmse_mps"], "zero_angle_positions_bitwise_equal": primary_error["all_positions_bitwise_equal"] if abs(comparison["theta_deg"]) < 1e-12 else None, "video": comparison["comparison_video"]}
        rows.append(row)
        cached[(row["group_id"], row["action_id"])] = (primary, free, comparison)
        with av.open(comparison["comparison_video"]) as container:
            image = next(container.decode(video=0)).to_ndarray(format="rgb24")
            first_hashes.append(hashlib.sha256(image.tobytes()).hexdigest())

    with (root / "comparison_table.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {"base_friction_mu": settings["base_friction_mu"], "maximum_static_xy_drift_mm": 1000 * max(row["metrics"]["maximum_xy_displacement_m"] for row in rest), "maximum_static_final_second_speed_mmps": 1000 * max(row["metrics"]["maximum_final_second_speed_mps"] for row in rest), "all_pushes_stopped_on_table": all(row["both_pushes_stopped_on_table"] for row in rows), "maximum_push_distance_difference_mm": max(abs(row["distance_difference_cm"]) * 10 for row in rows), "maximum_matched_free_distance_difference_mm": max(abs(row["matched_free_distance_difference_mm"]) for row in rows), "maximum_matched_free_trajectory_difference_mm": max(row["matched_free_common_window_max_x_error_mm"] for row in rows), "comparison_video_first_frame_unique_hash_count": len(set(first_hashes)), "rows": rows}
    if len(set(first_hashes)) != 1:
        raise RuntimeError("Comparison video first frames differ")
    (root / "analysis_report.json").write_text(json.dumps(result, indent=2))

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
    colors = ["#146C94", "#3B8D66", "#777777", "#D77A24", "#BE3A43"]
    for column, action in enumerate(settings["actions"]):
        for group in range(5):
            primary, free, comparison = cached[(group, int(action["action_id"]))]
            for condition_index, sequence in enumerate(primary):
                metadata = comparison["push_pair"][condition_index]
                begin = max(0, int(metadata["release_frame"]) - 1)
                end = min(metadata["metrics"]["left_safe_table_frame"] or len(sequence), begin + int(3.5 * fps))
                t = (np.arange(begin, end) - begin) / fps
                vx = [row["box_velocity"][0] for row in sequence[begin:end]]
                axes[0, column].plot(t, vx, color=colors[group], linestyle="-" if condition_index == 0 else "--", linewidth=1.6, alpha=0.9)
            free_pair = comparison["matched_velocity_free_slide_pair"]
            end = min(*(row["metrics"]["left_safe_table_frame"] or len(sequence) for row, sequence in zip(free_pair, free)), int(3.5 * fps))
            difference = 1000 * (np.asarray([row["box_xyz"][0] for row in free[0][:end]]) - np.asarray([row["box_xyz"][0] for row in free[1][:end]]))
            axes[1, column].plot(np.arange(end) / fps, difference, color=colors[group], label=f"theta={comparison['theta_deg']:+.3f} deg, mu_eff={comparison['equivalent_mu']:.4f}")
        axes[0, column].set_title(f"Fixed push action A={action['A']:.2f}: release and coast")
        axes[0, column].set_xlabel("Time after release (s)")
        axes[0, column].set_ylabel("Object forward velocity (m/s)")
        axes[0, column].legend(handles=[Line2D([0], [0], color="black", linestyle="-", label="Tilted gravity"), Line2D([0], [0], color="black", linestyle="--", label="Flat equivalent friction")], loc="upper right", fontsize=8)
        axes[1, column].set_title("Matched initial velocity: remaining trajectory difference")
        axes[1, column].set_xlabel("Free sliding time (s)")
        axes[1, column].set_ylabel("Tilt minus flat x (mm)")
        axes[1, column].axhline(0, color="#999999", linewidth=0.6)
        axes[1, column].legend(fontsize=7, loc="best")
        for axis in axes[:, column]:
            axis.grid(alpha=0.2)
    fig.savefig(root / "gravity_equivalence_velocity_and_residuals.png", dpi=180)
    plt.close(fig)
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}, indent=2))
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
