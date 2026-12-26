#!/usr/bin/env python3
"""Aggregate gravity comparisons with explicit finite-table censoring."""
from __future__ import annotations

import argparse
from collections import defaultdict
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
import pyarrow.parquet as pq


REPO = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = REPO / "outputs/pushbox/gravity_equivalence_low_high_20pairs_2026-11-06_hai-machine"


def statistics(values: list[float]) -> dict:
    array = np.asarray(values, dtype=float)
    return {"count": len(values), "mean": float(np.mean(array)) if len(array) else None, "median": float(np.median(array)) if len(array) else None, "max": float(np.max(array)) if len(array) else None}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    root = args.root.resolve()
    complete = json.loads((root / "collection_complete.json").read_text())
    batch = json.loads((root / "batch_config.json").read_text())
    references = REPO / batch["shared_action_reference_root"]
    rows, rest_rows = [], []
    raw_first_hashes = defaultdict(set)
    state_hashes, model_hashes, video_first_hashes = set(), set(), set()
    stored_actions = defaultdict(list)

    for child in complete["children"]:
        directory = Path(child["root"])
        mu = float(child["base_friction_mu"])
        report = json.loads((directory / "analysis_report.json").read_text())
        collection = json.loads((directory / "summary.json").read_text())
        rest_rows.extend(json.loads((directory / "rest_episodes.json").read_text()))
        for row, comparison in zip(report["rows"], collection["comparisons"]):
            paired = comparison["push_pair"]
            censored = any(item["metrics"]["left_safe_table_frame"] is not None for item in paired)
            output = {
                "sample_id": len(rows),
                "base_friction_mu": mu,
                "group_id": row["group_id"],
                "theta_deg": row["theta_deg"],
                "tan_theta_over_base_mu": float(np.tan(np.deg2rad(row["theta_deg"])) / mu),
                "equivalent_mu": row["mu_effective"],
                "equivalent_mu_change_percent": 100.0 * (row["mu_effective"] / mu - 1.0),
                "action_id": row["action_id"], "A": row["A"],
                "censored_at_table_edge": censored,
                "both_pushes_stopped_on_table": row["both_pushes_stopped_on_table"],
                "stopping_distance_tilt_cm": row["tilt_distance_cm"] if row["both_pushes_stopped_on_table"] else None,
                "stopping_distance_flat_cm": row["flat_distance_cm"] if row["both_pushes_stopped_on_table"] else None,
                "absolute_stopping_distance_difference_cm": abs(row["distance_difference_cm"]) if row["both_pushes_stopped_on_table"] else None,
                "common_on_table_window_max_x_difference_cm": row["push_common_window_max_x_error_mm"] / 10.0,
                "tilt_release_vx_mps": row["tilt_release_vx_mps"],
                "flat_release_vx_mps": row["flat_release_vx_mps"],
                "absolute_release_speed_difference_mps": abs(row["tilt_release_vx_mps"] - row["flat_release_vx_mps"]),
                "matched_velocity_free_window_max_x_difference_mm": row["matched_free_common_window_max_x_error_mm"],
                "matched_velocity_free_velocity_rmse_mps": row["matched_free_velocity_rmse_mps"],
                "video": row["video"],
            }
            rows.append(output)
            with av.open(row["video"]) as container:
                rgb = next(container.decode(video=0)).to_ndarray(format="rgb24")
                video_first_hashes.add(hashlib.sha256(rgb.tobytes()).hexdigest())
        for row in json.loads((directory / "push_episodes.json").read_text()):
            check = row["first_frame_check"]
            for camera, value in check["raw_first_frame_hashes"].items():
                raw_first_hashes[camera].add(value)
            state_hashes.add(check["observation_state_sha256"])
            model_hashes.add(check["model_geometry_and_mass_sha256"])
            index = int(row["episode_index"])
            values = np.asarray(pq.read_table(directory / "push_lerobot/data/chunk-000" / f"episode_{index:06d}.parquet", columns=["action"])["action"].to_pylist(), dtype=np.float32)
            stored_actions[int(row["action_id"])].append(values)

    if len(rows) != 20:
        raise RuntimeError(f"Expected twenty comparisons, got {len(rows)}")
    if not all(row["equivalent_mu"] > 0 and abs(row["tan_theta_over_base_mu"]) <= 0.80000001 for row in rows):
        raise RuntimeError("Static bound or positive effective-friction requirement violated")
    if len(state_hashes) != 1 or len(model_hashes) != 1 or len(video_first_hashes) != 1 or any(len(values) != 1 for values in raw_first_hashes.values()):
        raise RuntimeError("Initial state, geometry, or first-frame mismatch across baseline frictions")
    action_verification = {}
    for action_id, arrays in sorted(stored_actions.items()):
        expected = np.load(references / f"action_{action_id:02d}_commands.npy", allow_pickle=False).astype(np.float32)
        expected[:, -1] = (1.0 - expected[:, -1]) / 2.0
        same = all(np.array_equal(expected, array) for array in arrays)
        if not same:
            raise RuntimeError(f"Recorded actions changed for action_id={action_id}")
        action_verification[str(action_id)] = {"episode_count": len(arrays), "shape": list(expected.shape), "all_values_bitwise_match_previous_mu008_controls": same}

    def summarize(subset: list[dict]) -> dict:
        stopped = [row for row in subset if row["both_pushes_stopped_on_table"]]
        return {
            "paired_examples": len(subset),
            "complete_stop_pairs": len(stopped),
            "table_edge_censored_pairs": sum(row["censored_at_table_edge"] for row in subset),
            "equivalent_mu_min": min(row["equivalent_mu"] for row in subset),
            "equivalent_mu_max": max(row["equivalent_mu"] for row in subset),
            "common_window_max_x_difference_cm": statistics([row["common_on_table_window_max_x_difference_cm"] for row in subset]),
            "complete_stop_absolute_distance_error_cm": statistics([row["absolute_stopping_distance_difference_cm"] for row in stopped]),
            "absolute_release_speed_difference_mps": statistics([row["absolute_release_speed_difference_mps"] for row in subset]),
            "matched_velocity_free_max_x_difference_mm": statistics([row["matched_velocity_free_window_max_x_difference_mm"] for row in subset]),
            "matched_velocity_free_velocity_rmse_mps": statistics([row["matched_velocity_free_velocity_rmse_mps"] for row in subset]),
        }

    summary = {
        "paired_example_count": len(rows), "push_rollout_count": sum(len(items) for items in stored_actions.values()),
        "static_test_count": len(rest_rows), "all_static_tests_pass": all(row["metrics"]["static_pass"] for row in rest_rows),
        "static_test_duration_s": float(batch["recorded_rest_frames"]) / 20,
        "maximum_static_xy_drift_mm": max(row["metrics"]["maximum_xy_displacement_m"] for row in rest_rows) * 1000,
        "maximum_static_final_second_speed_mmps": max(row["metrics"]["maximum_final_second_speed_mps"] for row in rest_rows) * 1000,
        "all_effective_frictions_positive": True,
        "all_raw_and_comparison_first_frames_identical_across_baselines": True,
        "all_initial_proprioception_and_model_geometry_hashes_identical": True,
        "action_verification": action_verification,
        "overall": summarize(rows),
        "by_base_friction": {str(mu): summarize([row for row in rows if row["base_friction_mu"] == mu]) for mu in batch["base_frictions"]},
        "statistics_policy": batch["statistics_policy"],
        "rows": rows,
    }
    (root / "statistics.json").write_text(json.dumps(summary, indent=2))
    with (root / "comparison_20pairs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    colors = {0.17: "#146C94", 0.32: "#D77A24"}
    markers = {0.02: "o", 0.15: "s"}
    for row in rows:
        color = colors[row["A"]]
        axes[0].scatter(row["equivalent_mu"], row["common_on_table_window_max_x_difference_cm"], marker=markers[row["base_friction_mu"]], edgecolors=color, facecolors="none" if row["censored_at_table_edge"] else color, s=65, linewidths=1.5)
        axes[1].scatter(row["equivalent_mu"], row["matched_velocity_free_window_max_x_difference_mm"], marker=markers[row["base_friction_mu"]], color=color, s=65)
    for axis in axes:
        axis.set_xscale("log")
        axis.set_xlabel("Theoretical equivalent friction coefficient")
        axis.grid(alpha=0.2)
    axes[0].set_title("Fixed action: common on-table trajectory error")
    axes[0].set_ylabel("Maximum |x_tilt - x_flat| (cm)")
    axes[1].set_title("Matched release speed: free-slide trajectory error")
    axes[1].set_ylabel("Maximum |x_tilt - x_flat| (mm)")
    handles = [Line2D([0], [0], color=colors[amplitude], marker="o", linestyle="none", label=f"A={amplitude:.2f}") for amplitude in colors]
    handles += [Line2D([0], [0], color="#444444", marker=marker, linestyle="none", label=f"Base mu={mu:.2f}") for mu, marker in markers.items()]
    handles += [Line2D([0], [0], color="#444444", marker="o", markerfacecolor="none", linestyle="none", label="Hollow: table-edge censored")]
    axes[0].legend(handles=handles, fontsize=8)
    fig.savefig(root / "comparison_20pairs_statistics.png", dpi=180)
    plt.close(fig)
    print(json.dumps({key: value for key, value in summary.items() if key != "rows"}, indent=2))


if __name__ == "__main__":
    main()
