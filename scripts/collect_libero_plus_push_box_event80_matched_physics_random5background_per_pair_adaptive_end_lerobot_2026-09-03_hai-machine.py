#!/usr/bin/env python3
from __future__ import annotations

from collections import Counter
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
MATCHED_COLLECTOR = (
    REPO_ROOT
    / "scripts"
    / "collect_libero_plus_push_box_event80_matched_physics_random5background_per_friction_action_lerobot_2026-09-03_hai-machine.py"
)


def load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def active_config_path() -> Path:
    for index, argument in enumerate(sys.argv):
        if argument == "--config" and index + 1 < len(sys.argv):
            return Path(sys.argv[index + 1]).resolve()
        if argument.startswith("--config="):
            return Path(argument.split("=", 1)[1]).resolve()
    raise RuntimeError("This adaptive collector requires --config")


matched = load_module(MATCHED_COLLECTOR, "event80_matched_adaptive_source_20260819")
segmented = matched.segmented
base = segmented.base
experiment = json.loads(active_config_path().read_text(encoding="utf-8"))
adaptive = dict(experiment["adaptive_episode_end"])


def mean_absolute_difference(left: np.ndarray, right: np.ndarray) -> float:
    return float(
        np.mean(
            np.abs(
                np.asarray(left, dtype=np.float32)
                - np.asarray(right, dtype=np.float32)
            )
        )
    )


def adaptive_event80_rollout(
    case: Any,
    *,
    dataset: Any,
    seed: int,
    fps: int,
    jpeg_quality: int,
) -> tuple[int, dict[str, Any]]:
    env = base.LiberoPushBoxEnv(case, repo_root=REPO_ROOT, seed=seed)
    rows: list[dict[str, Any]] = []
    phase_counts: Counter[str] = Counter()
    contact_frame = None
    forced_stop = False
    forced_stop_frame = None
    stable_frame_count = 0
    adaptive_stop_frame = None
    termination_reason = "event80_hard_maximum"
    previous_agent = None
    previous_wrist = None
    previous_eef = None
    maximum_agent_mad = 0.0
    maximum_wrist_mad = 0.0
    final_agent_mad = None
    final_wrist_mad = None
    final_eef_speed = None

    visual_threshold = float(
        adaptive["visual_mean_absolute_difference_threshold"]
    )
    eef_speed_threshold = float(adaptive["eef_speed_threshold_mps"])
    required_stable_frames = int(adaptive["consecutive_stable_frames"])
    minimum_after_stop = int(adaptive["minimum_frames_after_event_stop"])

    try:
        obs = env.reset()
        reset_eef, start_eef = base.preposition_fixed_start(env)
        env.step_count = 0
        env._last_scripted_action = np.zeros(7, dtype=np.float64)
        env._last_scripted_phase = None
        obs = env._last_obs
        initial_xyz, _ = env.box_pose()
        init_x = float(initial_xyz[0])
        base.remove_current_episode_images(dataset)
        episode_index = int(dataset.meta.total_episodes)
        task = base.prompt_for_case("observation", "straight")

        for frame_idx in range(int(case.max_steps)):
            obs_for_frame = obs
            if forced_stop:
                obs, _, _, info = env.step(segmented.brake_action(case))
                info["push_box"]["phase"] = "event_stop"
            else:
                obs, _, _, info = env.step()

            row = dict(info["push_box"])
            row["frame_index"] = len(rows)
            rows.append(row)
            phase_counts[str(row.get("phase", "unknown"))] += 1

            agent, wrist = base._obs_to_images(obs_for_frame)
            current_eef = np.asarray(
                obs_for_frame["robot0_eef_pos"], dtype=np.float64
            )
            if previous_agent is None:
                agent_mad = float("inf")
                wrist_mad = float("inf")
                eef_speed = float("inf")
            else:
                agent_mad = mean_absolute_difference(agent, previous_agent)
                wrist_mad = mean_absolute_difference(wrist, previous_wrist)
                eef_speed = float(
                    np.linalg.norm(current_eef - previous_eef) * float(fps)
                )
                maximum_agent_mad = max(maximum_agent_mad, agent_mad)
                maximum_wrist_mad = max(maximum_wrist_mad, wrist_mad)
            final_agent_mad = agent_mad
            final_wrist_mad = wrist_mad
            final_eef_speed = eef_speed

            action = np.asarray(row["action"], dtype=np.float32)
            frame = {
                "observation.images.image": agent,
                "observation.images.wrist_image": wrist,
                "observation.state": base._obs_to_state(obs_for_frame),
                "action": base._env_action_to_fastwam_action(action),
            }
            dataset.add_frame(
                frame,
                task=task,
                timestamp=float(frame_idx) / float(fps),
            )
            base.write_image_for_last_frame(
                dataset,
                "observation.images.image",
                frame_idx,
                agent,
                jpeg_quality=jpeg_quality,
            )
            base.write_image_for_last_frame(
                dataset,
                "observation.images.wrist_image",
                frame_idx,
                wrist,
                jpeg_quality=jpeg_quality,
            )

            box_x = float(row["box_xyz"][0])
            vx = float(row["box_vxy"][0])
            if contact_frame is None and (
                (box_x - init_x) > segmented.CONTACT_MOVE_M
                or abs(vx) > segmented.CONTACT_SPEED_MPS
            ):
                contact_frame = len(rows) - 1
            if contact_frame is not None and not forced_stop:
                frames_after_contact = len(rows) - 1 - int(contact_frame)
                target_vx = max(
                    segmented.CONTACT_SPEED_MPS,
                    segmented.TRIGGER_VX_RATIO
                    * float(case.pusher_push_action_end),
                )
                vx_ready = abs(vx) >= target_vx
                timeout_ready = frames_after_contact >= segmented.MAX_CONTACT_HOLD
                min_hold_ready = (
                    frames_after_contact >= segmented.HOLD_AFTER_CONTACT
                )
                if min_hold_ready and (vx_ready or timeout_ready):
                    forced_stop = True
                    forced_stop_frame = len(rows)

            if forced_stop_frame is not None:
                frames_after_stop = len(rows) - int(forced_stop_frame)
                visually_stable = (
                    agent_mad <= visual_threshold
                    and wrist_mad <= visual_threshold
                )
                robot_stable = eef_speed <= eef_speed_threshold
                if (
                    frames_after_stop >= minimum_after_stop
                    and visually_stable
                    and robot_stable
                ):
                    stable_frame_count += 1
                else:
                    stable_frame_count = 0
                if stable_frame_count >= required_stable_frames:
                    adaptive_stop_frame = len(rows)
                    termination_reason = "visual_and_eef_stable"

            previous_agent = np.asarray(agent).copy()
            previous_wrist = np.asarray(wrist).copy()
            previous_eef = current_eef.copy()
            if adaptive_stop_frame is not None:
                break

        dataset.save_episode()
    finally:
        env.close()

    metrics = base.compute_metrics(
        rows,
        initial_xyz=initial_xyz,
        reset_eef=reset_eef,
        start_eef=start_eef,
        case=case,
    )
    phases = [str(row.get("phase", "")) for row in rows]
    vxs = np.asarray(
        [float(row["box_vxy"][0]) for row in rows], dtype=np.float64
    )
    push_start = int(case.pusher_approach_steps) + int(case.pusher_descend_steps)
    peak_index = int(np.argmax(vxs)) if len(vxs) else -1
    metrics.update(
        {
            "phase_counts": dict(phase_counts),
            "steps": len(rows),
            "contact_frame": contact_frame,
            "contact_local": (
                None
                if contact_frame is None
                else int(contact_frame - push_start)
            ),
            "peak_vx": float(vxs[peak_index]) if peak_index >= 0 else None,
            "peak_local": (
                int(peak_index - push_start) if peak_index >= 0 else None
            ),
            "forced_stop_frame": forced_stop_frame,
            "event_stop_frames": int(
                sum(phase == "event_stop" for phase in phases)
            ),
            "adaptive_stop_frame": adaptive_stop_frame,
            "adaptive_termination_reason": termination_reason,
            "adaptive_saved_frames_vs_hard_maximum": int(
                int(case.max_steps) - len(rows)
            ),
            "adaptive_stable_frame_count": int(stable_frame_count),
            "adaptive_final_agent_mad": final_agent_mad,
            "adaptive_final_wrist_mad": final_wrist_mad,
            "adaptive_final_eef_speed_mps": final_eef_speed,
            "adaptive_maximum_agent_mad": maximum_agent_mad,
            "adaptive_maximum_wrist_mad": maximum_wrist_mad,
            "adaptive_end_config": dict(adaptive),
        }
    )
    return episode_index, metrics


original_write_dataset_metadata = base.write_dataset_metadata


def write_dataset_metadata_with_adaptive_config(
    dataset_root: Path,
    metadata: dict[str, Any],
    rows: list[dict[str, Any]],
) -> Any:
    metadata["adaptive_episode_end"] = dict(adaptive)
    metadata["background_sampling"] = dict(experiment["background_sampling"])
    return original_write_dataset_metadata(dataset_root, metadata, rows)


segmented.rollout_to_lerobot_event_tap = adaptive_event80_rollout
base.write_dataset_metadata = write_dataset_metadata_with_adaptive_config


if __name__ == "__main__":
    matched.main()
