#!/usr/bin/env python3
"""Render the longer 20-demo play pilot with 40 percent long-distance episodes."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from typing import Any

import imageio.v2 as imageio


REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_SCRIPT = (
    REPO_ROOT
    / "scripts/render_libero_push_box_play_20demos_2026-07-19_hai-machine.py"
)
DEFAULT_CONFIG = (
    REPO_ROOT
    / "configs/libero_push_box_play_long40pct_20demos_2026-07-20_hai-machine.json"
)
PLAYBACK_SPEED = 2.0


def load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


play = load_module(BASE_SCRIPT, "push_box_play_long40pct_base_hai_machine")
play.DEFAULT_CONFIG = DEFAULT_CONFIG


def make_writer_2x(path: Path) -> Any:
    path.parent.mkdir(parents=True, exist_ok=True)
    return imageio.get_writer(
        path,
        fps=int(round(float(play.base.FPS) * PLAYBACK_SPEED)),
        codec="libx264",
        macro_block_size=None,
        ffmpeg_params=["-crf", str(play.base.VIDEO_CRF)],
    )


play.base.make_writer = make_writer_2x
original_run_segment = play.run_segment


def run_segment_with_natural_recovery(
    recorder: Any,
    segment: dict[str, Any],
    planner: dict[str, Any],
    rng: Any,
    segment_index: int,
) -> dict[str, Any]:
    first = original_run_segment(
        recorder,
        segment,
        planner,
        rng,
        segment_index,
    )
    if first["robot_box_contact_steps"] > 0 or bool(segment.get("allow_no_contact", False)):
        return first

    play.lift_clear(
        recorder,
        planner,
        phase=f"segment_{segment_index:02d}_miss_recovery_lift",
    )
    retry = dict(segment)
    retry["approach_offset_m"] = max(
        0.125,
        float(segment.get("approach_offset_m", 0.14)) - 0.012,
    )
    retry["lateral_offset_m"] = 0.0
    retry["steps"] = int(segment["steps"]) + 6
    if retry["kind"] == "pulse":
        retry["peak"] = min(0.38, float(segment["peak"]) * 1.15)
    else:
        retry["distance_m"] = float(segment["distance_m"]) + 0.035
        retry["max_action"] = min(
            0.17,
            float(segment.get("max_action", 0.11)) * 1.12,
        )
    recovery = original_run_segment(
        recorder,
        retry,
        planner,
        rng,
        segment_index,
    )
    return {
        "segment_index": int(segment_index),
        "natural_reapproach_used": True,
        "initial_attempt": first,
        "recovery_attempt": recovery,
        "robot_box_contact_steps": int(
            first["robot_box_contact_steps"] + recovery["robot_box_contact_steps"]
        ),
        "box_displacement_m": float(
            first["box_displacement_m"] + recovery["box_displacement_m"]
        ),
    }


play.run_segment = run_segment_with_natural_recovery


if __name__ == "__main__":
    play.main()
