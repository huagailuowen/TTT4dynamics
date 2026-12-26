#!/usr/bin/env python3
"""Render 10 source positions x 2 machine configs as three-way PNP comparisons."""

from __future__ import annotations

import argparse
import importlib.util
import json
from dataclasses import asdict
from pathlib import Path
import shutil
import sys
from typing import Any

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw


REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_SCRIPT = (
    REPO_ROOT
    / "scripts/render_libero_static_two_plate_last3_joint_gripper_pairs_2026-08-08_hai-machine.py"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "output/various_machine_dynamics/"
    "last3_joint_gripper_play_pairs_2026-08-08_hai-machine/"
    "multi_position_triple_grasp_10x2_2026-08-12_hai-machine"
)
FPS = 20
RESOLUTION = 224
SCENE_SEED = 20260812


def load_base() -> Any:
    spec = importlib.util.spec_from_file_location("focused_machine_dynamics", BASE_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {BASE_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


base = load_base()


SOURCE_POSITIONS = (
    ("p01_left_center", (-0.12, 0.00)),
    ("p02_far_left", (-0.23, 0.00)),
    ("p03_left_front", (-0.18, -0.12)),
    ("p04_left_back", (-0.18, 0.12)),
    ("p05_center_front", (-0.08, -0.16)),
    ("p06_center_back", (-0.07, 0.10)),
    ("p07_inner_front", (-0.02, -0.07)),
    ("p08_right_front", (0.05, -0.16)),
    ("p09_right_center", (0.08, -0.05)),
    ("p10_far_front", (-0.02, -0.22)),
)


JOINT_ONLY_CONFIGS = (
    ((15.0, -25.0, 30.0), (0.80, 1.20, 0.85)),
    ((-20.0, 30.0, -25.0), (1.20, 0.80, 1.15)),
    ((25.0, -18.0, 22.0), (0.78, 1.18, 0.88)),
    ((-15.0, 25.0, 30.0), (1.22, 0.82, 1.12)),
    ((30.0, -20.0, -15.0), (0.76, 1.24, 0.90)),
    ((-25.0, 15.0, 28.0), (1.18, 0.80, 1.20)),
    ((18.0, 30.0, -22.0), (0.82, 1.22, 0.78)),
    ((-30.0, -18.0, 25.0), (1.20, 0.85, 1.18)),
    ((22.0, -30.0, 18.0), (0.75, 1.20, 0.92)),
    ((-18.0, 22.0, -30.0), (1.24, 0.80, 1.10)),
)


JOINT_GRIPPER_CONFIGS = (
    ((-20.0, 30.0, -25.0), (1.20, 0.80, 1.15)),
    ((25.0, -20.0, 15.0), (0.78, 1.22, 0.85)),
    ((-30.0, 18.0, 25.0), (1.18, 0.82, 1.20)),
    ((20.0, 25.0, -30.0), (0.80, 1.20, 0.78)),
    ((-15.0, -28.0, 22.0), (1.22, 0.85, 1.15)),
    ((30.0, -22.0, -18.0), (0.76, 1.24, 0.90)),
    ((-25.0, 30.0, 18.0), (1.20, 0.80, 1.18)),
    ((18.0, -15.0, 30.0), (0.82, 1.18, 0.78)),
    ((-22.0, 25.0, -30.0), (1.24, 0.85, 1.12)),
    ((28.0, -30.0, 20.0), (0.78, 1.22, 0.88)),
)


def machine_pair(position_index: int) -> tuple[Any, Any]:
    offsets_a, response_a = JOINT_ONLY_CONFIGS[position_index]
    offsets_b, response_b = JOINT_GRIPPER_CONFIGS[position_index]
    return (
        base.MachineProfile(
            machine_id=f"cfg_a_{position_index + 1:02d}_last3",
            affected_joint_indices=(4, 5, 6),
            joint_initial_offset_deg=offsets_a,
            joint_response_scale=response_a,
            gripper_gain=1.0,
            description="Final-three joint tolerance; nominal gripper.",
        ),
        base.MachineProfile(
            machine_id=f"cfg_b_{position_index + 1:02d}_last3_sticky",
            affected_joint_indices=(4, 5, 6),
            joint_initial_offset_deg=offsets_b,
            joint_response_scale=response_b,
            gripper_gain=0.5,
            description="Final-three joint tolerance plus 0.5x absolute gripper closure.",
        ),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def labeled_frame(
    frame: np.ndarray,
    title: str,
    subtitle: str,
    success: bool,
) -> np.ndarray:
    image = Image.new("RGB", (RESOLUTION, RESOLUTION + 44), (17, 17, 17))
    image.paste(Image.fromarray(frame), (0, 44))
    draw = ImageDraw.Draw(image)
    color = (80, 220, 110) if success else (245, 90, 80)
    draw.text((7, 6), title, fill=color)
    draw.text((7, 24), subtitle, fill=(220, 220, 220))
    return np.asarray(image, dtype=np.uint8)


def write_triple_video(
    path: Path,
    normal: Any,
    wrong: Any,
    corrected: Any,
    position_label: str,
) -> None:
    frame_count = max(
        len(normal.frames_agent),
        len(wrong.frames_agent),
        len(corrected.frames_agent),
    )
    writer = imageio.get_writer(
        path,
        fps=FPS,
        codec="libx264",
        pixelformat="yuv420p",
        ffmpeg_params=["-crf", "18", "-preset", "medium"],
    )
    try:
        for index in range(frame_count):
            frames = (
                normal.frames_agent[min(index, len(normal.frames_agent) - 1)],
                wrong.frames_agent[min(index, len(wrong.frames_agent) - 1)],
                corrected.frames_agent[min(index, len(corrected.frames_agent) - 1)],
            )
            triple = np.concatenate(
                [
                    labeled_frame(
                        frames[0],
                        "NORMAL MACHINE | SUCCESS",
                        f"nominal action | {position_label}",
                        normal.success,
                    ),
                    labeled_frame(
                        frames[1],
                        "ALTERED MACHINE | FAIL",
                        "same nominal action",
                        wrong.success,
                    ),
                    labeled_frame(
                        frames[2],
                        "ALTERED MACHINE | SUCCESS",
                        "corrected action",
                        corrected.success,
                    ),
                ],
                axis=1,
            )
            writer.append_data(triple)
    finally:
        writer.close()


def compact_result(result: Any) -> dict[str, Any]:
    return {
        "success": bool(result.success),
        "frames": len(result.phases),
        "max_object_lift_m": float(result.max_object_lift_m),
        "final_target_xy_error_m": float(result.final_target_xy_error_m),
        "grasp_true_frames": int(result.grasp_true_frames),
        "initial_object_position": result.initial_object_position,
        "final_object_position": result.final_object_position,
        "phase_counts": result.phase_counts,
    }


def main() -> None:
    args = parse_args()
    output = args.output.resolve()
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(output)
        shutil.rmtree(output)
    output.mkdir(parents=True)

    nominal_profile = base.MachineProfile(
        "nominal_machine", (), (), (), 1.0, "Nominal machine"
    )
    manifest: dict[str, Any] = {
        "date": "2026-08-12",
        "machine": "hai-machine",
        "task": "10 source-plate positions x 2 machine configurations",
        "target_plate": "fixed for every rollout",
        "triple_semantics": [
            "nominal machine + nominal action",
            "altered machine + exactly the same nominal action",
            "same altered machine + corrected action",
        ],
        "scope": "Only joint indices 4, 5, 6 and absolute gripper closure vary.",
        "positions": [],
    }

    for position_index, (position_id, source_xy_tuple) in enumerate(SOURCE_POSITIONS):
        source_xy = np.asarray(source_xy_tuple, dtype=np.float64)
        print(f"[{position_id}] calibrating nominal action at {source_xy_tuple}", flush=True)
        nominal_actions, nominal_phases, nominal_metadata = base.generate_nominal_actions(
            source_plate_xy=source_xy,
            scene_seed=SCENE_SEED,
        )
        normal = base.run_standard(
            nominal_profile,
            nominal_actions,
            nominal_phases,
            source_plate_xy=source_xy,
            scene_seed=SCENE_SEED,
        )
        if not normal.success:
            raise RuntimeError(f"Nominal rollout failed at {position_id}")

        position_record: dict[str, Any] = {
            "position_id": position_id,
            "requested_source_plate_xy_m": source_xy.astype(float).tolist(),
            "actual_source_plate_xyz_m": nominal_metadata["source_plate_position"],
            "target_plate_xyz_m": nominal_metadata["target_plate_position"],
            "configs": [],
        }
        for config_index, profile in enumerate(machine_pair(position_index), start=1):
            print(f"[{position_id}][{profile.machine_id}] nominal action on altered machine", flush=True)
            wrong = base.run_standard(
                profile,
                nominal_actions,
                nominal_phases,
                source_plate_xy=source_xy,
                scene_seed=SCENE_SEED,
            )
            print(f"[{position_id}][{profile.machine_id}] corrected action", flush=True)
            corrected = base.run_repaired(
                profile,
                desired_eef_quat_xyzw=np.asarray(
                    nominal_metadata["initial_eef_quat_xyzw"], dtype=np.float64
                ),
                source_plate_xy=source_xy,
                scene_seed=SCENE_SEED,
            )
            scene_error = max(
                float(
                    np.max(
                        np.abs(
                            np.asarray(normal.initial_object_position)
                            - np.asarray(wrong.initial_object_position)
                        )
                    )
                ),
                float(
                    np.max(
                        np.abs(
                            np.asarray(normal.initial_object_position)
                            - np.asarray(corrected.initial_object_position)
                        )
                    )
                ),
            )
            if wrong.success:
                raise RuntimeError(
                    f"Expected altered machine with nominal action to fail: {position_id}/{profile.machine_id}"
                )
            if not corrected.success:
                raise RuntimeError(
                    f"Corrected action failed: {position_id}/{profile.machine_id}"
                )
            if scene_error > 1e-8:
                raise RuntimeError(
                    f"Triple initial scene mismatch {scene_error}: {position_id}/{profile.machine_id}"
                )

            video = output / f"{position_id}_cfg{config_index}_{profile.machine_id}_triple.mp4"
            write_triple_video(video, normal, wrong, corrected, position_id)
            trace = output / f"{position_id}_cfg{config_index}_{profile.machine_id}_actions.npz"
            np.savez_compressed(
                trace,
                nominal_published_action=nominal_actions.astype(np.float32),
                wrong_machine_effective_action=wrong.effective_actions,
                corrected_published_action=corrected.published_actions,
                corrected_effective_action=corrected.effective_actions,
                normal_eef_xyz=normal.eef_xyz,
                wrong_eef_xyz=wrong.eef_xyz,
                corrected_eef_xyz=corrected.eef_xyz,
                normal_object_xyz=normal.object_xyz,
                wrong_object_xyz=wrong.object_xyz,
                corrected_object_xyz=corrected.object_xyz,
            )
            position_record["configs"].append(
                {
                    "machine_profile": asdict(profile),
                    "same_initial_scene_max_error_m": scene_error,
                    "normal": compact_result(normal),
                    "wrong": compact_result(wrong),
                    "corrected": compact_result(corrected),
                    "video": str(video),
                    "action_trace": str(trace),
                }
            )
            print(
                f"[{position_id}][{profile.machine_id}] normal=success wrong=fail corrected=success",
                flush=True,
            )
        manifest["positions"].append(position_record)

    manifest_path = output / "multi_position_triple_grasp_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "complete",
                "output": str(output),
                "positions": len(SOURCE_POSITIONS),
                "videos": 2 * len(SOURCE_POSITIONS),
                "manifest": str(manifest_path),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
