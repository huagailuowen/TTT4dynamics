#!/usr/bin/env python3
"""Render a genuine-contact mass-balance demo with a physically grasped short rod.

Object poses are set once, immediately after reset, to make the initial apparatus exact.
After initialization settling and the first recorded observation, this script never
writes qpos, qvel, body poses, or constraints.
The Panda must grasp the free rod through finger contacts, insert it under the free
asymmetric beam, and lift the beam through rod-beam contact.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont


REPO_ROOT = Path("/home/yininghong/chenyuan/TTT-physics/repos/TTT4dynamics")
LIBERO_ROOT = REPO_ROOT.parent / "LIBERO"
OBJECT_XML = REPO_ROOT / "assets" / "asymmetric_carrying_beam_physical_rod_2026-07-21_hai-machine.xml"
ROD_XML = REPO_ROOT / "assets" / "short_lifting_rod_2026-07-21_hai-machine.xml"
DEFAULT_OUTPUT = REPO_ROOT / "data" / "mass_balance" / "demos" / "asymmetric_carrying_beam_physical_rod_multi_lift_demo_2026-07-21_hai-machine"

os.environ.setdefault("LIBERO_CONFIG_PATH", str(LIBERO_ROOT / ".libero_config"))
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
for local_path in (REPO_ROOT, LIBERO_ROOT):
    if str(local_path) not in sys.path:
        sys.path.insert(0, str(local_path))

from libero.libero.envs.base_object import register_object
from robosuite.models.objects import MujocoXMLObject

from ttt4dynamics.push_box_libero import LiberoPushBoxCase, LiberoPushBoxEnv


CAMERA_RESOLUTION = 320
FPS = 20
LOAD_NAME = "asymmetric_carrying_beam_1"
ROD_NAME = "short_lifting_rod_1"
COM_OFFSET_M = 0.07941176470588235
SUPPORT_OFFSETS_M = tuple(
    COM_OFFSET_M + delta
    for delta in (-0.030, -0.018, -0.015, 0.0, 0.015, 0.022, 0.025)
)
ROD_HALF_LENGTH_M = 0.090
ROD_HALF_WIDTH_M = 0.0200
ROD_HALF_HEIGHT_M = 0.0120


@register_object
class AsymmetricCarryingBeam(MujocoXMLObject):
    def __init__(self, name: str, joints: list[dict[str, Any]] | None = None):
        super().__init__(
            str(OBJECT_XML),
            name=name,
            joints=joints or [dict(type="free", damping="0.0005")],
            obj_type="all",
            duplicate_collision_geoms=False,
        )
        self.category_name = "asymmetric_carrying_beam"
        self.rotation = (0.0, 0.0)
        self.rotation_axis = "z"
        self.object_properties = {"vis_site_names": {}}


@register_object
class ShortLiftingRod(MujocoXMLObject):
    def __init__(self, name: str, joints: list[dict[str, Any]] | None = None):
        super().__init__(
            str(ROD_XML),
            name=name,
            joints=joints or [dict(type="free", damping="0.0005")],
            obj_type="all",
            duplicate_collision_geoms=False,
        )
        self.category_name = "short_lifting_rod"
        self.rotation = (0.0, 0.0)
        self.rotation_axis = "z"
        self.object_properties = {"vis_site_names": {}}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--support-offsets", type=float, nargs="+", default=list(SUPPORT_OFFSETS_M))
    parser.add_argument("--seed", type=int, default=20260721)
    return parser.parse_args()


def write_bddl(output: Path) -> Path:
    bddl_dir = output / "bddl"
    bddl_dir.mkdir(parents=True, exist_ok=True)
    path = bddl_dir / "physically_lift_horizontal_asymmetric_beam_with_grasped_rod.bddl"
    path.write_text(
        """(define (problem LIBERO_Tabletop_Manipulation)
  (:domain robosuite)
  (:language physically grasp the short rod and use it to lift the horizontal asymmetric carrying beam)
    (:regions
      (carrying_beam_init_region
          (:target main_table)
          (:ranges ((-0.0520 -0.0020 -0.0480 0.0020)))
          (:yaw_rotation ((1.5707963 1.5707963)))
      )
      (lifting_rod_init_region
          (:target main_table)
          (:ranges ((-0.2720 -0.2220 -0.2680 -0.2180)))
          (:yaw_rotation ((0.0 0.0)))
      )
      (dummy_goal_region
          (:target main_table)
          (:ranges ((0.3000 -0.0600 0.3400 -0.0200)))
          (:rgba (0.0 0.0 0.0 0.0))
      )
    )

  (:fixtures
    main_table - table
  )

  (:objects
    asymmetric_carrying_beam_1 - asymmetric_carrying_beam
    short_lifting_rod_1 - short_lifting_rod
  )

  (:obj_of_interest
    asymmetric_carrying_beam_1
    short_lifting_rod_1
  )

  (:init
    (On asymmetric_carrying_beam_1 main_table_carrying_beam_init_region)
    (On short_lifting_rod_1 main_table_lifting_rod_init_region)
  )

  (:goal
    (And (On asymmetric_carrying_beam_1 main_table_dummy_goal_region))
  )
)
""",
        encoding="utf-8",
    )
    return path


def quat_rotation_matrix(quat_wxyz: np.ndarray) -> np.ndarray:
    q = np.asarray(quat_wxyz, dtype=np.float64)
    q = q / max(float(np.linalg.norm(q)), 1e-12)
    w, x, y, z = q
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def object_instance(env: LiberoPushBoxEnv, name: str) -> Any:
    return env.inner_env.get_object(name)


def object_state(env: LiberoPushBoxEnv, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    obj = object_instance(env, name)
    joint = obj.joints[-1]
    qpos = np.asarray(env.inner_env.sim.data.get_joint_qpos(joint), dtype=np.float64).copy()
    qvel = np.asarray(env.inner_env.sim.data.get_joint_qvel(joint), dtype=np.float64).copy()
    return qpos[:3], qpos[3:7], qvel


def initialize_free_object(
    env: LiberoPushBoxEnv,
    name: str,
    position: np.ndarray,
    quat_wxyz: np.ndarray,
) -> None:
    """Set one deterministic reset pose; never called after initialization."""
    obj = object_instance(env, name)
    joint = obj.joints[-1]
    env.inner_env.sim.data.set_joint_qpos(
        joint,
        np.concatenate(
            [
                np.asarray(position, dtype=np.float64),
                np.asarray(quat_wxyz, dtype=np.float64),
            ]
        ),
    )
    env.inner_env.sim.data.set_joint_qvel(joint, np.zeros(6, dtype=np.float64))


def geom_ids(env: LiberoPushBoxEnv, name: str) -> set[int]:
    obj = object_instance(env, name)
    names = obj.contact_geoms() if callable(obj.contact_geoms) else obj.contact_geoms
    model = env.inner_env.sim.model
    result: set[int] = set()
    for geom_name in names:
        try:
            result.add(int(model.geom_name2id(geom_name)))
        except Exception:
            pass
    return result


def gripper_geom_ids(env: LiberoPushBoxEnv) -> set[int]:
    model = env.inner_env.sim.model
    result: set[int] = set()
    for geom_id in range(int(model.ngeom)):
        name = model.geom_id2name(geom_id) or ""
        if name.startswith("gripper0_") and ("collision" in name or "pad" in name):
            result.add(int(geom_id))
    return result


def has_contact(env: LiberoPushBoxEnv, first: set[int], second: set[int]) -> bool:
    data = env.inner_env.sim.data
    for index in range(int(data.ncon)):
        contact = data.contact[index]
        geom1, geom2 = int(contact.geom1), int(contact.geom2)
        if (geom1 in first and geom2 in second) or (geom2 in first and geom1 in second):
            return True
    return False


def robosuite_grasping(env: LiberoPushBoxEnv) -> bool:
    try:
        return bool(
            env.inner_env._check_grasp(
                gripper=env.inner_env.robots[0].gripper,
                object_geoms=object_instance(env, ROD_NAME),
            )
        )
    except Exception:
        return False


def beam_tilt_degrees(quat_wxyz: np.ndarray) -> float:
    beam_axis = quat_rotation_matrix(quat_wxyz)[:, 0]
    return math.degrees(math.asin(float(np.clip(abs(beam_axis[2]), 0.0, 1.0))))


def image_from_obs(obs: dict[str, Any]) -> np.ndarray:
    return np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]).astype(np.uint8)


def label_frame(frame: np.ndarray, phase: str, diagnostics: dict[str, Any]) -> np.ndarray:
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image, "RGBA")
    draw.rectangle((0, 0, image.width, 44), fill=(0, 0, 0, 176))
    try:
        title_font = ImageFont.truetype("DejaVuSans-Bold.ttf", 15)
        info_font = ImageFont.truetype("DejaVuSans.ttf", 12)
    except OSError:
        title_font = ImageFont.load_default()
        info_font = ImageFont.load_default()
    draw.text((7, 4), phase, font=title_font, fill=(255, 255, 255, 255))
    info = (
        f"grasp={int(diagnostics['grasp'])}  finger-rod={int(diagnostics['finger_rod_contact'])}  "
        f"rod-beam={int(diagnostics['rod_beam_contact'])}  lift={diagnostics['beam_lift_m'] * 100:.1f}cm  "
        f"tilt={diagnostics['beam_tilt_deg']:.1f}deg"
    )
    draw.text((7, 25), info, font=info_font, fill=(220, 244, 250, 255))
    return np.asarray(image)


def write_video(path: Path, frames: list[np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(path, frames, fps=FPS, codec="libx264", quality=8, macro_block_size=None)


def run_case(bddl_file: Path, *, support_offset_m: float, seed: int, video_path: Path) -> dict[str, Any]:
    case = LiberoPushBoxCase(
        case_id=f"mass_balance_physical_rod_{support_offset_m:+.4f}",
        friction_mu=0.45,
        bddl_file=str(bddl_file),
        box_name=LOAD_NAME,
        max_steps=520,
        camera_resolution=CAMERA_RESOLUTION,
        control_freq=float(FPS),
    )
    env = LiberoPushBoxEnv(case, repo_root=REPO_ROOT, seed=seed)
    frames: list[np.ndarray] = []
    records: list[dict[str, Any]] = []
    phase_counts: dict[str, int] = {}
    obs: dict[str, Any]

    try:
        obs = env.reset()
        initialize_free_object(
            env,
            LOAD_NAME,
            np.asarray([-0.05, 0.0, 0.9000], dtype=np.float64),
            np.asarray([math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)], dtype=np.float64),
        )
        initialize_free_object(
            env,
            ROD_NAME,
            np.asarray([-0.265, -0.205, 0.9120], dtype=np.float64),
            np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        )
        env.inner_env.sim.forward()
        initialization_action = np.asarray([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float64)
        for _ in range(16):
            obs, _, _, _ = env.step(initialization_action)
        beam_ids = geom_ids(env, LOAD_NAME)
        rod_ids = geom_ids(env, ROD_NAME)
        finger_ids = gripper_geom_ids(env)
        initial_beam_pos, initial_beam_quat, _ = object_state(env, LOAD_NAME)
        initial_rod_pos, initial_rod_quat, _ = object_state(env, ROD_NAME)
        beam_axis = quat_rotation_matrix(initial_beam_quat)[:, 0]
        rod_axis = quat_rotation_matrix(initial_rod_quat)[:, 0]
        to_beam = initial_beam_pos - initial_rod_pos
        insertion_axis = rod_axis if float(np.dot(rod_axis, to_beam)) >= 0.0 else -rod_axis
        support_point = initial_beam_pos + beam_axis * float(support_offset_m)

        def diagnostics() -> dict[str, Any]:
            beam_pos, beam_quat, beam_qvel = object_state(env, LOAD_NAME)
            rod_pos, rod_quat, rod_qvel = object_state(env, ROD_NAME)
            return {
                "beam_xyz_m": beam_pos.tolist(),
                "beam_quat_wxyz": beam_quat.tolist(),
                "beam_qvel": beam_qvel.tolist(),
                "rod_xyz_m": rod_pos.tolist(),
                "rod_quat_wxyz": rod_quat.tolist(),
                "rod_qvel": rod_qvel.tolist(),
                "eef_xyz_m": np.asarray(obs["robot0_eef_pos"], dtype=np.float64).tolist(),
                "grasp": robosuite_grasping(env),
                "finger_rod_contact": has_contact(env, finger_ids, rod_ids),
                "rod_beam_contact": has_contact(env, rod_ids, beam_ids),
                "gripper_beam_contact": has_contact(env, finger_ids, beam_ids),
                "beam_lift_m": float(beam_pos[2] - initial_beam_pos[2]),
                "beam_tilt_deg": beam_tilt_degrees(beam_quat),
            }

        def record(phase: str) -> None:
            diag = diagnostics()
            records.append({"frame": len(records), "phase": phase, **diag})
            frames.append(label_frame(image_from_obs(obs), phase, diag))
            phase_counts[phase] = phase_counts.get(phase, 0) + 1

        def step_to(
            phase: str,
            target_xyz: np.ndarray,
            *,
            steps: int,
            gripper: float,
            gain: float = 4.0,
            max_action: float = 0.45,
        ) -> None:
            nonlocal obs
            target = np.asarray(target_xyz, dtype=np.float64)
            for _ in range(int(steps)):
                eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
                action = np.zeros(7, dtype=np.float64)
                action[:3] = np.clip(gain * (target - eef), -max_action, max_action)
                action[-1] = float(gripper)
                obs, _, _, _ = env.step(action)
                record(phase)

        record("reset: exact initial apparatus, physics released")
        eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
        rod_pos, _, _ = object_state(env, ROD_NAME)
        grasp_xyz = np.asarray([rod_pos[0], rod_pos[1], rod_pos[2] - 0.010], dtype=np.float64)
        step_to("approach free rod (open)", np.asarray([grasp_xyz[0], grasp_xyz[1], rod_pos[2] + 0.125]), steps=38, gripper=-1.0)
        step_to("descend around free rod (open)", grasp_xyz, steps=34, gripper=-1.0, max_action=0.32)
        step_to("close fingers on rod", grasp_xyz, steps=32, gripper=1.0, max_action=0.20)

        rod_pos_after_grasp, _, _ = object_state(env, ROD_NAME)
        eef_after_grasp = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
        rod_minus_eef = rod_pos_after_grasp - eef_after_grasp

        def eef_for_rod_center(rod_center: np.ndarray) -> np.ndarray:
            return np.asarray(rod_center, dtype=np.float64) - rod_minus_eef

        tool_lift_center = rod_pos_after_grasp.copy()
        tool_lift_center[2] = initial_beam_pos[2] + 0.115
        step_to("lift physically grasped rod", eef_for_rod_center(tool_lift_center), steps=34, gripper=1.0, max_action=0.32)

        under_beam_z = float(initial_beam_pos[2] + 0.0260)
        final_rod_center = support_point - insertion_axis * 0.045
        final_rod_center[2] = under_beam_z
        staging_rod_center = final_rod_center - insertion_axis * 0.115
        staging_rod_center[2] = initial_beam_pos[2] + 0.115
        step_to("carry rod beside horizontal beam", eef_for_rod_center(staging_rod_center), steps=44, gripper=1.0)
        staging_rod_center[2] = under_beam_z
        step_to("lower rod to beam gap", eef_for_rod_center(staging_rod_center), steps=34, gripper=1.0, max_action=0.28)
        step_to("slide rod under beam", eef_for_rod_center(final_rod_center), steps=38, gripper=1.0, max_action=0.24)

        lifted_rod_center = final_rod_center.copy()
        lifted_rod_center[2] = initial_beam_pos[2] + 0.125
        step_to("lift beam through rod contact", eef_for_rod_center(lifted_rod_center), steps=60, gripper=1.0, max_action=0.18)
        step_to("hold: free beam balances or tips", eef_for_rod_center(lifted_rod_center), steps=42, gripper=1.0, max_action=0.18)

        write_video(video_path, frames)
        grasp_frames = sum(int(row["grasp"]) for row in records)
        finger_rod_frames = sum(int(row["finger_rod_contact"]) for row in records)
        rod_beam_frames = sum(int(row["rod_beam_contact"]) for row in records)
        gripper_beam_frames = sum(int(row["gripper_beam_contact"]) for row in records)
        max_lift = max(float(row["beam_lift_m"]) for row in records)
        max_tilt = max(float(row["beam_tilt_deg"]) for row in records)
        hold_records = [row for row in records if row["phase"] == "hold: free beam balances or tips"]
        hold_max_tilt = max(float(row["beam_tilt_deg"]) for row in hold_records)
        hold_final_tilt = float(hold_records[-1]["beam_tilt_deg"])
        stable_balance = bool(max_lift >= 0.025 and hold_max_tilt <= 5.0)
        result = {
            "support_offset_m": float(support_offset_m),
            "distance_from_theoretical_com_m": float(support_offset_m - COM_OFFSET_M),
            "video": str(video_path.resolve()),
            "frame_count": len(frames),
            "initial_beam_xyz_m": initial_beam_pos.tolist(),
            "initial_beam_quat_wxyz": initial_beam_quat.tolist(),
            "initial_beam_axis_world": beam_axis.tolist(),
            "initial_rod_xyz_m": initial_rod_pos.tolist(),
            "initial_rod_quat_wxyz": initial_rod_quat.tolist(),
            "initial_rod_axis_world": rod_axis.tolist(),
            "insertion_axis_world": insertion_axis.tolist(),
            "rod_minus_eef_after_grasp_m": rod_minus_eef.tolist(),
            "robosuite_grasp_frames": int(grasp_frames),
            "finger_rod_contact_frames": int(finger_rod_frames),
            "rod_beam_contact_frames": int(rod_beam_frames),
            "direct_gripper_beam_contact_frames": int(gripper_beam_frames),
            "max_beam_lift_m": float(max_lift),
            "max_beam_tilt_deg": float(max_tilt),
            "hold_max_beam_tilt_deg": float(hold_max_tilt),
            "hold_final_beam_tilt_deg": float(hold_final_tilt),
            "balance_outcome": "stable" if stable_balance else "unstable",
            "phase_counts": phase_counts,
            "valid_physical_demo": bool(grasp_frames >= 80 and rod_beam_frames >= 5 and gripper_beam_frames == 0 and max_lift >= 0.025),
            "records": records,
        }
        return result
    finally:
        env.close()


def main() -> None:
    args = parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    bddl_file = write_bddl(output)
    videos_dir = output / "videos"
    results = []
    for index, support_offset in enumerate(args.support_offsets):
        video_path = videos_dir / f"{index + 1:02d}_physical_rod_lift_at_{support_offset * 100:+05.1f}cm.mp4"
        result = run_case(
            bddl_file,
            support_offset_m=float(support_offset),
            seed=int(args.seed + index),
            video_path=video_path,
        )
        results.append(result)
        print(
            f"offset={support_offset:+.4f} grasp={result['robosuite_grasp_frames']} "
            f"finger_rod={result['finger_rod_contact_frames']} rod_beam={result['rod_beam_contact_frames']} "
            f"direct_gripper_beam={result['direct_gripper_beam_contact_frames']} "
            f"lift={result['max_beam_lift_m']:.4f} tilt={result['max_beam_tilt_deg']:.2f} "
            f"outcome={result['balance_outcome']} valid={result['valid_physical_demo']}",
            flush=True,
        )
    summary = {
        "created_at": dt.datetime.now().isoformat(),
        "artifact_type": "video_demo_only_not_a_training_dataset",
        "description": "A Panda physically grasps a separate free short rod and uses contact to lift a horizontal asymmetric carrying beam.",
        "physics_guarantees": {
            "object_initialization": "one exact free-joint pose and zero velocity per object immediately after reset, followed by 16 unrecorded physics-settling steps",
            "writes_after_first_observation": "none: no qpos/qvel/body-pose writes after the first recorded frame",
            "attachments_or_constraints": "none: no weld, suction, mocap following, or fake attach",
            "robot_control": "7D LIBERO OSC pose-delta action; translation plus physical gripper close",
            "validation": "robosuite grasp plus finger-rod and rod-beam MuJoCo contact records plus free-beam z lift",
        },
        "theoretical_com_offset_m": COM_OFFSET_M,
        "hidden_masses_kg": {"crossbar": 0.024, "left_end": 0.036, "right_end": 0.144, "total": 0.204},
        "rod_dimensions_m": [2 * ROD_HALF_LENGTH_M, 2 * ROD_HALF_WIDTH_M, 2 * ROD_HALF_HEIGHT_M],
        "support_width_along_beam_m": 2 * ROD_HALF_WIDTH_M,
        "measured_stable_interval_relative_to_com_m": [-0.016, 0.023],
        "cases": results,
    }
    summary_path = output / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"output={output}")
    print(f"summary={summary_path}")


if __name__ == "__main__":
    main()
