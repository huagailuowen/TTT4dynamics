#!/usr/bin/env python3
"""Collect v3 light-block, thin-stick, stratified-box-yaw narrow-gate play demos."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
from pathlib import Path
import shutil
import sys
from typing import Any

import numpy as np


REPO_ROOT = Path("/home/yininghong/chenyuan/TTT-physics/repos/TTT4dynamics")
LIBERO_ROOT = REPO_ROOT.parent / "LIBERO"
FASTWAM_ROOT = REPO_ROOT.parent / "FastWAM-TTT"
DEFAULT_CONFIG = REPO_ROOT / "configs" / "mass_uneven_gate_play_light_thin_stratifiedboxyaw_6demo_v3_2026-07-22_hai-machine.json"
BLOCK_XML = REPO_ROOT / "assets" / "mass_uneven_featured_rectangular_block_light_v2_2026-07-22_hai-machine.xml"
GATE_XML = REPO_ROOT / "assets" / "mass_uneven_narrow_gate_2026-07-22_hai-machine.xml"
STICK_XML = REPO_ROOT / "assets" / "mass_uneven_thin_square_pusher_stick_v2_2026-07-22_hai-machine.xml"
BLOCK_NAME = "featured_uneven_block_1"
GATE_NAME = "mass_uneven_gate_1"
STICK_NAME = "square_pusher_stick_1"
BLOCK_HALF_XY = np.asarray([0.080, 0.040], dtype=np.float64)
STICK_HALF_WIDTH_M = 0.0075

os.environ.setdefault("LIBERO_CONFIG_PATH", str(LIBERO_ROOT / ".libero_config"))
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
for local_path in (REPO_ROOT, REPO_ROOT / "scripts", LIBERO_ROOT, FASTWAM_ROOT / "src", FASTWAM_ROOT):
    if local_path.exists() and str(local_path) not in sys.path:
        sys.path.insert(0, str(local_path))

from collect_libero_push_box_rollout_target_lerobot_dataset import (  # noqa: E402
    _obs_to_images,
    _obs_to_state,
    _write_image_for_last_frame,
    patch_lerobot_video_crf,
)
from fastwam.datasets.lerobot.lerobot.lerobot_dataset import LeRobotDataset  # noqa: E402
from libero.libero.envs.base_object import register_object  # noqa: E402
from robosuite.models.objects import MujocoXMLObject  # noqa: E402
from robosuite.utils.errors import RandomizationError  # noqa: E402
from ttt4dynamics.push_box_libero import LiberoPushBoxCase, LiberoPushBoxEnv  # noqa: E402


@register_object
class FeaturedUnevenBlock(MujocoXMLObject):
    def __init__(self, name: str = "featured_uneven_block"):
        super().__init__(
            str(BLOCK_XML),
            name=name,
            joints=[dict(type="free", damping="0.0005")],
            obj_type="all",
            duplicate_collision_geoms=False,
        )
        self.category_name = "featured_uneven_block"
        self.rotation = (0.0, 0.0)
        self.rotation_axis = "z"
        self.object_properties = {"vis_site_names": {}}


@register_object
class MassUnevenGate(MujocoXMLObject):
    def __init__(self, name: str = "mass_uneven_gate"):
        super().__init__(
            str(GATE_XML),
            name=name,
            joints=[dict(type="free", damping="2.0")],
            obj_type="all",
            duplicate_collision_geoms=False,
        )
        self.category_name = "mass_uneven_gate"
        self.rotation = (0.0, 0.0)
        self.rotation_axis = "z"
        self.object_properties = {"vis_site_names": {}}


@register_object
class SquarePusherStick(MujocoXMLObject):
    def __init__(self, name: str = "square_pusher_stick"):
        super().__init__(
            str(STICK_XML),
            name=name,
            joints=[dict(type="free", damping="0.001")],
            obj_type="all",
            duplicate_collision_geoms=False,
        )
        self.category_name = "square_pusher_stick"
        self.rotation = (0.0, 0.0)
        self.rotation_axis = "z"
        self.object_properties = {"vis_site_names": {}}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument("--video-codec", default="h264")
    return parser.parse_args()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def build_features(camera_resolution: int) -> dict[str, dict[str, Any]]:
    image_shape = (3, int(camera_resolution), int(camera_resolution))
    return {
        "observation.images.image": {
            "dtype": "video",
            "shape": image_shape,
            "names": ["channel", "height", "width"],
        },
        "observation.images.wrist_image": {
            "dtype": "video",
            "shape": image_shape,
            "names": ["channel", "height", "width"],
        },
        "observation.state": {
            "dtype": "float32",
            "shape": (8,),
            "names": [
                "actual_eef_x_m",
                "actual_eef_y_m",
                "actual_eef_z_m",
                "actual_eef_axis_x_rad",
                "actual_eef_axis_y_rad",
                "actual_eef_axis_z_rad",
                "actual_gripper_qpos_0",
                "actual_gripper_qpos_1",
            ],
        },
        "observation.object_dynamics": {
            "dtype": "float32",
            "shape": (33,),
            "names": [
                "block_x_m", "block_y_m", "block_z_m",
                "block_qw", "block_qx", "block_qy", "block_qz",
                "block_vx_mps", "block_vy_mps", "block_vz_mps",
                "block_wx_radps", "block_wy_radps", "block_wz_radps",
                "stick_x_m", "stick_y_m", "stick_z_m",
                "stick_qw", "stick_qx", "stick_qy", "stick_qz",
                "stick_vx_mps", "stick_vy_mps", "stick_vz_mps",
                "stick_wx_radps", "stick_wy_radps", "stick_wz_radps",
                "gate_x_m", "gate_y_m", "gate_z_m",
                "gate_qw", "gate_qx", "gate_qy", "gate_qz",
            ],
        },
        "observation.contact_state": {
            "dtype": "float32",
            "shape": (5,),
            "names": [
                "robosuite_grasping_stick",
                "gripper_stick_contact",
                "stick_block_contact",
                "block_gate_contact",
                "direct_gripper_block_contact",
            ],
        },
        "action": {
            "dtype": "float32",
            "shape": (7,),
            "names": [
                "target_eef_x_m",
                "target_eef_y_m",
                "target_eef_z_m",
                "target_rx_rad",
                "target_ry_rad",
                "target_rz_rad",
                "target_gripper_open",
            ],
        },
    }


def object_instance(env: LiberoPushBoxEnv, name: str) -> Any:
    return env.inner_env.get_object(name)


def free_object_state(env: LiberoPushBoxEnv, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    obj = object_instance(env, name)
    joint = obj.joints[-1]
    qpos = np.asarray(env.inner_env.sim.data.get_joint_qpos(joint), dtype=np.float64).copy()
    qvel = np.asarray(env.inner_env.sim.data.get_joint_qvel(joint), dtype=np.float64).copy()
    return qpos[:3], qpos[3:7], qvel[:6]


def static_object_pose(env: LiberoPushBoxEnv, name: str) -> tuple[np.ndarray, np.ndarray]:
    obj = object_instance(env, name)
    body_id = int(env.inner_env.sim.model.body_name2id(obj.root_body))
    return (
        np.asarray(env.inner_env.sim.data.body_xpos[body_id], dtype=np.float64).copy(),
        np.asarray(env.inner_env.sim.data.body_xquat[body_id], dtype=np.float64).copy(),
    )


def initialize_free_object(
    env: LiberoPushBoxEnv,
    name: str,
    position: np.ndarray,
    quat_wxyz: np.ndarray,
) -> None:
    obj = object_instance(env, name)
    joint = obj.joints[-1]
    env.inner_env.sim.data.set_joint_qpos(
        joint,
        np.concatenate([np.asarray(position, dtype=np.float64), np.asarray(quat_wxyz, dtype=np.float64)]),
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
                object_geoms=object_instance(env, STICK_NAME),
            )
        )
    except Exception:
        return False


def copy_required_obs(obs: dict[str, Any]) -> dict[str, np.ndarray]:
    keys = (
        "agentview_image",
        "robot0_eye_in_hand_image",
        "robot0_eef_pos",
        "robot0_eef_quat",
        "robot0_gripper_qpos",
    )
    return {key: np.asarray(obs[key]).copy() for key in keys}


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


def yaw_degrees(quat_wxyz: np.ndarray) -> float:
    axis = quat_rotation_matrix(quat_wxyz)[:, 0]
    return math.degrees(math.atan2(float(axis[1]), float(axis[0])))


def object_dynamics_vector(env: LiberoPushBoxEnv) -> np.ndarray:
    block_pos, block_quat, block_vel = free_object_state(env, BLOCK_NAME)
    stick_pos, stick_quat, stick_vel = free_object_state(env, STICK_NAME)
    gate_pos, gate_quat = static_object_pose(env, GATE_NAME)
    return np.concatenate(
        [block_pos, block_quat, block_vel, stick_pos, stick_quat, stick_vel, gate_pos, gate_quat]
    ).astype(np.float32)


def phase_segments(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    segments: list[dict[str, Any]] = []
    for record in records:
        if not segments or segments[-1]["name"] != record["phase"]:
            segments.append(
                {
                    "phase_id": len(segments),
                    "name": str(record["phase"]),
                    "start_frame": int(record["frame_index"]),
                    "end_frame": int(record["frame_index"]),
                    "frame_count": 1,
                }
            )
        else:
            segments[-1]["end_frame"] = int(record["frame_index"])
            segments[-1]["frame_count"] += 1
    return segments


def reset_and_pregrip(
    env: LiberoPushBoxEnv,
    plan: dict[str, Any],
    config: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    for attempt in range(8):
        try:
            obs = env.reset()
            break
        except RandomizationError:
            if attempt == 7:
                raise
    block_pos, _, _ = free_object_state(env, BLOCK_NAME)
    gate_pos, _, _ = free_object_state(env, GATE_NAME)
    yaw = math.radians(float(plan["initial_yaw_deg"]))
    initialize_free_object(
        env,
        BLOCK_NAME,
        np.asarray(
            [
                float(config["block_initial_xy_m"][0]),
                float(plan["initial_y_m"]),
                float(block_pos[2]),
            ],
            dtype=np.float64,
        ),
        np.asarray([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)], dtype=np.float64),
    )
    initialize_free_object(
        env,
        GATE_NAME,
        np.asarray(
            [
                float(config["gate_center_xy_m"][0]),
                float(config["gate_center_xy_m"][1]),
                float(gate_pos[2]),
            ],
            dtype=np.float64,
        ),
        np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
    )
    sim = env.inner_env.sim
    gripper = env.inner_env.robots[0].gripper
    for joint, value in zip(gripper.joints, (0.016, -0.024)):
        sim.data.set_joint_qpos(joint, float(value))
    sim.forward()
    obs = env._refresh_obs()
    eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
    initialize_free_object(
        env,
        STICK_NAME,
        eef + np.asarray([0.0009, 0.00374, -0.01114], dtype=np.float64),
        np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
    )
    sim.forward()
    close_hold = np.asarray([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    grasp_checks = []
    for _ in range(int(config["pregrip_settle_steps"])):
        obs, _, _, _ = env.step(close_hold)
        grasp_checks.append(robosuite_grasping(env))
    if not all(grasp_checks[-min(10, len(grasp_checks)) :]):
        raise RuntimeError("Square pusher stick did not establish a stable physical grasp")
    block_pos, block_quat, _ = free_object_state(env, BLOCK_NAME)
    stick_pos, stick_quat, _ = free_object_state(env, STICK_NAME)
    gate_pos, gate_quat = static_object_pose(env, GATE_NAME)
    eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
    return obs, {
        "block_xyz_m": block_pos.tolist(),
        "block_quat_wxyz": block_quat.tolist(),
        "stick_xyz_m": stick_pos.tolist(),
        "stick_quat_wxyz": stick_quat.tolist(),
        "gate_xyz_m": gate_pos.tolist(),
        "gate_quat_wxyz": gate_quat.tolist(),
        "eef_xyz_m": eef.tolist(),
        "stick_minus_eef_m": (stick_pos - eef).tolist(),
        "settle_grasp_true_frames": int(sum(grasp_checks)),
        "settle_steps": int(config["pregrip_settle_steps"]),
    }


class EpisodeRunner:
    def __init__(self, env: LiberoPushBoxEnv, obs: dict[str, Any]):
        self.env = env
        self.obs = obs
        self.records: list[dict[str, Any]] = []
        self.last_target = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()
        self.gripper_ids = gripper_geom_ids(env)
        self.stick_ids = geom_ids(env, STICK_NAME)
        self.block_ids = geom_ids(env, BLOCK_NAME)
        self.gate_ids = geom_ids(env, GATE_NAME)

    def actual_eef(self) -> np.ndarray:
        return np.asarray(self.obs["robot0_eef_pos"], dtype=np.float64).copy()

    def step(self, target_xyz: np.ndarray, phase: str, *, max_delta_action: float) -> None:
        target = np.asarray(target_xyz, dtype=np.float64)
        absolute_action = np.asarray(
            [target[0], target[1], target[2], 0.0, 0.0, 0.0, 0.0], dtype=np.float32
        )
        eef = self.actual_eef()
        delta_action = np.zeros(7, dtype=np.float64)
        delta_action[:3] = np.clip(4.0 * (target - eef), -float(max_delta_action), float(max_delta_action))
        delta_action[-1] = 1.0
        contact_state = np.asarray(
            [
                float(robosuite_grasping(self.env)),
                float(has_contact(self.env, self.gripper_ids, self.stick_ids)),
                float(has_contact(self.env, self.stick_ids, self.block_ids)),
                float(has_contact(self.env, self.block_ids, self.gate_ids)),
                float(has_contact(self.env, self.gripper_ids, self.block_ids)),
            ],
            dtype=np.float32,
        )
        self.records.append(
            {
                "frame_index": len(self.records),
                "phase": str(phase),
                "obs": copy_required_obs(self.obs),
                "object_dynamics": object_dynamics_vector(self.env),
                "contact_state": contact_state,
                "absolute_action": absolute_action,
                "controller_delta_action": delta_action.copy(),
                "action_state_position_error_m": float(np.linalg.norm(target - eef)),
            }
        )
        self.obs, _, _, _ = self.env.step(delta_action)
        self.last_target = target.copy()

    def move(
        self,
        phase: str,
        end_xyz: np.ndarray,
        *,
        steps: int,
        max_delta_action: float,
        smooth: bool = True,
    ) -> None:
        start = self.actual_eef()
        end = np.asarray(end_xyz, dtype=np.float64)
        for index in range(int(steps)):
            alpha = float(index + 1) / float(max(1, int(steps)))
            if smooth:
                alpha = alpha * alpha * (3.0 - 2.0 * alpha)
            self.step(start + alpha * (end - start), phase, max_delta_action=max_delta_action)

    def hold(self, phase: str, steps: int, *, max_delta_action: float = 0.16) -> None:
        for _ in range(int(steps)):
            self.step(self.last_target, phase, max_delta_action=max_delta_action)

    def block_pose(self) -> tuple[np.ndarray, np.ndarray]:
        pos, quat, _ = free_object_state(self.env, BLOCK_NAME)
        return pos, quat


def projected_block_half_extent(quat_wxyz: np.ndarray, direction_xy: np.ndarray) -> float:
    rotation = quat_rotation_matrix(quat_wxyz)
    local_x = rotation[:2, 0]
    local_y = rotation[:2, 1]
    direction = np.asarray(direction_xy, dtype=np.float64)
    return float(
        abs(float(np.dot(direction, local_x))) * BLOCK_HALF_XY[0]
        + abs(float(np.dot(direction, local_y))) * BLOCK_HALF_XY[1]
    )


def run_interaction(
    runner: EpisodeRunner,
    interaction: dict[str, Any],
    interaction_index: int,
    config: dict[str, Any],
) -> dict[str, Any]:
    trajectory = config["trajectory"]
    angle = math.radians(float(interaction["direction_deg"]))
    direction = np.asarray([math.cos(angle), math.sin(angle)], dtype=np.float64)
    lateral = np.asarray([-direction[1], direction[0]], dtype=np.float64)
    block_pos, block_quat = runner.block_pose()
    extent = projected_block_half_extent(block_quat, direction)
    behind_xy = (
        block_pos[:2]
        - direction * (extent + STICK_HALF_WIDTH_M + float(trajectory["approach_gap_m"]))
        + lateral * float(interaction["lateral_offset_m"])
    )
    prefix = f"{interaction_index:02d}_{interaction['label']}"
    high = np.asarray([behind_xy[0], behind_xy[1], float(trajectory["approach_z_m"])], dtype=np.float64)
    contact = np.asarray(
        [behind_xy[0], behind_xy[1], float(trajectory["contact_eef_z_m"])], dtype=np.float64
    )
    runner.move(
        f"{prefix}_approach",
        high,
        steps=int(trajectory["approach_steps"]),
        max_delta_action=0.45,
    )
    runner.move(
        f"{prefix}_descend",
        contact,
        steps=int(trajectory["descend_steps"]),
        max_delta_action=0.28,
    )
    runner.hold(f"{prefix}_contact_settle", 4, max_delta_action=0.18)
    push_end = runner.actual_eef().copy()
    push_end[:2] += direction * float(interaction["push_distance_m"])
    runner.move(
        f"{prefix}_push",
        push_end,
        steps=int(interaction["push_steps"]),
        max_delta_action=0.24,
        smooth=False,
    )
    retreat = runner.actual_eef().copy()
    retreat[:2] -= direction * float(trajectory["retreat_distance_m"])
    runner.move(
        f"{prefix}_retreat",
        retreat,
        steps=int(trajectory["retreat_steps"]),
        max_delta_action=0.22,
    )
    lift = runner.actual_eef().copy()
    lift[2] = float(trajectory["approach_z_m"])
    runner.move(
        f"{prefix}_lift",
        lift,
        steps=int(trajectory["lift_steps"]),
        max_delta_action=0.24,
    )
    runner.hold(f"{prefix}_observe", int(interaction["observe_steps"]), max_delta_action=0.16)
    final_pos, final_quat = runner.block_pose()
    return {
        "label": str(interaction["label"]),
        "direction_deg": float(interaction["direction_deg"]),
        "lateral_offset_m": float(interaction["lateral_offset_m"]),
        "push_distance_m": float(interaction["push_distance_m"]),
        "push_steps": int(interaction["push_steps"]),
        "block_before_xyz_m": block_pos.tolist(),
        "block_before_yaw_deg": float(yaw_degrees(block_quat)),
        "block_after_xyz_m": final_pos.tolist(),
        "block_after_yaw_deg": float(yaw_degrees(final_quat)),
    }


def rollout_episode(
    env: LiberoPushBoxEnv,
    plan: dict[str, Any],
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    obs, initialization = reset_and_pregrip(env, plan, config)
    runner = EpisodeRunner(env, obs)
    runner.hold("initial_observation", 24, max_delta_action=0.16)
    interaction_rows = []
    for index, interaction in enumerate(plan["interactions"]):
        interaction_rows.append(run_interaction(runner, interaction, index, config))
    records = runner.records
    object_rows = np.asarray([row["object_dynamics"] for row in records], dtype=np.float64)
    contacts = np.asarray([row["contact_state"] for row in records], dtype=np.float64)
    initial_block = object_rows[0, :3]
    final_block = object_rows[-1, :3]
    initial_quat = object_rows[0, 3:7]
    final_quat = object_rows[-1, 3:7]
    gate_positions = object_rows[:, 26:29]
    gate_center = gate_positions[0]
    segments = phase_segments(records)
    metrics = {
        "frame_count": len(records),
        "robosuite_grasp_frames": int(np.sum(contacts[:, 0] > 0.5)),
        "gripper_stick_contact_frames": int(np.sum(contacts[:, 1] > 0.5)),
        "stick_block_contact_frames": int(np.sum(contacts[:, 2] > 0.5)),
        "block_gate_contact_frames": int(np.sum(contacts[:, 3] > 0.5)),
        "direct_gripper_block_contact_frames": int(np.sum(contacts[:, 4] > 0.5)),
        "block_displacement_m": float(np.linalg.norm(final_block[:2] - initial_block[:2])),
        "block_initial_xyz_m": initial_block.tolist(),
        "block_final_xyz_m": final_block.tolist(),
        "block_initial_yaw_deg": float(yaw_degrees(initial_quat)),
        "block_final_yaw_deg": float(yaw_degrees(final_quat)),
        "max_block_speed_mps": float(np.max(np.linalg.norm(object_rows[:, 7:9], axis=1))),
        "gate_max_translation_m": float(np.max(np.linalg.norm(gate_positions - gate_center, axis=1))),
        "passed_gate": bool(
            final_block[0] > gate_center[0] + 0.055
            and abs(float(final_block[1] - gate_center[1])) < 0.075
        ),
        "max_action_state_position_error_m": float(
            max(float(row["action_state_position_error_m"]) for row in records)
        ),
        "phase_segments": segments,
        "interactions": interaction_rows,
        "initialization": initialization,
    }
    valid = bool(
        metrics["robosuite_grasp_frames"] == len(records)
        and metrics["stick_block_contact_frames"] >= 1
        and metrics["block_displacement_m"] >= 0.01
        and metrics["direct_gripper_block_contact_frames"] == 0
        and metrics["gate_max_translation_m"] <= 0.002
    )
    metrics["valid_physical_episode"] = valid
    if not valid:
        raise RuntimeError(f"Invalid physical uneven-mass play episode: {metrics}")
    return records, metrics


def write_episode(
    dataset: LeRobotDataset,
    records: list[dict[str, Any]],
    *,
    task: list[str],
    fps: int,
    jpeg_quality: int,
) -> int:
    episode_index = int(dataset.meta.total_episodes)
    for frame_index, record in enumerate(records):
        agent, wrist = _obs_to_images(record["obs"])
        frame = {
            "observation.images.image": agent,
            "observation.images.wrist_image": wrist,
            "observation.state": _obs_to_state(record["obs"]),
            "observation.object_dynamics": np.asarray(record["object_dynamics"], dtype=np.float32),
            "observation.contact_state": np.asarray(record["contact_state"], dtype=np.float32),
            "action": np.asarray(record["absolute_action"], dtype=np.float32),
        }
        dataset.add_frame(frame, task=task, timestamp=float(frame_index) / float(fps))
        _write_image_for_last_frame(
            dataset,
            "observation.images.image",
            frame_index,
            agent,
            jpeg_quality=jpeg_quality,
        )
        _write_image_for_last_frame(
            dataset,
            "observation.images.wrist_image",
            frame_index,
            wrist,
            jpeg_quality=jpeg_quality,
        )
    dataset.save_episode()
    return episode_index


def compiled_physics(env: LiberoPushBoxEnv) -> dict[str, Any]:
    block = object_instance(env, BLOCK_NAME)
    block_body = int(env.inner_env.sim.model.body_name2id(block.root_body))
    model = env.inner_env.sim.model
    table_friction = []
    for geom_id in range(int(model.ngeom)):
        name = model.geom_id2name(geom_id) or ""
        if name in {"table_collision", "main_table_collision"}:
            table_friction.append(np.asarray(model.geom_friction[geom_id], dtype=float).tolist())
    return {
        "compiled_block_mass_kg": float(model.body_mass[block_body]),
        "compiled_block_local_com_m": np.asarray(model.body_ipos[block_body], dtype=float).tolist(),
        "table_geom_friction": table_friction,
    }


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    output = (args.output or Path(config["output"])).resolve()
    plans = list(config["plans"])
    if args.max_episodes is not None:
        plans = plans[: int(args.max_episodes)]
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output exists; pass --overwrite: {output}")
        shutil.rmtree(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    patch_lerobot_video_crf(int(config["video_crf"]))
    dataset = LeRobotDataset.create(
        repo_id=str(config["repo_id"]),
        root=output,
        fps=int(config["fps"]),
        features=build_features(int(config["camera_resolution"])),
        use_videos=True,
        video_codec=str(args.video_codec),
        is_compute_episode_stats_image=False,
    )
    write_json(output / "resolved_generation_config.json", config)
    source_assets = [BLOCK_XML, GATE_XML, STICK_XML]
    for source in source_assets:
        destination = output / "assets" / source.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    bddl_source = Path(config["bddl_file"])
    bddl_copy = output / "bddl" / bddl_source.name
    bddl_copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(bddl_source, bddl_copy)

    case = LiberoPushBoxCase(
        case_id="mass_uneven_gate_play",
        friction_mu=float(config["table_friction_mu"]),
        bddl_file=str(bddl_source),
        box_name=BLOCK_NAME,
        max_steps=1000,
        camera_resolution=int(config["camera_resolution"]),
        control_freq=float(config["fps"]),
    )
    env = LiberoPushBoxEnv(case, repo_root=REPO_ROOT, seed=int(config["seed"]))
    rows: list[dict[str, Any]] = []
    metadata: dict[str, Any] = {
        "created_at": dt.datetime.now().isoformat(),
        "dataset_type": config["dataset_type"],
        "episodes_requested": len(plans),
        "scene": {
            "block_dimensions_m": config["block_dimensions_m"],
            "gate_clear_width_m": float(config["gate_clear_width_m"]),
            "gate_total_mass_kg": float(config["gate_total_mass_kg"]),
            "stick_dimensions_m": config["stick_dimensions_m"],
            "pushing_shaft_cross_section_m": config["pushing_shaft_cross_section_m"],
            "table_friction_mu": float(config["table_friction_mu"]),
            "initial_yaw_sampling": {
                "target_object": "featured uneven rectangular block",
                "distribution": "one independent uniform draw per configured stratum",
                "range_deg": config["initial_yaw_range_deg"],
                "strata_deg": config["initial_yaw_strata_deg"],
                "seed": int(config["seed"]) + 1701,
            },
            "corner_ballast_kg": config["corner_ballast_kg"],
            "corner_visual_identity": {
                "rear_negative_y": "red circle",
                "front_negative_y": "blue double bars",
                "rear_positive_y": "yellow cross",
                "front_positive_y": "green diamond",
            },
        },
        "action_definition": {
            "type": "absolute_eef_setpoint_not_state",
            "vector": ["target_x_m", "target_y_m", "target_z_m", "target_rx_rad", "target_ry_rad", "target_rz_rad", "gripper_open"],
            "rotation": "fixed [0,0,0] command",
            "gripper": "fixed 0.0 closed in dataset convention",
            "simulator_boundary": "clipped 4*(absolute target - actual EEF); internal delta is not stored",
        },
        "physics_guarantees": {
            "gate": "50 kg free rigid MuJoCo frame with ordinary contact friction and damping; no pose locking",
            "stick": "free rigid body physically grasped by the Panda; no weld, suction, or mocap following",
            "after_frame_zero": "no qpos, qvel, pose, mass, friction, collision, or attachment writes",
        },
        "camera_resolution": int(config["camera_resolution"]),
        "fps": int(config["fps"]),
        "video_crf": int(config["video_crf"]),
        "episodes": rows,
    }

    def autosave() -> None:
        metadata["episodes_collected"] = len(rows)
        write_json(output / "mass_uneven_generation_metadata.json", metadata)
        write_jsonl(output / "meta" / "mass_uneven_episode_metadata.jsonl", rows)

    try:
        metadata["compiled_physics"] = None
        yaw_rng = np.random.default_rng(int(config["seed"]) + 1701)
        yaw_strata = [tuple(float(value) for value in bounds) for bounds in config["initial_yaw_strata_deg"]]
        if len(yaw_strata) != len(plans):
            raise ValueError(f"Expected one box-yaw stratum per plan: {len(yaw_strata)} strata for {len(plans)} plans")
        for plan_index, plan in enumerate(plans):
            sampled_plan = dict(plan)
            sampled_plan["interactions"] = list(plan["interactions"])
            yaw_low_deg, yaw_high_deg = yaw_strata[plan_index]
            sampled_plan["initial_yaw_deg"] = float(yaw_rng.uniform(yaw_low_deg, yaw_high_deg))
            records, metrics = rollout_episode(env, sampled_plan, config)
            if metadata["compiled_physics"] is None:
                metadata["compiled_physics"] = compiled_physics(env)
            task = [
                "mass-uneven rectangular block narrow-gate physical play",
                f"Explore with the thinner square stick using {sampled_plan['name']}.",
                "Probe the visibly identified corners to reveal the uneven mass response.",
                "Try to push the rectangle through the narrow opening with absolute EEF control.",
            ]
            episode_index = write_episode(
                dataset,
                records,
                task=task,
                fps=int(config["fps"]),
                jpeg_quality=int(config["jpeg_quality"]),
            )
            row = {
                "episode_index": int(episode_index),
                "plan_index": int(plan_index),
                "plan_name": str(sampled_plan["name"]),
                "initial_y_m": float(sampled_plan["initial_y_m"]),
                "initial_yaw_deg": float(sampled_plan["initial_yaw_deg"]),
                "interactions_commanded": sampled_plan["interactions"],
                "phase_segments": metrics["phase_segments"],
                "metrics": metrics,
            }
            rows.append(row)
            autosave()
            print(
                f"collect {len(rows):02d}/{len(plans):02d} plan={sampled_plan['name']} yaw0={sampled_plan['initial_yaw_deg']:+.2f}deg frames={metrics['frame_count']} "
                f"stick_block={metrics['stick_block_contact_frames']} gate_contact={metrics['block_gate_contact_frames']} "
                f"travel={metrics['block_displacement_m'] * 100:.1f}cm yaw={metrics['block_final_yaw_deg']:.1f}deg "
                f"passed={metrics['passed_gate']}",
                flush=True,
            )
    finally:
        env.close()
    autosave()
    print(f"dataset={output}")
    print(f"episodes={len(rows)}")


if __name__ == "__main__":
    main()
