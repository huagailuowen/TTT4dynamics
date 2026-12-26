#!/usr/bin/env python3
"""Render focused PNP previews varying only the final three joints and gripper."""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
import sys
import types
from typing import Any

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw


REPO_ROOT = Path(__file__).resolve().parents[1]
LIBERO_ROOT = REPO_ROOT.parent / "LIBERO"
BDDL = (
    REPO_ROOT
    / "generated_bddl/various_machine_dynamics/"
    "STATIC_TWO_PLATE_PNP_pick_from_white_plate_and_place_on_blue_plate.bddl"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "output/various_machine_dynamics/"
    "static_two_plate_last3_joint_gripper_pairs_2026-08-08_hai-machine"
)
DATA_ROOT = REPO_ROOT / "data/various_machine_dynamics"
FPS = 20
CAMERA_RESOLUTION = 224
SCENE_SEED = 20260808
SETTLE_STEPS = 20
NOMINAL_GRIPPER_CLOSURE = 0.5
NOMINAL_GRIPPER_CLOSE_ACTION = 2.0 * NOMINAL_GRIPPER_CLOSURE - 1.0
GRIPPER_CLOSE_STEPS = 16

os.environ.setdefault("LIBERO_CONFIG_PATH", str(LIBERO_ROOT / ".libero_config"))
if str(LIBERO_ROOT) not in sys.path:
    sys.path.insert(0, str(LIBERO_ROOT))

from libero.libero.envs import OffScreenRenderEnv
from libero.libero.envs.base_object import register_object
from libero.libero.envs.objects.google_scanned_objects import GoogleScannedObject
import robosuite.utils.transform_utils as transform_utils


@register_object
class FixedPlate(GoogleScannedObject):
    """Official LIBERO plate geometry compiled as a zero-DOF static fixture."""

    def __init__(self, name: str = "fixed_plate", joints: None = None):
        super().__init__(name=name, obj_name="plate", joints=joints)


@dataclass(frozen=True)
class MachineProfile:
    machine_id: str
    affected_joint_indices: tuple[int, ...]
    joint_initial_offset_deg: tuple[float, ...]
    joint_response_scale: tuple[float, ...]
    gripper_gain: float
    description: str

    def validate(self) -> None:
        count = len(self.affected_joint_indices)
        if count != len(self.joint_initial_offset_deg) or count != len(self.joint_response_scale):
            raise ValueError(f"Mismatched profile vectors for {self.machine_id}")
        if count > 3:
            raise ValueError(f"More than three affected joints in {self.machine_id}")
        if any(index not in (4, 5, 6) for index in self.affected_joint_indices):
            raise ValueError(
                f"Only final-three joint indices 4, 5, 6 may vary in {self.machine_id}"
            )
        if any(abs(offset) < 15.0 or abs(offset) > 30.0 for offset in self.joint_initial_offset_deg):
            raise ValueError(f"Joint offset must be within 15 to 30 degrees in {self.machine_id}")
        if any(scale < 0.75 or scale > 1.25 for scale in self.joint_response_scale):
            raise ValueError(f"Joint response scale outside [0.75, 1.25] in {self.machine_id}")
        if self.gripper_gain < 0.5 or self.gripper_gain > 1.25:
            raise ValueError(f"Gripper gain outside [0.5, 1.25] in {self.machine_id}")


PROFILES = (
    MachineProfile(
        machine_id="w01_joint5_only",
        affected_joint_indices=(4,),
        joint_initial_offset_deg=(20.0,),
        joint_response_scale=(0.78,),
        gripper_gain=1.0,
        description="Only joint index 4 has a +20 degree offset and 0.78x response.",
    ),
    MachineProfile(
        machine_id="w02_joint6_joint7",
        affected_joint_indices=(5, 6),
        joint_initial_offset_deg=(-20.0, 25.0),
        joint_response_scale=(0.80, 1.20),
        gripper_gain=1.0,
        description="The final two joints have opposite offsets and slow/fast responses.",
    ),
    MachineProfile(
        machine_id="w03_last3_mixed",
        affected_joint_indices=(4, 5, 6),
        joint_initial_offset_deg=(15.0, -25.0, 30.0),
        joint_response_scale=(0.80, 1.20, 0.85),
        gripper_gain=1.0,
        description="All final three joints have mixed offsets and response scales.",
    ),
    MachineProfile(
        machine_id="w04_sticky_gripper_only",
        affected_joint_indices=(),
        joint_initial_offset_deg=(),
        joint_response_scale=(),
        gripper_gain=0.5,
        description="All arm joints are nominal; absolute gripper closure is scaled by 0.5.",
    ),
    MachineProfile(
        machine_id="w05_last3_plus_sticky",
        affected_joint_indices=(4, 5, 6),
        joint_initial_offset_deg=(-20.0, 30.0, -25.0),
        joint_response_scale=(1.20, 0.80, 1.15),
        gripper_gain=0.5,
        description="All final three joints and the absolute gripper closure differ.",
    ),
)


@dataclass
class SceneGeometry:
    source_plate_position: np.ndarray
    target_plate_position: np.ndarray
    object_position: np.ndarray
    approach_target: np.ndarray
    grasp_target: np.ndarray
    lift_source_target: np.ndarray
    lift_target_target: np.ndarray
    place_target: np.ndarray
    retreat_target: np.ndarray


@dataclass
class RolloutResult:
    mode: str
    success: bool
    bddl_success: bool
    max_object_lift_m: float
    final_target_xy_error_m: float
    grasp_true_frames: int
    final_target_contact: bool
    final_object_speed_mps: float
    initial_object_position: list[float]
    final_object_position: list[float]
    initial_arm_qpos: list[float]
    final_arm_qpos: list[float]
    phase_counts: dict[str, int]
    frames_agent: list[np.ndarray]
    frames_wrist: list[np.ndarray]
    published_actions: np.ndarray
    effective_actions: np.ndarray
    arm_qpos: np.ndarray
    arm_qvel: np.ndarray
    eef_xyz: np.ndarray
    object_xyz: np.ndarray
    phases: list[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def object_pose(inner: Any, name: str) -> tuple[np.ndarray, np.ndarray]:
    obj = inner.get_object(name)
    if obj.joints:
        qpos = np.asarray(inner.sim.data.get_joint_qpos(obj.joints[-1]), dtype=np.float64)
        return qpos[:3].copy(), qpos[3:7].copy()
    body_id = inner.sim.model.body_name2id(obj.root_body)
    return (
        np.asarray(inner.sim.data.body_xpos[body_id], dtype=np.float64).copy(),
        np.asarray(inner.sim.data.body_xquat[body_id], dtype=np.float64).copy(),
    )


def object_speed(inner: Any, name: str) -> float:
    obj = inner.get_object(name)
    if not obj.joints:
        return 0.0
    qvel = np.asarray(inner.sim.data.get_joint_qvel(obj.joints[-1]), dtype=np.float64)
    return float(np.linalg.norm(qvel[:3]))


def objects_in_contact(inner: Any, first: str, second: str) -> bool:
    model = inner.sim.model
    first_prefix = first + "_"
    second_prefix = second + "_"
    for index in range(inner.sim.data.ncon):
        contact = inner.sim.data.contact[index]
        geom1 = model.geom_id2name(contact.geom1) or ""
        geom2 = model.geom_id2name(contact.geom2) or ""
        if (
            geom1.startswith(first_prefix) and geom2.startswith(second_prefix)
        ) or (
            geom1.startswith(second_prefix) and geom2.startswith(first_prefix)
        ):
            return True
    return False


def refresh_obs(inner: Any) -> dict[str, Any]:
    inner.sim.forward()
    return inner._get_observations()


def recolor_plates(inner: Any) -> None:
    model = inner.sim.model
    colors = {
        "plate_1": np.asarray([0.95, 0.95, 0.95, 1.0], dtype=np.float32),
        "plate_2": np.asarray([0.08, 0.32, 0.88, 1.0], dtype=np.float32),
    }
    for prefix, color in colors.items():
        visual_id = model.geom_name2id(f"{prefix}_g0")
        model.geom_matid[visual_id] = -1
        model.geom_rgba[visual_id] = color


def frame_images(obs: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    agent = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]).astype(np.uint8)
    wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]).astype(np.uint8)
    return agent, wrist


def eef_position(obs: dict[str, Any]) -> np.ndarray:
    return np.asarray(obs["robot0_eef_pos"], dtype=np.float64)


def is_grasping(inner: Any) -> bool:
    obj = inner.get_object("cream_cheese_1")
    try:
        return bool(inner._check_grasp(gripper=inner.robots[0].gripper, object_geoms=obj))
    except Exception:
        return False


def bddl_success(inner: Any) -> bool:
    try:
        return bool(inner._check_success())
    except Exception:
        return False


def cart_action(
    obs: dict[str, Any],
    target: np.ndarray,
    gripper: float,
    gain: float = 14.0,
    max_action: float = 1.0,
    desired_quat_xyzw: np.ndarray | None = None,
) -> np.ndarray:
    action = np.zeros(7, dtype=np.float64)
    action[:3] = np.clip(
        gain * (np.asarray(target, dtype=np.float64) - eef_position(obs)),
        -float(max_action),
        float(max_action),
    )
    if desired_quat_xyzw is not None:
        desired = np.asarray(desired_quat_xyzw, dtype=np.float64)
        desired /= np.linalg.norm(desired)
        current = np.asarray(obs["robot0_eef_quat"], dtype=np.float64)
        current /= np.linalg.norm(current)
        error_quat = transform_utils.quat_distance(desired, current).astype(np.float64)
        if error_quat[3] < 0.0:
            error_quat *= -1.0
        rotation_vector = transform_utils.quat2axisangle(error_quat)
        action[3:6] = np.clip(rotation_vector / 0.5, -1.0, 1.0)
    action[-1] = float(gripper)
    return action


class MachineEnv:
    def __init__(
        self,
        profile: MachineProfile,
        seed: int,
        source_plate_xy: np.ndarray | None = None,
    ):
        profile.validate()
        self.profile = profile
        self.env = OffScreenRenderEnv(
            bddl_file_name=str(BDDL),
            camera_heights=CAMERA_RESOLUTION,
            camera_widths=CAMERA_RESOLUTION,
        )
        self.env.seed(int(seed))
        self.inner = self.env.env
        self.obs = self.env.reset()
        self._install_absolute_gripper_position_control()
        recolor_plates(self.inner)
        for plate_name in ("plate_1", "plate_2"):
            plate = self.inner.get_object(plate_name)
            body_id = self.inner.sim.model.body_name2id(plate.root_body)
            if plate.joints or self.inner.sim.model.body_dofnum[body_id] != 0:
                raise RuntimeError(f"{plate_name} must be a fixed, zero-DOF fixture")
        self._set_source_plate_xy(source_plate_xy)
        self._initialize_payload_above_source_plate()
        self._apply_actuator_response_scales()
        for _ in range(SETTLE_STEPS):
            idle = np.zeros(7, dtype=np.float64)
            idle[-1] = -1.0
            self.obs, _, _, _ = self.env.step(idle)
        if not objects_in_contact(self.inner, "cream_cheese_1", "plate_1"):
            raise RuntimeError("Payload did not physically settle on the source plate")
        if object_speed(self.inner, "cream_cheese_1") > 0.01:
            raise RuntimeError("Payload is not stationary after physical settling")
        self._apply_initial_joint_offsets()
        self.obs = refresh_obs(self.inner)

    @property
    def robot(self) -> Any:
        return self.inner.robots[0]

    def _install_absolute_gripper_position_control(self) -> None:
        """Map the last action dimension to an absolute finger-position target."""

        def format_action(gripper: Any, action: np.ndarray) -> np.ndarray:
            command = float(np.clip(np.asarray(action).reshape(-1)[0], -1.0, 1.0))
            closure = 0.5 * (command + 1.0)
            gripper.current_action = np.asarray(
                [1.0 - 2.0 * closure, -1.0 + 2.0 * closure],
                dtype=np.float64,
            )
            return gripper.current_action

        gripper = self.robot.gripper
        gripper.format_action = types.MethodType(format_action, gripper)
        gripper.current_action = np.asarray([1.0, -1.0], dtype=np.float64)

    def _initialize_payload_above_source_plate(self) -> None:
        """Set the reset state once, then leave the payload free for the full rollout."""
        source_position, _ = object_pose(self.inner, "plate_1")
        payload = self.inner.get_object("cream_cheese_1")
        qpos = np.asarray(
            self.inner.sim.data.get_joint_qpos(payload.joints[-1]), dtype=np.float64
        ).copy()
        qpos[:3] = source_position + np.asarray([0.0, 0.0, 0.10])
        self.inner.sim.data.set_joint_qpos(payload.joints[-1], qpos)
        self.inner.sim.data.set_joint_qvel(
            payload.joints[-1], np.zeros(6, dtype=np.float64)
        )
        self.inner.sim.forward()

    def _set_source_plate_xy(self, source_plate_xy: np.ndarray | None) -> None:
        """Configure the fixed source fixture once during reset."""
        if source_plate_xy is None:
            return
        source_xy = np.asarray(source_plate_xy, dtype=np.float64)
        if source_xy.shape != (2,):
            raise ValueError(f"source_plate_xy must have shape (2,), got {source_xy.shape}")
        if abs(float(source_xy[0])) > 0.30 or abs(float(source_xy[1])) > 0.30:
            raise ValueError(f"source plate position is outside the preview workspace: {source_xy}")
        plate = self.inner.get_object("plate_1")
        body_id = self.inner.sim.model.body_name2id(plate.root_body)
        self.inner.sim.model.body_pos[body_id, :2] = source_xy
        self.inner.sim.forward()

    def _apply_initial_joint_offsets(self) -> None:
        if not self.profile.affected_joint_indices:
            return
        qpos_indexes = np.asarray(self.robot._ref_joint_pos_indexes, dtype=np.int64)
        qvel_indexes = np.asarray(self.robot._ref_joint_vel_indexes, dtype=np.int64)
        for local_index, offset_deg in zip(
            self.profile.affected_joint_indices,
            self.profile.joint_initial_offset_deg,
        ):
            self.inner.sim.data.qpos[qpos_indexes[local_index]] += math.radians(float(offset_deg))
            self.inner.sim.data.qvel[qvel_indexes[local_index]] = 0.0
        self.inner.sim.forward()
        self.robot.controller.update_initial_joints(self.arm_qpos())
        self.robot.controller.update(force=True)
        self.robot.controller.reset_goal()

    def _apply_actuator_response_scales(self) -> None:
        dof_indexes = np.asarray(self.robot._ref_joint_vel_indexes, dtype=np.int64)
        for local_index, scale in zip(
            self.profile.affected_joint_indices,
            self.profile.joint_response_scale,
        ):
            dof_index = dof_indexes[local_index]
            self.inner.sim.model.dof_damping[dof_index] /= float(scale)
            self.inner.sim.model.dof_armature[dof_index] /= float(scale) ** 2

    def arm_qpos(self) -> np.ndarray:
        return np.asarray(self.inner.sim.data.qpos)[self.robot._ref_joint_pos_indexes].copy()

    def arm_qvel(self) -> np.ndarray:
        return np.asarray(self.inner.sim.data.qvel)[self.robot._ref_joint_vel_indexes].copy()

    def step(self, published_action: np.ndarray) -> tuple[dict[str, Any], np.ndarray]:
        published = np.asarray(published_action, dtype=np.float64)
        effective = published.copy()
        published_gripper = float(np.clip(published[-1], -1.0, 1.0))
        requested_closure = 0.5 * (published_gripper + 1.0)
        executed_closure = float(
            np.clip(requested_closure * self.profile.gripper_gain, 0.0, 1.0)
        )
        effective[-1] = 2.0 * executed_closure - 1.0
        self.obs, _, _, _ = self.env.step(effective)
        return self.obs, effective

    def close(self) -> None:
        self.env.close()


def scene_geometry(machine: MachineEnv) -> SceneGeometry:
    source_plate, _ = object_pose(machine.inner, "plate_1")
    target_plate, _ = object_pose(machine.inner, "plate_2")
    payload, _ = object_pose(machine.inner, "cream_cheese_1")
    payload_above_plate = float(payload[2] - source_plate[2])
    grasp_z = float(payload[2] + 0.010)
    lift_z = float(payload[2] + 0.130)
    place_z = float(target_plate[2] + payload_above_plate + 0.004)
    return SceneGeometry(
        source_plate_position=source_plate,
        target_plate_position=target_plate,
        object_position=payload,
        approach_target=np.asarray([payload[0], payload[1], payload[2] + 0.055]),
        grasp_target=np.asarray([payload[0], payload[1], grasp_z]),
        lift_source_target=np.asarray([payload[0], payload[1], lift_z]),
        lift_target_target=np.asarray([target_plate[0], target_plate[1], lift_z]),
        place_target=np.asarray([target_plate[0], target_plate[1], place_z]),
        retreat_target=np.asarray([target_plate[0], target_plate[1], lift_z]),
    )


def nominal_phase_plan(
    geometry: SceneGeometry,
) -> list[tuple[str, np.ndarray | None, float, int, int, float]]:
    return [
        ("approach", geometry.approach_target, -1.0, 4, 36, 0.010),
        ("descend", geometry.grasp_target, -1.0, 4, 24, 0.007),
        (
            "close",
            geometry.grasp_target,
            NOMINAL_GRIPPER_CLOSE_ACTION,
            GRIPPER_CLOSE_STEPS,
            GRIPPER_CLOSE_STEPS,
            0.007,
        ),
        ("lift", geometry.lift_source_target, NOMINAL_GRIPPER_CLOSE_ACTION, 4, 32, 0.012),
        ("transfer", geometry.lift_target_target, NOMINAL_GRIPPER_CLOSE_ACTION, 4, 45, 0.012),
        ("lower", geometry.place_target, NOMINAL_GRIPPER_CLOSE_ACTION, 4, 40, 0.006),
        ("release", geometry.place_target, -1.0, 16, 16, 0.009),
        ("retreat", geometry.retreat_target, -1.0, 4, 32, 0.012),
        ("settle", None, -1.0, 10, 10, 0.0),
    ]


def generate_nominal_actions(
    source_plate_xy: np.ndarray | None = None,
    scene_seed: int = SCENE_SEED,
) -> tuple[np.ndarray, list[str], dict[str, Any]]:
    profile = MachineProfile("nominal", (), (), (), 1.0, "Standard machine")
    machine = MachineEnv(profile, scene_seed, source_plate_xy=source_plate_xy)
    try:
        geometry = scene_geometry(machine)
        initial_eef_quat_xyzw = np.asarray(
            machine.obs["robot0_eef_quat"], dtype=np.float64
        ).copy()
        actions: list[np.ndarray] = []
        phases: list[str] = []
        max_lift = float(geometry.object_position[2])
        for phase, target, gripper, minimum_steps, maximum_steps, tolerance in nominal_phase_plan(geometry):
            stable = 0
            for step in range(maximum_steps):
                if target is None:
                    action = np.zeros(7, dtype=np.float64)
                    action[-1] = gripper
                else:
                    action = cart_action(machine.obs, target, gripper)
                actions.append(action.copy())
                phases.append(phase)
                machine.step(action)
                payload, _ = object_pose(machine.inner, "cream_cheese_1")
                max_lift = max(max_lift, float(payload[2]))
                if target is None:
                    continue
                error = float(np.linalg.norm(eef_position(machine.obs) - target))
                stable = stable + 1 if error <= tolerance else 0
                if (
                    phase == "lower"
                    and step + 1 >= minimum_steps
                    and objects_in_contact(machine.inner, "cream_cheese_1", "plate_2")
                ):
                    placed_payload, _ = object_pose(machine.inner, "cream_cheese_1")
                    target_rest_z = geometry.target_plate_position[2] + (
                        geometry.object_position[2] - geometry.source_plate_position[2]
                    )
                    if placed_payload[2] <= target_rest_z + 0.002:
                        break
                fixed_duration = phase in {"close", "release"}
                if not fixed_duration and step + 1 >= minimum_steps and stable >= 2:
                    break
        final_payload, _ = object_pose(machine.inner, "cream_cheese_1")
        error = float(np.linalg.norm(final_payload[:2] - geometry.target_plate_position[:2]))
        success = bool(
            error <= 0.085
            and max_lift - geometry.object_position[2] >= 0.05
            and objects_in_contact(machine.inner, "cream_cheese_1", "plate_2")
            and bddl_success(machine.inner)
        )
        if not success:
            raise RuntimeError(
                f"Nominal action calibration failed: target_error={error:.4f}, "
                f"lift={max_lift - geometry.object_position[2]:.4f}"
            )
        metadata = {
            "initial_object_position": geometry.object_position.astype(float).tolist(),
            "source_plate_position": geometry.source_plate_position.astype(float).tolist(),
            "target_plate_position": geometry.target_plate_position.astype(float).tolist(),
            "final_object_position": final_payload.astype(float).tolist(),
            "target_xy_error_m": error,
            "max_object_lift_m": max_lift - float(geometry.object_position[2]),
            "steps": len(actions),
            "initial_eef_quat_xyzw": initial_eef_quat_xyzw.astype(float).tolist(),
        }
        return np.asarray(actions, dtype=np.float64), phases, metadata
    finally:
        machine.close()


def append_step(
    machine: MachineEnv,
    phase: str,
    published: np.ndarray,
    storage: dict[str, list[Any]],
) -> None:
    agent, wrist = frame_images(machine.obs)
    payload, _ = object_pose(machine.inner, "cream_cheese_1")
    storage["frames_agent"].append(agent)
    storage["frames_wrist"].append(wrist)
    storage["published_actions"].append(np.asarray(published, dtype=np.float64).copy())
    storage["arm_qpos"].append(machine.arm_qpos())
    storage["arm_qvel"].append(machine.arm_qvel())
    storage["eef_xyz"].append(eef_position(machine.obs))
    storage["object_xyz"].append(payload)
    storage["grasping"].append(is_grasping(machine.inner))
    storage["phases"].append(phase)
    _, effective = machine.step(published)
    storage["effective_actions"].append(effective.copy())


def empty_storage() -> dict[str, list[Any]]:
    return {
        "frames_agent": [],
        "frames_wrist": [],
        "published_actions": [],
        "effective_actions": [],
        "arm_qpos": [],
        "arm_qvel": [],
        "eef_xyz": [],
        "object_xyz": [],
        "grasping": [],
        "phases": [],
    }


def finalize_rollout(
    machine: MachineEnv,
    mode: str,
    geometry: SceneGeometry,
    initial_qpos: np.ndarray,
    storage: dict[str, list[Any]],
) -> RolloutResult:
    final_payload, _ = object_pose(machine.inner, "cream_cheese_1")
    object_xyz = np.asarray(storage["object_xyz"], dtype=np.float64)
    max_lift = float(object_xyz[:, 2].max() - geometry.object_position[2])
    error = float(np.linalg.norm(final_payload[:2] - geometry.target_plate_position[:2]))
    grasp_frames = int(np.count_nonzero(storage["grasping"]))
    target_contact = objects_in_contact(machine.inner, "cream_cheese_1", "plate_2")
    final_speed = object_speed(machine.inner, "cream_cheese_1")
    reached_bddl_goal = bddl_success(machine.inner)
    success = bool(
        error <= 0.085
        and max_lift >= 0.05
        and grasp_frames > 0
        and target_contact
        and final_speed <= 0.05
        and reached_bddl_goal
    )
    phase_counts: dict[str, int] = {}
    for phase in storage["phases"]:
        phase_counts[phase] = phase_counts.get(phase, 0) + 1
    return RolloutResult(
        mode=mode,
        success=success,
        bddl_success=reached_bddl_goal,
        max_object_lift_m=max_lift,
        final_target_xy_error_m=error,
        grasp_true_frames=grasp_frames,
        final_target_contact=target_contact,
        final_object_speed_mps=final_speed,
        initial_object_position=geometry.object_position.astype(float).tolist(),
        final_object_position=final_payload.astype(float).tolist(),
        initial_arm_qpos=initial_qpos.astype(float).tolist(),
        final_arm_qpos=machine.arm_qpos().astype(float).tolist(),
        phase_counts=phase_counts,
        frames_agent=storage["frames_agent"],
        frames_wrist=storage["frames_wrist"],
        published_actions=np.asarray(storage["published_actions"], dtype=np.float32),
        effective_actions=np.asarray(storage["effective_actions"], dtype=np.float32),
        arm_qpos=np.asarray(storage["arm_qpos"], dtype=np.float32),
        arm_qvel=np.asarray(storage["arm_qvel"], dtype=np.float32),
        eef_xyz=np.asarray(storage["eef_xyz"], dtype=np.float32),
        object_xyz=object_xyz.astype(np.float32),
        phases=list(storage["phases"]),
    )


def run_standard(
    profile: MachineProfile,
    nominal_actions: np.ndarray,
    nominal_phases: list[str],
    source_plate_xy: np.ndarray | None = None,
    scene_seed: int = SCENE_SEED,
) -> RolloutResult:
    machine = MachineEnv(profile, scene_seed, source_plate_xy=source_plate_xy)
    try:
        geometry = scene_geometry(machine)
        initial_qpos = machine.arm_qpos()
        storage = empty_storage()
        for phase, action in zip(nominal_phases, nominal_actions):
            append_step(machine, phase, action, storage)
        return finalize_rollout(machine, "standard_action", geometry, initial_qpos, storage)
    finally:
        machine.close()


def run_repaired(
    profile: MachineProfile,
    desired_eef_quat_xyzw: np.ndarray | None = None,
    source_plate_xy: np.ndarray | None = None,
    scene_seed: int = SCENE_SEED,
) -> RolloutResult:
    machine = MachineEnv(profile, scene_seed, source_plate_xy=source_plate_xy)
    try:
        geometry = scene_geometry(machine)
        initial_qpos = machine.arm_qpos()
        storage = empty_storage()
        repaired_open_action = -1.0
        repaired_requested_closure = float(
            np.clip(NOMINAL_GRIPPER_CLOSURE / profile.gripper_gain, 0.0, 1.0)
        )
        repaired_close_action = 2.0 * repaired_requested_closure - 1.0
        phase_plan = [
            ("approach", geometry.approach_target, repaired_open_action, 4, 45, 0.012),
            ("descend", geometry.grasp_target, repaired_open_action, 4, 30, 0.008),
            (
                "close",
                geometry.grasp_target,
                repaired_close_action,
                GRIPPER_CLOSE_STEPS,
                GRIPPER_CLOSE_STEPS,
                0.008,
            ),
            ("lift", geometry.lift_source_target, repaired_close_action, 4, 40, 0.014),
            ("transfer", geometry.lift_target_target, repaired_close_action, 4, 50, 0.014),
            ("lower", geometry.place_target, repaired_close_action, 4, 50, 0.006),
            ("release", geometry.place_target, repaired_open_action, 16, 16, 0.011),
            ("retreat", geometry.retreat_target, repaired_open_action, 4, 30, 0.014),
        ]
        carried_eef_minus_object_xy: np.ndarray | None = None
        for phase, target, gripper, minimum_steps, maximum_steps, tolerance in phase_plan:
            stable = 0
            for step in range(maximum_steps):
                if phase == "release" and step == 0:
                    target = eef_position(machine.obs).copy()
                    target[2] = max(float(geometry.place_target[2]), float(target[2] - 0.006))
                if phase == "retreat" and step == 0:
                    target = eef_position(machine.obs).copy()
                    target[2] = geometry.retreat_target[2]
                command_target = np.asarray(target, dtype=np.float64).copy()
                object_xy_error = 0.0
                if phase in {"transfer", "lower"} and is_grasping(machine.inner):
                    payload, _ = object_pose(machine.inner, "cream_cheese_1")
                    if carried_eef_minus_object_xy is None:
                        carried_eef_minus_object_xy = eef_position(machine.obs)[:2] - payload[:2]
                    command_target[:2] = (
                        geometry.target_plate_position[:2] + carried_eef_minus_object_xy
                    )
                    if profile.affected_joint_indices:
                        command_target[0] += 0.025
                    object_xy_error = float(
                        np.linalg.norm(payload[:2] - geometry.target_plate_position[:2])
                    )
                gain = 16.0 if profile.affected_joint_indices else 12.0
                max_action = 0.90 if profile.affected_joint_indices else 0.80
                action = cart_action(
                    machine.obs,
                    command_target,
                    gripper,
                    gain=gain,
                    max_action=max_action,
                    desired_quat_xyzw=desired_eef_quat_xyzw,
                )
                append_step(machine, phase, action, storage)
                error = float(np.linalg.norm(eef_position(machine.obs) - command_target))
                if phase == "lower":
                    placed_payload, _ = object_pose(machine.inner, "cream_cheese_1")
                    target_rest_z = geometry.target_plate_position[2] + (
                        geometry.object_position[2] - geometry.source_plate_position[2]
                    )
                    reached = (
                        objects_in_contact(machine.inner, "cream_cheese_1", "plate_2")
                        and object_xy_error <= 0.020
                        and placed_payload[2] <= target_rest_z + 0.002
                    )
                elif phase == "transfer":
                    reached = (
                        abs(float(eef_position(machine.obs)[2] - command_target[2])) <= tolerance
                        and object_xy_error <= 0.012
                    )
                else:
                    reached = error <= tolerance
                stable = stable + 1 if reached else 0
                if phase == "close":
                    if step + 1 >= minimum_steps:
                        break
                    continue
                if step + 1 >= minimum_steps and stable >= 2:
                    break
        for _ in range(10):
            action = np.zeros(7, dtype=np.float64)
            action[-1] = repaired_open_action
            hold_target = eef_position(machine.obs)
            action = cart_action(
                machine.obs,
                hold_target,
                repaired_open_action,
                gain=8.0,
                max_action=0.25,
                desired_quat_xyzw=desired_eef_quat_xyzw,
            )
            append_step(machine, "settle", action, storage)
        return finalize_rollout(machine, "repaired_action", geometry, initial_qpos, storage)
    finally:
        machine.close()


def result_summary(result: RolloutResult) -> dict[str, Any]:
    return {
        "mode": result.mode,
        "success": result.success,
        "bddl_success": result.bddl_success,
        "frames": len(result.phases),
        "max_object_lift_m": result.max_object_lift_m,
        "final_target_xy_error_m": result.final_target_xy_error_m,
        "grasp_true_frames_proxy": result.grasp_true_frames,
        "final_target_contact": result.final_target_contact,
        "final_object_speed_mps": result.final_object_speed_mps,
        "initial_object_position": result.initial_object_position,
        "final_object_position": result.final_object_position,
        "initial_arm_qpos": result.initial_arm_qpos,
        "final_arm_qpos": result.final_arm_qpos,
        "phase_counts": result.phase_counts,
    }


def labeled_frame(frame: np.ndarray, title: str, success: bool) -> np.ndarray:
    image = Image.new("RGB", (CAMERA_RESOLUTION, CAMERA_RESOLUTION + 32), (18, 18, 18))
    image.paste(Image.fromarray(frame), (0, 32))
    draw = ImageDraw.Draw(image)
    color = (80, 220, 110) if success else (245, 90, 80)
    draw.text((7, 8), f"{title} | {'SUCCESS' if success else 'FAIL'}", fill=color)
    return np.asarray(image, dtype=np.uint8)


def write_pair_video(
    path: Path,
    standard_frames: list[np.ndarray],
    repaired_frames: list[np.ndarray],
    standard_success: bool,
    repaired_success: bool,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame_count = max(len(standard_frames), len(repaired_frames))
    writer = imageio.get_writer(
        path,
        fps=FPS,
        codec="libx264",
        pixelformat="yuv420p",
        ffmpeg_params=["-crf", "18", "-preset", "medium"],
    )
    try:
        for index in range(frame_count):
            standard = standard_frames[min(index, len(standard_frames) - 1)]
            repaired = repaired_frames[min(index, len(repaired_frames) - 1)]
            pair = np.concatenate(
                [
                    labeled_frame(standard, "STANDARD ACTION", standard_success),
                    labeled_frame(repaired, "REPAIRED ACTION", repaired_success),
                ],
                axis=1,
            )
            writer.append_data(pair)
    finally:
        writer.close()


def write_action_artifacts(
    output: Path,
    profile: MachineProfile,
    standard: RolloutResult,
    repaired: RolloutResult,
) -> dict[str, Any]:
    npz_path = output / f"{profile.machine_id}_published_and_effective_actions.npz"
    np.savez_compressed(
        npz_path,
        standard_published_action=standard.published_actions,
        standard_effective_action=standard.effective_actions,
        standard_arm_qpos=standard.arm_qpos,
        standard_arm_qvel=standard.arm_qvel,
        standard_eef_xyz=standard.eef_xyz,
        standard_object_xyz=standard.object_xyz,
        repaired_published_action=repaired.published_actions,
        repaired_effective_action=repaired.effective_actions,
        repaired_arm_qpos=repaired.arm_qpos,
        repaired_arm_qvel=repaired.arm_qvel,
        repaired_eef_xyz=repaired.eef_xyz,
        repaired_object_xyz=repaired.object_xyz,
    )
    overlap = min(len(standard.published_actions), len(repaired.published_actions))
    difference = repaired.published_actions[:overlap] - standard.published_actions[:overlap]
    return {
        "artifact": str(npz_path),
        "overlap_frames": overlap,
        "published_action_mean_abs_difference": np.abs(difference).mean(axis=0).astype(float).tolist(),
        "published_action_max_abs_difference": np.abs(difference).max(axis=0).astype(float).tolist(),
        "standard_published_action_range": {
            "min": standard.published_actions.min(axis=0).astype(float).tolist(),
            "max": standard.published_actions.max(axis=0).astype(float).tolist(),
        },
        "repaired_published_action_range": {
            "min": repaired.published_actions.min(axis=0).astype(float).tolist(),
            "max": repaired.published_actions.max(axis=0).astype(float).tolist(),
        },
    }


def main() -> None:
    args = parse_args()
    output = args.output.resolve()
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(output)
        import shutil

        shutil.rmtree(output)
    output.mkdir(parents=True)
    DATA_ROOT.mkdir(parents=True, exist_ok=True)

    nominal_actions, nominal_phases, nominal_metadata = generate_nominal_actions()
    np.save(output / "nominal_standard_published_actions.npy", nominal_actions.astype(np.float32))
    manifest: dict[str, Any] = {
        "created_for_machine": "hai-machine",
        "date": "2026-08-08",
        "task": "static two-plate physical pick-and-place",
        "scope_constraint": (
            "Only arm joint indices 4, 5, 6 and absolute gripper closure may vary; "
            "joint indices 0 through 3 remain nominal in every profile."
        ),
        "physics_policy": (
            "Plates are zero-DOF MJCF fixtures. The payload remains a free body for the entire "
            "rollout after one reset-state placement above the source plate; no per-step qpos "
            "writeback, attachment, support insertion, or target snapping is used."
        ),
        "bddl": str(BDDL),
        "scene_seed": SCENE_SEED,
        "camera_resolution_per_view": CAMERA_RESOLUTION,
        "fps": FPS,
        "video_crf": 18,
        "pair_semantics": {
            "standard": "Replay the exact nominal published action sequence on the tolerant machine.",
            "repaired": "Keep the same machine tolerances and publish feedback and calibration-compensated actions.",
            "gripper_repair": (
                "The last action is absolute: -1/0/+1 requests 0%/50%/100% closure. "
                "Nominal action 0 reaches 50% on a standard gripper but only 25% on a "
                "0.5x sticky gripper; repaired action +1 restores 50% physical closure."
            ),
            "arm_repair": "Use measured EEF feedback and hold waypoints until the altered joints reach the target.",
        },
        "gripper_response_implementation": (
            "Each command directly sets an absolute Panda position-actuator target. "
            "Machine gripper_gain scales absolute closure, and repeating a command does not "
            "accumulate travel. MuJoCo alone resolves finger and placement contacts."
        ),
        "joint_response_implementation": (
            "Selected-joint MuJoCo damping is scaled by 1/s and armature by 1/s^2; "
            "gravity-compensation actuator gear is unchanged."
        ),
        "nominal_action_calibration": nominal_metadata,
        "profiles": [],
    }

    for profile in PROFILES:
        print(f"[{profile.machine_id}] standard action", flush=True)
        standard = run_standard(profile, nominal_actions, nominal_phases)
        print(f"[{profile.machine_id}] repaired action", flush=True)
        repaired = run_repaired(
            profile,
            desired_eef_quat_xyzw=np.asarray(
                nominal_metadata["initial_eef_quat_xyzw"], dtype=np.float64
            ),
        )
        initial_scene_error = float(
            np.max(
                np.abs(
                    np.asarray(standard.initial_object_position)
                    - np.asarray(repaired.initial_object_position)
                )
            )
        )
        if initial_scene_error > 1e-8:
            raise RuntimeError(f"Pair scene mismatch for {profile.machine_id}: {initial_scene_error}")

        agent_video = output / f"{profile.machine_id}_pair_agentview.mp4"
        wrist_video = output / f"{profile.machine_id}_pair_wrist.mp4"
        write_pair_video(
            agent_video,
            standard.frames_agent,
            repaired.frames_agent,
            standard.success,
            repaired.success,
        )
        write_pair_video(
            wrist_video,
            standard.frames_wrist,
            repaired.frames_wrist,
            standard.success,
            repaired.success,
        )
        action_artifacts = write_action_artifacts(output, profile, standard, repaired)
        pair_summary = {
            "machine_profile": asdict(profile),
            "affected_component_count": len(profile.affected_joint_indices)
            + int(profile.gripper_gain != 1.0),
            "same_initial_scene_max_error": initial_scene_error,
            "standard": result_summary(standard),
            "repaired": result_summary(repaired),
            "action_comparison": action_artifacts,
            "videos": {
                "agentview_pair": str(agent_video),
                "wrist_pair": str(wrist_video),
            },
        }
        summary_path = output / f"{profile.machine_id}_pair_summary.json"
        summary_path.write_text(json.dumps(pair_summary, indent=2) + "\n", encoding="utf-8")
        manifest["profiles"].append(pair_summary)
        print(
            f"[{profile.machine_id}] standard={standard.success} "
            f"repair={repaired.success} standard_err={standard.final_target_xy_error_m:.3f} "
            f"repair_err={repaired.final_target_xy_error_m:.3f}",
            flush=True,
        )

    if not all(row["repaired"]["success"] for row in manifest["profiles"]):
        failed = [
            row["machine_profile"]["machine_id"]
            for row in manifest["profiles"]
            if not row["repaired"]["success"]
        ]
        raise RuntimeError(f"Repaired preview failed for: {failed}")

    manifest_path = output / "preview_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": "complete",
        "output": str(output),
        "data_root_created": str(DATA_ROOT),
        "pairs": len(PROFILES),
        "manifest": str(manifest_path),
        "outcomes": [
            {
                "machine_id": row["machine_profile"]["machine_id"],
                "standard_success": row["standard"]["success"],
                "repaired_success": row["repaired"]["success"],
            }
            for row in manifest["profiles"]
        ],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
