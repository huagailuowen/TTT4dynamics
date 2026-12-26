#!/usr/bin/env python3
"""Collect 20 machine variants x 30 shared absolute-EEF actions as LeRobot.

The stored 7-D action is always an absolute target:
    [target_xyz_m, target_axis_angle_rad, absolute_gripper_closure]

LIBERO still requires a per-step OSC command. That command is produced internally
from feedback and is deliberately not stored as the training action.

Scene placement is performed only during reset. All recorded interaction uses
MuJoCo contact; there is no object attachment, qpos tracking, or collision ban.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import shutil
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
from PIL import Image


REPO = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO / "configs/various_machine_dynamics/20machine_30action_absolute_eef_600eps_2026-08-14_hai-machine.json"
OUTPUT_DEFAULT = REPO / "data/various_machine_dynamics/libero_20machine_30action_absolute_eef_600eps_lerobot_2026-08-14_hai-machine"
TRIPLE_SCRIPT = REPO / "scripts/render_libero_last2_joint_gripper_triple_previews_2026-08-13_hai-machine.py"
PUSH_BDDL = REPO / "generated_bddl/various_machine_dynamics/STATIC_TABLETOP_LIGHT_PUSH_2026-08-14_hai-machine.bddl"
PNP_BDDL = REPO / "generated_bddl/various_machine_dynamics/STATIC_TWO_PLATE_PNP_pick_from_white_plate_and_place_on_blue_plate.bddl"


def load_local_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


triple = load_local_module("ttt4d_last2_triple_base", TRIPLE_SCRIPT)
base = triple.base

from lerobot.datasets.lerobot_dataset import LeRobotDataset
import lerobot.datasets.lerobot_dataset as lerobot_dataset_module
import lerobot.datasets.video_utils as lerobot_video_utils


FPS = 20
RESOLUTION = 224
AXIS_ACTION_NAMES = [
    "eef_target_x_m",
    "eef_target_y_m",
    "eef_target_z_m",
    "eef_target_axis_x_rad",
    "eef_target_axis_y_rad",
    "eef_target_axis_z_rad",
    "gripper_absolute_closure",
]
TASK_NAMES = ("wrist_play", "tabletop_push", "physical_pick_place")
TASK_PROMPTS = {
    "wrist_play": "move and rotate the wrist while opening and closing the gripper",
    "tabletop_push": "push the block across the table",
    "physical_pick_place": "physically grasp the object from the white plate and place it on the blue plate",
}


def install_high_quality_video_encoder(crf: int) -> None:
    original = lerobot_video_utils.encode_video_frames

    def encode_with_crf(*args, **kwargs):
        kwargs["vcodec"] = "h264"
        kwargs["crf"] = int(crf)
        return original(*args, **kwargs)

    lerobot_dataset_module.encode_video_frames = encode_with_crf


def jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return value


def normalize_quat_xyzw(q: Iterable[float]) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n < 1e-10:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return q / n


def quat_mul_xyzw(a: Iterable[float], b: Iterable[float]) -> np.ndarray:
    ax, ay, az, aw = normalize_quat_xyzw(a)
    bx, by, bz, bw = normalize_quat_xyzw(b)
    return normalize_quat_xyzw(
        np.array(
            [
                aw * bx + ax * bw + ay * bz - az * by,
                aw * by - ax * bz + ay * bw + az * bx,
                aw * bz + ax * by - ay * bx + az * bw,
                aw * bw - ax * bx - ay * by - az * bz,
            ]
        )
    )


def rotvec_to_quat_xyzw(rotvec: Iterable[float]) -> np.ndarray:
    rv = np.asarray(rotvec, dtype=np.float64)
    angle = float(np.linalg.norm(rv))
    if angle < 1e-10:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    axis = rv / angle
    return normalize_quat_xyzw(np.r_[axis * math.sin(0.5 * angle), math.cos(0.5 * angle)])


def quat_to_continuous_rotvec(q: Iterable[float], previous_q: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    q = normalize_quat_xyzw(q)
    if previous_q is not None and float(np.dot(q, previous_q)) < 0.0:
        q = -q
    v = q[:3]
    n = float(np.linalg.norm(v))
    if n < 1e-10:
        return np.zeros(3, dtype=np.float64), q
    angle = 2.0 * math.atan2(n, float(q[3]))
    return v / n * angle, q


def smoothstep01(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def interpolate(a: np.ndarray, b: np.ndarray, frames: int, smooth: bool = True) -> np.ndarray:
    t = np.linspace(0.0, 1.0, max(1, int(frames)), endpoint=True)
    if smooth:
        t = smoothstep01(t)
    return a[None, :] + (b - a)[None, :] * t[:, None]


@dataclass(frozen=True)
class MachineConfig:
    index: int
    joint5_offset_deg: float
    joint6_offset_deg: float
    joint5_response_scale: float
    joint6_response_scale: float
    gripper_gain: float

    @property
    def vector(self) -> np.ndarray:
        return np.asarray(
            [
                self.joint5_offset_deg,
                self.joint6_offset_deg,
                self.joint5_response_scale,
                self.joint6_response_scale,
                self.gripper_gain,
            ],
            dtype=np.float32,
        )


@dataclass
class ActionTemplate:
    index: int
    task: str
    local_index: int
    seed: int
    scene: dict[str, Any]
    actions: np.ndarray
    phase_indices: np.ndarray
    controller_gain: float = 20.0
    controller_max_action: float = 0.25


def latin_hypercube(rng: np.random.Generator, count: int, low: float, high: float) -> np.ndarray:
    bins = (np.arange(count, dtype=np.float64) + rng.random(count)) / count
    return low + (high - low) * bins[rng.permutation(count)]


def make_machine_configs(seed: int, count: int = 20) -> list[MachineConfig]:
    rng = np.random.default_rng(seed + 11)
    columns = [
        latin_hypercube(rng, count, -20.0, 20.0),
        latin_hypercube(rng, count, -20.0, 20.0),
        latin_hypercube(rng, count, 0.75, 1.25),
        latin_hypercube(rng, count, 0.75, 1.25),
        latin_hypercube(rng, count, 0.50, 1.25),
    ]
    return [
        MachineConfig(i, *(float(column[i]) for column in columns))
        for i in range(count)
    ]


class SceneRuntime:
    """LIBERO runtime with reset-only scene placement and physical machine changes."""

    def __init__(self, bddl_path: Path):
        self.bddl_path = bddl_path
        self.env = base.OffScreenRenderEnv(
            bddl_file_name=str(bddl_path),
            camera_heights=RESOLUTION,
            camera_widths=RESOLUTION,
            camera_depths=False,
        )
        self.inner = self.env.env
        self.sim = None
        self.model = None
        self._bind_current_sim()
        self.machine = MachineConfig(0, 0.0, 0.0, 1.0, 1.0, 1.0)
        self.obs: dict[str, Any] | None = None

    def _bind_current_sim(self) -> None:
        """Refresh handles because LIBERO hard reset replaces the MjSim object."""
        self.sim = self.inner.sim
        self.model = self.sim.model
        self.robot = self.inner.robots[0]
        self._install_absolute_gripper_position_control()
        self._damping0 = np.asarray(self.model.dof_damping).copy()
        self._armature0 = np.asarray(self.model.dof_armature).copy()
        self._plate_body_pos0 = np.asarray(self.model.body_pos).copy()
        self._robot_qpos_addr, self._robot_dof_addr = self._find_robot_joint_addresses()
        self.payload_joint_id, self.payload_body_id = self._find_payload()
        self.source_body_id, self.target_body_id = self._find_plate_bodies()

    def _install_absolute_gripper_position_control(self) -> None:
        """Use the validated preview mapping from absolute closure to finger target."""

        def format_action(gripper: Any, action: np.ndarray) -> np.ndarray:
            command = float(np.clip(np.asarray(action).reshape(-1)[0], -1.0, 1.0))
            closure = 0.5 * (command + 1.0)
            gripper.current_action = np.asarray(
                [1.0 - 2.0 * closure, -1.0 + 2.0 * closure], dtype=np.float64
            )
            return gripper.current_action

        gripper = self.robot.gripper
        gripper.format_action = types.MethodType(format_action, gripper)
        gripper.current_action = np.asarray([1.0, -1.0], dtype=np.float64)

    def _find_robot_joint_addresses(self) -> tuple[list[int], list[int]]:
        names = list(self.inner.robots[0].robot_joints)
        qpos_addr: list[int] = []
        dof_addr: list[int] = []
        for name in names[:7]:
            qaddr = self.model.get_joint_qpos_addr(name)
            daddr = self.model.get_joint_qvel_addr(name)
            qpos_addr.append(int(qaddr[0] if isinstance(qaddr, tuple) else qaddr))
            dof_addr.append(int(daddr[0] if isinstance(daddr, tuple) else daddr))
        if len(qpos_addr) != 7:
            raise RuntimeError(f"Expected 7 robot joints, found {len(qpos_addr)}")
        return qpos_addr, dof_addr

    def _joint_name(self, joint_id: int) -> str:
        name = self.model.joint_id2name(joint_id)
        return "" if name is None else str(name)

    def _body_name(self, body_id: int) -> str:
        name = self.model.body_id2name(body_id)
        return "" if name is None else str(name)

    def _find_payload(self) -> tuple[int, int]:
        robot_tokens = ("panda", "robot", "gripper", "finger")
        candidates: list[tuple[int, int, str]] = []
        for jid in range(int(self.model.njnt)):
            if int(self.model.jnt_type[jid]) != 0:
                continue
            name = self._joint_name(jid).lower()
            body_id = int(self.model.jnt_bodyid[jid])
            body_name = self._body_name(body_id).lower()
            text = f"{name} {body_name}"
            if any(token in text for token in robot_tokens):
                continue
            candidates.append((jid, body_id, text))
        non_plate = [item for item in candidates if not any(token in item[2] for token in ("plate", "dish", "tray"))]
        chosen = (non_plate or candidates)
        if not chosen:
            raise RuntimeError(f"No non-robot free-joint payload found in {self.bddl_path.name}")
        return int(chosen[0][0]), int(chosen[0][1])

    def _find_plate_bodies(self) -> tuple[int | None, int | None]:
        candidates: list[tuple[int, str]] = []
        for bid in range(1, int(self.model.nbody)):
            name = self._body_name(bid).lower()
            if any(token in name for token in ("plate", "dish")):
                candidates.append((bid, name))
        source = next((bid for bid, name in candidates if "white" in name), None)
        target = next((bid for bid, name in candidates if any(token in name for token in ("blue", "target"))), None)
        roots = []
        for bid, name in candidates:
            parent = int(self.model.body_parentid[bid])
            if not any(parent == other for other, _ in candidates):
                roots.append((bid, name))
        pool = roots or candidates
        if source is None and pool:
            source = pool[0][0]
        if target is None:
            target = next((bid for bid, _ in pool if bid != source), None)
        return source, target

    def _apply_machine_model(self, machine: MachineConfig) -> None:
        self.model.dof_damping[:] = self._damping0
        self.model.dof_armature[:] = self._armature0
        for joint_index, response in ((5, machine.joint5_response_scale), (6, machine.joint6_response_scale)):
            dof = self._robot_dof_addr[joint_index]
            self.model.dof_damping[dof] = self._damping0[dof] / response
            self.model.dof_armature[dof] = self._armature0[dof] / (response * response)

    def _apply_initial_joint_offsets(self, machine: MachineConfig) -> None:
        for joint_index, offset_deg in ((5, machine.joint5_offset_deg), (6, machine.joint6_offset_deg)):
            self.sim.data.qpos[self._robot_qpos_addr[joint_index]] += math.radians(offset_deg)
            self.sim.data.qvel[self._robot_dof_addr[joint_index]] = 0.0
        self.sim.forward()
        arm_qpos = np.asarray(self.sim.data.qpos[self._robot_qpos_addr], dtype=np.float64)
        self.robot.controller.update_initial_joints(arm_qpos)
        self.robot.controller.update(force=True)
        self.robot.controller.reset_goal()

    def _set_body_world_xy(self, body_id: int, xy: Iterable[float]) -> None:
        xy = np.asarray(xy, dtype=np.float64)
        parent = int(self.model.body_parentid[body_id])
        parent_xy = np.asarray(self.sim.data.body_xpos[parent, :2], dtype=np.float64)
        self.model.body_pos[body_id, :2] = xy - parent_xy

    def _set_payload(self, xy: Iterable[float], z: float | None = None) -> None:
        addr = int(self.model.jnt_qposadr[self.payload_joint_id])
        self.sim.data.qpos[addr : addr + 2] = np.asarray(xy, dtype=np.float64)
        if z is not None:
            self.sim.data.qpos[addr + 2] = float(z)
        vel_addr = int(self.model.jnt_dofadr[self.payload_joint_id])
        self.sim.data.qvel[vel_addr : vel_addr + 6] = 0.0

    def reset(self, machine: MachineConfig, scene: dict[str, Any]) -> dict[str, Any]:
        self.machine = machine
        obs = self.env.reset()
        if self.sim is not self.inner.sim:
            self._bind_current_sim()
        self.model.body_pos[:] = self._plate_body_pos0
        self._apply_machine_model(machine)
        self._apply_initial_joint_offsets(machine)
        self.sim.forward()

        if scene["task"] == "physical_pick_place":
            if self.source_body_id is None or self.target_body_id is None:
                raise RuntimeError("The PNP scene does not expose two plate bodies")
            self._set_body_world_xy(self.source_body_id, scene["source_xy"])
            self._set_body_world_xy(self.target_body_id, scene["target_xy"])
            self.sim.forward()
            source_z = float(self.sim.data.body_xpos[self.source_body_id, 2])
            self._set_payload(scene["source_xy"], source_z + 0.10)
        else:
            self._set_payload(scene["object_xy"])
        self.sim.forward()
        self.obs = self._refresh_obs(obs)
        self._settle(35 if scene["task"] == "physical_pick_place" else 12)
        return self.obs

    def _refresh_obs(self, fallback: dict[str, Any] | None = None) -> dict[str, Any]:
        try:
            return self.inner._get_observations(force_update=True)
        except (AttributeError, TypeError):
            if fallback is None:
                raise
            return fallback

    def _obs_axis_angle(self, obs: dict[str, Any]) -> np.ndarray:
        quat = normalize_quat_xyzw(obs["robot0_eef_quat"])
        rotvec, _ = quat_to_continuous_rotvec(quat)
        return rotvec

    def step_absolute(self, action: np.ndarray, gain: float = 20.0, max_action: float = 0.25):
        if self.obs is None:
            raise RuntimeError("reset() must be called before step_absolute()")
        target_xyz = np.asarray(action[:3], dtype=np.float64)
        target_quat = rotvec_to_quat_xyzw(action[3:6])
        desired_closure = float(np.clip(action[6], 0.0, 1.0))
        physical_closure = float(np.clip(desired_closure * self.machine.gripper_gain, 0.0, 1.0))
        gripper_command = 2.0 * physical_closure - 1.0
        osc_action = base.cart_action(
            self.obs,
            target_xyz,
            gripper_command,
            gain=float(gain),
            max_action=float(max_action),
            desired_quat_xyzw=target_quat,
        )
        self.obs, reward, done, info = self.env.step(osc_action)
        return self.obs, reward, done, info

    def _settle(self, frames: int) -> None:
        if self.obs is None:
            return
        xyz = np.asarray(self.obs["robot0_eef_pos"], dtype=np.float64)
        aa = self._obs_axis_angle(self.obs)
        action = np.r_[xyz, aa, 0.0]
        for _ in range(frames):
            self.step_absolute(action, gain=12.0, max_action=0.15)

    def frame_images(self) -> tuple[np.ndarray, np.ndarray]:
        if self.obs is None:
            raise RuntimeError("No current observation")
        return base.frame_images(self.obs)

    def payload_pose(self) -> np.ndarray:
        xyz = np.asarray(self.sim.data.body_xpos[self.payload_body_id], dtype=np.float64)
        wxyz = np.asarray(self.sim.data.body_xquat[self.payload_body_id], dtype=np.float64)
        return np.r_[xyz, wxyz[[1, 2, 3, 0]]]

    def body_pose(self, body_id: int | None) -> np.ndarray:
        if body_id is None:
            return np.zeros(7, dtype=np.float64)
        xyz = np.asarray(self.sim.data.body_xpos[body_id], dtype=np.float64)
        wxyz = np.asarray(self.sim.data.body_xquat[body_id], dtype=np.float64)
        return np.r_[xyz, wxyz[[1, 2, 3, 0]]]

    def object_state(self) -> np.ndarray:
        payload = self.payload_pose()
        source = self.body_pose(self.source_body_id)
        target = self.body_pose(self.target_body_id)
        flags = np.asarray([1.0, float(self.source_body_id is not None), float(self.target_body_id is not None)])
        return np.r_[payload, source, target, flags].astype(np.float32)

    def robot_state(self) -> tuple[np.ndarray, np.ndarray]:
        if self.obs is None:
            raise RuntimeError("No current observation")
        xyz = np.asarray(self.obs["robot0_eef_pos"], dtype=np.float64)
        aa = self._obs_axis_angle(self.obs)
        gripper = np.asarray(self.obs["robot0_gripper_qpos"], dtype=np.float64)[:2]
        arm = np.asarray(self.obs["robot0_joint_pos"], dtype=np.float64)[:7]
        return np.r_[xyz, aa, gripper].astype(np.float32), np.r_[arm, gripper].astype(np.float32)

    def close(self) -> None:
        self.env.close()


def make_scene_specs(seed: int) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed + 101)
    scenes: list[dict[str, Any]] = []
    for local in range(10):
        scenes.append(
            {
                "task": "wrist_play",
                "local_index": local,
                "seed": int(rng.integers(0, 2**31 - 1)),
                "anchor_xyz": [
                    float(rng.uniform(-0.16, 0.02)),
                    float(rng.uniform(-0.16, 0.16)),
                    float(rng.uniform(0.94, 1.04)),
                ],
                "object_xy": [float(rng.uniform(0.08, 0.16)), float(rng.uniform(-0.16, 0.16))],
                "active_frames": int(rng.integers(64, 89)),
                "cycles": [int(rng.integers(1, 3)), int(rng.integers(1, 4)), int(rng.integers(1, 3))],
                "amplitude_deg": [
                    float(rng.uniform(10.0, 28.0)),
                    float(rng.uniform(10.0, 34.0)),
                    float(rng.uniform(10.0, 32.0)),
                ],
                "phase": [float(rng.uniform(0.0, 2.0 * math.pi)) for _ in range(3)],
                "gripper_cycles": int(rng.integers(1, 4)),
                "gripper_peak": float(rng.uniform(0.42, 0.72)),
            }
        )
    for local in range(10):
        angle = math.radians(float(rng.uniform(-16.0, 16.0)))
        scenes.append(
            {
                "task": "tabletop_push",
                "local_index": local,
                "seed": int(rng.integers(0, 2**31 - 1)),
                "object_xy": [float(rng.uniform(-0.17, -0.08)), float(rng.uniform(-0.11, 0.11))],
                "direction_rad": angle,
                "start_offset_m": float(rng.uniform(0.055, 0.065)),
                "travel_m": float(rng.uniform(0.105, 0.13)),
                "speed_m_per_s": float(rng.uniform(0.065, 0.10)),
                "gripper_closure": 0.5,
            }
        )
    grasp_closures = np.linspace(0.40, 1.00, 10)
    rng.shuffle(grasp_closures)
    for local in range(10):
        while True:
            source = np.asarray([rng.uniform(-0.18, -0.08), rng.uniform(-0.13, 0.13)])
            target = np.asarray([rng.uniform(0.04, 0.15), rng.uniform(-0.14, 0.14)])
            if float(np.linalg.norm(target - source)) >= 0.18:
                break
        scenes.append(
            {
                "task": "physical_pick_place",
                "local_index": local,
                "seed": int(rng.integers(0, 2**31 - 1)),
                "source_xy": source.tolist(),
                "target_xy": target.tolist(),
                "close_amount": float(grasp_closures[local]),
                "approach_frames": int(rng.integers(18, 27)),
                "transit_frames": int(rng.integers(22, 33)),
            }
        )
    return scenes


def append_phase(
    actions: list[np.ndarray], phases: list[int], xyzs: np.ndarray, rotvecs: np.ndarray, closures: np.ndarray, phase: int
) -> None:
    count = len(xyzs)
    if len(rotvecs) == 1 and count != 1:
        rotvecs = np.repeat(rotvecs, count, axis=0)
    if len(closures) == 1 and count != 1:
        closures = np.repeat(closures, count)
    for xyz, rotvec, closure in zip(xyzs, rotvecs, closures, strict=True):
        actions.append(np.r_[xyz, rotvec, float(closure)].astype(np.float32))
        phases.append(int(phase))


def build_wrist_template(index: int, runtime: SceneRuntime, scene: dict[str, Any]) -> ActionTemplate:
    obs = runtime.obs
    assert obs is not None
    start_xyz = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
    base_q = normalize_quat_xyzw(obs["robot0_eef_quat"])
    base_rv, previous_q = quat_to_continuous_rotvec(base_q)
    anchor = np.asarray(scene["anchor_xyz"], dtype=np.float64)
    actions: list[np.ndarray] = []
    phases: list[int] = []
    approach = interpolate(start_xyz, anchor, 32)
    append_phase(actions, phases, approach, base_rv[None, :], np.zeros(1), 0)
    append_phase(actions, phases, np.repeat(anchor[None, :], 20, axis=0), base_rv[None, :], np.zeros(1), 1)

    n = int(scene["active_frames"])
    t = np.linspace(0.0, 1.0, n, endpoint=True)
    rotvecs: list[np.ndarray] = []
    for value in t:
        angles = np.asarray(
            [
                math.radians(scene["amplitude_deg"][axis])
                * math.sin(2.0 * math.pi * scene["cycles"][axis] * value + scene["phase"][axis])
                for axis in range(3)
            ]
        )
        q = quat_mul_xyzw(base_q, rotvec_to_quat_xyzw(angles))
        rv, previous_q = quat_to_continuous_rotvec(q, previous_q)
        rotvecs.append(rv)
    closure = scene["gripper_peak"] * 0.5 * (
        1.0 - np.cos(2.0 * math.pi * scene["gripper_cycles"] * t)
    )
    append_phase(
        actions,
        phases,
        np.repeat(anchor[None, :], n, axis=0),
        np.asarray(rotvecs),
        closure,
        2,
    )
    settle_rv = np.asarray(rotvecs[-1])[None, :]
    append_phase(actions, phases, np.repeat(anchor[None, :], 10, axis=0), settle_rv, np.zeros(1), 3)
    return ActionTemplate(index, scene["task"], scene["local_index"], scene["seed"], scene, np.asarray(actions), np.asarray(phases))


def build_push_template(index: int, runtime: SceneRuntime, scene: dict[str, Any]) -> ActionTemplate:
    obs = runtime.obs
    assert obs is not None
    start_xyz = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
    base_rv, _ = quat_to_continuous_rotvec(obs["robot0_eef_quat"])
    block = runtime.payload_pose()[:3]
    direction = np.asarray([math.cos(scene["direction_rad"]), math.sin(scene["direction_rad"]), 0.0])
    behind = block - direction * scene["start_offset_m"]
    push_z = float(block[2] + 0.012)
    behind[2] = push_z
    above = behind.copy()
    above[2] = float(block[2] + 0.130)
    end = behind + direction * scene["travel_m"]
    end[2] = push_z
    closure = float(scene["gripper_closure"])
    actions: list[np.ndarray] = []
    phases: list[int] = []
    append_phase(actions, phases, interpolate(start_xyz, above, 36), base_rv[None, :], np.zeros(1), 0)
    append_phase(actions, phases, np.repeat(above[None, :], 14, axis=0), base_rv[None, :], np.full(1, closure), 1)
    append_phase(actions, phases, interpolate(above, behind, 30), base_rv[None, :], np.full(1, closure), 2)
    append_phase(actions, phases, np.repeat(behind[None, :], 20, axis=0), base_rv[None, :], np.full(1, closure), 3)
    push_distance = float(np.linalg.norm(end[:2] - behind[:2]))
    push_frames = max(10, int(round(push_distance / scene["speed_m_per_s"] * FPS)))
    append_phase(actions, phases, interpolate(behind, end, push_frames, smooth=False), base_rv[None, :], np.full(1, closure), 4)
    append_phase(actions, phases, np.repeat(end[None, :], 12, axis=0), base_rv[None, :], np.full(1, closure), 5)
    append_phase(actions, phases, np.repeat(end[None, :], 10, axis=0), base_rv[None, :], np.zeros(1), 6)
    retreat = end.copy()
    retreat[2] = float(block[2] + 0.142)
    append_phase(actions, phases, interpolate(end, retreat, 26), base_rv[None, :], np.zeros(1), 7)
    append_phase(actions, phases, np.repeat(retreat[None, :], 14, axis=0), base_rv[None, :], np.zeros(1), 8)
    return ActionTemplate(index, scene["task"], scene["local_index"], scene["seed"], scene, np.asarray(actions), np.asarray(phases))


def build_pnp_template(index: int, runtime: SceneRuntime, scene: dict[str, Any]) -> ActionTemplate:
    obs = runtime.obs
    assert obs is not None
    base_rv, _ = quat_to_continuous_rotvec(obs["robot0_eef_quat"])
    payload = runtime.payload_pose()[:3]
    source = runtime.body_pose(runtime.source_body_id)[:3]
    target = runtime.body_pose(runtime.target_body_id)[:3]
    payload_above_plate = float(payload[2] - source[2])
    above_grasp = np.asarray([payload[0], payload[1], payload[2] + 0.055], dtype=np.float64)
    grasp = np.asarray([payload[0], payload[1], payload[2] + 0.010], dtype=np.float64)
    lift = np.asarray([payload[0], payload[1], payload[2] + 0.130], dtype=np.float64)
    above_target = np.asarray([target[0], target[1], payload[2] + 0.130], dtype=np.float64)
    place = np.asarray([target[0], target[1], target[2] + payload_above_plate + 0.004], dtype=np.float64)
    close = float(scene["close_amount"])
    actions: list[np.ndarray] = []
    phases: list[int] = []
    append_phase(actions, phases, np.repeat(above_grasp[None, :], 36, axis=0), base_rv[None, :], np.zeros(1), 0)
    append_phase(actions, phases, np.repeat(grasp[None, :], 24, axis=0), base_rv[None, :], np.zeros(1), 1)
    append_phase(actions, phases, np.repeat(grasp[None, :], 16, axis=0), base_rv[None, :], np.full(1, close), 2)
    append_phase(actions, phases, np.repeat(lift[None, :], 32, axis=0), base_rv[None, :], np.full(1, close), 3)
    append_phase(actions, phases, np.repeat(above_target[None, :], 45, axis=0), base_rv[None, :], np.full(1, close), 4)
    append_phase(actions, phases, np.repeat(place[None, :], 40, axis=0), base_rv[None, :], np.full(1, close), 5)
    append_phase(actions, phases, np.repeat(place[None, :], 16, axis=0), base_rv[None, :], np.zeros(1), 6)
    append_phase(actions, phases, np.repeat(above_target[None, :], 32, axis=0), base_rv[None, :], np.zeros(1), 7)
    append_phase(actions, phases, np.repeat(above_target[None, :], 10, axis=0), base_rv[None, :], np.zeros(1), 8)
    return ActionTemplate(index, scene["task"], scene["local_index"], scene["seed"], scene, np.asarray(actions), np.asarray(phases))


def build_templates(seed: int, runtimes: dict[str, SceneRuntime]) -> list[ActionTemplate]:
    nominal = MachineConfig(-1, 0.0, 0.0, 1.0, 1.0, 1.0)
    templates: list[ActionTemplate] = []
    for index, scene in enumerate(make_scene_specs(seed)):
        runtime = runtimes[scene["task"]]
        runtime.reset(nominal, scene)
        if scene["task"] == "wrist_play":
            template = build_wrist_template(index, runtime, scene)
        elif scene["task"] == "tabletop_push":
            template = build_push_template(index, runtime, scene)
        else:
            template = build_pnp_template(index, runtime, scene)
        templates.append(template)
    return templates


def dataset_features() -> dict[str, dict[str, Any]]:
    return {
        "observation.images.image": {
            "dtype": "video",
            "shape": (3, RESOLUTION, RESOLUTION),
            "names": ["channel", "height", "width"],
        },
        "observation.images.wrist_image": {
            "dtype": "video",
            "shape": (3, RESOLUTION, RESOLUTION),
            "names": ["channel", "height", "width"],
        },
        "observation.state": {
            "dtype": "float32",
            "shape": (8,),
            "names": ["eef_x_m", "eef_y_m", "eef_z_m", "eef_axis_x_rad", "eef_axis_y_rad", "eef_axis_z_rad", "gripper_qpos_0", "gripper_qpos_1"],
        },
        "observation.joint_state": {
            "dtype": "float32",
            "shape": (9,),
            "names": ["joint_0", "joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6", "gripper_qpos_0", "gripper_qpos_1"],
        },
        "observation.object_state": {
            "dtype": "float32",
            "shape": (24,),
            "names": [
                "payload_x", "payload_y", "payload_z", "payload_qx", "payload_qy", "payload_qz", "payload_qw",
                "source_x", "source_y", "source_z", "source_qx", "source_qy", "source_qz", "source_qw",
                "target_x", "target_y", "target_z", "target_qx", "target_qy", "target_qz", "target_qw",
                "payload_present", "source_present", "target_present",
            ],
        },
        "machine_parameters": {
            "dtype": "float32",
            "shape": (5,),
            "names": ["joint5_offset_deg", "joint6_offset_deg", "joint5_response_scale", "joint6_response_scale", "gripper_gain"],
        },
        "machine_index": {"dtype": "int64", "shape": (1,), "names": ["machine_index"]},
        "task_type_index": {"dtype": "int64", "shape": (1,), "names": ["task_type_index"]},
        "action_template_index": {"dtype": "int64", "shape": (1,), "names": ["action_template_index"]},
        "phase_index": {"dtype": "int64", "shape": (1,), "names": ["phase_index"]},
        "action": {"dtype": "float32", "shape": (7,), "names": AXIS_ACTION_NAMES},
    }


def save_plan(output: Path, config: dict[str, Any], machines: list[MachineConfig], templates: list[ActionTemplate]) -> None:
    meta = output / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    plan = {
        "config": config,
        "machine_configs": [jsonable(machine.__dict__) for machine in machines],
        "templates": [
            {
                "index": template.index,
                "task": template.task,
                "local_index": template.local_index,
                "seed": template.seed,
                "scene": template.scene,
                "frame_count": int(len(template.actions)),
                "action_array_key": f"template_{template.index:02d}_action",
                "phase_array_key": f"template_{template.index:02d}_phase",
            }
            for template in templates
        ],
        "reproduction": "Reset with the episode scene and machine config, then replay the referenced absolute action array at 20 Hz.",
    }
    (meta / "collection_plan_2026-08-14_hai-machine.json").write_text(json.dumps(jsonable(plan), indent=2) + "\n")
    arrays: dict[str, np.ndarray] = {}
    for template in templates:
        arrays[f"template_{template.index:02d}_action"] = template.actions.astype(np.float32)
        arrays[f"template_{template.index:02d}_phase"] = template.phase_indices.astype(np.int64)
    np.savez_compressed(meta / "absolute_eef_action_templates_2026-08-14_hai-machine.npz", **arrays)


def collect_episode(
    dataset: LeRobotDataset,
    runtime: SceneRuntime,
    machine: MachineConfig,
    template: ActionTemplate,
    episode_index: int,
) -> dict[str, Any]:
    runtime.reset(machine, template.scene)
    initial_payload = runtime.payload_pose().copy()
    max_payload_z = float(initial_payload[2])
    for frame_index, (action, phase_index) in enumerate(zip(template.actions, template.phase_indices, strict=True)):
        obs, _, _, _ = runtime.step_absolute(action, template.controller_gain, template.controller_max_action)
        agent_image, wrist_image = runtime.frame_images()
        robot_state, joint_state = runtime.robot_state()
        object_state = runtime.object_state()
        max_payload_z = max(max_payload_z, float(object_state[2]))
        frame = {
            "observation.images.image": Image.fromarray(np.asarray(agent_image, dtype=np.uint8)),
            "observation.images.wrist_image": Image.fromarray(np.asarray(wrist_image, dtype=np.uint8)),
            "observation.state": robot_state,
            "observation.joint_state": joint_state,
            "observation.object_state": object_state,
            "machine_parameters": machine.vector,
            "machine_index": np.asarray([machine.index], dtype=np.int64),
            "task_type_index": np.asarray([TASK_NAMES.index(template.task)], dtype=np.int64),
            "action_template_index": np.asarray([template.index], dtype=np.int64),
            "phase_index": np.asarray([phase_index], dtype=np.int64),
            "action": action.astype(np.float32),
        }
        dataset.add_frame(frame, task=TASK_PROMPTS[template.task], timestamp=frame_index / FPS)
    final_payload = runtime.payload_pose().copy()
    metrics: dict[str, Any] = {
        "episode_index": episode_index,
        "machine_index": machine.index,
        "template_index": template.index,
        "task": template.task,
        "local_template_index": template.local_index,
        "frame_count": int(len(template.actions)),
        "machine": machine.__dict__,
        "scene": template.scene,
        "initial_payload_pose_xyzw": initial_payload,
        "final_payload_pose_xyzw": final_payload,
        "max_payload_z_m": max_payload_z,
    }
    if template.task == "tabletop_push":
        direction = np.asarray([math.cos(template.scene["direction_rad"]), math.sin(template.scene["direction_rad"])])
        displacement = final_payload[:2] - initial_payload[:2]
        along = float(np.dot(displacement, direction))
        lateral = float(np.cross(np.r_[direction, 0.0], np.r_[displacement, 0.0])[2])
        metrics.update({"push_along_m": along, "push_lateral_m": lateral, "success": bool(along > 0.01)})
    elif template.task == "physical_pick_place":
        target_xy = np.asarray(template.scene["target_xy"], dtype=np.float64)
        final_error = float(np.linalg.norm(final_payload[:2] - target_xy))
        lift = float(max_payload_z - initial_payload[2])
        metrics.update({"max_lift_m": lift, "final_target_xy_error_m": final_error, "success": bool(lift > 0.05 and final_error < 0.10)})
    else:
        finite = bool(np.all(np.isfinite(final_payload)))
        metrics.update({"success": finite})
    dataset.save_episode()
    return jsonable(metrics)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT_DEFAULT)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--max-machines", type=int, default=20)
    parser.add_argument("--templates-per-task", type=int, default=10)
    parser.add_argument("--video-crf", type=int, default=18)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text())
    seed = int(config["seed"])
    machine_count = min(20, max(1, int(args.max_machines)))
    templates_per_task = min(10, max(1, int(args.templates_per_task)))
    machines = make_machine_configs(seed, 20)[:machine_count]
    runtimes = {
        "wrist_play": SceneRuntime(PUSH_BDDL),
        "tabletop_push": SceneRuntime(PUSH_BDDL),
        "physical_pick_place": SceneRuntime(PNP_BDDL),
    }
    try:
        templates_all = build_templates(seed, runtimes)
        templates = [template for template in templates_all if template.local_index < templates_per_task]
        expected = len(machines) * len(templates)
        if args.output.exists():
            if not args.overwrite:
                raise FileExistsError(f"Output already exists: {args.output}; pass --overwrite to replace it")
            shutil.rmtree(args.output)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.plan_only:
            args.output.mkdir(parents=True, exist_ok=False)
            save_plan(args.output, config, machines, templates)
            print(f"Wrote plan for {expected} episodes to {args.output}", flush=True)
            return

        install_high_quality_video_encoder(args.video_crf)
        dataset = LeRobotDataset.create(
            repo_id="local/libero_20machine_30action_absolute_eef_600eps_hai_machine",
            root=args.output,
            fps=FPS,
            features=dataset_features(),
            use_videos=True,
        )
        save_plan(args.output, config, machines, templates)
        records_path = args.output / "meta/episode_configs_and_outcomes_2026-08-14_hai-machine.jsonl"
        episode_index = 0
        for machine in machines:
            for template in templates:
                runtime = runtimes[template.task]
                metrics = collect_episode(dataset, runtime, machine, template, episode_index)
                with records_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(metrics) + "\n")
                episode_index += 1
                print(
                    f"[{episode_index:03d}/{expected:03d}] machine={machine.index:02d} "
                    f"task={template.task} template={template.local_index:02d} success={metrics['success']}",
                    flush=True,
                )
        print(f"Completed {episode_index} episodes: {args.output}", flush=True)
    finally:
        for runtime in runtimes.values():
            runtime.close()


if __name__ == "__main__":
    main()
