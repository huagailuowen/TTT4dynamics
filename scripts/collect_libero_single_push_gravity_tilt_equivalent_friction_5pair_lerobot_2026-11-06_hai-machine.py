#!/usr/bin/env python3
"""Matched gravity-tilt/friction comparisons using existing fric80 controls."""
from __future__ import annotations

import argparse
import copy
from dataclasses import replace
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont


REPO = Path(__file__).resolve().parents[1]
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ["LIBERO_CONFIG_PATH"] = str(REPO / "configs/libero_runtime_2026-07-18_hai-machine")
DEFAULT_CONFIG = REPO / "configs/libero_single_push_gravity_tilt_equivalent_friction_5pair_2026-11-06_hai-machine.json"
DEFAULT_OUTPUT = REPO / "outputs/pushbox/gravity_tilt_equivalent_friction_5pair_2026-11-06_hai-machine"
IO_SCRIPT = REPO / "scripts/collect_libero_two_box_mass_friction_canonical_framewise_lerobot_2026-10-21_hai-machine.py"


def load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def digest(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


class Experiment:
    def __init__(self, settings: dict[str, Any], output: Path):
        self.settings, self.output = settings, output
        self.source = load(REPO / settings["source_script"], "gravity_tilt_fric80_source")
        self.base = self.source.base
        self.io = load(IO_SCRIPT, "gravity_tilt_framewise_io")
        self.base.TASK = self.base.prompt_for_case("observation", "straight")
        self.io.install_framewise_io(self.base)
        self.config = self.source.configure_current_dataset(self.base.load_config(self.source.CONFIG_PATH))
        self.config["camera_resolution"] = int(settings["camera_resolution"])
        self.bddl = self.base.write_hidden_bddl(self.config, bddl_dir=output / "bddl", geometry_id="single_push_gravity_equivalent_friction")
        self.snapshot: dict[str, Any] | None = None
        self.reference_images: tuple[np.ndarray, np.ndarray] | None = None
        self.reference_state: np.ndarray | None = None
        self.reference_model_hash: str | None = None
        self.canonical_report: dict[str, Any] = {}
        self.actions: dict[int, dict[str, Any]] = {}
        self.metadata: dict[str, list[dict[str, Any]]] = {"push": [], "rest": [], "free_slide": []}
        self.datasets = {key: self.base.LeRobotDataset.create(repo_id=f"single_push_gravity_equivalent_{key}_hai_machine", root=output / f"{key}_lerobot", fps=int(settings["fps"]), features=self.base.build_features(int(settings["camera_resolution"])), use_videos=True, video_codec="h264", is_compute_episode_stats_image=False) for key in self.metadata}

    def case(self, action: dict[str, Any], mu: float) -> Any:
        return self.base.build_fixed_case(self.config, mu=mu, action_cfg=action, case_id="gravity_equivalent_single_push", bddl_file=self.bddl, camera_resolution=int(self.settings["camera_resolution"]))

    def target_ids(self, env: Any) -> list[int]:
        model = env.inner_env.sim.model
        prefix = env.case.box_name + "_"
        return [i for i in range(model.ngeom) if (model.geom_id2name(i) or "").startswith(prefix) and (int(model.geom_contype[i]) or int(model.geom_conaffinity[i]))]

    def table_ids(self, env: Any) -> list[int]:
        model = env.inner_env.sim.model
        return [i for i in range(model.ngeom) if model.geom_id2name(i) in ("table_collision", "main_table_collision")]

    def set_exact_object_pose(self, env: Any) -> dict[str, Any]:
        sim = env.inner_env.sim
        obj = env.inner_env.get_object(env.case.box_name)
        joint = obj.joints[-1]
        pose = np.asarray(sim.data.get_joint_qpos(joint), dtype=np.float64).copy()
        pose[:2] = self.config["init_xy"]
        pose[3:7] = self.settings["canonical_object_quaternion_wxyz"]
        sim.data.set_joint_qpos(joint, pose)
        sim.forward()
        table = self.table_ids(env)[0]
        table_rotation = np.asarray(sim.data.geom_xmat[table]).reshape(3, 3)
        table_top = float(sim.data.geom_xpos[table, 2] + np.abs(table_rotation[2]) @ sim.model.geom_size[table])
        bottoms = []
        x_supports = []
        for i in self.target_ids(env):
            if int(sim.model.geom_type[i]) != 6:
                raise RuntimeError("Canonical placement requires box collision geometry")
            rotation = np.asarray(sim.data.geom_xmat[i]).reshape(3, 3)
            bottoms.append(float(sim.data.geom_xpos[i, 2] - np.abs(rotation[2]) @ sim.model.geom_size[i] - pose[2]))
            x_supports.append(float(np.abs(rotation[0]) @ sim.model.geom_size[i]))
        pose[2] = table_top - min(bottoms)
        sim.data.set_joint_qpos(joint, pose)
        sim.data.qvel[:] = 0.0
        sim.forward()
        table_half_x = float(np.abs(table_rotation[0]) @ sim.model.geom_size[table])
        table_half_y = float(np.abs(table_rotation[1]) @ sim.model.geom_size[table])
        return {"object_qpos": pose.tolist(), "table_top_z_m": table_top, "safe_center_x_bounds_m": [float(sim.data.geom_xpos[table, 0] - table_half_x + max(x_supports) + 0.005), float(sim.data.geom_xpos[table, 0] + table_half_x - max(x_supports) - 0.005)], "table_y_bounds_m": [float(sim.data.geom_xpos[table, 1] - table_half_y), float(sim.data.geom_xpos[table, 1] + table_half_y)]}

    def model_hash(self, env: Any) -> str:
        model = env.inner_env.sim.model
        hasher = hashlib.sha256()
        for name in ("body_pos", "body_quat", "body_mass", "body_inertia", "geom_pos", "geom_quat", "geom_size", "cam_pos", "cam_quat", "cam_fovy"):
            hasher.update(np.ascontiguousarray(getattr(model, name)).tobytes())
        return hasher.hexdigest()

    def restore(self, env: Any) -> None:
        if self.snapshot is None:
            raise RuntimeError("Reference initial state missing")
        sim = env.inner_env.sim
        for key, value in self.snapshot["arrays"].items():
            getattr(sim.data, key)[:] = value
        sim.data.time = self.snapshot["time"]
        for key in ("qacc_warmstart", "qfrc_applied", "xfrc_applied"):
            if hasattr(sim.data, key):
                getattr(sim.data, key)[:] = 0.0
        env.step_count = 0
        env._last_scripted_action = np.zeros(7)
        env._last_scripted_phase = None
        env.inner_env.timestep = self.snapshot["timestep"]
        env.inner_env.cur_time = self.snapshot["cur_time"]
        for robot, action in zip(env.inner_env.robots, self.snapshot["grippers"]):
            robot.gripper.current_action = action.copy()
        sim.forward()
        controller = env._controller()
        controller.initial_joint = self.snapshot["initial_joint"].copy()
        controller.update(force=True)
        controller.reset_goal()
        if hasattr(sim.data, "qacc_warmstart"):
            sim.data.qacc_warmstart[:] = 0.0
        env._initial_box_xyz = np.asarray(env.box_pose()[0]).copy()
        env._last_obs = env._refresh_obs()

    def first_frame_check(self, env: Any) -> dict[str, Any]:
        observation = env._refresh_obs()
        env._last_obs = observation
        images = self.base._obs_to_images(observation)
        state = self.base._obs_to_state(observation)
        if self.reference_images is None:
            self.reference_images = tuple(image.copy() for image in images)
            self.reference_state = state.copy()
            self.reference_model_hash = self.model_hash(env)
        hashes = {}
        for key, image, reference in zip(("image", "wrist_image"), images, self.reference_images):
            if not np.array_equal(image, reference):
                raise RuntimeError(f"Initial raw pixels changed: {key}")
            hashes[key] = digest(image)
        if not np.array_equal(state, self.reference_state) or self.model_hash(env) != self.reference_model_hash:
            raise RuntimeError("Initial state, mass, geometry, or camera configuration changed")
        return {"raw_first_frame_hashes": hashes, "observation_state_sha256": digest(state), "model_geometry_and_mass_sha256": self.reference_model_hash}

    def prepare_canonical(self) -> None:
        action = self.settings["actions"][0]
        env = self.base.LiberoPushBoxEnv(self.case(action, float(self.settings["base_friction_mu"])), repo_root=REPO, seed=int(self.settings["seed"]))
        try:
            env.reset()
            self.base.preposition_fixed_start(env)
            self.canonical_report = self.set_exact_object_pose(env)
            data = env.inner_env.sim.data
            arrays = {key: np.asarray(getattr(data, key)).copy() for key in ("qpos", "qvel", "ctrl", "act", "mocap_pos", "mocap_quat", "userdata") if hasattr(data, key)}
            arrays["qvel"].fill(0.0)
            if "act" in arrays:
                arrays["act"].fill(0.0)
            self.snapshot = {"arrays": arrays, "time": float(data.time), "timestep": int(env.inner_env.timestep), "cur_time": float(env.inner_env.cur_time), "initial_joint": np.asarray(env._controller().initial_joint).copy(), "grippers": [np.asarray(robot.gripper.current_action).copy() for robot in env.inner_env.robots]}
            self.restore(env)
            self.canonical_report.update(self.first_frame_check(env))
            np.savez(self.output / "canonical_state.npz", **arrays)
            write_json(self.output / "canonical_state.json", self.canonical_report)
        finally:
            env.close()

    def make_env(self, action: dict[str, Any], condition: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
        env = self.base.LiberoPushBoxEnv(self.case(action, float(condition["friction_mu"])), repo_root=REPO, seed=int(self.settings["seed"]))
        try:
            env.reset()
            self.restore(env)
            env.inner_env.sim.model.opt.gravity[:] = condition["gravity_vector_mps2"]
            env.inner_env.sim.forward()
            return env, self.first_frame_check(env)
        except BaseException:
            env.close()
            raise

    def release(self, env: Any) -> None:
        sim = env.inner_env.sim
        bit = 1 << 20
        for i in self.target_ids(env):
            sim.model.geom_contype[i] = bit
            sim.model.geom_conaffinity[i] = 0
        for i in self.table_ids(env):
            sim.model.geom_conaffinity[i] |= bit
        sim.forward()

    def observation_copy(self, observation: dict[str, Any]) -> dict[str, Any]:
        return {key: np.array(value, copy=True) if isinstance(value, np.ndarray) else value for key, value in observation.items()}

    def physics_row(self, env: Any, frame: int) -> dict[str, Any]:
        sim = env.inner_env.sim
        target_ids, table_ids = set(self.target_ids(env)), set(self.table_ids(env))
        table_contact_count = robot_contact_count = 0
        table_normal_z = 0.0
        friction_values = []
        for i in range(int(sim.data.ncon)):
            contact = sim.data.contact[i]
            pair = {int(contact.geom1), int(contact.geom2)}
            if not pair.intersection(target_ids):
                continue
            if pair.intersection(table_ids):
                table_contact_count += 1
                friction_values.append(float(contact.friction[0]))
                force = np.zeros(6)
                mujoco.mj_contactForce(sim.model._model, sim.data._data, i, force)
                world_force = np.asarray(contact.frame).reshape(3, 3).T @ force[:3]
                table_normal_z += abs(float(world_force[2]))
            else:
                other = next(iter(pair - target_ids), None)
                name = (sim.model.geom_id2name(other) or "") if other is not None else ""
                if any(word in name.lower() for word in ("robot", "gripper", "finger")):
                    robot_contact_count += 1
        xyz, quat = env.box_pose()
        return {"frame_index": frame, "box_xyz": np.asarray(xyz).astype(float).tolist(), "box_quat_wxyz": np.asarray(quat).astype(float).tolist(), "box_velocity": np.asarray(env.box_velocity()).astype(float).tolist(), "eef_xyz": np.asarray(env._last_obs["robot0_eef_pos"]).astype(float).tolist(), "table_contact_count": table_contact_count, "robot_contact_count": robot_contact_count, "normal_load_z_N": table_normal_z, "table_contact_friction_coefficients": friction_values}

    def reference_action(self, action: dict[str, Any]) -> dict[str, Any]:
        gravity = float(self.settings["gravity_magnitude_mps2"])
        condition = {"friction_mu": self.settings["base_friction_mu"], "gravity_vector_mps2": [0.0, 0.0, -gravity]}
        env, _ = self.make_env(action, condition)
        commands, records = [], []
        contact_frame = stop_frame = None
        initial = np.asarray(env.box_pose()[0]).copy()
        try:
            for index in range(int(self.settings["recorded_push_frames"])):
                if stop_frame is not None:
                    command = np.zeros(7)
                    command[-1] = float(env.case.pusher_gripper)
                    _, _, _, info = env.step(command)
                else:
                    _, _, _, info = env.step()
                command = np.asarray(info["push_box"]["action"], dtype=np.float64)
                commands.append(command.copy())
                row = self.physics_row(env, index)
                records.append(row)
                vx = float(row["box_velocity"][0])
                if contact_frame is None and (row["box_xyz"][0] - initial[0] > self.source.CONTACT_MOVE_M or abs(vx) > self.source.CONTACT_SPEED_MPS):
                    contact_frame = index
                if contact_frame is not None and stop_frame is None:
                    age = index - contact_frame
                    if age >= self.source.HOLD_AFTER_CONTACT and (abs(vx) >= max(self.source.CONTACT_SPEED_MPS, self.source.TRIGGER_VX_RATIO * float(action["A"])) or age >= self.source.MAX_CONTACT_HOLD):
                        stop_frame = index + 1
                        self.release(env)
            if stop_frame is None:
                raise RuntimeError(f"Reference action did not reach the object: {action}")
            values = np.asarray(commands, dtype=np.float64)
            packet = {"action": action, "commands": values, "stop_frame": stop_frame, "first_contact_frame": contact_frame, "release_vx_mps": float(records[stop_frame - 1]["box_velocity"][0]), "sha256": digest(values)}
            np.save(self.output / f"action_{int(action['action_id']):02d}_commands.npy", values)
            write_json(self.output / f"action_{int(action['action_id']):02d}_template.json", {key: value for key, value in packet.items() if key != "commands"})
            print(f"REFERENCE action={action['action_id']} A={action['A']} contact={contact_frame} release={stop_frame} vx={packet['release_vx_mps']:.6f}", flush=True)
            return packet
        finally:
            env.close()

    def conditions(self) -> list[dict[str, Any]]:
        mu = float(self.settings["base_friction_mu"])
        gravity = float(self.settings["gravity_magnitude_mps2"])
        groups = []
        for group, ratio in enumerate(self.settings["slope_to_friction_ratios"]):
            theta = math.atan(float(ratio) * mu)
            equivalent = mu * math.cos(theta) - math.sin(theta)
            if abs(math.tan(theta)) >= mu or equivalent <= 0.0:
                raise RuntimeError("Slope violates the static-friction bound")
            groups.append({"group_id": group, "ratio": ratio, "theta_deg": math.degrees(theta), "base_mu": mu, "equivalent_mu": equivalent, "static_threshold_deg": math.degrees(math.atan(mu)), "conditions": [{"name": "tilted_gravity", "friction_mu": mu, "gravity_vector_mps2": [gravity * math.sin(theta), 0.0, -gravity * math.cos(theta)]}, {"name": "flat_equivalent", "friction_mu": equivalent, "gravity_vector_mps2": [0.0, 0.0, -gravity]}]})
        return groups

    def save(self, key: str, frames: list[dict[str, Any]], row: dict[str, Any]) -> dict[str, Any]:
        dataset = self.datasets[key]
        index = self.base.save_lerobot_episode(dataset, frames, fps=int(self.settings["fps"]), jpeg_quality=95)
        row["episode_index"] = index
        self.metadata[key].append(row)
        metadata = {"experiment": self.settings, "purpose": key, "formal_dataset_started": False, "episodes": self.metadata[key]}
        self.base.write_dataset_metadata(dataset.root, metadata, self.metadata[key])
        write_json(self.output / f"{key}_episodes.json", self.metadata[key])
        return row

    def summarize(self, records: list[dict[str, Any]], initial_xyz: np.ndarray, stop_frame: int) -> dict[str, Any]:
        fps = float(self.settings["fps"])
        xyz = np.asarray([row["box_xyz"] for row in records])
        velocity = np.asarray([row["box_velocity"] for row in records])
        safe_min, safe_max = self.canonical_report["safe_center_x_bounds_m"]
        safe = (xyz[:, 0] >= safe_min) & (xyz[:, 0] <= safe_max) & (np.abs(xyz[:, 2] - initial_xyz[2]) < 0.02)
        unsafe = np.flatnonzero(~safe)
        end = int(unsafe[0]) if len(unsafe) else len(records)
        valid_end = max(1, end)
        speed = np.linalg.norm(velocity[:, :2], axis=1)
        return {"final_forward_displacement_m": float(xyz[-1, 0] - initial_xyz[0]), "safe_table_forward_displacement_m": float(xyz[valid_end - 1, 0] - initial_xyz[0]), "left_safe_table_frame": end if len(unsafe) else None, "peak_vx_mps": float(np.max(velocity[:valid_end, 0])), "release_vx_mps": float(velocity[min(max(stop_frame - 1, 0), len(records) - 1), 0]), "final_speed_mps": float(speed[-1]), "maximum_lateral_displacement_m": float(np.max(np.abs(xyz[:valid_end, 1] - initial_xyz[1]))), "robot_contact_frames": [row["frame_index"] for row in records if row["robot_contact_count"]], "forward_displacement_1s_after_release_m": float(xyz[min(stop_frame + int(fps) - 1, valid_end - 1), 0] - initial_xyz[0]), "normal_load_mean_N": float(np.mean([row["normal_load_z_N"] for row in records[max(stop_frame + 2, 0):valid_end]])) if valid_end > stop_frame + 2 else None}

    def rollout(self, kind: str, group: dict[str, Any], condition: dict[str, Any], packet: dict[str, Any]) -> dict[str, Any]:
        action = packet["action"]
        env, first = self.make_env(action, condition)
        initial = np.asarray(env.box_pose()[0]).copy()
        frames, records = [], []
        if kind == "push":
            commands = packet["commands"]
            stop_frame = int(packet["stop_frame"])
        else:
            steps = int(self.settings["recorded_rest_frames"] if kind == "rest" else self.settings["recorded_free_slide_frames"])
            commands = np.zeros((steps, 7), dtype=np.float64)
            commands[:, -1] = float(env.case.pusher_gripper)
            stop_frame = 0
        try:
            if kind == "free_slide":
                self.release(env)
                obj = env.inner_env.get_object(env.case.box_name)
                velocity = np.zeros(6)
                velocity[0] = float(packet["release_vx_mps"])
                if velocity[0] <= 0.05:
                    raise RuntimeError("Reference launch speed is too small for a free-slide check")
                env.inner_env.sim.data.set_joint_qvel(obj.joints[-1], velocity)
                env.inner_env.sim.forward()
                env._last_obs = env._refresh_obs()
                self.first_frame_check(env)
            obj = env.inner_env.get_object(env.case.box_name)
            joint_id = env.inner_env.sim.model.joint_name2id(obj.joints[-1])
            damping = float(env.inner_env.sim.model.dof_damping[int(env.inner_env.sim.model.jnt_dofadr[joint_id])])
            body_id = env.inner_env.sim.model.body_name2id(obj.root_body)
            mass = float(env.inner_env.sim.model.body_mass[body_id])
            for index, command in enumerate(commands):
                if kind == "push" and index == stop_frame:
                    self.release(env)
                observation = self.observation_copy(env._last_obs)
                _, _, _, info = env.step(command)
                actual = np.asarray(info["push_box"]["action"], dtype=np.float64)
                if not np.array_equal(actual, command):
                    raise RuntimeError("Simulator changed the recorded action")
                frames.append({"obs": observation, "action": actual.copy()})
                row = self.physics_row(env, index)
                records.append(row)
                if ((kind == "push" and index >= stop_frame) or kind == "free_slide") and row["robot_contact_count"]:
                    raise RuntimeError("Robot-object contact persisted after release")
            metrics = self.summarize(records, initial, stop_frame)
            if kind == "rest":
                positions = np.asarray([row["box_xyz"] for row in records])
                speeds = np.asarray([np.linalg.norm(np.asarray(row["box_velocity"])[:2]) for row in records])
                displacement = float(np.max(np.linalg.norm(positions[:, :2] - initial[:2], axis=1)))
                final_speed = float(np.max(speeds[-int(self.settings["fps"]):]))
                limits = self.settings["rest_limits"]
                metrics.update({"maximum_xy_displacement_m": displacement, "maximum_final_second_speed_mps": final_speed, "static_pass": displacement <= float(limits["maximum_xy_displacement_m"]) and final_speed <= float(limits["maximum_final_second_speed_mps"])})
            else:
                vx = np.asarray([row["box_velocity"][0] for row in records])
                xyz = np.asarray([row["box_xyz"] for row in records])
                vmid = 0.5 * (vx[:-1] + vx[1:])
                deceleration = -np.diff(vx) * float(self.settings["fps"])
                start = max(stop_frame + 2, 3)
                end = int(metrics["left_safe_table_frame"] or len(vx)) - 1
                selected = (np.arange(len(vmid)) >= start) & (np.arange(len(vmid)) < end) & (vmid > 0.05)
                if np.count_nonzero(selected) >= 3:
                    apparent = (deceleration[selected] - damping / mass * vmid[selected]) / float(self.settings["gravity_magnitude_mps2"])
                    metrics["fitted_mu_effective_mean"] = float(np.mean(apparent))
                    metrics["fitted_mu_effective_median"] = float(np.median(apparent))
                    metrics["fit_frame_count"] = int(np.count_nonzero(selected))
                else:
                    metrics["fitted_mu_effective_mean"] = None
                    metrics["fit_frame_count"] = int(np.count_nonzero(selected))
            row = {"kind": kind, "group_id": group["group_id"], "theta_deg": group["theta_deg"], "equivalent_mu_theory": group["equivalent_mu"], "condition": condition, "action_id": int(action["action_id"]), "A": float(action["A"]), "source_action": action, "command_sha256": digest(np.asarray(commands, dtype=np.float64)), "release_frame": stop_frame, "mass_kg": mass, "linear_dof_damping": damping, "first_frame_check": first, "metrics": metrics}
            saved = self.save(kind, frames, row)
            write_json(self.output / "diagnostics" / f"{kind}_{saved['episode_index']:03d}.json", records)
            print(f"{kind.upper()} group={group['group_id']} {condition['name']} A={action['A']:.2f} dx={metrics['safe_table_forward_displacement_m']*100:.3f}cm mu_fit={metrics.get('fitted_mu_effective_mean')} static={metrics.get('static_pass')}", flush=True)
            return saved
        finally:
            env.close()

    def comparison_video(self, pair: list[dict[str, Any]], group: dict[str, Any], action: dict[str, Any]) -> str:
        dataset = self.datasets["push"]
        sequences = []
        for row in pair:
            paths = sorted((dataset.root / "raw_frames/observation.images.image" / f"episode_{row['episode_index']:06d}").glob("frame_*.png"))
            sequences.append(paths)
        font_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
        font = ImageFont.truetype(str(font_path), 12) if font_path.exists() else ImageFont.load_default()
        images = []
        for left, right in zip(*sequences):
            canvas = Image.new("RGB", (448, 256), (24, 26, 29))
            draw = ImageDraw.Draw(canvas)
            draw.text((8, 8), "TILTED GRAVITY", font=font, fill=(240, 240, 240))
            draw.text((232, 8), "FLAT / EQUIVALENT MU", font=font, fill=(240, 240, 240))
            with Image.open(left) as image:
                canvas.paste(image.convert("RGB"), (0, 32))
            with Image.open(right) as image:
                canvas.paste(image.convert("RGB"), (224, 32))
            images.append(np.asarray(canvas))
        path = self.output / "comparison_videos" / f"group{group['group_id']}_theta{group['theta_deg']:+.4f}_muEff{group['equivalent_mu']:.6f}_A{action['A']:.2f}_hai-machine.mp4"
        self.io.encode_images(images, path, int(self.settings["fps"]))
        return str(path)

    def run(self) -> None:
        groups = self.conditions()
        write_json(self.output / "groups.json", groups)
        self.prepare_canonical()
        self.io.validate_encoding(self.output, None)
        for action in self.settings["actions"]:
            self.actions[int(action["action_id"])] = self.reference_action(action)
        for group in groups:
            for condition in group["conditions"]:
                row = self.rollout("rest", group, condition, next(iter(self.actions.values())))
                if not row["metrics"]["static_pass"]:
                    raise RuntimeError(f"Static stability test failed: {row}")
        comparisons = []
        for group in groups:
            for action in self.settings["actions"]:
                packet = self.actions[int(action["action_id"])]
                pair = [self.rollout("push", group, condition, packet) for condition in group["conditions"]]
                if pair[0]["command_sha256"] != pair[1]["command_sha256"]:
                    raise RuntimeError("Paired actions differ")
                video = self.comparison_video(pair, group, action)
                comparisons.append({"group_id": group["group_id"], "theta_deg": group["theta_deg"], "equivalent_mu": group["equivalent_mu"], "action_id": action["action_id"], "A": action["A"], "push_pair": pair, "comparison_video": video})
                write_json(self.output / "comparisons.json", comparisons)
        for comparison in comparisons:
            group = groups[int(comparison["group_id"])]
            packet = self.actions[int(comparison["action_id"])]
            comparison["matched_velocity_free_slide_pair"] = [self.rollout("free_slide", group, condition, packet) for condition in group["conditions"]]
            write_json(self.output / "comparisons.json", comparisons)
        decoded_hashes = {}
        for kind, dataset in self.datasets.items():
            for key in dataset.meta.video_keys:
                hashes = []
                for index in range(len(self.metadata[kind])):
                    decoded = self.io.decode_images(dataset.root / dataset.meta.get_video_file_path(index, key))
                    hashes.append(digest(decoded[0]))
                if len(set(hashes)) != 1:
                    raise RuntimeError(f"Decoded initial frames differ: {kind}, {key}")
                decoded_hashes[f"{kind}.{key}"] = hashes[0]
        report = {"group_count": len(groups), "push_episode_count": len(self.metadata["push"]), "static_episode_count": len(self.metadata["rest"]), "free_slide_episode_count": len(self.metadata["free_slide"]), "all_static_tests_pass": True, "all_raw_and_decoded_first_frames_identical": True, "all_geometry_mass_and_camera_hashes_identical": True, "same_action_commands_identical_across_all_groups": True, "decoded_first_frame_hashes": decoded_hashes, "groups": groups, "comparisons": comparisons, "formal_dataset_started": False}
        write_json(self.output / "summary.json", report)
        print(f"COMPLETE groups=5 push_episodes=20 comparison_videos=10 output={self.output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output_root.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    output.mkdir(parents=True)
    settings = json.loads(args.config.read_text())
    write_json(output / "config_used.json", settings)
    Experiment(settings, output).run()


if __name__ == "__main__":
    main()
