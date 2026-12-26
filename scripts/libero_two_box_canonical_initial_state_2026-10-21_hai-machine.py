"""Canonical pre-action state for the existing two-box collection pipeline."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np


def array_hash(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


class FirstObservationCaptured(Exception):
    def __init__(self, observation: dict[str, Any]):
        super().__init__("Captured before the first commanded action")
        self.observation = observation


class CanonicalInitialState:
    def __init__(self, collector: Any, demo: Any, friction_state: dict[str, Any], policy: dict[str, Any]):
        self.collector = collector
        self.demo = demo
        self.friction_state = friction_state
        self.policy = policy
        self.original_place = collector.place_objects_at_exact_initial_poses
        self.snapshot: dict[str, Any] | None = None
        self.reference_images: tuple[np.ndarray, np.ndarray] | None = None
        self.reference_state: np.ndarray | None = None
        self.last_report: dict[str, Any] = {}
        self.ablation_enabled = False
        collector.place_objects_at_exact_initial_poses = self.place

    def object_joint(self, env: Any, name: str) -> str:
        return self.demo.object_instance(env, name).joints[-1]

    def put_objects_on_table(self, env: Any) -> dict[str, Any]:
        sim = env.inner_env.sim
        model, data = sim.model, sim.data
        table_ids = [i for i in range(model.ngeom) if model.geom_id2name(i) in ("table_collision", "main_table_collision")]
        if not table_ids:
            raise RuntimeError("No table collision geometry found")
        tops = []
        for i in table_ids:
            if int(model.geom_type[i]) != 6:
                raise RuntimeError("Canonical table support requires box collision geometry")
            rotation = np.asarray(data.geom_xmat[i]).reshape(3, 3)
            tops.append(float(data.geom_xpos[i, 2] + np.abs(rotation[2]) @ model.geom_size[i]))
        table_top = max(tops)
        quat = np.asarray(self.policy["object_quaternion_wxyz"], dtype=np.float64)
        objects = {}
        for name, xy in ((self.demo.PROJECTILE_NAME, self.demo.PROJECTILE_INIT_XY), (self.demo.TARGET_NAME, self.demo.TARGET_INIT_XY)):
            joint = self.object_joint(env, name)
            pose = np.asarray(data.get_joint_qpos(joint), dtype=np.float64).copy()
            pose[:2] = xy
            pose[3:7] = quat
            data.set_joint_qpos(joint, pose)
            data.set_joint_qvel(joint, np.zeros(6))
        sim.forward()
        for name in (self.demo.PROJECTILE_NAME, self.demo.TARGET_NAME):
            joint = self.object_joint(env, name)
            pose = np.asarray(data.get_joint_qpos(joint), dtype=np.float64).copy()
            bottoms = []
            for i in sorted(self.demo.object_geom_ids(env, name)):
                if not (int(model.geom_contype[i]) or int(model.geom_conaffinity[i])):
                    continue
                if int(model.geom_type[i]) != 6:
                    raise RuntimeError(f"Expected box collision geometry for {name}")
                rotation = np.asarray(data.geom_xmat[i]).reshape(3, 3)
                bottoms.append(float(data.geom_xpos[i, 2] - np.abs(rotation[2]) @ model.geom_size[i] - pose[2]))
            if not bottoms:
                raise RuntimeError(f"No collision support found for {name}")
            pose[2] = table_top - min(bottoms) + float(self.policy["table_clearance_m"])
            data.set_joint_qpos(joint, pose)
            data.set_joint_qvel(joint, np.zeros(6))
            objects[name] = {"joint": joint, "qpos": pose.tolist()}
        sim.forward()
        return {"table_top_z_m": table_top, "objects": objects}

    def capture_snapshot(self, env: Any) -> dict[str, Any]:
        data = env.inner_env.sim.data
        arrays = {}
        for key in ("qpos", "qvel", "ctrl", "act", "mocap_pos", "mocap_quat", "userdata"):
            if hasattr(data, key):
                arrays[key] = np.asarray(getattr(data, key)).copy()
        arrays["qvel"].fill(0.0)
        if "act" in arrays:
            arrays["act"].fill(0.0)
        controller = env._controller()
        grippers = [np.asarray(robot.gripper.current_action).copy() for robot in env.inner_env.robots]
        return {
            "arrays": arrays,
            "time": float(data.time),
            "step_count": int(env.step_count),
            "initial_joint": np.asarray(controller.initial_joint).copy(),
            "grippers": grippers,
            "timestep": int(env.inner_env.timestep),
            "cur_time": float(env.inner_env.cur_time),
        }

    def apply_snapshot(self, env: Any) -> None:
        if self.snapshot is None:
            raise RuntimeError("Canonical snapshot has not been prepared")
        snapshot = self.snapshot
        sim, inner = env.inner_env.sim, env.inner_env
        for key, value in snapshot["arrays"].items():
            destination = getattr(sim.data, key)
            if np.asarray(destination).shape != value.shape:
                raise RuntimeError(f"Canonical state shape mismatch: {key}")
            destination[:] = value
        sim.data.time = snapshot["time"]
        for key in ("qacc_warmstart", "qfrc_applied", "xfrc_applied"):
            if hasattr(sim.data, key):
                getattr(sim.data, key)[:] = 0.0
        env.step_count = snapshot["step_count"]
        inner.timestep = snapshot["timestep"]
        inner.cur_time = snapshot["cur_time"]
        for robot, action in zip(inner.robots, snapshot["grippers"]):
            robot.gripper.current_action = action.copy()
        sim.forward()
        controller = env._controller()
        controller.initial_joint = snapshot["initial_joint"].copy()
        controller.update(force=True)
        controller.reset_goal()
        if hasattr(sim.data, "qacc_warmstart"):
            sim.data.qacc_warmstart[:] = 0.0

    def rendered(self, env: Any) -> tuple[np.ndarray, np.ndarray]:
        return self.collector._obs_to_images(env._refresh_obs())

    def image_report(self, images: tuple[np.ndarray, np.ndarray]) -> dict[str, Any]:
        if self.reference_images is None:
            raise RuntimeError("Missing reference images")
        result = {}
        for key, image, reference in zip(("image", "wrist_image"), images, self.reference_images):
            difference = np.abs(image.astype(np.int16) - reference.astype(np.int16))
            result[key] = {
                "sha256": array_hash(image),
                "changed_pixels": int(np.any(difference, axis=-1).sum()),
                "mean_absolute_difference": float(difference.mean()),
                "maximum_difference": int(difference.max()),
            }
        return result

    def place(self, demo: Any, env: Any) -> dict[str, float]:
        count = int(getattr(env, "_canonical_place_count", 0)) + 1
        env._canonical_place_count = count
        alignment = self.original_place(demo, env)
        if count == 1:
            return alignment
        if count != 2:
            raise RuntimeError(f"Unexpected placement call count: {count}")
        before_qpos = np.asarray(env.inner_env.sim.data.qpos).copy()
        before = self.rendered(env) if self.ablation_enabled and self.reference_images is not None else None
        geometry = self.put_objects_on_table(env)
        object_only = self.rendered(env) if before is not None else None
        if self.snapshot is None:
            self.snapshot = self.capture_snapshot(env)
        self.apply_snapshot(env)
        observation = env._refresh_obs()
        images = self.collector._obs_to_images(observation)
        state = self.collector._obs_to_state(observation)
        if self.reference_images is None:
            self.reference_images = tuple(image.copy() for image in images)
            self.reference_state = state.copy()
        comparisons = self.image_report(images)
        if any(item["changed_pixels"] for item in comparisons.values()):
            raise RuntimeError(f"Raw first frame is not canonical: {comparisons}")
        if not np.array_equal(state, self.reference_state):
            raise RuntimeError("Observation state does not match the canonical initial state")
        qpos = np.asarray(env.inner_env.sim.data.qpos)
        qvel = np.asarray(env.inner_env.sim.data.qvel)
        if not np.array_equal(qpos, self.snapshot["arrays"]["qpos"]) or np.any(qvel):
            raise RuntimeError("Canonical qpos/qvel verification failed")
        actual_poses = {name: np.asarray(env.inner_env.sim.data.get_joint_qpos(self.object_joint(env, name))).tolist() for name in (demo.PROJECTILE_NAME, demo.TARGET_NAME)}
        self.last_report = {
            "qpos_sha256": array_hash(qpos),
            "qvel_sha256": array_hash(qvel),
            "state_sha256": array_hash(state),
            "geometry": geometry,
            "actual_object_qpos": actual_poses,
            "raw_first_frames": comparisons,
            "maximum_precanonical_qpos_difference": float(np.max(np.abs(before_qpos - qpos))),
        }
        if before is not None:
            self.last_report["ablation"] = {"old_initialization": self.image_report(before), "fixed_object_pose_only": self.image_report(object_only), "full_canonical_state": comparisons}
        projectile, _, _ = demo.object_state(env, demo.PROJECTILE_NAME)
        target, _, _ = demo.object_state(env, demo.TARGET_NAME)
        return {"center_gap_m": float(target[0] - projectile[0]), "lateral_offset_m": float(target[1] - projectile[1])}

    def first_observation(self, *, bddl_file: str, target_mass_kg: float, action_cfg: dict[str, Any], recorded_steps: int, seed: int) -> dict[str, Any]:
        original_copy = self.collector.copy_obs

        def capture(observation: dict[str, Any]) -> None:
            raise FirstObservationCaptured(original_copy(observation))

        self.collector.copy_obs = capture
        try:
            self.collector.rollout_episode(self.demo, bddl_file=bddl_file, target_mass_kg=target_mass_kg, action_cfg=action_cfg, recorded_steps=recorded_steps, seed=seed)
        except FirstObservationCaptured as captured:
            return captured.observation
        finally:
            self.collector.copy_obs = original_copy
        raise RuntimeError("First observation capture was not reached")

    def prepare_reference(self, *, bddl_file: str, action_cfg: dict[str, Any], recorded_steps: int) -> None:
        old_mu = self.friction_state["target_mu"]
        self.friction_state["target_mu"] = float(self.policy["reference_friction_mu"])
        try:
            self.first_observation(bddl_file=bddl_file, target_mass_kg=float(self.policy["reference_target_mass_kg"]), action_cfg=action_cfg, recorded_steps=recorded_steps, seed=int(self.policy["reference_seed"]))
        finally:
            self.friction_state["target_mu"] = old_mu

    def save_snapshot(self, path: Path) -> None:
        if self.snapshot is None:
            raise RuntimeError("No canonical state to save")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **self.snapshot["arrays"], initial_joint=self.snapshot["initial_joint"])
