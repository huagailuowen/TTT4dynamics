#!/usr/bin/env python3
"""Rebuild gravity experiments through the untouched event80 rollout and encoder."""
from __future__ import annotations

import argparse
import copy
from dataclasses import replace
import hashlib
import html
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys
import traceback
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import av
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO / "configs/libero_push_box_gravity_event80_exact_15env_2026-11-07_hai-machine.json"
DEFAULT_OUTPUT = REPO / "data/pushbox/libero_push_box_gravity_event80_exact_15env_150eps_lerobot_2026-11-07_hai-machine"
DEFAULT_ARTIFACTS = REPO / "outputs/pushbox/gravity_event80_exact_15env_2026-11-07_hai-machine"
CAMERAS = ("observation.images.image", "observation.images.wrist_image")


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def load(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("gravity_exact_original_event80", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def arrays(root: Path, index: int) -> tuple[np.ndarray, np.ndarray]:
    paths = list(root.glob(f"data/**/episode_{index:06d}.parquet"))
    if len(paths) != 1:
        raise RuntimeError(f"Cannot locate unique episode {index} in {root}")
    table = pq.read_table(paths[0], columns=["observation.state", "action"])
    return tuple(np.asarray(table[key].to_pylist(), dtype=np.float64) for key in ("observation.state", "action"))


def decode(path: Path, limit: int = 106) -> tuple[list[np.ndarray], dict[str, str]]:
    frames, parameters = [], {}
    with av.open(str(path)) as source:
        for packet in source.demux(video=0):
            data = bytes(packet)
            start = data.find(b"x264 - core")
            if start >= 0:
                message = data[start:].split(b"\0", 1)[0].decode("ascii", errors="replace")
                parameters = dict(re.findall(r"(?:^|\s)([a-zA-Z0-9_]+)=([^\s]+)", message))
            for frame in packet.decode():
                frames.append(frame.to_ndarray(format="rgb24"))
                if len(frames) >= limit:
                    return frames, parameters
    return frames, parameters


def image_errors(left: list[np.ndarray], right: list[np.ndarray], end: int) -> dict[str, Any]:
    result = []
    for index in range(min(end, len(left), len(right))):
        difference = left[index].astype(np.float32) - right[index].astype(np.float32)
        mse = float(np.mean(difference * difference))
        result.append({"frame": index, "mae": float(np.mean(np.abs(difference))),
                       "psnr_db": 99.0 if mse == 0 else 10.0 * math.log10(255.0**2 / mse),
                       "changed_pixel_fraction": float(np.mean(np.any(difference != 0, axis=2)))})
    return {"frames": result, "frame_count": len(result),
            "max_frame_mae": max(r["mae"] for r in result),
            "mean_frame_mae": float(np.mean([r["mae"] for r in result])),
            "min_frame_psnr_db": min(r["psnr_db"] for r in result)}


class Collector:
    def __init__(self, settings: dict[str, Any], output: Path, artifacts: Path):
        self.settings, self.output, self.artifacts = settings, output, artifacts
        self.source = load(REPO / settings["original_collector"])
        self.base = self.source.base
        self.original_root = REPO / settings["original_dataset"]
        original = json.loads((self.original_root / "manifest.json").read_text())
        self.config = original["config"]
        self.old_rows = original["episodes"]
        self.old_dataset = self.original_root / "hidden_straight_lerobot"
        self.configured_actions = self.config["actions"]
        self.environment_rows = self.environments()
        self.current: dict[str, Any] | None = None
        self.rows: dict[str, list[dict[str, Any]]] = {"reference": [], "actual": [], "fidelity": []}
        self.comparisons: list[dict[str, Any]] = []
        self.base.patch_lerobot_video_crf(int(settings["legacy_video_crf"]))
        self.install_observation_hooks()
        self.datasets = {
            "actual": self.source.create_dataset(output, config=self.config, video_codec="h264"),
            "reference": self.source.create_dataset(artifacts / "flat_equivalent_reference_lerobot", config=self.config, video_codec="h264"),
            "fidelity": self.source.create_dataset(artifacts / "legacy_fidelity_lerobot", config=self.config, video_codec="h264"),
        }
        write_json(artifacts / "environments.json", self.environment_rows)
        write_json(output / "meta/gravity_environments.json", self.environment_rows)

    def environments(self) -> list[dict[str, Any]]:
        result = []
        g = float(self.settings["gravity_magnitude_mps2"])
        for block in self.settings["environment_blocks"]:
            mu = float(block["base_mu"])
            for effective in block["effective_mu"]:
                theta = math.atan(mu) - math.asin(float(effective) / math.sqrt(1.0 + mu * mu))
                if abs(theta) < 1e-12:
                    theta = 0.0
                if not 0 < effective <= .2 or abs(math.tan(theta)) >= mu:
                    raise RuntimeError("Environment is outside the approved static-friction range")
                result.append({"environment_id": len(result), "base_friction_mu": mu,
                               "equivalent_friction_mu": float(effective), "tilt_angle_deg": math.degrees(theta),
                               "gravity_vector_mps2": [g * math.sin(theta), 0.0, -g * math.cos(theta)]})
        return result

    def install_observation_hooks(self) -> None:
        owner, base = self, self.base
        original_env = base.LiberoPushBoxEnv
        original_prepare = base.preposition_fixed_start
        original_write_image = base.write_image_for_last_frame

        def activate_gravity(env, context):
            sim = env.inner_env.sim
            if owner.settings.get("gravity_application_scope", "world_global") == "pushed_object_only":
                flat = np.array([0.0, 0.0, -float(owner.settings["gravity_magnitude_mps2"])])
                sim.model.opt.gravity[:] = flat
                obj = env.inner_env.get_object(env.case.box_name)
                body = sim.model.body_name2id(obj.root_body)
                sim.data.xfrc_applied[body, :3] = float(sim.model.body_mass[body]) * (np.asarray(context["gravity"]) - flat)
            else:
                sim.model.opt.gravity[:] = context["gravity"]
            context["gravity_active"] = True
            sim.forward()

        class ObservedOriginalEnv(original_env):
            def step(self, action=None):
                context = owner.current
                recording = context is not None and context.get("recording", False)
                if recording and not context.get("gravity_active", False) and len(context["records"]) >= int(owner.settings.get("gravity_activation_frame", 0)):
                    activate_gravity(self, context)
                if recording and context.get("planned_commands") is not None:
                    action = np.asarray(context["planned_commands"][len(context["records"])], dtype=np.float64)
                if recording:
                    state = base._obs_to_state(self._last_obs).astype(float).tolist()
                    pose = np.asarray(self.box_pose()[0]).copy()
                    sim = self.inner_env.sim
                    camera_poses = {}
                    for camera_id in range(sim.model.ncam):
                        name = sim.model.camera_id2name(camera_id) or ""
                        if name == "agentview" or "eye_in_hand" in name:
                            camera_poses[name] = {"position": np.asarray(sim.data.cam_xpos[camera_id]).astype(float).tolist(),
                                                  "rotation": np.asarray(sim.data.cam_xmat[camera_id]).reshape(3, 3).astype(float).tolist()}
                result = super().step(action)
                if recording:
                    row = copy.deepcopy(result[3]["push_box"])
                    row["frame_index"] = len(context["records"])
                    if context.get("planned_stop") is not None and row["frame_index"] >= context["planned_stop"]:
                        row["phase"] = "event_stop"
                    row["observation_state"] = state
                    row["observation_box_xyz"] = pose.tolist()
                    row["camera_world_poses"] = camera_poses
                    context["records"].append(row)
                return result

        def prepare(env):
            result = original_prepare(env)
            context = owner.current
            context["initial_object_qpos"] = np.r_[env.box_pose()[0], env.box_pose()[1]].astype(float).tolist()
            context["original_model_gravity"] = np.asarray(env.inner_env.sim.model.opt.gravity).astype(float).tolist()
            if int(owner.settings.get("gravity_activation_frame", 0)) == 0:
                activate_gravity(env, context)
            env.inner_env.sim.forward()
            env._last_obs = env._refresh_obs()
            context["recording"] = True
            return result

        def write_image(dataset, key, frame_index, image, *, jpeg_quality):
            if owner.current is not None and frame_index < 106:
                owner.current["raw_images"][key].append(np.array(image, copy=True))
            original_write_image(dataset, key, frame_index, image, jpeg_quality=jpeg_quality)

        base.LiberoPushBoxEnv = ObservedOriginalEnv
        base.preposition_fixed_start = prepare
        base.write_image_for_last_frame = write_image

    def progress(self, stage: str, **extra: Any) -> None:
        write_json(self.artifacts / "progress.json", {
            "stage": stage, "completed_episodes": len(self.rows["actual"]),
            "validated_episodes": sum(c["passed"] for c in self.comparisons),
            "expected_episodes": 150, "reference_episodes": len(self.rows["reference"]),
            "dataset_root": str(self.output), **extra,
        })

    def old_row(self, mu: float, action_id: int) -> dict[str, Any]:
        candidates = [r for r in self.old_rows if int(r["action_id"]) == action_id]
        return min(candidates, key=lambda r: abs(float(r["mu"]) - mu))

    def episode(self, kind: str, environment: dict[str, Any], action: dict[str, Any], reference: dict[str, Any] | None = None) -> dict[str, Any]:
        mu = float(environment["base_friction_mu"] if kind == "actual" else environment["equivalent_friction_mu"])
        gravity = environment["gravity_vector_mps2"] if kind == "actual" else [0.0, 0.0, -9.81]
        case_id = f"event80_exact_e{environment['environment_id']:02d}_a{action['action_id']:02d}"
        bddl = self.base.write_hidden_bddl(self.config, bddl_dir=self.artifacts / "bddl", geometry_id=case_id)
        case = self.base.build_fixed_case(self.config, mu=mu, action_cfg=action, case_id=case_id,
                                         bddl_file=bddl, camera_resolution=int(self.config["camera_resolution"]))
        context = {"recording": False, "gravity": gravity, "records": [], "raw_images": {k: [] for k in CAMERAS}}
        if kind == "actual" and self.settings.get("control_policy") == "equivalent_event80_reference_actions":
            if reference is None:
                raise RuntimeError("Equivalent-friction reference is required for matched actions")
            context["planned_commands"] = [r["action"] for r in reference["records"]]
            context["planned_stop"] = reference["row"]["stop_frame"]
        self.current = context
        dataset = self.datasets[kind]
        try:
            index, metrics = self.source.rollout_to_lerobot_event_tap(
                case, dataset=dataset, seed=int(self.settings["seed"]),
                fps=int(self.config["fps"]), jpeg_quality=int(self.settings["legacy_jpeg_quality"]))
        finally:
            self.current = None
        if context.get("planned_stop") is not None:
            metrics["actual_velocity_trigger_candidate_stop_frame"] = metrics["forced_stop_frame"]
            metrics["forced_stop_frame"] = context["planned_stop"]
            metrics["event_stop_frames"] = len(context["records"]) - context["planned_stop"]
            metrics["control_stop_source"] = "Original event80 event decision in the corresponding flat equivalent-friction reference"
            phases = [r["phase"] for r in context["records"]]
            metrics["phase_counts"] = {p: phases.count(p) for p in set(phases)}
        row = {"episode_index": index, "kind": kind, "environment": environment,
               "environment_id": environment["environment_id"], "action_id": int(action["action_id"]),
               "A": float(action["A"]), "push_steps": int(action["push_steps"]),
               "friction_mu": mu, "base_friction_mu": environment["base_friction_mu"],
               "tilt_angle_deg": environment["tilt_angle_deg"] if kind == "actual" else 0.0,
               "equivalent_friction_mu": environment["equivalent_friction_mu"],
               "gravity_vector_mps2": gravity, "gravity_application_scope": self.settings.get("gravity_application_scope", "world_global"),
               "control_policy": self.settings.get("control_policy", "original_feedback_and_actual_event"),
               "gravity_activation_frame": int(self.settings.get("gravity_activation_frame", 0)),
               "model_gravity_vector_mps2": ([0.0, 0.0, -float(self.settings["gravity_magnitude_mps2"])] if self.settings.get("gravity_application_scope") == "pushed_object_only" else gravity),
               "initial_object_qpos": context["initial_object_qpos"],
               "contact_frame": metrics["contact_frame"], "stop_frame": metrics["forced_stop_frame"],
               "length": metrics["steps"], "metrics": metrics, "validation_status": "pending",
               "video_paths": {key: str(dataset.root / dataset.meta.get_video_file_path(index, key)) for key in CAMERAS}}
        state, actions = arrays(dataset.root, index)
        row["recorded_action_sha256"] = hashlib.sha256(np.ascontiguousarray(actions.astype(np.float32)).tobytes()).hexdigest()
        self.rows[kind].append(row)
        self.save_metadata(kind)
        write_json(self.artifacts / "diagnostics" / f"{kind}_{index:06d}.json", context["records"])
        decoded, encoders = {}, {}
        for key in CAMERAS:
            decoded[key], encoders[key] = decode(Path(row["video_paths"][key]))
        print(f"EPISODE kind={kind} env={environment['environment_id']} A={action['A']} initial={context['initial_object_qpos'][:3]} contact={row['contact_frame']} stop={row['stop_frame']}", flush=True)
        return {"row": row, "records": context["records"], "raw_images": context["raw_images"],
                "state": state, "actions": actions, "decoded": decoded, "encoders": encoders}

    def save_metadata(self, kind: str) -> None:
        self.base.write_dataset_metadata(self.datasets[kind].root, {
            "dataset_type": "gravity_event80_exact_legacy_h264", "settings": self.settings,
            "original_event80_config": self.config, "purpose": kind, "episodes": self.rows[kind],
        }, self.rows[kind])

    def fidelity(self) -> dict[str, Any]:
        environment = {"environment_id": -1, "base_friction_mu": .06, "equivalent_friction_mu": .06,
                       "tilt_angle_deg": 0.0, "gravity_vector_mps2": [0.0, 0.0, -9.81]}
        action = next(a for a in self.configured_actions if a["action_id"] == 6)
        self.progress("original_event80_fidelity")
        fresh = self.episode("fidelity", environment, action)
        original = self.old_row(.06, 6)
        old_state, old_action = arrays(self.old_dataset, int(original["episode_index"]))
        n = min(len(old_state), len(fresh["state"]))
        report = {"old_episode_index": original["episode_index"], "state_max_abs_error": float(np.max(np.abs(old_state[:n] - fresh["state"][:n]))),
                  "action_max_abs_error": float(np.max(np.abs(old_action[:n] - fresh["actions"][:n]))),
                  "old_length": len(old_state), "new_length": len(fresh["state"]), "cameras": {}}
        for key in CAMERAS:
            old_video = self.old_dataset / f"videos/chunk-000/{key}/episode_{original['episode_index']:06d}.mp4"
            images, encoder = decode(old_video)
            report["cameras"][key] = {"decoded_prefix": image_errors(images, fresh["decoded"][key], 66), "old_encoder": encoder, "new_encoder": fresh["encoders"][key]}
        gates = self.settings["gates"]
        report["passed"] = (report["state_max_abs_error"] <= gates["legacy_state_error_max"]
                             and report["action_max_abs_error"] <= gates["legacy_action_error_max"]
                             and report["old_length"] == report["new_length"]
                             and all(v["decoded_prefix"]["max_frame_mae"] <= gates["prefix_frame_mae_max"] for v in report["cameras"].values()))
        fresh["row"]["validation_status"] = "pass" if report["passed"] else "failed"
        self.save_metadata("fidelity")
        write_json(self.artifacts / "legacy_fidelity_report.json", report)
        print("LEGACY_FIDELITY " + json.dumps({k: v for k, v in report.items() if k != "cameras"}), flush=True)
        if not report["passed"]:
            raise RuntimeError("The original event80 baseline does not reproduce the recorded dataset; do not collect tilted data")
        return report

    def compare(self, reference: dict[str, Any], actual: dict[str, Any]) -> dict[str, Any]:
        gates = self.settings["gates"]
        end = int(gates["prefix_end_inclusive"]) + 1
        left, right = reference["state"], actual["state"]
        n = min(len(left), len(right))
        xyz_errors = np.linalg.norm(left[:n, :3] - right[:n, :3], axis=1)
        angular = (Rotation.from_rotvec(left[:n, 3:6]).inv() * Rotation.from_rotvec(right[:n, 3:6])).magnitude() * 180.0 / np.pi
        cameras = {}
        encoder_keys = ("keyint", "bframes", "rc", "crf", "mbtree", "rc_lookahead")
        for key in CAMERAS:
            cameras[key] = {"decoded_prefix": image_errors(reference["decoded"][key], actual["decoded"][key], end),
                            "raw_prefix": image_errors(reference["raw_images"][key], actual["raw_images"][key], end),
                            "decoded_through_105": image_errors(reference["decoded"][key], actual["decoded"][key], 106),
                            "encoder": actual["encoders"][key]}
        a, b = reference["row"], actual["row"]
        contact_error = abs(a["contact_frame"] - b["contact_frame"]) if a["contact_frame"] is not None and b["contact_frame"] is not None else 999
        stop_error = abs(a["stop_frame"] - b["stop_frame"]) if a["stop_frame"] is not None and b["stop_frame"] is not None else 999
        lx = np.asarray([r["box_xyz"] for r in reference["records"][:n]])
        rx = np.asarray([r["box_xyz"] for r in actual["records"][:n]])
        lv = np.asarray([r["box_vxy"][0] for r in reference["records"][:n]])
        rv = np.asarray([r["box_vxy"][0] for r in actual["records"][:n]])
        indices = np.arange(n)
        visible = (indices >= gates["chunk_start"]) & (indices < gates["chunk_end_exclusive"]) & (lx[:, 0] < .45) & (rx[:, 0] < .45) & (lx[:, 2] > .88) & (rx[:, 2] > .88)
        x_error = float(np.max(np.abs(lx[visible, 0] - rx[visible, 0]))) if np.any(visible) else 999.0
        velocity_rmse = float(np.sqrt(np.mean((lv[visible] - rv[visible]) ** 2))) if np.any(visible) else 999.0
        camera_trajectories = {}
        for name in reference["records"][0]["camera_world_poses"]:
            left_camera = [r["camera_world_poses"][name] for r in reference["records"][:n]]
            right_camera = [r["camera_world_poses"][name] for r in actual["records"][:n]]
            pos = np.linalg.norm(np.asarray([r["position"] for r in left_camera]) - np.asarray([r["position"] for r in right_camera]), axis=1)
            angle = (Rotation.from_matrix(np.asarray([r["rotation"] for r in left_camera])).inv() * Rotation.from_matrix(np.asarray([r["rotation"] for r in right_camera]))).magnitude() * 180.0 / np.pi
            camera_trajectories[name] = {"prefix_position_error_max_m": float(np.max(pos[:end])),
                                         "prefix_rotation_error_max_deg": float(np.max(angle[:end])),
                                         "chunk_position_error_max_m": float(np.max(pos[65:105])),
                                         "chunk_rotation_error_max_deg": float(np.max(angle[65:105]))}
        checks = {
            "matched_reference_actions": (np.array_equal(reference["actions"], actual["actions"]) if self.settings.get("control_policy") == "equivalent_event80_reference_actions" else True),
            "prefix_eef": float(np.max(xyz_errors[:end])) <= gates["prefix_eef_error_max_m"],
            "prefix_rotation": float(np.max(angular[:end])) <= gates["prefix_rotation_error_max_deg"],
            "chunk_eef": float(np.max(xyz_errors[gates["chunk_start"]:gates["chunk_end_exclusive"]])) <= gates["chunk_eef_error_max_m"],
            "chunk_rotation": float(np.max(angular[65:105])) <= gates.get("chunk_rotation_error_max_deg", 180.0),
            "camera_trajectories": all(v["prefix_position_error_max_m"] <= gates["prefix_eef_error_max_m"] and v["prefix_rotation_error_max_deg"] <= gates["prefix_rotation_error_max_deg"] and v["chunk_position_error_max_m"] <= gates.get("chunk_camera_position_error_max_m", gates["chunk_eef_error_max_m"]) and v["chunk_rotation_error_max_deg"] <= gates.get("chunk_camera_rotation_error_max_deg", 180.0) for v in camera_trajectories.values()),
            "decoded_prefix": all(v["decoded_prefix"]["max_frame_mae"] <= gates["prefix_frame_mae_max"] and v["decoded_prefix"]["min_frame_psnr_db"] >= gates["prefix_frame_psnr_min_db"] for v in cameras.values()),
            "same_legacy_encoder": all(all(actual["encoders"][key].get(k) == reference["encoders"][key].get(k) for k in encoder_keys) for key in CAMERAS),
            "contact_frame": contact_error <= gates["contact_frame_error_max"],
            "stop_frame": stop_error <= gates["stop_frame_error_max"],
            "visible_object_x": x_error <= gates["visible_object_x_error_max_m"],
            "visible_velocity": velocity_rmse <= max(gates["visible_velocity_rmse_abs_mps"], gates["visible_velocity_rmse_relative"] * float(np.max(np.abs(lv)))),
        }
        return {"environment_id": b["environment_id"], "action_id": b["action_id"], "A": b["A"],
                "reference_episode_index": a["episode_index"], "actual_episode_index": b["episode_index"],
                "prefix_eef_max_error_m": float(np.max(xyz_errors[:end])),
                "prefix_rotation_max_error_deg": float(np.max(angular[:end])),
                "chunk_eef_max_error_m": float(np.max(xyz_errors[65:105])),
                "chunk_rotation_max_error_deg": float(np.max(angular[65:105])),
                "camera_trajectories": camera_trajectories,
                "contact_frame_error": contact_error, "stop_frame_error": stop_error,
                "reference_contact_stop": [a["contact_frame"], a["stop_frame"]],
                "actual_contact_stop": [b["contact_frame"], b["stop_frame"]],
                "visible_object_x_max_error_m": x_error, "visible_velocity_rmse_mps": velocity_rmse,
                "visible_compared_frames": int(np.sum(visible)), "cameras": cameras,
                "checks": checks, "passed": all(checks.values())}

    def index(self) -> None:
        parts = ["<!doctype html><meta charset='utf-8'><title>Event80 gravity replica</title>",
                 "<style>body{font-family:Georgia,serif;background:#eeeadd;color:#213b35;padding:24px}video{width:224px;height:224px}article{display:inline-block;background:white;padding:12px;margin:10px;vertical-align:top}</style>",
                 f"<h1>Event80 gravity replica: {len(self.comparisons)}/150</h1><p>Left: original-controller flat equivalent friction. Right: tilted gravity.</p>"]
        videos = []
        for report, ref, row in zip(self.comparisons, self.rows["reference"], self.rows["actual"]):
            videos.append({"environment_id": row["environment_id"], "action_id": row["action_id"], "reference": ref["video_paths"], "actual": row["video_paths"], "passed": report["passed"]})
            paths = [html.escape(os.path.relpath(r["video_paths"][CAMERAS[0]], self.artifacts), quote=True) for r in (ref, row)]
            wrist = html.escape(os.path.relpath(row["video_paths"][CAMERAS[1]], self.artifacts), quote=True)
            parts.append(f"<article><h3>Env {row['environment_id']:02d}, A={row['A']:.3f}, {'PASS' if report['passed'] else 'FAIL'}</h3><p>mu={row['base_friction_mu']:.3f}; theta={row['tilt_angle_deg']:+.4f}; mu_eff={row['equivalent_friction_mu']:.3f}</p><video controls preload='none' src='{paths[0]}'></video><video controls preload='none' src='{paths[1]}'></video><p><a href='{wrist}'>Tilted wrist camera</a></p></article>")
        (self.artifacts / "index.html").write_text("\n".join(parts), encoding="utf-8")
        write_json(self.artifacts / "interaction_videos.json", videos)

    def run(self, limit: int | None) -> None:
        fidelity = self.fidelity()
        # Test the most demanding downhill/uphill regimes first, without changing env IDs.
        order = self.settings.get("execution_environment_order", [0, 14, 9] + [i for i in range(15) if i not in (0, 14, 9)])
        action_order = self.settings.get("execution_action_order", [6, 3, 9] + [int(a["action_id"]) for a in self.configured_actions if a["action_id"] not in (6, 3, 9)])
        actions = {int(a["action_id"]): a for a in self.configured_actions}
        for environment_id in order:
            environment = self.environment_rows[environment_id]
            for action_id in action_order:
                self.progress("collecting_reference", environment_id=environment_id, action_id=action_id)
                reference = self.episode("reference", environment, actions[action_id])
                self.progress("collecting_tilted", environment_id=environment_id, action_id=action_id)
                actual = self.episode("actual", environment, actions[action_id], reference=reference)
                report = self.compare(reference, actual)
                self.comparisons.append(report)
                for packet in (reference, actual):
                    packet["row"]["validation_status"] = "pass" if report["passed"] else "failed"
                self.save_metadata("reference")
                self.save_metadata("actual")
                write_json(self.artifacts / "comparisons.json", self.comparisons)
                write_json(self.artifacts / "reports" / f"env{environment_id:02d}_action{action_id:02d}.json", report)
                self.index()
                print("VALIDATION " + json.dumps({k: v for k, v in report.items() if k != "cameras"}), flush=True)
                if not report["passed"]:
                    self.progress("failed_acceptance", failed_checks=[k for k, v in report["checks"].items() if not v])
                    raise RuntimeError("Strict acceptance failed; preserve diagnostics and do not label this a completed dataset")
                self.progress("validated")
                if limit is not None and len(self.comparisons) >= limit:
                    self.progress("preflight_complete")
                    return
        summary = {"episode_count": len(self.rows["actual"]), "environment_count": 15, "action_count": 10,
                   "all_acceptance_checks_pass": all(r["passed"] for r in self.comparisons),
                   "legacy_fidelity_pass": fidelity["passed"], "encoding": "Original H264 CRF18 GOP2; not noleak",
                   "dataset_root": str(self.output), "artifact_root": str(self.artifacts), "environments": self.environment_rows}
        write_json(self.output / "summary.json", summary)
        write_json(self.artifacts / "summary.json", summary)
        self.progress("complete")
        print("COMPLETE " + json.dumps(summary), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--artifact-root", type=Path, default=DEFAULT_ARTIFACTS)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    for root in (args.output_root, args.artifact_root):
        if root.exists():
            raise FileExistsError(f"Refusing to replace existing files: {root}")
    args.artifact_root.mkdir(parents=True)
    settings = json.loads(args.config.read_text())
    write_json(args.artifact_root / "config_used.json", settings)
    collector = None
    try:
        collector = Collector(settings, args.output_root.resolve(), args.artifact_root.resolve())
        collector.run(args.limit)
    except BaseException as error:
        write_json(args.artifact_root / "failure.json", {"error": str(error), "traceback": traceback.format_exc()})
        if collector is not None:
            collector.progress("failed", error=str(error))
        raise


if __name__ == "__main__":
    main()
