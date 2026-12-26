#!/usr/bin/env python3
"""Collect four tilt shards and replace the old dataset only after production merge."""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time
import traceback

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "configs/libero_tilt20_shared_collision_replace_2026-11-09_hai-machine.json"
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("LIBERO_CONFIG_PATH", str(REPO / "configs/libero_runtime_2026-07-18_hai-machine"))

spec = importlib.util.spec_from_file_location("shared_collision_old_tilt", REPO / "scripts/collect_libero_push_box_tilt_fixed_actions_20env_main120_mjpeg_2026-11-08_hai-machine.py")
old = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = old
spec.loader.exec_module(old)
read, write = old.read, old.write


def configuration():
    overrides = read(CONFIG)
    config = read(REPO / overrides["source_config"])
    config.update(overrides)
    envs = old.environments(config)
    for environment in envs:
        environment.update(physics_protocol=config["physics_protocol"],
                           collision_friction_mu=environment["equivalent_friction_mu"],
                           collision_gravity_vector_mps2=config["collision_gravity_mps2"],
                           gravity_activation_rule="after_primary_contact_release_plus_6ms",
                           event_used_for_action_control=False,
                           event_used_for_environment_physics=True)
    return config, envs


def launch(config, envs):
    root, artifacts = REPO / config["output_root"], REPO / config["artifact_root"]
    previous = REPO / config["replacement_target"]
    static = read(previous / "static_stability_checks.json")
    summary = read(previous / "summary.json")
    if len(static) != 20 or not all(check["passed"] for check in static):
        raise RuntimeError("The original final-tilt no-push checks are unavailable")
    root.mkdir(parents=True, exist_ok=False)
    artifacts.mkdir(parents=True, exist_ok=False)
    write(root / "config_used.json", config)
    write(root / "environments.json", envs)
    write(artifacts / "previous_static_stability_checks.json", static)
    write(artifacts / "previous_dataset_summary.json", summary)
    jobs = [{"worker_id": wid, "environment_ids": list(range(wid * 5, (wid + 1) * 5)),
             "session": f"pushbox_tilt20_shared_1109_w{wid}"} for wid in range(config["workers"])]
    write(root / "plan.json", jobs)
    for job in jobs:
        command = shlex.join([str(REPO / ".venv/bin/python"), "-u", str(Path(__file__).resolve()), "--worker", str(job["worker_id"])])
        command += " > " + shlex.quote(str(artifacts / f"worker_{job['worker_id']}.log")) + " 2>&1"
        subprocess.run(["tmux", "new-session", "-d", "-s", job["session"], "-c", str(REPO), command], check=True)
    old.status(config, root)


def worker(config, envs, wid):
    import mujoco
    import numpy as np
    from robosuite.utils.binding_utils import MjSim

    root, artifacts = REPO / config["output_root"], REPO / config["artifact_root"]
    path = root / f"worker_shards/worker_{wid}"
    path.mkdir(parents=True, exist_ok=False)
    job = next(job for job in read(root / "plan.json") if job["worker_id"] == wid)
    static = read(artifacts / "previous_static_stability_checks.json")
    settings = read(REPO / config["base_config"])
    settings.update(purpose=config["purpose"], dataset_type="tilt20_shared_collision_main120_mjpeg",
                    dataset_name=f"tilt20_shared_collision_worker{wid}_hai_machine", tilt_config=config)
    fixed = old.base_module()

    class SharedCollisionCollection(fixed.Collection):
        def __init__(self):
            self.active_environment = None
            self.phase = None
            self.static_checks = [{**check, "reused_original_probe": True,
                                   "probe_provenance": "original native-tilt no-push rollout; identical final friction/gravity"}
                                  for check in static if check["environment_id"] in job["environment_ids"]]
            super().__init__(settings, path)
            write(path / "static_checks.json", self.static_checks)
            owner = self
            original_env = self.base.LiberoPushBoxEnv
            self.original_env = original_env

            class SharedCollisionEnv(original_env):
                def step(env, action=None):
                    result = super().step(action)
                    if owner.current_env is env and owner.phase is not None:
                        phase = owner.phase
                        result[3]["push_box"].update(
                            physics_protocol=config["physics_protocol"], gravity_active=phase["switched"],
                            effective_gravity_vector_mps2=(owner.active_environment["gravity_vector_mps2"]
                                                           if phase["switched"] else config["collision_gravity_mps2"]),
                            active_friction_mu=(owner.active_environment["base_friction_mu"]
                                                if phase["switched"] else owner.active_environment["equivalent_friction_mu"]),
                            gravity_activation_native_index=phase["switch_index"],
                            event_used_for_action_control=False, state_overwritten=False)
                    return result

            self.base.LiberoPushBoxEnv = SharedCollisionEnv
            original_step = MjSim.step
            self.original_native_step = original_step

            def native_step(sim, with_udd=True):
                env = owner.current_env
                if env is None or env.inner_env.sim is not sim or owner.current_frame is None or owner.phase is None:
                    return original_step(sim)
                phase = owner.phase
                if phase["body"] is None:
                    obj = env.inner_env.get_object(env.case.box_name)
                    phase["body"] = sim.model.body_name2id(obj.root_body)
                    phase["mass"] = float(sim.model.body_mass[phase["body"]])
                    phase["dt"] = float(sim.model.opt.timestep)
                    phase["quiet_steps"] = max(1, int(np.ceil(config["release_confirmation_s"] / phase["dt"])))
                    phase["table_ids"] = {i for i in range(sim.model.ngeom)
                                          if sim.model.geom_id2name(i) in ("table_collision", "main_table_collision")}
                    if not phase["table_ids"]:
                        raise RuntimeError("No named table collision geom")
                k = phase["native_index"]
                if (not phase["switched"] and phase["last_contact"] is not None
                        and k - phase["last_contact"] >= phase["quiet_steps"] + 1
                        and owner.current_frame >= config["gravity_activation_not_before_frame"]):
                    before_pos, before_vel = sim.data.qpos.copy(), sim.data.qvel.copy()
                    ids = sorted(owner.target_ids | phase["table_ids"])
                    sim.model.geom_friction[ids, 0] = owner.active_environment["base_friction_mu"]
                    env.case = env.case.with_friction(owner.active_environment["base_friction_mu"], case_id=env.case.case_id)
                    phase.update(switched=True, switch_index=k, switch_frame=owner.current_frame,
                                 switch_time_s=float(sim.data.time))
                    if not np.array_equal(before_pos, sim.data.qpos) or not np.array_equal(before_vel, sim.data.qvel):
                        raise RuntimeError("Parameter switch overwrote simulation state")
                force = (phase["mass"] * (np.asarray(owner.active_environment["gravity_vector_mps2"])
                                          - np.asarray(config["collision_gravity_mps2"]))
                         if phase["switched"] else np.zeros(3))
                sim.data.xfrc_applied[phase["body"], :3] = force
                sim.data.xfrc_applied[phase["body"], 3:] = 0.0
                result = original_step(sim)
                active = False
                if owner.current_frame >= config["gravity_activation_not_before_frame"]:
                    for i in range(int(sim.data.ncon)):
                        contact = sim.data.contact[i]
                        ids = (int(contact.geom1), int(contact.geom2))
                        if not (set(ids) & owner.target_ids):
                            continue
                        names = [sim.model.geom_id2name(g) or "" for g in ids]
                        if not any(any(word in name.lower() for word in ("robot", "gripper", "finger")) for name in names):
                            continue
                        wrench = np.zeros(6)
                        mujoco.mj_contactForce(sim.model._model, sim.data._data, i, wrench)
                        active = active or float(wrench[0]) >= config["active_contact_normal_force_threshold_N"]
                if active:
                    if phase["switched"]:
                        phase["post_switch_active_contact_samples"] += 1
                    else:
                        if phase["first_contact"] is None:
                            phase["first_contact"] = k
                        phase["last_contact"] = k
                phase["native_index"] += 1
                return result

            MjSim.step = native_step

        def progress(self, stage):
            write(self.root / "progress.json", {"stage": stage, "episodes": len(self.rows), "expected": 50,
                  "static_probes_passed": len(self.static_checks), "static_probes_reused": True,
                  "elapsed_seconds": time.time() - self.started,
                  "active_environment_id": self.active_environment["environment_id"] if self.active_environment else None,
                  "physics_protocol": config["physics_protocol"], "monitor_process": False})

        def collect(self, environment, packet):
            self.active_environment = environment
            self.phase = {"native_index": 0, "body": None, "first_contact": None, "last_contact": None,
                          "switched": False, "switch_index": None, "switch_frame": None, "switch_time_s": None,
                          "post_switch_active_contact_samples": 0}
            self.run_episode(environment["equivalent_friction_mu"], packet)
            phase = self.phase
            if phase["first_contact"] is None or not phase["switched"]:
                raise RuntimeError("No confirmed primary collision/release; original dataset remains untouched")
            self.rows[-1].update(environment_id=environment["environment_id"], environment=environment,
                mu=environment["base_friction_mu"], friction=environment["base_friction_mu"],
                **{key: environment[key] for key in ("base_friction_mu", "equivalent_friction_mu", "tilt_angle_deg",
                                                    "gravity_vector_mps2", "gravity_application_scope")},
                gravity_activation_frame=phase["switch_frame"], gravity_activation_native_index=phase["switch_index"],
                gravity_activation_sim_time_s=phase["switch_time_s"], native_timestep_s=phase["dt"],
                primary_first_contact_native_index=phase["first_contact"], primary_last_contact_native_index=phase["last_contact"],
                release_confirmation_s=config["release_confirmation_s"], collision_friction_mu=environment["equivalent_friction_mu"],
                physics_protocol=config["physics_protocol"], event_used_for_control=False,
                event_used_for_action_control=False, event_used_for_environment_physics=True, state_overwritten=False,
                post_switch_active_contact_samples=phase["post_switch_active_contact_samples"])
            write(self.root / "episodes.json", self.rows)
            self.base.write_dataset_metadata(self.dataset.root,
                {"dataset_type": settings["dataset_type"], "config": config, "environments": envs, "episodes": self.rows}, self.rows)
            self.progress("collecting_shared_collision_tilt")
            print("SHARED_TILT_PROGRESS " + json.dumps({"worker": wid, "episodes": len(self.rows),
                  "environment_id": environment["environment_id"], "A": packet["action"]["A"],
                  "switch_native_index": phase["switch_index"], "switch_frame": phase["switch_frame"]}), flush=True)

        def run_shard(self):
            try:
                for eid in job["environment_ids"]:
                    for packet in self.templates:
                        if shutil.disk_usage(self.root).free < 512 * 1024**2:
                            raise RuntimeError("Free space below the 512MiB reserve")
                        self.collect(envs[eid], packet)
                if len(self.rows) != 50:
                    raise RuntimeError("Incomplete shard")
                write(self.root / "summary.json", {"episodes": 50, "physics_protocol": config["physics_protocol"],
                      "static_probes_reused": True, "all_prefix_checks_passed": True})
                self.progress("worker_complete")
            finally:
                MjSim.step = self.original_native_step
                self.base.LiberoPushBoxEnv = self.original_env

    try:
        SharedCollisionCollection().run_shard()
    except BaseException as error:
        write(path / "failure.json", {"error": str(error), "traceback": traceback.format_exc()})
        write(path / "progress.json", {"stage": "failed", "error": str(error)})
        staged = path / "main_camera_lerobot/images"
        if staged.is_dir():
            shutil.rmtree(staged)
        raise


def merge_and_replace(config, envs):
    root, artifacts = REPO / config["output_root"], REPO / config["artifact_root"]
    target = REPO / config["replacement_target"]
    old.merge(config, root, artifacts, envs)
    rows = read(root / "episodes.json")
    dataset = root / "main_camera_lerobot"
    info = read(dataset / "meta/info.json")
    info.update(dataset_type="tilt20_shared_collision_main120_mjpeg", physics_protocol=config["physics_protocol"],
                gravity_activation_frame=None, gravity_activation_rule="per_episode_primary_contact_release_plus_6ms",
                event_used_for_action_control=False, event_used_for_environment_physics=True)
    write(dataset / "meta/info.json", info)
    metadata = old.lines(dataset / "meta/episodes.jsonl")
    keys = ("physics_protocol", "gravity_activation_native_index", "gravity_activation_sim_time_s", "native_timestep_s",
            "primary_first_contact_native_index", "primary_last_contact_native_index", "release_confirmation_s",
            "collision_friction_mu", "event_used_for_action_control", "event_used_for_environment_physics",
            "state_overwritten", "post_switch_active_contact_samples")
    for episode in metadata:
        row = rows[episode["episode_index"]]
        episode.update({key: row[key] for key in keys})
    with (dataset / "meta/episodes.jsonl").open("w") as handle:
        for episode in metadata:
            handle.write(json.dumps(episode) + "\n")
    summary = read(root / "summary.json")
    summary.update(physics_protocol=config["physics_protocol"], gravity_activation_frame=None,
                   gravity_activation_rule="per_episode_primary_contact_release_plus_6ms", static_probes_reused=True,
                   static_probe_provenance=str(artifacts / "previous_static_stability_checks.json"),
                   no_pose_or_velocity_override=True, event_used_for_action_control=False,
                   event_used_for_environment_physics=True, original_dataset_replaced=True,
                   dataset_root=str(target / "main_camera_lerobot"))
    write(root / "summary.json", summary)
    write(root / "progress.json", dict(summary, stage="complete", expected=200))
    # Rebase serialized absolute paths before the completed directory is installed.
    for pattern in ("*.json", "*.jsonl"):
        for file in root.rglob(pattern):
            text = file.read_text()
            rebased = text.replace(str(root), str(target))
            if rebased != text:
                file.write_text(rebased)
    backup = artifacts / "superseded_original_dataset"
    if backup.exists():
        raise FileExistsError(backup)
    target.rename(backup)
    try:
        root.rename(target)
    except BaseException:
        backup.rename(target)
        raise
    write(artifacts / "summary.json", summary)
    write(artifacts / "installation.json", {"stage": "complete", "episodes": 200,
          "dataset_root": str(target / "main_camera_lerobot"), "physics_protocol": config["physics_protocol"]})
    shutil.rmtree(backup)
    print("REPLACEMENT_COMPLETE " + json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--launch", action="store_true")
    modes.add_argument("--worker", type=int)
    modes.add_argument("--status", action="store_true")
    modes.add_argument("--merge-and-replace", action="store_true")
    args = parser.parse_args()
    config, envs = configuration()
    if args.launch:
        launch(config, envs)
    elif args.worker is not None:
        worker(config, envs, args.worker)
    elif args.merge_and_replace:
        merge_and_replace(config, envs)
    else:
        root = REPO / config["output_root"]
        old.status(config, root if root.exists() else REPO / config["replacement_target"])


if __name__ == "__main__":
    main()
