#!/usr/bin/env python3
"""Paired experiments for exogenous friction changes before action frame 80."""
from __future__ import annotations

import argparse
import copy
import csv
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO / "configs/libero_push_box_timevarying_friction_experiment_2026-11-08_hai-machine.json"
SPEC = importlib.util.spec_from_file_location("timevarying_fixed_actions", REPO / "scripts/collect_libero_event80_fixed_actions_main120_mjpeg_2026-11-08_hai-machine.py")
fixed = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = fixed
SPEC.loader.exec_module(fixed)
write = fixed.driver.write


class Experiment(fixed.Collection):
    def __init__(self, settings, root, experiment):
        self.experiment = experiment
        self.specifications = []
        for mu in experiment["constant_frictions"]:
            for aid in experiment["action_ids"]:
                self.specifications.append(self.specification("constant", mu, mu, aid, False))
        for pair in experiment["friction_pairs"]:
            for aid in experiment["action_ids"]:
                self.specifications.append(self.specification("switch", pair["before"], pair["after"], aid, True))
        for pair_index in experiment["repeat_pair_indices"]:
            pair = experiment["friction_pairs"][pair_index]
            for aid in experiment["action_ids"]:
                self.specifications.append(self.specification("repeat", pair["before"], pair["after"], aid, True))
        for aid in experiment["action_ids"]:
            mu = experiment["noop_friction"]
            self.specifications.append(self.specification("noop", mu, mu, aid, True))
        if len(self.specifications) != experiment["expected_rollouts"]:
            raise RuntimeError("Incorrect experiment count")
        self.trajectories = {}
        self.metrics = []
        self.active = None
        super().__init__(settings, root)
        self.original_env = self.base.LiberoPushBoxEnv
        owner = self

        class VariableFrictionEnv(owner.original_env):
            def step(env, action=None):
                frame = owner.current_frame
                active = owner.current_env is env and owner.active is not None
                if active and frame == experiment["switch_frame_index"] and owner.active["apply_at80"]:
                    sim = env.inner_env.sim
                    qpos, qvel = sim.data.qpos.copy(), sim.data.qvel.copy()
                    old_time = float(sim.data.time)
                    old_friction = sim.model.geom_friction.copy()
                    old_mass = sim.model.body_mass.copy()
                    env.case = env.case.with_friction(owner.active["after"], case_id=env.case.case_id)
                    # Match the original box/table contact geoms, but mutate only
                    # sliding friction. The next physics step refreshes contacts;
                    # an extra forward() can renormalize the free quaternion.
                    table_ids = {i for i in range(sim.model.ngeom)
                                 if sim.model.geom_id2name(i) in ("table_collision", "main_table_collision")}
                    geom_ids = sorted(owner.target_ids | table_ids)
                    sim.model.geom_friction[geom_ids, 0] = float(owner.active["after"])
                    if not np.array_equal(qpos, sim.data.qpos) or not np.array_equal(qvel, sim.data.qvel) or float(sim.data.time) != old_time:
                        raise RuntimeError("Changing friction teleported state or advanced time")
                    if not np.array_equal(old_mass, sim.model.body_mass):
                        raise RuntimeError("Changing friction changed body mass")
                    changed = np.flatnonzero(np.any(old_friction != sim.model.geom_friction, axis=1))
                    if owner.active["before"] != owner.active["after"] and not len(changed):
                        raise RuntimeError("No contact-friction model parameter changed")
                    owner.switch_event = {"frame_index": frame, "time_s": old_time,
                        "before": owner.active["before"], "after": owner.active["after"],
                        "position_jump_max_m": 0.0, "velocity_jump_max": 0.0, "time_jump_s": 0.0,
                        "changed_geoms": [{"name": sim.model.geom_id2name(int(i)),
                            "before": old_friction[i].tolist(), "after": sim.model.geom_friction[i].tolist()} for i in changed]}
                result = super().step(action)
                if active:
                    info = result[3]["push_box"]
                    model, data = env.inner_env.sim.model, env.inner_env.sim.data
                    contact_mu = []
                    for i in range(int(data.ncon)):
                        contact = data.contact[i]
                        pair = {int(contact.geom1), int(contact.geom2)}
                        if pair.intersection(owner.target_ids):
                            other = pair - owner.target_ids
                            if any("table" in (model.geom_id2name(g) or "").lower() for g in other):
                                contact_mu.append(float(contact.friction[0]))
                    if contact_mu and max(abs(mu-env.case.friction_mu) for mu in contact_mu) > 1e-9:
                        raise RuntimeError("Actual table-contact friction does not match the schedule")
                    info["scheduled_mu"] = float(env.case.friction_mu)
                    info["box_table_contact_mu"] = contact_mu
                    info["friction_switch_this_step"] = bool(owner.active["apply_at80"] and frame == experiment["switch_frame_index"])
                    captured = copy.deepcopy(info)
                    captured["frame_index"] = frame
                    owner.capture.append(captured)
                return result

        self.base.LiberoPushBoxEnv = VariableFrictionEnv

    @staticmethod
    def specification(kind, before, after, aid, apply):
        return {"kind": kind, "before": before, "after": after, "action_id": aid, "apply_at80": apply,
                "case_id": f"{kind}_mu{before:.3f}_to{after:.3f}_action{aid:02d}"}

    def progress(self, stage):
        write(self.root / "progress.json", {"stage": stage, "rollouts": len(self.rows),
            "expected": len(self.specifications), "elapsed_seconds": time.time()-self.started,
            "formal_collection_authorized": False, "active_case": self.active})

    def measure(self, specification, records, native):
        xyz = np.asarray([r["box_xyz"] for r in records])
        vx = np.asarray([r["box_vxy"][0] for r in records])
        safe = (xyz[:,0] > -.45) & (xyz[:,0] < .45) & (np.abs(xyz[:,2]-self.initial_box[2]) < .02)
        outside = np.flatnonzero(~safe)
        end = int(outside[0]) if len(outside) else len(records)
        robot_frames = {hit["frame"] for hit in native if hit["robot_contact"]}
        indices = np.arange(len(records))
        free = np.asarray([i not in robot_frames for i in indices])
        moving = (vx > .03) & (indices < end) & free & ((xyz[:,0]-self.initial_box[0]) < .5)
        def slope(start, stop):
            selected = np.flatnonzero(moving & (indices >= start) & (indices < stop))
            return float(np.polyfit(selected*.05, vx[selected], 1)[0]) if len(selected) >= 3 else None
        stopped = None
        for i in range(80, max(80,end-4)):
            if np.max(np.abs(vx[i:i+5])) < .005:
                stopped = i
                break
        result = {**specification, "episode_index": self.rows[-1]["episode_index"], "A": self.rows[-1]["A"],
            "vx_before_step80_mps": float(vx[79]), "vx_after_step80_mps": float(vx[80]),
            "vx_at_video_frame90_mps": float(vx[89]) if end > 89 else None,
            "vx_at_video_frame105_mps": float(vx[104]) if end > 104 else None,
            "forward_at_video_frame90_m": float(xyz[89,0]-self.initial_box[0]) if end > 89 else None,
            "forward_at_video_frame105_m": float(xyz[104,0]-self.initial_box[0]) if end > 104 else None,
            "pre_switch_free_vx_slope_mps2": slope(74,80), "post_switch_free_vx_slope_mps2": slope(81,106),
            "first_contact_frame": self.rows[-1]["first_contact_frame"],
            "robot_contact_frames_from80": sorted(i for i in robot_frames if i >= 80),
            "left_table_frame": int(end) if len(outside) else None, "observed_stop_frame": stopped,
            "observed_stop_forward_m": float(xyz[stopped,0]-self.initial_box[0]) if stopped is not None else None,
            "switch_event": self.switch_event,
            "actual_table_contact_mu_samples": sorted({mu for r in records for mu in r["box_table_contact_mu"]})}
        return result

    def finish_analysis(self):
        comparisons, repeats, noops = [], [], []
        constants = {(m["before"],m["action_id"]):m for m in self.metrics if m["kind"] == "constant"}
        switches = {(m["before"],m["after"],m["action_id"]):m for m in self.metrics if m["kind"] == "switch"}
        for metric in self.metrics:
            if metric["kind"] == "constant":
                continue
            baseline = constants[(metric["before"],metric["action_id"])]
            a = self.trajectories[metric["case_id"]]
            b = self.trajectories[baseline["case_id"]]
            pre_error = float(np.max(np.abs(a[:80]-b[:80])))
            if pre_error > 1e-10:
                raise RuntimeError("A scheduled future change affected physics before frame80")
            if metric["kind"] == "switch":
                after = constants[(metric["after"],metric["action_id"])]
                comparisons.append({"case_id":metric["case_id"], "before":metric["before"], "after":metric["after"], "A":metric["A"],
                    "pre_switch_state_error_max":pre_error, "v80_before":metric["vx_before_step80_mps"],
                    "v90_switch":metric["vx_at_video_frame90_mps"], "v90_constant_before":baseline["vx_at_video_frame90_mps"],
                    "x90_switch_cm":100*metric["forward_at_video_frame90_m"], "x90_constant_before_cm":100*baseline["forward_at_video_frame90_m"],
                    "post_switch_vx_slope":metric["post_switch_free_vx_slope_mps2"],
                    "constant_before_vx_slope":baseline["post_switch_free_vx_slope_mps2"],
                    "constant_after_vx_slope":after["post_switch_free_vx_slope_mps2"],
                    "stop_frame":metric["observed_stop_frame"], "robot_contact_frames_from80":metric["robot_contact_frames_from80"]})
            elif metric["kind"] == "repeat":
                original = switches[(metric["before"],metric["after"],metric["action_id"])]
                repeats.append({"case_id":metric["case_id"], "trajectory_max_error":float(np.max(np.abs(a-self.trajectories[original["case_id"]])))})
            else:
                noops.append({"case_id":metric["case_id"], "trajectory_max_error":float(np.max(np.abs(a-b)))})
        write(self.root / "comparisons.json", comparisons)
        with (self.root / "comparisons.csv").open("w",newline="") as stream:
            writer = csv.DictWriter(stream,fieldnames=list(comparisons[0]))
            writer.writeheader(); writer.writerows(comparisons)
        self.plot_examples(switches, constants)
        parts = ["<!doctype html><meta charset='utf-8'><h1>Frame80 friction-switch experiments</h1>",
                 "<p>Experiment only. MJPEG/MKV videos: open in VLC or ffplay. Video frame80 is the pre-step boundary; frame81 first reflects changed friction.</p>",
                 "<img src='friction_switch_velocity_examples.png' width='1000'><table border='1'><tr><th>case</th><th>A</th><th>video</th></tr>"]
        for row in self.rows:
            path = next(iter(row["videos"].values()))
            parts.append(f"<tr><td>{row['experiment_case']['case_id']}</td><td>{row['A']}</td><td><a href='{os.path.relpath(path,self.root)}'>main camera</a></td></tr>")
        (self.root / "index.html").write_text("\n".join(parts)+"</table>",encoding="utf-8")
        summary = {"experiment_only":True, "formal_collection_authorized":False, "rollouts":len(self.rows),
            "friction_pairs":self.experiment["friction_pairs"], "actions":[.17,.32], "switch_frame_index":80,
            "all_actions_fixed_across_schedules":True, "all_prefixes_through65_identical":True,
            "all_scheduled_switches_preserved_position_velocity_time":True,
            "all_observed_table_contact_friction_matched_schedule":True,
            "pre_switch_state_error_max":max(c["pre_switch_state_error_max"] for c in comparisons),
            "repeat_checks":repeats, "noop_checks":noops, "comparisons":comparisons,
            "elapsed_seconds":time.time()-self.started}
        write(self.root / "summary.json",summary)
        self.progress("experiment_complete")
        print("EXPERIMENT_COMPLETE "+json.dumps(summary),flush=True)

    def plot_examples(self, switches, constants):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        figure, axes = plt.subplots(2,2,figsize=(12,7),sharex=True)
        for column,(before,after) in enumerate(((.005,.2),(.15,.005))):
            for row,aid in enumerate(self.experiment["action_ids"]):
                axis = axes[row,column]
                for metric,label,style in ((constants[(before,aid)],f"constant {before:g}","--"),
                    (constants[(after,aid)],f"constant {after:g}",":"),
                    (switches[(before,after,aid)],f"{before:g} -> {after:g}","-")):
                    trajectory = self.trajectories[metric["case_id"]]
                    indices = np.arange(len(trajectory))
                    displacement = trajectory[:,0]-self.initial_box[0]
                    valid = (indices >= 65) & (indices <= 105) & (displacement <= .5)
                    if metric["left_table_frame"] is not None:valid &= indices < metric["left_table_frame"]
                    axis.plot(indices[valid],trajectory[valid,3],style,label=label,linewidth=2)
                axis.axvline(80,color="black",alpha=.4,linewidth=1)
                axis.set_title(f"A={switches[(before,after,aid)]['A']:.2f}, switch at frame80")
                axis.set_xlabel("Video/action frame boundary (0-based)");axis.set_ylabel("Object vx (m/s)")
                axis.grid(alpha=.2);axis.legend(fontsize=8)
        figure.suptitle("Friction-switch response; curves censored at 50 cm or table exit")
        figure.tight_layout();figure.savefig(self.root / "friction_switch_velocity_examples.png",dpi=160);plt.close(figure)

    def run(self):
        try:
            for specification in self.specifications:
                self.active, self.capture, self.switch_event = specification, [], None
                packet = next(p for p in self.templates if p["action_id"] == specification["action_id"])
                self.run_episode(specification["before"],packet)
                if specification["apply_at80"] and self.switch_event is None:
                    raise RuntimeError("The scheduled switch did not execute")
                trajectory = np.asarray([r["box_xyz"]+r["box_vxy"] for r in self.capture])
                self.trajectories[specification["case_id"]] = trajectory
                metric = self.measure(specification,self.capture,self.native)
                self.metrics.append(metric)
                self.rows[-1].update(experiment_case=specification,friction_switch_event=self.switch_event,
                    friction_schedule=[{"start_frame_index":0,"mu":specification["before"]},
                                       {"start_frame_index":80,"mu":specification["after"]}])
                write(self.root / "episodes.json",self.rows)
                write(self.root / "metrics.json",self.metrics)
                self.base.write_dataset_metadata(self.dataset.root,{"purpose":self.experiment["purpose"],
                    "experiment":self.experiment,"episodes":self.rows},self.rows)
                self.progress("experiment_running")
                print("FRICTION_EXPERIMENT "+json.dumps({"completed":len(self.rows),"expected":len(self.specifications),
                    "case":specification,"vx_before80":metric["vx_before_step80_mps"],
                    "vx_frame90":metric["vx_at_video_frame90_mps"],"contact_mu":metric["actual_table_contact_mu_samples"]}),flush=True)
            self.finish_analysis()
        finally:
            self.base.LiberoPushBoxEnv = self.original_env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=DEFAULT_CONFIG)
    args = parser.parse_args()
    experiment = json.loads(args.config.read_text())
    settings = json.loads((REPO / experiment["base_config"]).read_text())
    settings.update(purpose=experiment["purpose"],formal_collection_authorized=False,
        dataset_type="timevarying_friction_feasibility_experiment",
        dataset_name="push_box_frame80_friction_experiment_hai_machine",output_root=experiment["output_root"])
    root = REPO / experiment["output_root"]
    if root.exists():raise FileExistsError(root)
    root.mkdir(parents=True)
    write(root / "config_used.json",{"experiment":experiment,"base_settings":settings})
    try:
        Experiment(settings,root,experiment).run()
    except BaseException as error:
        write(root / "failure.json",{"error":str(error),"traceback":traceback.format_exc()})
        write(root / "progress.json",{"stage":"failed","error":str(error)})
        staged = root / "main_camera_lerobot/images"
        if staged.is_dir():shutil.rmtree(staged)
        raise


if __name__ == "__main__":main()
