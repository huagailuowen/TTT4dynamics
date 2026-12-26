#!/usr/bin/env python3
"""Compare fixed switch frames 84/85/90 on representative full-range actions."""
from __future__ import annotations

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
CONFIG = REPO / "configs/libero_push_box_friction_switch_timing_2026-11-08_hai-machine.json"
SOURCE = REPO / "scripts/test_libero_push_box_timevarying_friction_2026-11-08_hai-machine.py"
spec = importlib.util.spec_from_file_location("friction_switch_timing_original", SOURCE)
original = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = original
spec.loader.exec_module(original)
write = original.write


class TimingStudy(original.Experiment):
    def __init__(self, settings, root, study):
        self.study = study
        protocol = {"purpose": study["purpose"], "constant_frictions": [], "action_ids": [],
                    "friction_pairs": [], "repeat_pair_indices": [], "noop_friction": .05,
                    "expected_rollouts": 0, "switch_frame_index": 84}
        super().__init__(settings, root, protocol)
        self.specifications = []
        for mu in study["constant_frictions"]:
            for aid in study["action_ids"]:
                entry = self.specification("constant", mu, mu, aid, False)
                entry["switch_frame"] = None
                self.specifications.append(entry)
        for frame in study["candidate_frames"]:
            for pair in study["friction_pairs"]:
                for aid in study["action_ids"]:
                    entry = self.specification("switch", pair["before"], pair["after"], aid, True)
                    entry["switch_frame"] = frame
                    entry["case_id"] += f"_frame{frame}"
                    self.specifications.append(entry)
        if len(self.specifications) != study["expected_rollouts"]:
            raise RuntimeError("Unexpected number of timing-study rollouts")
        self.progress("timing_study_running")

    def measure_timing(self, entry, records, native):
        positions = np.asarray([r["box_xyz"] for r in records])
        velocity = np.asarray([r["box_vxy"] for r in records])
        displacement = positions[:,0]-self.initial_box[0]
        safe = (positions[:,0] > -.45) & (positions[:,0] < .45) & (np.abs(positions[:,2]-self.initial_box[2]) < .02)
        outside = np.flatnonzero(~safe)
        end = int(outside[0]) if len(outside) else len(records)
        hits = [hit for hit in native if hit["robot_contact"]]
        frame = entry["switch_frame"]
        result = {**entry, "episode_index": self.rows[-1]["episode_index"], "A": self.rows[-1]["A"],
                  "first_contact_frame": hits[0]["frame"] if hits else None,
                  "table_exit_frame": end if len(outside) else None}
        if frame is not None:
            before_hits = [hit for hit in hits if hit["frame"] < frame]
            after_frames = sorted({hit["frame"] for hit in hits if hit["frame"] >= frame})
            switch_time = self.switch_event["time_s"]
            result.update(speed_before_switch_mps=float(np.linalg.norm(velocity[frame-1])),
                vx_before_switch_mps=float(velocity[frame-1,0]),
                forward_before_switch_cm=float(100*displacement[frame-1]),
                inside_table_at_switch=bool(frame <= end and safe[frame-1]),
                within_first50cm_at_switch=bool(displacement[frame-1] <= self.study["motion_window_m"]),
                first_contact_before_switch=bool(before_hits),
                robot_contact_at_switch=bool(frame in after_frames),
                robot_contact_frames_after_switch=after_frames,
                gap_since_last_contact_before_switch_ms=1000*(switch_time-before_hits[-1]["time_s"]) if before_hits else None,
                state_continuity_verified=True)
        return result

    def run(self):
        try:
            for entry in self.specifications:
                self.active, self.capture, self.switch_event = entry, [], None
                self.experiment["switch_frame_index"] = entry["switch_frame"] or 84
                packet = next(p for p in self.templates if p["action_id"] == entry["action_id"])
                self.run_episode(entry["before"], packet)
                if entry["apply_at80"] and self.switch_event is None:
                    raise RuntimeError("The scheduled switch did not happen")
                self.trajectories[entry["case_id"]] = np.asarray([r["box_xyz"]+r["box_vxy"] for r in self.capture])
                metric = self.measure_timing(entry,self.capture,self.native)
                self.metrics.append(metric)
                self.rows[-1].update(timing_case=entry, friction_switch_event=self.switch_event)
                write(self.root / "episodes.json",self.rows)
                write(self.root / "timing_metrics.json",self.metrics)
                self.progress("timing_study_running")
                print("TIMING_STUDY "+json.dumps({"completed":len(self.rows),"expected":len(self.specifications),
                      "case":entry,"speed_at_switch":metric.get("speed_before_switch_mps"),
                      "post_switch_contacts":metric.get("robot_contact_frames_after_switch")}),flush=True)
            self.analyze()
        finally:
            self.base.LiberoPushBoxEnv = self.original_env

    def analyze(self):
        baselines = {(m["before"],m["action_id"]):m for m in self.metrics if m["kind"] == "constant"}
        comparisons = []
        for metric in self.metrics:
            if metric["kind"] != "switch":
                continue
            before = baselines[(metric["before"],metric["action_id"])]
            a = self.trajectories[metric["case_id"]]
            b = self.trajectories[before["case_id"]]
            frame = metric["switch_frame"]
            prefix_error = float(np.max(np.abs(a[:frame]-b[:frame])))
            if prefix_error > 1e-10:
                raise RuntimeError("A future switch changed the earlier physical trajectory")
            indices = np.arange(len(a))
            safe_end = min(metric["table_exit_frame"] or len(a),before["table_exit_frame"] or len(b))
            common = (indices >= frame) & (indices < safe_end) & (indices < self.study["training_end_frame_index"])
            common &= ((a[:,0]-self.initial_box[0]) <= self.study["motion_window_m"])
            common &= ((b[:,0]-self.initial_box[0]) <= self.study["motion_window_m"])
            count = int(common.sum())
            position_effect = float(np.max(np.abs(a[common,0]-b[common,0]))) if count else 0.0
            velocity_effect = float(np.max(np.abs(a[common,3]-b[common,3]))) if count else 0.0
            moving = metric["speed_before_switch_mps"] >= self.study["moving_speed_threshold_mps"]
            clean = metric["first_contact_before_switch"] and not metric["robot_contact_frames_after_switch"]
            observable = count >= 3 and (position_effect >= self.study["minimum_visible_position_effect_m"] or velocity_effect >= self.study["minimum_visible_velocity_effect_mps"])
            usable = moving and clean and metric["inside_table_at_switch"] and metric["within_first50cm_at_switch"] and observable
            comparison = {**metric,"pre_switch_physics_error_max":prefix_error,
                "moving_at_switch":moving,"clean_post_contact_slide":clean,
                "common_observable_frames":count,"max_visible_position_effect_cm":100*position_effect,
                "max_visible_velocity_effect_mps":velocity_effect,"observable_effect":observable,"usable_free_slide_change":bool(usable)}
            comparisons.append(comparison)
        summaries = []
        for frame in self.study["candidate_frames"]:
            rows = [c for c in comparisons if c["switch_frame"] == frame]
            summaries.append({"frame":frame,"cases":len(rows),"moving_cases":sum(c["moving_at_switch"] for c in rows),
                "clean_post_contact_cases":sum(c["clean_post_contact_slide"] for c in rows),
                "inside_table_cases":sum(c["inside_table_at_switch"] for c in rows),
                "within_first50cm_cases":sum(c["within_first50cm_at_switch"] for c in rows),
                "observable_effect_cases":sum(c["observable_effect"] for c in rows),
                "usable_free_slide_change_cases":sum(c["usable_free_slide_change"] for c in rows)})
        write(self.root / "timing_comparisons.json",comparisons)
        with (self.root / "timing_comparisons.csv").open("w",newline="") as stream:
            writer = csv.DictWriter(stream,fieldnames=list(comparisons[0]));writer.writeheader();writer.writerows(comparisons)
        self.base.write_dataset_metadata(self.dataset.root,{"purpose":self.study["purpose"],"study":self.study,"episodes":self.rows},self.rows)
        self.plot(comparisons,baselines)
        summary = {"experiment_only":True,"formal_collection_authorized":False,"rollouts":len(self.rows),
            "action_ids":self.study["action_ids"],"candidate_frames":self.study["candidate_frames"],
            "all_actions_unchanged":True,"all_first65_raw_encoded_frames_identical":True,
            "all_switches_preserved_position_velocity_time":True,"all_pre_switch_physics_matched_baselines":True,
            "timing_summary":summaries,"elapsed_seconds":time.time()-self.started}
        write(self.root / "summary.json",summary)
        self.progress("timing_study_complete")
        print("TIMING_STUDY_COMPLETE "+json.dumps(summary),flush=True)

    def plot(self,comparisons,baselines):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        figure,axes = plt.subplots(2,3,figsize=(14,7),sharex=True)
        for column,aid in enumerate((0,6,9)):
            for row,(before,after) in enumerate(((.005,.2),(.15,.005))):
                axis=axes[row,column]
                entries=[(baselines[(before,aid)],"constant before","--")]
                entries += [(m,f"switch {m['switch_frame']}","-") for m in comparisons if m["action_id"]==aid and m["before"]==before and m["after"]==after]
                for metric,label,style in entries:
                    trajectory=self.trajectories[metric["case_id"]];index=np.arange(len(trajectory))
                    valid=(index>=75)&(index<=105)&((trajectory[:,0]-self.initial_box[0])<=.5)
                    if metric["table_exit_frame"] is not None:valid &= index<metric["table_exit_frame"]
                    axis.plot(index[valid],trajectory[valid,3],style,label=label,linewidth=1.8)
                axis.set_title(f"A={baselines[(before,aid)]['A']:.2f}, mu {before:g}->{after:g}")
                axis.set_xlabel("0-based action frame");axis.set_ylabel("Object vx (m/s)");axis.grid(alpha=.2);axis.legend(fontsize=8)
        figure.suptitle("Switch timing; curves censored at 50 cm displacement or table exit")
        figure.tight_layout();figure.savefig(self.root / "switch_timing_velocity.png",dpi=150);plt.close(figure)


def main():
    study=json.loads(CONFIG.read_text())
    settings=json.loads((REPO/study["base_config"]).read_text())
    settings.update(purpose=study["purpose"],formal_collection_authorized=False,dataset_type="friction_switch_timing_experiment",
                    dataset_name="push_box_friction_switch_timing_hai_machine",output_root=study["output_root"])
    root=REPO/study["output_root"]
    if root.exists():raise FileExistsError(root)
    root.mkdir(parents=True);write(root/"config_used.json",{"study":study,"base_settings":settings})
    try:TimingStudy(settings,root,study).run()
    except BaseException as error:
        write(root/"failure.json",{"error":str(error),"traceback":traceback.format_exc()})
        write(root/"progress.json",{"stage":"failed","error":str(error)})
        staging=root/"main_camera_lerobot/images"
        if staging.is_dir():shutil.rmtree(staging)
        raise


if __name__=="__main__":main()
