#!/usr/bin/env python3
"""Paired old-event/fixed-action experiments for every original mu <= 0.02."""
from __future__ import annotations

import argparse
import copy
import csv
import importlib.util
import json
import os
from pathlib import Path
import sys
import types
import traceback

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[1]
SOURCE = REPO / "scripts/collect_libero_event80_fixed_actions_ffv1_preview_2026-11-08_hai-machine.py"
DEFAULT_CONFIG = REPO / "configs/libero_event80_fixed_actions_ultralow_12fric_10action_2026-11-08_hai-machine.json"
DEFAULT_OUTPUT = REPO / "outputs/pushbox/event80_fixed_actions_ultralow_12fric_10action_2026-11-08_hai-machine"

spec = importlib.util.spec_from_file_location("ultralow_fixed_event80_preview", SOURCE)
preview = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = preview
spec.loader.exec_module(preview)
write = preview.write


class LowFrictionReview(preview.Preview):
    def __init__(self, settings, root):
        super().__init__(settings, root)
        self.frictions = [float(x) for x in self.config["frictions"] if x <= .02]
        if len(self.frictions) != 12 or len(self.templates) != 10:
            raise RuntimeError("Expected all twelve original ultra-low frictions and all ten actions")
        approved = {a["action_id"]: a for a in settings["approved_action_programs"]}
        if any(t["recorded_action_sha256"] != approved[t["action_id"]]["recorded_action_sha256"] for t in self.templates):
            raise RuntimeError("The experiment does not use the previously tested recommended actions")
        features = self.base.build_features(224)
        features = {k: v for k, v in features.items() if v["dtype"] != "video"}
        # Existing old H264 videos already exist. Re-run old physics into a compact
        # low-dimensional LeRobot reference, avoiding duplicate video/image storage.
        self.old_dataset = self.base.LeRobotDataset.create(
            repo_id="old_event80_ultralow_reference_hai_machine", root=root / "old_event_reference_lerobot",
            fps=20, features=features, use_videos=False, is_compute_episode_stats_image=False)
        original_add = self.old_dataset.add_frame
        def add_reference_frame(dataset, frame, **kwargs):
            return original_add({k: v for k, v in frame.items() if k in features}, **kwargs)
        self.old_dataset.add_frame = types.MethodType(add_reference_frame, self.old_dataset)
        self.old_reference_rows = []
        self.comparisons = []

    def old_episode(self, mu, packet):
        owner = self
        original_env = self.base.LiberoPushBoxEnv
        original_prepare = self.base.preposition_fixed_start
        original_write = self.base.write_image_for_last_frame
        captured = {"rows": []}

        class ObserveOld(original_env):
            def step(self, action=None):
                active = getattr(self, "capture_active", False)
                frame = owner.current_frame
                result = super().step(action)
                if active:
                    row = copy.deepcopy(result[3]["push_box"])
                    row["frame_index"] = frame
                    captured["rows"].append(row)
                    owner.current_frame = frame + 1
                return result

        def prepare(env):
            result = original_prepare(env)
            captured["initial_xyz"] = np.asarray(env.box_pose()[0]).copy()
            owner.current_env = env
            owner.current_frame = 0
            owner.native = []
            model = env.inner_env.sim.model
            owner.target_ids = {i for i in range(model.ngeom) if (model.geom_id2name(i) or "").startswith(env.case.box_name + "_")}
            env.capture_active = True
            return result

        self.base.LiberoPushBoxEnv = ObserveOld
        self.base.preposition_fixed_start = prepare
        self.base.write_image_for_last_frame = lambda *args, **kwargs: None
        try:
            index, metrics = self.source.rollout_to_lerobot_event_tap(
                self.case(mu, packet), dataset=self.old_dataset, seed=self.settings["seed"], fps=20, jpeg_quality=98)
        finally:
            self.base.LiberoPushBoxEnv = original_env
            self.base.preposition_fixed_start = original_prepare
            self.base.write_image_for_last_frame = original_write
            self.current_env = self.current_frame = None
        stored = min((x for x in self.old_rows if x["action_id"] == packet["action_id"]), key=lambda x: abs(x["mu"] - mu))
        fidelity_error = abs(metrics["final_forward_m"] - stored["metrics"]["final_forward_m"])
        if fidelity_error > 1e-7 or metrics["forced_stop_frame"] != stored["metrics"]["forced_stop_frame"]:
            raise RuntimeError(f"Fresh old-event reference does not reproduce the original data: {fidelity_error}")
        old_path = list(self.old_dataset.root.glob(f"data/**/episode_{index:06d}.parquet"))[0]
        original_path = list((REPO / self.settings["source_dataset"] / "hidden_straight_lerobot").glob(f"data/**/episode_{stored['episode_index']:06d}.parquet"))[0]
        actions = np.asarray(pq.read_table(old_path, columns=["action"])["action"].to_pylist(), dtype=np.float32)
        original_actions = np.asarray(pq.read_table(original_path, columns=["action"])["action"].to_pylist(), dtype=np.float32)
        action_error = float(np.max(np.abs(actions - original_actions)))
        if action_error > 1e-7:
            raise RuntimeError("Fresh old-event reference actions differ from original event80")
        row = {"episode_index": index, "mu": mu, "action_id": packet["action_id"], "A": packet["action"]["A"],
               "old_stored_episode": stored["episode_index"], "event_stop_frame": metrics["forced_stop_frame"],
               "fidelity_final_distance_error_m": fidelity_error, "fidelity_action_error_max": action_error, "metrics": metrics}
        self.old_reference_rows.append(row)
        self.base.write_dataset_metadata(self.old_dataset.root, {"purpose": "Unmodified old event-control physics reference; not fixed-action training data", "episodes": self.old_reference_rows}, self.old_reference_rows)
        write(self.root / "old_event_diagnostics" / f"episode_{index:06d}.json", captured["rows"])
        return row, captured["rows"], captured["initial_xyz"], copy.deepcopy(self.native)

    def compare_pair(self, new, old, new_records, old_records, old_initial, old_native):
        n = min(len(new_records), len(old_records))
        nx = np.asarray([x["box_xyz"] for x in new_records[:n]])
        ox = np.asarray([x["box_xyz"] for x in old_records[:n]])
        nv = np.asarray([x["box_vxy"][0] for x in new_records[:n]])
        ov = np.asarray([x["box_vxy"][0] for x in old_records[:n]])
        initial_new = np.asarray(self.initial_box)
        safe_new = (nx[:, 0] > -.45) & (nx[:, 0] < .45) & (np.abs(nx[:, 2]-initial_new[2]) < .02)
        safe_old = (ox[:, 0] > -.45) & (ox[:, 0] < .45) & (np.abs(ox[:, 2]-old_initial[2]) < .02)
        outside = np.flatnonzero(~(safe_new & safe_old))
        end = int(outside[0]) if len(outside) else n
        indices = np.arange(n)
        moving = (indices >= 70) & (indices < end) & (np.maximum(np.abs(nv), np.abs(ov)) > .01)
        displacement_error = (nx[:,0]-initial_new[0]) - (ox[:,0]-old_initial[0])
        old_hits = [x for x in old_native if x["robot_contact"]]
        old_bursts = []
        for hit in old_hits:
            if not old_bursts or hit["time_s"]-old_bursts[-1][-1]["time_s"]>.02: old_bursts.append([hit])
            else: old_bursts[-1].append(hit)
        result = {"new_episode_index": new["episode_index"], "old_reference_episode_index": old["episode_index"],
                  "mu": new["mu"], "action_id": new["action_id"], "A": new["A"],
                  "fixed_stop_offset": new["fixed_stop_offset"], "old_event_stop_offset": old["event_stop_frame"]-70,
                  "new_first_contact_frame": new["first_contact_frame"],
                  "old_first_contact_frame": old_hits[0]["frame"] if old_hits else None,
                  "missed_contact": new["first_contact_frame"] is None,
                  "contact_not_before_fixed_stop": new["first_contact_frame"] is None or new["first_contact_frame"] >= new["fixed_stop_frame"],
                  "new_contact_bursts": len(new["macroscopic_contact_bursts"]), "old_contact_bursts": len(old_bursts),
                  "common_safe_end_frame": end,
                  "new_table_exit_frame": new["left_safe_table_frame"],
                  "old_table_exit_frame": int(np.flatnonzero(~safe_old)[0]) if np.any(~safe_old) else None,
                  "safe_motion_max_displacement_error_m": float(np.max(np.abs(displacement_error[:max(end,1)]))),
                  "safe_moving_velocity_rmse_mps": float(np.sqrt(np.mean((nv[moving]-ov[moving])**2))) if np.any(moving) else 0.0,
                  "new_peak_vx_before_exit_mps": float(np.max(nv[:max(end,1)])),
                  "old_peak_vx_before_exit_mps": float(np.max(ov[:max(end,1)])),
                  "new_final_forward_m": new["final_forward_m"], "old_final_forward_m": old["metrics"]["final_forward_m"],
                  "final_forward_delta_m": new["final_forward_m"]-old["metrics"]["final_forward_m"],
                  "old_reference_fidelity_error_m": old["fidelity_final_distance_error_m"],
                  "recorded_action_sha256": new["recorded_action_sha256"], "new_videos": new["videos"]}
        if end > 105:
            result["visible_65to105_max_displacement_error_m"] = float(np.max(np.abs(displacement_error[65:105])))
        else:
            result["visible_65to105_max_displacement_error_m"] = None
        return result

    def save_results(self):
        write(self.root / "paired_ultralow_comparisons.json", self.comparisons)
        fields = ("mu", "A", "fixed_stop_offset", "old_event_stop_offset", "new_first_contact_frame", "old_first_contact_frame",
                  "missed_contact", "contact_not_before_fixed_stop", "safe_motion_max_displacement_error_m", "safe_moving_velocity_rmse_mps",
                  "new_peak_vx_before_exit_mps", "old_peak_vx_before_exit_mps", "new_final_forward_m", "old_final_forward_m", "final_forward_delta_m",
                  "new_table_exit_frame", "old_table_exit_frame", "new_contact_bursts", "old_contact_bursts")
        with (self.root / "old_vs_fixed_ultralow.csv").open("w", newline="") as handle:
            writer=csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
            writer.writerows({k:x[k] for k in fields} for x in self.comparisons)
        write(self.root / "progress.json", {"stage": "testing_ultralow", "completed_pairs": len(self.comparisons),
              "new_fixed_episodes": len(self.rows), "old_event_episodes": len(self.old_reference_rows),
              "expected_pairs": 120, "formal_collection_authorized": False})

    def run(self):
        write(self.root / "ultralow_frictions.json", self.frictions)
        for mu in self.frictions:
            for packet in self.templates:
                self.run_episode(mu, packet)
                new = self.rows[-1]
                new_records = json.loads((self.root / "diagnostics" / f"episode_{new['episode_index']:06d}.json").read_text())
                old, old_records, initial, native = self.old_episode(mu, packet)
                comparison=self.compare_pair(new,old,new_records,old_records,initial,native)
                self.comparisons.append(comparison);self.save_results()
                print("ULTRALOW_PAIR "+json.dumps({k:v for k,v in comparison.items() if k!='new_videos'}), flush=True)
        if len(self.comparisons)!=120:raise RuntimeError("Incomplete twelve-friction/ten-action comparison")
        for aid in range(10):
            hashes={r["recorded_action_sha256"] for r in self.comparisons if r["action_id"]==aid}
            if len(hashes)!=1:raise RuntimeError("Fixed action differs across frictions")
        if any(self.dataset.root.rglob('*.png')) or any(self.dataset.root.rglob('*.jpg')):raise RuntimeError("Raw images retained")
        summary={"paired_cases":120,"fixed_episodes":120,"old_reference_episodes":120,"frictions":self.frictions,
                 "action_count":10,"all_original_lowest_12_frictions_tested":True,
                 "missed_contact_count":sum(r['missed_contact'] for r in self.comparisons),
                 "contact_too_late_count":sum(r['contact_not_before_fixed_stop'] for r in self.comparisons),
                 "safe_motion_max_displacement_error_m":max(r['safe_motion_max_displacement_error_m'] for r in self.comparisons),
                 "safe_velocity_rmse_max_mps":max(r['safe_moving_velocity_rmse_mps'] for r in self.comparisons),
                 "raw_final_forward_delta_max_m":max(abs(r['final_forward_delta_m']) for r in self.comparisons),
                 "contact_burst_count_changed_cases":sum(r['new_contact_bursts']!=r['old_contact_bursts'] for r in self.comparisons),
                 "old_reproduction_max_final_distance_error_m":max(r['old_reference_fidelity_error_m'] for r in self.comparisons),
                 "all_new_action_arrays_fixed_across_frictions":True,"raw_images_retained":False,
                 "old_references_are_lowdim_lerobot_without_duplicated_videos":True,"formal_collection_authorized":False}
        write(self.root/'ultralow_summary.json',summary)
        write(self.root/'progress.json',{'stage':'ultralow_test_complete','completed_pairs':120,'formal_collection_authorized':False})
        print('ULTRALOW_COMPLETE '+json.dumps(summary),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    parser.add_argument('--output-root',type=Path,default=DEFAULT_OUTPUT)
    args=parser.parse_args();root=args.output_root.resolve()
    if root.exists():raise FileExistsError(root)
    root.mkdir(parents=True)
    settings=json.loads(args.config.read_text());write(root/'config_used.json',settings)
    try:
        preview.codec_probe(root,settings['encoding'])
        LowFrictionReview(settings,root).run()
    except BaseException as error:
        write(root/'failure.json',{'error':str(error),'traceback':traceback.format_exc()})
        write(root/'progress.json',{'stage':'failed','error':str(error),'formal_collection_authorized':False})
        raise


if __name__=='__main__':main()
