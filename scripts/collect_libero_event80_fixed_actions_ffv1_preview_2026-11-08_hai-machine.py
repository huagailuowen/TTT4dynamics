#!/usr/bin/env python3
"""Preview truly fixed event80 actions with lossless frame-independent videos."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import types
from collections import Counter
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import av
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
os.environ.setdefault("LIBERO_CONFIG_PATH", str(REPO / "configs/libero_runtime_2026-07-18_hai-machine"))
DEFAULT_CONFIG = REPO / "configs/libero_event80_fixed_actions_ffv1_preview_2026-11-08_hai-machine.json"
DEFAULT_OUTPUT = REPO / "outputs/pushbox/event80_fixed_actions_ffv1_preview_2026-11-08_hai-machine"
CAMERAS = ("observation.images.image", "observation.images.wrist_image")


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def digest(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def load(path: Path):
    spec = importlib.util.spec_from_file_location("fixed_event80_original", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def encode_ffv1(images, path: Path, fps: int, settings: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    options = {k: str(settings[k]) for k in ("level", "coder", "context", "slices", "slicecrc")}
    options.update(g="1", threads="1")
    with av.open(str(path), "w", format="matroska") as output:
        stream = output.add_stream("ffv1", rate=fps, options=options)
        stream.pix_fmt = "bgr0"
        stream.width = stream.height = 224
        stream.codec_context.gop_size = 1
        stream.codec_context.thread_count = 1
        for array in images:
            for packet in stream.encode(av.VideoFrame.from_ndarray(np.asarray(array), format="rgb24")):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)


def decode_and_packets(path: Path):
    images, packets, keyframes = [], [], []
    with av.open(str(path)) as source:
        stream = source.streams.video[0]
        extra = bytes(stream.codec_context.extradata)
        if stream.codec_context.name != "ffv1" or (stream.width, stream.height) != (224, 224):
            raise RuntimeError("Unexpected video codec or dimensions")
        for packet in source.demux(video=0):
            if packet.size:
                packets.append(bytes(packet))
            for frame in packet.decode():
                images.append(frame.to_ndarray(format="rgb24"))
                keyframes.append(bool(frame.key_frame))
    return images, packets, keyframes, extra


def codec_probe(root: Path, settings: dict) -> dict:
    rng = np.random.default_rng(20261108)
    images = [rng.integers(0, 256, (224, 224, 3), dtype=np.uint8) for _ in range(12)]
    changed = images[:6] + [np.zeros_like(images[0])] * 6
    sequences = [images, changed, images[::-1]]
    results = []
    for name, frames in zip(("original", "changed_future", "reversed"), sequences):
        path = root / "codec_validation" / f"{name}.mkv"
        encode_ffv1(frames, path, 20, settings)
        decoded, packets, keys, extra = decode_and_packets(path)
        if len(decoded) != len(frames) or not all(keys) or not all(np.array_equal(a, b) for a, b in zip(decoded, frames)):
            raise RuntimeError("FFV1 is not lossless/keyframe-only")
        results.append((decoded, packets, extra))
    if results[0][1][:6] != results[1][1][:6] or results[0][1] != results[2][1][::-1]:
        raise RuntimeError("Encoded packet content depends on other frames")
    decoder = av.CodecContext.create("ffv1", "r")
    decoder.width = decoder.height = 224
    decoder.extradata = results[0][2]
    isolated = decoder.decode(av.Packet(results[0][1][7]))
    if len(isolated) != 1 or not np.array_equal(isolated[0].to_ndarray(format="rgb24"), images[7]):
        raise RuntimeError("An individual frame cannot be decoded independently")
    report = {"codec": "ffv1", "container": "matroska", "all_frames_keyframes": True,
              "rgb_roundtrip_lossless": True, "same_prefix_changed_future_same_packet_bytes": True,
              "reordered_frame_same_packet_bytes": True, "isolated_packet_decodes_without_previous_frames": True,
              "raw_images_retained": False, "options": settings}
    write(root / "codec_validation.json", report)
    return report


def install_video_only_writer(base, dataset):
    """Retain the installed writer semantics, adapting its MP4-only assertion to MKV.

    This local bound method does not modify FastWAM/LeRobot source files. Temporary
    staging images are deleted after every episode, just like the original writer.
    """
    dm = sys.modules[base.LeRobotDataset.__module__]
    video_globals = dm.get_video_info.__globals__
    original_channels = video_globals["get_video_pixel_channels"]
    def logical_rgb_channels(pixel_format):
        if pixel_format in ("bgr0", "bgr24"):
            return 3
        return original_channels(pixel_format)
    video_globals["get_video_pixel_channels"] = logical_rgb_channels

    def save_episode(self):
        buffer = self.episode_buffer
        dm.validate_episode_buffer(buffer, self.meta.total_episodes, self.features)
        length = buffer.pop("size")
        tasks = buffer.pop("task")
        episode_tasks = list(set(item for sublist in tasks for item in sublist))
        index = buffer["episode_index"]
        buffer["index"] = np.arange(self.meta.total_frames, self.meta.total_frames + length)
        buffer["episode_index"] = np.full((length,), index)
        for task in episode_tasks:
            if self.meta.get_task_index(task) is None:
                self.meta.add_task(task)
        for column, item in (("coarse_task_index", 0), ("task_index", 1), ("coarse_quality_index", 2), ("quality_index", 3)):
            buffer[column] = np.array([self.meta.get_task_index(task[item]) for task in tasks])
        done = {"index", "episode_index", "coarse_task_index", "task_index", "coarse_quality_index", "quality_index"}
        for key, feature in self.features.items():
            if key not in done and feature["dtype"] not in ("image", "video"):
                buffer[key] = np.stack(buffer[key])
        self._wait_image_writer()
        self._save_episode_table(buffer, index)
        stats = dm.compute_episode_stats(buffer, self.features, self.is_compute_episode_stats_image)
        paths = self.encode_episode_videos(index)
        for key in self.meta.video_keys:
            buffer[key] = paths[key]
        self.meta.save_episode(index, length, episode_tasks, stats, None)
        ranges = dm.get_episode_data_index(self.meta.episodes, [index])
        ranges = {key: value.numpy() for key, value in ranges.items()}
        dm.check_timestamps_sync(buffer["timestamp"], buffer["episode_index"], ranges, self.fps, self.tolerance_s)
        if len(list(self.root.rglob("*.mkv"))) != self.num_episodes * len(self.meta.video_keys):
            raise RuntimeError("Wrong video count")
        if len(list(self.root.rglob("*.parquet"))) != self.num_episodes:
            raise RuntimeError("Wrong Parquet count")
        if (self.root / "images").is_dir():
            shutil.rmtree(self.root / "images")
        self.episode_buffer = self.create_episode_buffer()

    dataset.save_episode = types.MethodType(save_episode, dataset)


class Preview:
    def __init__(self, settings, root):
        self.settings, self.root = settings, root
        self.source = load(REPO / settings["source_collector"])
        self.base = self.source.base
        original = REPO / settings["source_dataset"]
        manifest = json.loads((original / "manifest.json").read_text())
        self.config, self.old_rows = manifest["config"], manifest["episodes"]
        self.old_dataset = original / "hidden_straight_lerobot"
        self.push_start = int(self.config["prepare_config"]["approach_steps"]) + int(self.config["prepare_config"]["descend_steps"])
        self.bddl = self.base.write_hidden_bddl(self.config, bddl_dir=root / "bddl", geometry_id="fixed_event80_ffv1")
        self.templates = self.make_templates()
        self.first_frame_hashes = None
        self.rows = []
        self.native = []
        self.current_env = None
        self.current_frame = None
        self.dataset = self.base.LeRobotDataset.create(repo_id="event80_fixed_actions_ffv1_preview_hai_machine", root=root / "fixed_actions_lerobot", fps=20,
            features=self.base.build_features(224), use_videos=True, video_codec="ffv1", is_compute_episode_stats_image=False)
        self.dataset.meta.info["video_path"] = self.dataset.meta.info["video_path"].replace(".mp4", ".mkv")
        write(self.dataset.root / "meta/info.json", self.dataset.meta.info)
        install_video_only_writer(self.base, self.dataset)
        dm = sys.modules[self.base.LeRobotDataset.__module__]

        def encode(imgs_dir, path, fps, **kwargs):
            files = sorted(Path(imgs_dir).glob("frame_*.png"))
            if not files:
                raise RuntimeError("Lossless temporary frames missing")
            def read():
                for p in files:
                    with Image.open(p) as image:
                        yield np.asarray(image.convert("RGB"))
            encode_ffv1(read(), Path(path), fps, self.settings["encoding"])
        dm.encode_video_frames = encode
        self.prepare_snapshot()
        self.install_native_contact_observer()

    def make_templates(self):
        templates, stats = [], []
        for action in self.config["actions"]:
            aid = int(action["action_id"])
            rows = [r for r in self.old_rows if r["action_id"] == aid]
            stop_counts = Counter(r["metrics"]["forced_stop_frame"] - self.push_start for r in rows)
            contact_counts = Counter(r["metrics"]["contact_frame"] - self.push_start for r in rows)
            offsets = [(int(self.settings["fixed_stop_offsets_from_push_start"][aid]), "primary")]
            if aid == 2 and self.settings["include_action014_stop12_comparison"]:
                offsets.append((12, "legacy_stop12_comparison"))
            for offset, variant in offsets:
                candidates = [r for r in rows if r["metrics"]["forced_stop_frame"] == self.push_start + offset]
                row = min(candidates, key=lambda r: abs(r["mu"] - self.settings["reference_friction"]))
                paths = list(self.old_dataset.glob(f"data/**/episode_{row['episode_index']:06d}.parquet"))
                recorded = np.asarray(pq.read_table(paths[0], columns=["action"])["action"].to_pylist(), dtype=np.float32)
                commands = recorded.astype(np.float64)
                commands[:, -1] = 1.0 - 2.0 * commands[:, -1]
                key = f"action{aid:02d}_{variant}"
                np.save(self.root / f"{key}_commands.npy", commands)
                packet = {"action": action, "action_id": aid, "variant": variant, "key": key,
                          "stop_frame": self.push_start + offset, "fixed_stop_offset": offset,
                          "source_episode_index": row["episode_index"], "source_friction": row["mu"],
                          "recorded_action_sha256": digest(recorded), "recorded": recorded, "commands": commands}
                templates.append(packet)
            stats.append({"action_id": aid, "A": action["A"], "contact_offsets": dict(contact_counts), "old_stop_offsets": dict(stop_counts),
                          "primary_fixed_stop_offset": offsets[0][0]})
        write(self.root / "old_event80_timing_statistics.json", stats)
        write(self.root / "fixed_action_templates.json", [{k: v for k, v in t.items() if k not in ("recorded", "commands")} for t in templates])
        return templates

    def case(self, mu, packet):
        return self.base.build_fixed_case(self.config, mu=float(mu), action_cfg=packet["action"], case_id=packet["key"], bddl_file=self.bddl, camera_resolution=224)

    def prepare_snapshot(self):
        packet = next(t for t in self.templates if t["action_id"] == 3)
        env = self.base.LiberoPushBoxEnv(self.case(self.settings["reference_friction"], packet), repo_root=REPO, seed=self.settings["seed"])
        try:
            env.reset(); self.base.preposition_fixed_start(env)
            data = env.inner_env.sim.data
            names = ("qpos", "qvel", "ctrl", "act", "mocap_pos", "mocap_quat", "userdata", "qacc_warmstart")
            self.snapshot = {"arrays": {k: np.asarray(getattr(data, k)).copy() for k in names if hasattr(data, k)},
                             "time": float(data.time), "timestep": int(env.inner_env.timestep), "cur_time": float(env.inner_env.cur_time),
                             "initial_joint": np.asarray(env._controller().initial_joint).copy(),
                             "grippers": [np.asarray(r.gripper.current_action).copy() for r in env.inner_env.robots]}
            self.initial_box = np.asarray(env.box_pose()[0]).copy()
            write(self.root / "original_initial_pose.json", {"xyz": self.initial_box.tolist(), "quaternion_wxyz": np.asarray(env.box_pose()[1]).tolist(),
                                                            "policy": self.settings["initialization"]})
            np.savez(self.root / "original_initial_state.npz", **self.snapshot["arrays"])
        finally:
            env.close()

    def restore(self, env):
        sim = env.inner_env.sim
        for key, value in self.snapshot["arrays"].items():
            getattr(sim.data, key)[:] = value
        sim.data.time = self.snapshot["time"]
        env.inner_env.timestep = self.snapshot["timestep"]
        env.inner_env.cur_time = self.snapshot["cur_time"]
        for robot, action in zip(env.inner_env.robots, self.snapshot["grippers"]):
            robot.gripper.current_action = action.copy()
        env.step_count = 0
        env._last_scripted_action = np.zeros(7)
        env._last_scripted_phase = None
        sim.forward()
        controller = env._controller()
        controller.initial_joint = self.snapshot["initial_joint"].copy()
        controller.update(force=True); controller.reset_goal()
        if "qacc_warmstart" in self.snapshot["arrays"]:
            sim.data.qacc_warmstart[:] = self.snapshot["arrays"]["qacc_warmstart"]
        env._initial_box_xyz = self.initial_box.copy()
        env._last_obs = env._refresh_obs()

    def install_native_contact_observer(self):
        from robosuite.utils.binding_utils import MjSim
        original = MjSim.step
        owner = self
        def observe(sim):
            result = original(sim)
            if owner.current_env is None or owner.current_env.inner_env.sim is not sim or owner.current_frame is None:
                return result
            target = owner.target_ids
            hit = False
            for i in range(int(sim.data.ncon)):
                c = sim.data.contact[i]
                pair = {int(c.geom1), int(c.geom2)}
                if pair.intersection(target):
                    other = pair - target
                    hit = hit or any(any(w in (sim.model.geom_id2name(g) or "").lower() for w in ("robot", "gripper", "finger")) for g in other)
            owner.native.append({"frame": owner.current_frame, "time_s": float(sim.data.time), "robot_contact": bool(hit)})
            return result
        MjSim.step = observe
        self.original_native_step = original

    def run_episode(self, mu, packet):
        env = self.base.LiberoPushBoxEnv(self.case(mu, packet), repo_root=REPO, seed=self.settings["seed"])
        expected_hashes = {key: [] for key in CAMERAS}
        records, self.native = [], []
        index = int(self.dataset.meta.total_episodes)
        try:
            env.reset(); self.restore(env)
            model = env.inner_env.sim.model
            self.target_ids = {i for i in range(model.ngeom) if (model.geom_id2name(i) or "").startswith(env.case.box_name + "_")}
            self.current_env = env
            initial = np.asarray(env.box_pose()[0]).copy()
            first = {key: digest(img) for key, img in zip(CAMERAS, self.base._obs_to_images(env._last_obs))}
            if self.first_frame_hashes is None:self.first_frame_hashes = first
            if first != self.first_frame_hashes:raise RuntimeError("Raw first frame leaked the environment")
            for frame_index, command in enumerate(packet["commands"]):
                obs = env._last_obs
                images = self.base._obs_to_images(obs)
                state = self.base._obs_to_state(obs)
                self.current_frame = frame_index
                _, _, _, info = env.step(command)
                row = copy.deepcopy(info["push_box"]); row["frame_index"] = frame_index
                records.append(row)
                recorded = self.base._env_action_to_fastwam_action(np.asarray(row["action"], dtype=np.float32))
                if not np.array_equal(recorded, packet["recorded"][frame_index]):raise RuntimeError("Action changed")
                frame = {CAMERAS[0]: images[0], CAMERAS[1]: images[1], "observation.state": state, "action": recorded}
                self.dataset.add_frame(frame, task=self.base.prompt_for_case("observation", "straight"), timestamp=frame_index/20.0)
                for key, image in zip(CAMERAS, images):
                    expected_hashes[key].append(digest(image))
                    staged = self.dataset._get_image_file_path(episode_index=index, image_key=key, frame_index=frame_index).with_suffix(".png")
                    staged.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(image).save(staged)
            self.dataset.save_episode()
        finally:
            self.current_env = self.current_frame = None
            env.close()
        videos = {}
        for key in CAMERAS:
            path = self.dataset.root / self.dataset.meta.get_video_file_path(index, key)
            images, packets, keys, _ = decode_and_packets(path)
            if [digest(x) for x in images] != expected_hashes[key] or not all(keys):raise RuntimeError("Video is not frame-exact independent RGB")
            videos[key] = str(path)
        data_path = list(self.dataset.root.glob(f"data/**/episode_{index:06d}.parquet"))[0]
        saved = np.asarray(pq.read_table(data_path, columns=["action"])["action"].to_pylist(), dtype=np.float32)
        if not np.array_equal(saved, packet["recorded"]):raise RuntimeError("Stored action is not the fixed template")
        xyz = np.asarray([x["box_xyz"] for x in records]); vx = np.asarray([x["box_vxy"][0] for x in records])
        safe = (xyz[:,0]<.45)&(xyz[:,0]>-.45)&(np.abs(xyz[:,2]-initial[2])<.02)
        exits = np.flatnonzero(~safe); end = int(exits[0]) if len(exits) else len(xyz)
        native_hits = [x for x in self.native if x["robot_contact"]]
        bursts = []
        for hit in native_hits:
            if not bursts or hit["time_s"]-bursts[-1][-1]["time_s"]>.02:bursts.append([hit])
            else:bursts[-1].append(hit)
        old = min((x for x in self.old_rows if x["action_id"]==packet["action_id"]), key=lambda x:abs(x["mu"]-mu))
        final = xyz[-1]-initial
        old_final_xy = np.asarray(old["metrics"]["final_xy"])
        old_final_inside_xy = bool(-.45 < old_final_xy[0] < .45 and -.6 < old_final_xy[1] < .6)
        final_speed = float(np.linalg.norm(np.asarray(records[-1]["box_vxy"])))
        push_commands = packet["commands"][self.push_start:packet["stop_frame"], 0]
        push_eef = np.asarray([r["eef_xyz"][0] for r in records[self.push_start:packet["stop_frame"]]])
        result = {"episode_index":index,"mu":float(mu),"action_id":packet["action_id"],"A":packet["action"]["A"],"variant":packet["variant"],
                  "fixed_stop_frame":packet["stop_frame"],"fixed_stop_offset":packet["fixed_stop_offset"],"event_used_for_control":False,
                  "recorded_action_sha256":digest(saved),"source_template_episode":packet["source_episode_index"],
                  "raw_and_decoded_first_frame_hashes":first,"video_lossless_all_frames_verified":True,"all_frames_keyframes":True,
                  "steps":len(xyz),"final_forward_m":float(final[0]),"final_planar_m":float(np.linalg.norm(final[:2])),
                  "left_safe_table_frame":int(end) if len(exits) else None,"safe_table_forward_m":float(xyz[max(0,end-1),0]-initial[0]),
                  "forward_at_frame105_m":float(xyz[min(104,len(xyz)-1),0]-initial[0]),"peak_vx_mps":float(np.max(vx[:max(end,1)])),
                  "first_contact_frame":native_hits[0]["frame"] if native_hits else None,
                  "macroscopic_contact_bursts":[{"start_time_s":b[0]["time_s"],"end_time_s":b[-1]["time_s"],"first_frame":b[0]["frame"],"last_frame":b[-1]["frame"]} for b in bursts],
                  "old_episode_index":old["episode_index"],"old_mu":old["mu"],"old_final_forward_m":old["metrics"]["final_forward_m"],
                  "old_final_planar_m":old["metrics"]["final_displacement_m"],"old_event_stop_frame":old["metrics"]["forced_stop_frame"],
                  "old_stop_offset":old["metrics"]["forced_stop_frame"]-self.push_start,
                  "old_final_xy_inside_safe_table":old_final_inside_xy,
                  "old_safe_table_path_available":False,
                  "old_safe_table_limitation":"Original event80 metadata has final XY but no saved per-frame object trajectory; do not infer its full table path or a censored stopping distance.",
                  "new_final_speed_mps":final_speed,"new_stop_observed_on_table":bool(not len(exits) and final_speed<.005),
                  "positive_x_command_frames":int(np.sum(push_commands>1e-8)),"negative_x_command_frames":int(np.sum(push_commands < -1e-8)),
                  "push_eef_backward_steps":int(np.sum(np.diff(push_eef)<-1e-4)),
                  "final_forward_delta_m":float(final[0]-old["metrics"]["final_forward_m"]),
                  "final_planar_delta_m":float(np.linalg.norm(final[:2])-old["metrics"]["final_displacement_m"]),"videos":videos}
        self.rows.append(result)
        write(self.root / "episodes.json",self.rows)
        write(self.root / "diagnostics" / f"episode_{index:06d}.json",records)
        self.base.write_dataset_metadata(self.dataset.root,{"dataset_type":"event80_fixed_actions_ffv1_preview","settings":self.settings,"episodes":self.rows},self.rows)
        write(self.root / "progress.json",{"stage":"collecting_preview","episodes":len(self.rows),"expected":len(self.templates)*len(self.frictions),"formal_collection_authorized":False})
        self.write_comparison()
        print(f"PREVIEW {len(self.rows)}/{len(self.templates)*len(self.frictions)} mu={mu:.4f} A={result['A']:.2f} {packet['variant']} fixed={packet['fixed_stop_offset']} old={result['old_final_forward_m']*100:.2f}cm new={result['final_forward_m']*100:.2f}cm exits={result['left_safe_table_frame']} contacts={len(bursts)}",flush=True)

    def write_comparison(self):
        fields=("episode_index","mu","action_id","A","variant","fixed_stop_offset","old_stop_offset","positive_x_command_frames","negative_x_command_frames","old_final_forward_m","final_forward_m","final_forward_delta_m","old_final_xy_inside_safe_table","left_safe_table_frame","new_stop_observed_on_table","safe_table_forward_m","forward_at_frame105_m","peak_vx_mps","push_eef_backward_steps")
        with (self.root / "old_vs_fixed_final_distances.csv").open("w",newline="") as handle:
            writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader();writer.writerows({k:r[k] for k in fields} for r in self.rows)
        parts=["<!doctype html><meta charset='utf-8'><title>Fixed event80 / FFV1 preview</title>","<h1>Fixed event80 actions: preview only</h1><p>Lossless FFV1/MKV, all-keyframe. Open the video links with VLC or ffplay; browser playback is not assumed.</p><table border='1'><tr><th>mu</th><th>A</th><th>variant</th><th>fixed frames</th><th>old final cm</th><th>new final cm</th><th>table exit</th><th>videos</th></tr>"]
        for r in self.rows:
            links=" / ".join(f"<a href='{os.path.relpath(p,self.root)}'>{key}</a>" for key,p in r['videos'].items())
            parts.append(f"<tr><td>{r['mu']:.4f}</td><td>{r['A']:.2f}</td><td>{r['variant']}</td><td>{r['fixed_stop_offset']}</td><td>{r['old_final_forward_m']*100:.2f}</td><td>{r['final_forward_m']*100:.2f}</td><td>{r['left_safe_table_frame']}</td><td>{links}</td></tr>")
        parts.append("</table><p>Final positions after table exits are not valid on-table stopping distances. See the CSV and per-episode metadata for the safe-table/visible-window metrics.</p>")
        (self.root / "index.html").write_text("\n".join(parts),encoding="utf-8")

    def run(self):
        values=self.config['frictions']
        self.frictions=[min(values,key=lambda x:abs(x-t)) for t in self.settings['preview_friction_targets']]
        for mu in self.frictions:
            for packet in self.templates:self.run_episode(mu,packet)
        hashes={}
        for packet in self.templates:
            subset=[r for r in self.rows if r['action_id']==packet['action_id'] and r['variant']==packet['variant']]
            unique={r['recorded_action_sha256'] for r in subset}
            if len(unique)!=1:raise RuntimeError("Action leaks friction")
            hashes[packet['key']]=next(iter(unique))
        if any(self.dataset.root.rglob('*.png')) or any(self.dataset.root.rglob('*.jpg')):raise RuntimeError('Raw image files retained')
        # Exercise the actual installed dataset reader, not just the encoder.
        reader=self.base.LeRobotDataset(repo_id='event80_fixed_actions_ffv1_preview_hai_machine',root=self.dataset.root,video_backend='pyav',is_compute_episode_stats_image=False)
        for i in (0,65,105):
            item=reader[i]
            if tuple(item[CAMERAS[0]].shape)!=(3,224,224):raise RuntimeError('Reader shape mismatch')
        size=sum(p.stat().st_size for p in self.dataset.root.rglob('*.mkv'))
        report={'preview_episodes':len(self.rows),'primary_episodes':sum(r['variant']=='primary' for r in self.rows),'frictions':self.frictions,
                'all_fixed_actions_identical_across_frictions':True,'action_sha256':hashes,'all_first_frames_identical_across_environments':True,
                'all_video_frames_lossless_and_keyframes':True,'raw_images_retained':False,'installed_lerobot_reader_mkv_test_passed':True,
                'video_bytes':size,'estimated_800_episode_video_bytes':int(size/len(self.rows)*800),'formal_collection_authorized':False}
        write(self.root / 'summary.json',report)
        write(self.root / 'progress.json',{'stage':'preview_complete','episodes':len(self.rows),'formal_collection_authorized':False})
        print('PREVIEW_COMPLETE '+json.dumps(report),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    parser.add_argument('--output-root',type=Path,default=DEFAULT_OUTPUT)
    args=parser.parse_args();root=args.output_root.resolve()
    if root.exists():raise FileExistsError(root)
    root.mkdir(parents=True)
    settings=json.loads(args.config.read_text());write(root/'config_used.json',settings)
    try:
        codec_probe(root,settings['encoding'])
        Preview(settings,root).run()
    except BaseException as error:
        import traceback
        write(root/'failure.json',{'error':str(error),'traceback':traceback.format_exc()})
        write(root/'progress.json',{'stage':'failed','error':str(error),'formal_collection_authorized':False})
        staged = root/'fixed_actions_lerobot/images'
        if staged.is_dir():shutil.rmtree(staged)
        raise


if __name__=='__main__':main()
