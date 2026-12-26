#!/usr/bin/env python3
"""Collect 80 x 10 fixed-action episodes, one camera and 120 independent JPEG frames."""
from __future__ import annotations

import argparse
import copy
from fractions import Fraction
import importlib.util
import io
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

import av
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO / "configs/libero_event80_fixed_actions_main120_mjpeg_2026-11-08_hai-machine.json"
spec = importlib.util.spec_from_file_location("main120_reuse_event80", REPO / "scripts/collect_libero_event80_fixed_actions_ffv1_preview_2026-11-08_hai-machine.py")
driver = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = driver
spec.loader.exec_module(driver)
CAMERA = "observation.images.image"


def jpeg_bytes(rgb, settings):
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format="JPEG", quality=settings["jpeg_quality"],
                              subsampling=settings["subsampling"], optimize=False, progressive=False)
    return buffer.getvalue()


class Collection(driver.Preview):
    def __init__(self, settings, root):
        self.settings, self.root = settings, root
        self.started = time.time()
        self.source = driver.load(REPO / settings["source_collector"])
        self.base = self.source.base
        original = REPO / settings["source_dataset"]
        manifest = json.loads((original / "manifest.json").read_text())
        self.config, self.old_rows = manifest["config"], manifest["episodes"]
        self.old_dataset = original / "hidden_straight_lerobot"
        self.frictions = settings["frictions"]
        if self.frictions != self.config["frictions"] or len(self.frictions) != 80:
            raise RuntimeError("The original 80-friction schedule must remain unchanged")
        self.research = json.loads((REPO / settings["research_summary"]).read_text())
        for key in ("all_frame65_original_rgb_identical", "all_frame65_jpeg_payloads_identical",
                    "all_frame65_decoded_rgb_identical", "changed_future_same_prefix_packets",
                    "reversed_order_same_packets", "isolated_frame65_decodes", "all_keyframes"):
            if self.research.get(key) is not True:
                raise RuntimeError("Required encoding experiment failed: " + key)
        driver.write(root / "encoding_research.json", self.research)
        self.push_start = int(self.config["prepare_config"]["approach_steps"]) + int(self.config["prepare_config"]["descend_steps"])
        self.bddl = self.base.write_hidden_bddl(self.config, bddl_dir=root / "bddl", geometry_id="fixed_event80_main120_mjpeg")
        self.templates = self.make_templates()
        self.rows, self.native = [], []
        self.current_env = self.current_frame = None
        self.prefix_hashes = self.prefix_packet_hashes = self.decoded65_hash = None
        features = self.base.build_features(224)
        features.pop("observation.images.wrist_image")
        self.dataset = self.base.LeRobotDataset.create(repo_id=settings["dataset_name"], root=root / "main_camera_lerobot",
            fps=20, features=features, use_videos=True, video_codec="mjpeg", is_compute_episode_stats_image=False)
        self.dataset.meta.info["video_path"] = self.dataset.meta.info["video_path"].replace(".mp4", ".mkv")
        self.dataset.meta.info.update(dataset_type=settings["dataset_type"], encoding=settings["encoding"], max_episode_frames=120)
        driver.write(self.dataset.root / "meta/info.json", self.dataset.meta.info)
        driver.install_video_only_writer(self.base, self.dataset)
        dm = sys.modules[self.base.LeRobotDataset.__module__]
        globals_ = dm.get_video_info.__globals__
        original_channels = globals_["get_video_pixel_channels"]

        def channels(pixel_format):
            return 3 if pixel_format in ("yuvj420p", "yuvj422p", "yuvj444p") else original_channels(pixel_format)

        globals_["get_video_pixel_channels"] = channels
        dm.encode_video_frames = self.encode_video
        self.prepare_snapshot()
        self.install_native_contact_observer()
        self.progress("collecting")

    def make_templates(self):
        packets = []
        for reference in self.settings["action_templates"]:
            aid = reference["action_id"]
            row = next(row for row in self.old_rows if row["episode_index"] == reference["source_episode_index"])
            path = next(self.old_dataset.glob(f"data/**/episode_{row['episode_index']:06d}.parquet"))
            full = np.asarray(pq.read_table(path, columns=["action"])["action"].to_pylist(), dtype=np.float32)
            if driver.digest(full) != reference["source_full_action_sha256"] or row["mu"] != self.settings["reference_friction"]:
                raise RuntimeError("Source template is not the approved full 7D program")
            recorded = full[:self.settings["max_frames"]].copy()
            if len(recorded) != 120:
                raise RuntimeError("The source template is shorter than 120 frames")
            commands = recorded.astype(np.float64)
            commands[:, -1] = 1.0 - 2.0 * commands[:, -1]
            action = next(action for action in self.config["actions"] if action["action_id"] == aid)
            if action["A"] != reference["A"]:
                raise RuntimeError("Unexpected action amplitude")
            offset = self.settings["fixed_stop_offsets_from_push_start"][aid]
            if row["metrics"]["forced_stop_frame"] != self.push_start + offset:
                raise RuntimeError("Unexpected source template timing")
            packet = {"action": action, "action_id": aid, "key": f"action{aid:02d}_fixed", "source_episode_index": row["episode_index"],
                      "source_full_action_sha256": reference["source_full_action_sha256"],
                      "recorded_action_sha256": driver.digest(recorded), "fixed_stop_offset": offset,
                      "commands": commands, "recorded": recorded}
            np.save(self.root / f"action{aid:02d}_commands_120frames.npy", commands)
            packets.append(packet)
        if len(packets) != 10:
            raise RuntimeError("Expected 10 fixed action programs")
        driver.write(self.root / "fixed_action_templates.json", [{k: v for k, v in p.items() if k not in ("commands", "recorded")} for p in packets])
        return packets

    def encode_video(self, imgs_dir, path, fps, **kwargs):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        files = sorted(Path(imgs_dir).glob("frame_*.png"))
        if len(files) != 120:
            raise RuntimeError("Expected exactly 120 temporary original RGB frames")
        self.last_packet_hashes = []
        with av.open(str(path), "w", format="matroska") as output:
            stream = output.add_stream("mjpeg", rate=fps)
            stream.width = stream.height = 224
            stream.pix_fmt = "yuvj420p"
            for index, file in enumerate(files):
                with Image.open(file) as image:
                    blob = jpeg_bytes(np.asarray(image.convert("RGB")), self.settings["encoding"])
                self.last_packet_hashes.append(driver.hashlib.sha256(blob).hexdigest())
                packet = av.Packet(blob)
                packet.stream = stream
                packet.pts = packet.dts = index
                packet.duration = 1
                packet.time_base = Fraction(1, fps)
                packet.is_keyframe = True
                output.mux(packet)

    def run_episode(self, mu, packet):
        env = self.base.LiberoPushBoxEnv(self.case(mu, packet), repo_root=REPO, seed=self.settings["seed"])
        index = int(self.dataset.meta.total_episodes)
        records, prefix = [], []
        self.native = []
        try:
            env.reset()
            self.restore(env)
            model = env.inner_env.sim.model
            self.target_ids = {i for i in range(model.ngeom) if (model.geom_id2name(i) or "").startswith(env.case.box_name + "_")}
            self.current_env = env
            initial = np.asarray(env.box_pose()[0]).copy()
            for frame_index, command in enumerate(packet["commands"]):
                obs = env._last_obs
                image = self.base._obs_to_images(obs)[0]
                state = self.base._obs_to_state(obs)
                if frame_index <= 65:
                    prefix.append(driver.digest(image))
                    if self.prefix_hashes is not None and prefix[-1] != self.prefix_hashes[frame_index]:
                        raise RuntimeError(f"Raw prefix mismatch: episode {index}, frame {frame_index}")
                if frame_index == 65 and prefix[-1] != self.research["raw_frame65_sha256"]:
                    raise RuntimeError("Raw frame65 differs from the validated original preview")
                self.current_frame = frame_index
                _, _, _, info = env.step(command)
                record = copy.deepcopy(info["push_box"])
                record["frame_index"] = frame_index
                records.append(record)
                action = self.base._env_action_to_fastwam_action(np.asarray(record["action"], dtype=np.float32))
                if not np.array_equal(action, packet["recorded"][frame_index]):
                    raise RuntimeError("Action changed from the frozen template")
                self.dataset.add_frame({CAMERA: image, "observation.state": state, "action": action},
                                       task=self.base.prompt_for_case("observation", "straight"), timestamp=frame_index/20.0)
                staged = self.dataset._get_image_file_path(episode_index=index, image_key=CAMERA, frame_index=frame_index).with_suffix(".png")
                staged.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(image).save(staged)
            self.dataset.save_episode()
        finally:
            self.current_env = self.current_frame = None
            env.close()
        path = self.dataset.root / self.dataset.meta.get_video_file_path(index, CAMERA)
        payloads, frames = [], []
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            if stream.codec_context.name != "mjpeg" or (stream.width, stream.height) != (224, 224):
                raise RuntimeError("Unexpected video stream")
            for encoded in container.demux(video=0):
                if encoded.size:
                    payloads.append(bytes(encoded))
                for frame in encoded.decode():
                    if not frame.key_frame:
                        raise RuntimeError("A video frame is not independent")
                    frames.append(frame.to_ndarray(format="rgb24"))
        hashes = [driver.hashlib.sha256(blob).hexdigest() for blob in payloads]
        if len(frames) != 120 or hashes != self.last_packet_hashes:
            raise RuntimeError("Muxed video changed the independently encoded JPEG payloads")
        if hashes[65] != self.research["jpeg_frame65_sha256"]:
            raise RuntimeError("Compressed frame65 differs from the validated original preview")
        decoder = av.CodecContext.create("mjpeg", "r")
        isolated = decoder.decode(av.Packet(payloads[65]))
        if len(isolated) != 1 or not np.array_equal(isolated[0].to_ndarray(format="rgb24"), frames[65]):
            raise RuntimeError("Frame65 does not independently decode to the same RGB")
        decoded_hash = driver.digest(frames[65])
        if self.prefix_hashes is None:
            self.prefix_hashes, self.prefix_packet_hashes, self.decoded65_hash = prefix, hashes[:66], decoded_hash
            reader = self.base.LeRobotDataset(repo_id=self.settings["dataset_name"], root=self.dataset.root,
                                              video_backend="pyav", is_compute_episode_stats_image=False)
            image = np.rint(reader[65][CAMERA].numpy().transpose(1, 2, 0)*255).astype(np.uint8)
            if not np.array_equal(image, frames[65]):
                raise RuntimeError("The installed LeRobot reader returns a different frame65")
            driver.write(self.root / "prefix_reference.json", {"raw_rgb_sha256": prefix, "jpeg_packet_sha256": hashes[:66],
                         "decoded_frame65_sha256": decoded_hash, "installed_lerobot_reader_verified": True})
        elif prefix != self.prefix_hashes or hashes[:66] != self.prefix_packet_hashes or decoded_hash != self.decoded65_hash:
            raise RuntimeError("The start of the training chunk leaks environment/action identity")
        data_path = self.dataset.root / self.dataset.meta.get_data_file_path(index)
        stored = np.asarray(pq.read_table(data_path, columns=["action"])["action"].to_pylist(), dtype=np.float32)
        if not np.array_equal(stored, packet["recorded"]):
            raise RuntimeError("Stored full 7D actions do not match the fixed template")
        xyz = np.asarray([row["box_xyz"] for row in records])
        safe = (xyz[:, 0] > -.45) & (xyz[:, 0] < .45) & (np.abs(xyz[:, 2]-initial[2]) < .02)
        exits = np.flatnonzero(~safe)
        hits = [hit for hit in self.native if hit["robot_contact"]]
        bursts = []
        for hit in hits:
            if not bursts or hit["time_s"]-bursts[-1][-1]["time_s"] > .02:
                bursts.append([hit])
            else:
                bursts[-1].append(hit)
        row = {"episode_index": index, "mu": float(mu), "friction": float(mu), "action_id": packet["action_id"],
               "A": packet["action"]["A"], "steps": 120, "event_used_for_control": False,
               "fixed_stop_offset": packet["fixed_stop_offset"], "recorded_action_sha256": driver.digest(stored),
               "source_template_episode": packet["source_episode_index"], "source_full_action_sha256": packet["source_full_action_sha256"],
               "raw_prefix_identical": True, "compressed_prefix_identical": True,
               "raw_frame65_sha256": prefix[65], "jpeg_frame65_sha256": hashes[65], "decoded_frame65_sha256": decoded_hash,
               "all_frames_independently_encoded": True, "all_frames_keyframes": True,
               "first_contact_frame": hits[0]["frame"] if hits else None, "contact_bursts": len(bursts),
               "left_safe_table_frame": int(exits[0]) if len(exits) else None,
               "forward_at_frame105_m": float(xyz[104, 0]-initial[0]),
               "forward_at_cutoff_m": float(xyz[-1, 0]-initial[0]),
               "cutoff_speed_mps": float(np.linalg.norm(records[-1]["box_vxy"])),
               "distance_at_cutoff_is_not_stopping_distance": True, "video_bytes": path.stat().st_size,
               "videos": {CAMERA: str(path)}}
        self.rows.append(row)
        driver.write(self.root / "diagnostics" / f"episode_{index:06d}.json", records)
        self.base.write_dataset_metadata(self.dataset.root, {"dataset_type": self.settings["dataset_type"],
            "config": self.settings, "source_config": self.config, "episodes": self.rows}, self.rows)
        driver.write(self.root / "episodes.json", self.rows)
        self.progress("collecting")
        print("MAIN120_PROGRESS " + json.dumps({"episodes": len(self.rows), "expected": 800,
              "mu": mu, "A": row["A"], "video_bytes": row["video_bytes"], "frame65_identical": True}), flush=True)

    def progress(self, stage):
        count, elapsed = len(self.rows), time.time()-self.started
        video_bytes = sum(row["video_bytes"] for row in self.rows)
        driver.write(self.root / "progress.json", {"stage": stage, "episodes": count, "expected": 800,
            "formal_collection_authorized": True, "elapsed_seconds": elapsed,
            "estimated_remaining_seconds": elapsed*(800-count)/count if count else None,
            "video_bytes": video_bytes, "estimated_final_video_bytes": int(video_bytes/count*800) if count else None,
            "camera_count": 1, "frames_per_episode": 120, "raw_images_retained": False,
            "dataset_root": str(self.dataset.root), "last_episode": {key: self.rows[-1][key] for key in ("episode_index", "mu", "action_id", "A")} if count else None})

    def run(self):
        for mu in self.frictions:
            for packet in self.templates:
                if shutil.disk_usage(self.root).free < 512*1024**2:
                    raise RuntimeError("Free disk space is below the 512 MiB reserve")
                self.run_episode(mu, packet)
        for packet in self.templates:
            rows = [row for row in self.rows if row["action_id"] == packet["action_id"]]
            if len(rows) != 80 or {row["recorded_action_sha256"] for row in rows} != {packet["recorded_action_sha256"]}:
                raise RuntimeError("Action arrays differ across environments")
        if len(self.rows) != 800 or any(self.dataset.root.rglob("*.png")) or any(self.dataset.root.rglob("*.jpg")):
            raise RuntimeError("Collection is incomplete or staging images remain")
        driver.write(self.root / "summary.json", {"episodes": 800, "friction_count": 80, "action_count": 10,
            "camera_count": 1, "frames_per_episode": 120, "total_frames": 96000,
            "codec": "mjpeg", "jpeg_quality": 90, "raw_images_retained": False,
            "all_actions_fixed_across_environments": True, "all_raw_prefixes_through65_identical": True,
            "all_encoded_prefixes_through65_identical": True, "all_decoded_frame65_identical": True,
            "all_frames_independently_encoded": True, "video_bytes": sum(row["video_bytes"] for row in self.rows),
            "elapsed_seconds": time.time()-self.started, "dataset_root": str(self.dataset.root)})
        self.progress("complete")
        print("MAIN120_COMPLETE", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    settings = json.loads(args.config.read_text())
    if not settings.get("formal_collection_authorized"):
        raise RuntimeError("Formal collection is not authorized")
    root = REPO / settings["output_root"]
    if root.exists():
        raise FileExistsError(root)
    root.mkdir(parents=True)
    driver.write(root / "config_used.json", settings)
    driver.write(root / "progress.json", {"stage": "initializing", "episodes": 0, "expected": 800})
    try:
        Collection(settings, root).run()
    except BaseException as error:
        driver.write(root / "failure.json", {"error": str(error), "traceback": traceback.format_exc()})
        driver.write(root / "progress.json", {"stage": "failed", "error": str(error)})
        staged = root / "main_camera_lerobot/images"
        if staged.is_dir():
            shutil.rmtree(staged)
        raise


if __name__ == "__main__":
    main()
