#!/usr/bin/env python3
"""Validate or collect the existing 100-env design with a common initial state."""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
from pathlib import Path
import sys
from typing import Any

import av
import numpy as np
from PIL import Image


REPO = Path(__file__).resolve().parents[1]
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ["LIBERO_CONFIG_PATH"] = str(REPO / "configs/libero_runtime_2026-07-18_hai-machine")
DEFAULT_CONFIG = REPO / "configs/libero_two_box_mass_friction_canonical_framewise_2026-10-21_hai-machine.json"
DEFAULT_OUTPUT = REPO / "outputs/mass_friction_canonical_framewise_validation_2026-10-21_hai-machine"
LEGACY = REPO / "scripts/collect_libero_two_box_mass_friction_balanced100env_9action_lerobot_2026-07-18_hai-machine.py"
HELPER = REPO / "scripts/libero_two_box_canonical_initial_state_2026-10-21_hai-machine.py"


def load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


ENCODING_OPTIONS = {
    "g": "1", "bf": "0", "qp": "18", "tune": "zerolatency", "threads": "1",
    "x264-params": "keyint=1:min-keyint=1:scenecut=0:rc-lookahead=0:sync-lookahead=0:mbtree=0:bframes=0",
}


def encode_images(images: list[np.ndarray], path: Path, fps: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as output:
        stream = output.add_stream("h264", fps, options=ENCODING_OPTIONS)
        stream.pix_fmt = "yuv420p"
        stream.width = images[0].shape[1]
        stream.height = images[0].shape[0]
        for image in images:
            for packet in stream.encode(av.VideoFrame.from_image(Image.fromarray(image))):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)


def decode_images(path: Path) -> list[np.ndarray]:
    with av.open(str(path)) as source:
        return [frame.to_ndarray(format="rgb24") for frame in source.decode(video=0)]


def validate_encoding(output: Path, helper: Any) -> dict[str, Any]:
    rng = np.random.default_rng(20261021)
    images = [rng.integers(0, 256, (224, 224, 3), dtype=np.uint8) for _ in range(12)]
    altered = images[:6] + [np.zeros_like(images[0])] * 6
    paths = [output / "encoding_probe_original.mp4", output / "encoding_probe_changed_future.mp4", output / "encoding_probe_reordered.mp4"]
    for frames, path in zip((images, altered, images[::-1]), paths):
        encode_images(frames, path, 20)
    baseline, changed, reordered = [decode_images(path) for path in paths]
    prefix_equal = all(np.array_equal(a, b) for a, b in zip(baseline[:6], changed[:6]))
    order_independent = all(np.array_equal(a, b) for a, b in zip(baseline, reordered[::-1]))
    if not prefix_equal or not order_independent:
        raise RuntimeError("Frame independence verification failed")
    result = {"same_prefix_different_future_identical": prefix_equal, "same_frame_different_sequence_position_identical": order_independent, "options": ENCODING_OPTIONS}
    write_json(output / "encoding_validation.json", result)
    return result


def install_framewise_io(collector: Any) -> None:
    def encode_frames(imgs_dir: Path, video_path: Path, fps: int, **kwargs: Any) -> None:
        files = sorted(Path(imgs_dir).glob("frame_*.png"))
        if not files:
            raise RuntimeError(f"Lossless input images missing: {imgs_dir}")
        encode_images([np.array(Image.open(path).convert("RGB")) for path in files], Path(video_path), fps)

    # Patch the function used by LeRobot, without changing its installed source.
    dataset_module = sys.modules[collector.LeRobotDataset.__module__]
    dataset_module.encode_video_frames = encode_frames

    def save_episode(dataset: Any, records: list[dict[str, Any]], *, fps: int, jpeg_quality: int) -> int:
        index = int(dataset.meta.total_episodes)
        for frame_index, record in enumerate(records):
            agent, wrist = collector._obs_to_images(record["obs"])
            frame = {
                "observation.images.image": agent,
                "observation.images.wrist_image": wrist,
                "observation.state": collector._obs_to_state(record["obs"]),
                "action": collector._env_action_to_fastwam_action(np.asarray(record["action"], dtype=np.float32)),
            }
            dataset.add_frame(frame, task=collector.TASK, timestamp=frame_index / float(fps))
            for key, image in (("observation.images.image", agent), ("observation.images.wrist_image", wrist)):
                staged = dataset._get_image_file_path(episode_index=index, image_key=key, frame_index=frame_index).with_suffix(".png")
                staged.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(image).save(staged)
                master = dataset.root / "raw_frames" / key / f"episode_{index:06d}" / staged.name
                master.parent.mkdir(parents=True, exist_ok=True)
                os.link(staged, master)
        dataset.save_episode()
        return index

    collector.save_lerobot_episode = save_episode


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--mode", choices=("validate", "collect"), default="validate")
    args = parser.parse_args()
    output = args.output_root.resolve()
    if output.exists():
        raise FileExistsError(f"Output exists: {output}; choose a fresh directory")
    output.mkdir(parents=True)
    settings = json.loads(args.config.read_text())
    source_root = REPO / settings["source_output_root"]
    config = json.loads((source_root / "config_used.json").read_text())
    old_summary = json.loads((source_root / "summary.json").read_text())
    environments = json.loads((source_root / "environment_execution_order.json").read_text())
    original_rows = [json.loads(line) for line in (source_root / "episodes.jsonl").open() if line.strip()]
    source_by_case = {(int(row["pair_index"]), int(row["action_id"])): row for row in original_rows}
    write_json(output / "config_used.json", {"physics": config, "repair": settings, "encoding": ENCODING_OPTIONS})
    legacy = load(LEGACY, "canonical_balanced_design")
    boundary = load(legacy.BOUNDARY_COLLECTOR, "canonical_boundary")
    collector = boundary.load_module(boundary.BASE_COLLECTOR, "canonical_collision_collector")
    helper = load(HELPER, "canonical_initial_state")
    demo = collector.load_collision_demo()
    collector.configure_demo(demo, config)
    implementation = config["friction_implementation"]
    friction_state = boundary.install_target_friction_router(demo, projectile_mu=float(config["projectile_table_friction_mu"]), projectile_priority=int(implementation["projectile_geom_priority"]), target_priority=int(implementation["target_geom_priority"]), table_priority=int(implementation["table_geom_priority"]))
    pairs = legacy.build_balanced_pairs(config["target_masses_kg"], config["target_table_friction_values"], seed=int(config["sampling_policy"]["selection_seed"]))
    if legacy.selection_hash(pairs) != old_summary["selection_sha256"]:
        raise RuntimeError("Environment selection differs from the original dataset")
    actions = list(config["actions"])
    hashes = {str(action["action_id"]): collector.hash_actions(collector.build_fixed_actions(demo, action, int(config["recorded_steps"]))) for action in actions}
    if hashes != old_summary["action_sha256_by_action"]:
        raise RuntimeError("Actions differ from the original dataset")
    write_json(output / "action_hashes.json", hashes)
    write_json(output / "environment_execution_order.json", environments)
    encoding_check = validate_encoding(output, helper)
    install_framewise_io(collector)
    canonical = helper.CanonicalInitialState(collector, demo, friction_state, settings["canonical_initialization"])
    bddl = demo.write_two_box_bddl(output)
    canonical.prepare_reference(bddl_file=bddl, action_cfg=actions[0], recorded_steps=int(config["recorded_steps"]))
    canonical.save_snapshot(output / "canonical_initial_state.npz")
    write_json(output / "canonical_reference.json", canonical.last_report)
    canonical.ablation_enabled = args.mode == "validate"

    if args.mode == "validate":
        first_dataset = collector.create_dataset(output / "initial_observation_lerobot", config, "h264")
        first_rows = []
        for environment in environments:
            original = source_by_case[(int(environment["pair_index"]), 0)]
            friction_state["target_mu"] = float(environment["target_table_friction_mu"])
            obs = canonical.first_observation(bddl_file=bddl, target_mass_kg=float(environment["target_mass_kg"]), action_cfg=actions[0], recorded_steps=int(config["recorded_steps"]), seed=int(original["episode_seed"]))
            index = collector.save_lerobot_episode(first_dataset, [{"obs": obs, "action": collector.build_fixed_actions(demo, actions[0], int(config["recorded_steps"]))[0]}], fps=int(config["fps"]), jpeg_quality=95)
            first_rows.append({"episode_index": index, "environment": environment, "seed": original["episode_seed"], "canonical_initialization": copy.deepcopy(canonical.last_report)})
            write_json(output / "initialization_validation.json", first_rows)
            print(f"initial_state {len(first_rows)}/100 env={environment['pair_index']} both_cameras_identical=True", flush=True)
        decoded_hashes = {}
        for key in first_dataset.meta.video_keys:
            values = [helper.array_hash(decode_images(first_dataset.root / first_dataset.meta.get_video_file_path(index, key))[0]) for index in range(100)]
            if len(set(values)) != 1:
                raise RuntimeError(f"Encoded first frames differ across environments: {key}")
            decoded_hashes[key] = values[0]
        write_json(output / "initial_observation_lerobot" / "canonical_metadata.json", {"episodes": first_rows, "decoded_first_frame_hashes": decoded_hashes})
        selected = []
        for desired_mass in (0, 10, 19):
            selected.append(next(env for env in environments if int(env["mass_index"]) == desired_mass and env["matching_name"] == "identity"))
    else:
        selected = environments

    dataset = collector.create_dataset(output / ("rollout_validation_lerobot" if args.mode == "validate" else "libero_two_box_canonical_framewise_900eps_lerobot"), config, "h264")
    rows = []
    for environment in selected:
        friction_state["target_mu"] = float(environment["target_table_friction_mu"])
        for action in actions:
            original = source_by_case[(int(environment["pair_index"]), int(action["action_id"]))]
            records, diagnostics, commanded = collector.rollout_episode(demo, bddl_file=bddl, target_mass_kg=float(environment["target_mass_kg"]), action_cfg=action, recorded_steps=int(config["recorded_steps"]), seed=int(original["episode_seed"]))
            current_hash = collector.hash_actions(commanded)
            if current_hash != hashes[str(action["action_id"])]:
                raise RuntimeError("Action changed across environments")
            index = collector.save_lerobot_episode(dataset, records, fps=int(config["fps"]), jpeg_quality=95)
            row = {"episode_index": index, "environment": environment, "action": action, "episode_seed": int(original["episode_seed"]), "action_sha256": current_hash, "canonical_initialization": copy.deepcopy(canonical.last_report), "metrics": collector.to_jsonable(diagnostics)}
            rows.append(row)
            collector.write_json(output / "diagnostics" / f"episode_{index:06d}.json", collector.diagnostics_rows(records))
            write_json(output / "episodes.json", rows)
            collector.write_dataset_metadata(dataset.root, {"dataset_type": "mass_friction_canonical_framewise", "encoding": ENCODING_OPTIONS, "canonical_initialization": settings["canonical_initialization"], "episodes": rows}, rows)
            print(f"rollout {len(rows)}/{len(selected)*9} env={environment['pair_index']} action={action['action_id']} action_unchanged=True", flush=True)
    first_hashes = {}
    for key in dataset.meta.video_keys:
        values = [helper.array_hash(decode_images(dataset.root / dataset.meta.get_video_file_path(index, key))[0]) for index in range(len(rows))]
        if len(set(values)) != 1:
            raise RuntimeError(f"Decoded first frames differ across actions/environments: {key}")
        first_hashes[key] = values[0]
    summary = {"mode": args.mode, "rollout_episode_count": len(rows), "initialization_env_count": 100 if args.mode == "validate" else len(selected), "all_raw_first_frames_identical": True, "all_decoded_first_frames_identical": True, "all_action_hashes_match_original": True, "environment_selection_sha256": old_summary["selection_sha256"], "decoded_first_frame_hashes": first_hashes, "encoding_validation": encoding_check, "lerobot_root": str(dataset.root)}
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
