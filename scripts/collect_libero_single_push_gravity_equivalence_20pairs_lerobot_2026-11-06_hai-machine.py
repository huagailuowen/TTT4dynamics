#!/usr/bin/env python3
"""Extend the five-pair gravity experiment without recalibrating actions per env."""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


REPO = Path(__file__).resolve().parents[1]
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
SOURCE = REPO / "scripts/collect_libero_single_push_gravity_tilt_equivalent_friction_5pair_lerobot_2026-11-06_hai-machine.py"
ANALYSIS = REPO / "scripts/analyze_libero_single_push_gravity_equivalence_5pair_2026-11-06_hai-machine.py"
DEFAULT_CONFIG = REPO / "configs/libero_single_push_gravity_equivalence_low_high_20pairs_2026-11-06_hai-machine.json"
DEFAULT_OUTPUT = REPO / "outputs/pushbox/gravity_equivalence_low_high_20pairs_2026-11-06_hai-machine"


def load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


source = load(SOURCE, "gravity_equivalence_20pair_source")


class SharedControlsExperiment(source.Experiment):
    def __init__(self, settings: dict[str, Any], output: Path, reference: Path, canonical_mu: float):
        self.shared_reference = reference
        self.canonical_mu = canonical_mu
        super().__init__(settings, output)

    def prepare_canonical(self) -> None:
        actual_mu = self.settings["base_friction_mu"]
        self.settings["base_friction_mu"] = self.canonical_mu
        try:
            super().prepare_canonical()
        finally:
            self.settings["base_friction_mu"] = actual_mu
        expected = json.loads((self.shared_reference / "canonical_state.json").read_text())
        for key in ("raw_first_frame_hashes", "observation_state_sha256", "model_geometry_and_mass_sha256", "object_qpos"):
            if self.canonical_report[key] != expected[key]:
                raise RuntimeError(f"Canonical initial state differs from the existing mu=0.08 experiment: {key}")

    def reference_action(self, action: dict[str, Any]) -> dict[str, Any]:
        action_id = int(action["action_id"])
        template = json.loads((self.shared_reference / f"action_{action_id:02d}_template.json").read_text())
        commands = np.load(self.shared_reference / f"action_{action_id:02d}_commands.npy", allow_pickle=False)
        if template["sha256"] != source.digest(commands):
            raise RuntimeError(f"Shared action checksum mismatch: {action_id}")
        if float(template["action"]["A"]) != float(action["A"]):
            raise RuntimeError("Configured peak does not match shared action")
        np.save(self.output / f"action_{action_id:02d}_commands.npy", commands)
        source.write_json(self.output / f"action_{action_id:02d}_template.json", template)
        print(f"SHARED_ACTION id={action_id} A={action['A']} sha256={template['sha256']}", flush=True)
        return {**template, "action": action, "commands": commands}

    def comparison_video(self, pair: list[dict[str, Any]], group: dict[str, Any], action: dict[str, Any]) -> str:
        dataset = self.datasets["push"]
        sequences = [sorted((dataset.root / "raw_frames/observation.images.image" / f"episode_{row['episode_index']:06d}").glob("frame_*.png")) for row in pair]
        ends = [row["metrics"]["left_safe_table_frame"] for row in pair if row["metrics"]["left_safe_table_frame"] is not None]
        end = min(min(ends) + 1, *(len(paths) for paths in sequences)) if ends else min(len(paths) for paths in sequences)
        font_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
        font = ImageFont.truetype(str(font_path), 12) if font_path.exists() else ImageFont.load_default()
        frames = []
        for left, right in zip(sequences[0][:end], sequences[1][:end]):
            canvas = Image.new("RGB", (448, 256), (24, 26, 29))
            draw = ImageDraw.Draw(canvas)
            draw.text((8, 8), "TILTED GRAVITY", font=font, fill=(240, 240, 240))
            draw.text((232, 8), "FLAT / EQUIVALENT MU", font=font, fill=(240, 240, 240))
            with Image.open(left) as image:
                canvas.paste(image.convert("RGB"), (0, 32))
            with Image.open(right) as image:
                canvas.paste(image.convert("RGB"), (224, 32))
            frames.append(np.asarray(canvas))
        suffix = "_table_window" if ends else "_complete_stop"
        path = self.output / "comparison_videos" / f"group{group['group_id']}_theta{group['theta_deg']:+.4f}_muEff{group['equivalent_mu']:.6f}_A{action['A']:.2f}{suffix}_hai-machine.mp4"
        self.io.encode_images(frames, path, int(self.settings["fps"]))
        return str(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output_root.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    output.mkdir(parents=True)
    batch = json.loads(args.config.read_text())
    source.write_json(output / "batch_config.json", batch)
    template = json.loads((REPO / batch["template_config"]).read_text())
    reference = REPO / batch["shared_action_reference_root"]
    children = []
    for mu in batch["base_frictions"]:
        settings = copy.deepcopy(template)
        settings["base_friction_mu"] = float(mu)
        settings["slope_to_friction_ratios"] = list(batch["slope_to_friction_ratios"])
        settings["recorded_rest_frames"] = int(batch["recorded_rest_frames"])
        settings["experiment"] = f"Larger gravity-direction changes at fixed mu={mu}; shared controls and initial state"
        child = output / f"mu{int(round(float(mu)*10000)):04d}"
        child.mkdir()
        source.write_json(child / "config_used.json", settings)
        print(f"BASE_START mu={mu} output={child}", flush=True)
        experiment = SharedControlsExperiment(settings, child, reference, float(batch["canonical_reference_mu"]))
        experiment.run()
        subprocess.run([sys.executable, str(ANALYSIS), "--root", str(child)], cwd=REPO, check=True)
        children.append({"base_friction_mu": float(mu), "root": str(child)})
        source.write_json(output / "completed_bases.json", children)
    source.write_json(output / "collection_complete.json", {"base_count": len(children), "paired_examples": int(batch["pair_count_expected"]), "push_rollouts": int(batch["push_episode_count_expected"]), "children": children, "formal_dataset_started": False})
    print(f"BATCH_COMPLETE paired_examples=20 push_rollouts=40 output={output}", flush=True)


if __name__ == "__main__":
    main()
