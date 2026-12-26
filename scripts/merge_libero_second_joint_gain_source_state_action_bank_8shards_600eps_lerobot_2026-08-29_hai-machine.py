#!/usr/bin/env python3
"""Merge and clean the eight joint-1 gain-only LeRobot collection shards."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
BASE_MERGER = REPO / "scripts" / (
    "merge_libero_last_joint_source_state_action_bank_8shards_600eps_lerobot_"
    "2026-08-20_hai-machine.py"
)


def load_local_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


base = load_local_module("second_joint_gain_base_merger", BASE_MERGER)
base.BASE_NAME = (
    "libero_second_joint_gain_source_state_action_bank_20machine_3position_"
    "10source_600eps_lerobot_2026-08-29_hai-machine"
)
base.FINAL_ROOT = base.DATA_ROOT / base.BASE_NAME
base.TEMP_ROOT = base.DATA_ROOT / f"{base.BASE_NAME}_merging_tmp"
base.CONFIG_PATH = REPO / "configs" / "various_machine_dynamics" / (
    "second_joint_gain_source_state_action_bank_20machine_3position_10source_"
    "600eps_lerobot_2026-08-29_hai-machine.json"
)
base.RECORDS_NAME = (
    "episode_configs_and_outcomes_2026-08-29_hai-machine.jsonl"
)
base.PLAN_NAME = "collection_plan_2026-08-29_hai-machine.json"
base.NOMINAL_NAME = "nominal_trajectory_metadata_2026-08-29_hai-machine.json"
base.PROGRESS_NAME = "collection_progress_2026-08-29_hai-machine.json"
base.AUDIT_NAME = "merge_and_integrity_audit_2026-08-29_hai-machine.json"


if __name__ == "__main__":
    base.main()
