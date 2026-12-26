#!/usr/bin/env python3
"""Gain-only joint-1 dynamics support for the physical LIBERO PnP action bank."""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


REPO = Path(__file__).resolve().parents[1]
BASE_SCRIPT = REPO / "scripts" / (
    "render_libero_last_joint_reference_state_action_bank_grid_demo_"
    "2026-08-20_hai-machine.py"
)
AFFECTED_JOINT_INDEX = 1
GAIN_COMPENSATED_PHASES: set[str] = set()


def load_local_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


base = sys.modules.get("ttt4d_last_joint_action_bank_preview")
if base is None:
    base = load_local_module("second_joint_gain_reference_support_base", BASE_SCRIPT)
bank = base.bank
install_bddl_override = base.install_bddl_override


@dataclass(frozen=True)
class SecondJointGainMachine:
    index: int
    machine_id: str
    joint1_command_response_gain: float
    joint1_initial_offset_deg: float = 0.0
    joint6_initial_offset_deg: float = 0.0
    joint6_command_response_gain: float = 1.0

    def validate(self) -> None:
        if abs(self.joint1_initial_offset_deg) > 1e-12:
            raise ValueError(f"joint-1 machine offset must be zero: {self}")
        if not 0.5 <= self.joint1_command_response_gain <= 2.0:
            raise ValueError(f"joint-1 response gain outside [0.5, 2.0]: {self}")
        if abs(self.joint6_initial_offset_deg) > 1e-12:
            raise ValueError(f"compatibility joint-6 offset must be zero: {self}")
        if abs(self.joint6_command_response_gain - 1.0) > 1e-12:
            raise ValueError(f"compatibility joint-6 gain must be one: {self}")


class SourceNativeAbsoluteJointEnv(base.SourceNativeAbsoluteJointEnv):
    """Apply machine response gain only to controller command joint index 1."""

    replay_initial_joint6_shift_deg = 0.0

    def align_source_to_nominal_reference(self) -> None:
        return None

    def step(self, absolute_action: np.ndarray) -> np.ndarray:
        action = np.asarray(absolute_action, dtype=np.float64)
        if action.shape != (8,):
            raise ValueError(f"Expected absolute 8D joint action, got {action.shape}")
        normalized_delta = self.inverse_controller_scale(
            action[:7] - self.joint_qpos()
        )
        controller_action = np.concatenate((normalized_delta, action[7:8]))
        controller_action[AFFECTED_JOINT_INDEX] = float(
            np.clip(
                controller_action[AFFECTED_JOINT_INDEX]
                * self.absolute_machine.joint1_command_response_gain,
                -1.0,
                1.0,
            )
        )
        return bank.RandomStartJointPnPEnv.step(self, controller_action)


def calibrate_reference_state_program(
    source_machine: SecondJointGainMachine,
    source_xy: np.ndarray,
    seed: int,
    random_start_offsets_deg: np.ndarray,
    targets: np.ndarray,
    closures: np.ndarray,
    phases: list[str],
):
    """Calibrate a successful source action sequence with zero machine offset."""

    perturbation = np.asarray(random_start_offsets_deg, dtype=np.float64).copy()
    env = SourceNativeAbsoluteJointEnv(
        source_machine,
        source_xy,
        seed,
        perturbation,
    )
    reference_qpos = env.joint_qpos().copy()
    source_native_initial_qpos = reference_qpos.copy()
    published_actions: list[np.ndarray] = []
    source_qpos: list[np.ndarray] = []
    expanded_phases: list[str] = []
    phase_waypoint_counts: dict[str, int] = {}
    tolerance_rad = np.deg2rad(0.75)
    initial_payload = env.payload_xyz()
    max_lift_z = float(initial_payload[2])
    source_outcome: dict[str, Any] = {}

    try:
        for index, (target, closure, phase) in enumerate(
            zip(targets, closures, phases, strict=True)
        ):
            if phase in base.OMITTED_PHASES:
                continue
            phase_endpoint = index == len(phases) - 1 or phases[index + 1] != phase
            phase_waypoint_index = phase_waypoint_counts.get(phase, 0)
            phase_waypoint_counts[phase] = phase_waypoint_index + 1
            if (
                phase in base.MOTION_PHASES
                and not phase_endpoint
                and phase_waypoint_index % base.MOTION_WAYPOINT_STRIDE != 0
            ):
                continue

            fixed_duration = phase in base.FIXED_DURATION_PHASES
            if phase == "settle":
                max_substeps = base.POST_RELEASE_SETTLE_REPEAT
            elif fixed_duration:
                max_substeps = 1
            elif phase_endpoint:
                max_substeps = base.PHASE_ENDPOINT_MAX_SUBSTEPS.get(phase, 12)
            else:
                max_substeps = base.PHASE_INTERMEDIATE_MAX_SUBSTEPS.get(phase, 8)

            for _ in range(max_substeps):
                current_qpos = env.joint_qpos()
                physical_command_target = np.asarray(target, dtype=np.float64).copy()
                if phase in GAIN_COMPENSATED_PHASES:
                    response_gain = max(
                        float(source_machine.joint1_command_response_gain), 1e-6
                    )
                    physical_command_target[AFFECTED_JOINT_INDEX] = (
                        current_qpos[AFFECTED_JOINT_INDEX]
                        + (
                            target[AFFECTED_JOINT_INDEX]
                            - current_qpos[AFFECTED_JOINT_INDEX]
                        )
                        / response_gain
                    )
                absolute_action = np.concatenate(
                    (
                        physical_command_target,
                        np.asarray(
                            [2.0 * float(closure) - 1.0], dtype=np.float64
                        ),
                    )
                )
                env.step(absolute_action)
                published_actions.append(absolute_action.copy())
                source_qpos.append(env.joint_qpos())
                expanded_phases.append(phase)
                max_lift_z = max(max_lift_z, float(env.payload_xyz()[2]))
                arm_error = np.max(np.abs(env.joint_qpos() - target))
                if not fixed_duration and arm_error <= tolerance_rad:
                    break
        source_outcome = bank.demo.outcome_metrics(env, initial_payload, max_lift_z)
    finally:
        final_qpos = env.joint_qpos().copy()
        env.close()

    if not bool(source_outcome.get("success", False)):
        raise RuntimeError(
            "Source program failed its own dynamics validation: "
            f"source={source_machine.machine_id}, metrics={source_outcome}"
        )

    return bank.demo.ActionProgram(
        source_id=source_machine.machine_id,
        source_machine=source_machine,
        published_actions=np.asarray(published_actions, dtype=np.float32),
        source_qpos=np.asarray(source_qpos, dtype=np.float32),
        phases=expanded_phases,
        source_metrics={
            **source_outcome,
            "action_format": "absolute_joint_target_rad_plus_absolute_gripper",
            "reference_machine": "nominal_all_offsets_0deg_all_gains_1",
            "affected_joint_index_zero_based": AFFECTED_JOINT_INDEX,
            "joint1_command_response_gain": float(
                source_machine.joint1_command_response_gain
            ),
            "machine_initial_offset_deg": 0.0,
            "nominal_command_perturbation_deg_joint4_5_6": perturbation.tolist(),
            "source_reset_offsets_deg_joint4_5_6": perturbation.tolist(),
            "reference_physical_joint_qpos_rad": reference_qpos.tolist(),
            "source_native_initial_joint_state_rad": (
                source_native_initial_qpos.tolist()
            ),
            "source_final_joint_qpos_rad": final_qpos.tolist(),
            "source_program_frames": len(published_actions),
            "motion_phase_waypoint_stride": base.MOTION_WAYPOINT_STRIDE,
            "joint1_gain_compensated_phases": sorted(GAIN_COMPENSATED_PHASES),
            "omitted_phases": sorted(base.OMITTED_PHASES),
            "post_release_settle_frames": 10 * base.POST_RELEASE_SETTLE_REPEAT,
        },
    )
