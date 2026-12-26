#!/usr/bin/env python3
"""Render cross-dynamics PnP demos from a nominal reference physical state.

The action bank and the target rollout deliberately use different reset rules:

1. A nominal machine maps ``q_nominal + delta_q`` to a reference physical pose.
2. Every source dynamics is physically initialized at that same reference pose and
   produces a source-native absolute joint-target action sequence that completes PnP.
3. Each source-native first state is interpreted by the target dynamics. Different
   sources therefore produce different target physical poses in the first frame.
4. The remaining source sequence is replayed open loop without correction.

Only joint 6 (the last Panda arm joint) has machine-specific bias / response gain.
The reset perturbation spans joints 4, 5, and 6 and is not a machine parameter.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_SCRIPT = REPO_ROOT / "scripts" / (
    "render_libero_last_joint_joint_position_cross_action_random_start_grid_demo_"
    "2026-08-20_hai-machine.py"
)
CONFIG_PATH = REPO_ROOT / "configs" / "various_machine_dynamics" / (
    "last_joint_joint_position_cross_action_random_start_brisk_centered_20machine_"
    "2026-08-20_hai-machine.json"
)
BDDL_PATH = REPO_ROOT / "generated_bddl" / "various_machine_dynamics" / (
    "STATIC_TWO_PLATE_PNP_centered_close_target_2026-08-20_hai-machine.bddl"
)
OUTPUT_DEFAULT = REPO_ROOT / "output" / "various_machine_dynamics" / (
    "last_joint_reference_state_action_bank_brisk_centered_close_target_grid_demo_"
    "2026-08-20_hai-machine"
)
MOTION_PHASES = {"approach", "transfer"}
MOTION_WAYPOINT_STRIDE = 2
OMITTED_PHASES = {"retreat"}
FIXED_DURATION_PHASES = {"close", "release", "settle"}
GAIN_COMPENSATED_PHASES: set[str] = set()
PHASE_INTERMEDIATE_MAX_SUBSTEPS = {
    "approach": 8,
    "descend": 8,
    "lift": 8,
    "transfer": 8,
    "lower": 4,
}
PHASE_ENDPOINT_MAX_SUBSTEPS = {
    "approach": 16,
    "descend": 24,
    "lift": 12,
    "transfer": 12,
    "lower": 24,
}
POST_RELEASE_SETTLE_REPEAT = 2


def load_local_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def install_bddl_override() -> None:
    """Point every locally loaded environment layer at the centered target task."""
    visited: set[int] = set()
    pending = [bank]
    while pending:
        module = pending.pop()
        if id(module) in visited:
            continue
        visited.add(id(module))
        if hasattr(module, "BDDL"):
            module.BDDL = BDDL_PATH
        for attribute in ("demo", "base", "triple"):
            child = getattr(module, attribute, None)
            if child is not None:
                pending.append(child)


bank = load_local_module("last_joint_random_start_demo", BASE_SCRIPT)
BaseRandomStartEnv = bank.RandomStartJointPnPEnv
OriginalReplayProgram = bank.replay_program

REPLAY_RECORDS: list[dict[str, Any]] = []


def machine_bias_rad(machine: Any) -> float:
    return float(np.deg2rad(machine.joint6_initial_offset_deg))


def _vector(value: Any, size: int, default: float) -> np.ndarray:
    if value is None:
        return np.full(size, default, dtype=np.float64)
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if array.size == 1:
        return np.full(size, float(array[0]), dtype=np.float64)
    if array.size < size:
        return np.pad(array, (0, size - array.size), constant_values=float(array[-1]))
    return array[:size]


class SourceNativeAbsoluteJointEnv(BaseRandomStartEnv):
    """Interpret the first seven action values as absolute source joint targets."""

    last_initial_record: dict[str, Any] | None = None
    replay_initial_joint6_shift_deg: float = 0.0

    def __init__(
        self,
        machine: Any,
        source_xy: np.ndarray,
        seed: int,
        random_start_offsets_deg: np.ndarray,
    ):
        self.absolute_machine = machine
        super().__init__(machine, source_xy, seed, random_start_offsets_deg)
        if abs(type(self).replay_initial_joint6_shift_deg) > 1e-12:
            self.shift_joint6_physical(
                np.deg2rad(type(self).replay_initial_joint6_shift_deg)
            )
        self.initial_joint_qpos = self.joint_qpos().copy()
        type(self).last_initial_record = {
            "machine_id": machine.machine_id,
            "input_perturbation_deg_joint4_5_6": np.asarray(
                random_start_offsets_deg, dtype=np.float64
            ).tolist(),
            "physical_joint_qpos_rad": self.initial_joint_qpos.tolist(),
        }

    def _get_robot(self):
        wrapped = self.env
        while hasattr(wrapped, "env") and not hasattr(wrapped, "robots"):
            wrapped = wrapped.env
        return wrapped.robots[0]

    def joint_qpos(self) -> np.ndarray:
        robot = self._get_robot()
        qpos = getattr(robot, "_joint_positions", None)
        if qpos is None:
            qpos = getattr(robot, "joint_positions")
        return np.asarray(qpos, dtype=np.float64).copy()

    def shift_joint6_physical(self, shift_rad: float) -> None:
        """Set an episode's initial physical state before its first frame."""
        robot = self._get_robot()
        wrapped = self.env
        while not hasattr(wrapped, "sim"):
            wrapped = wrapped.env
        sim = wrapped.sim
        qpos_index = int(np.asarray(robot._ref_joint_pos_indexes)[6])
        qvel_index = int(np.asarray(robot._ref_joint_vel_indexes)[6])
        sim.data.qpos[qpos_index] += float(shift_rad)
        sim.data.qvel[qvel_index] = 0.0
        sim.forward()

        controller = robot.controller
        if hasattr(controller, "goal_qpos"):
            controller.goal_qpos = self.joint_qpos()
        if hasattr(controller, "update"):
            controller.update(force=True)

    def align_source_to_nominal_reference(self) -> None:
        """Remove only the source reset bias in the action-planning simulator."""
        self.shift_joint6_physical(-machine_bias_rad(self.absolute_machine))

    def inverse_controller_scale(self, delta_q: np.ndarray) -> np.ndarray:
        controller = self._get_robot().controller
        input_min = _vector(getattr(controller, "input_min", None), 7, -1.0)
        input_max = _vector(getattr(controller, "input_max", None), 7, 1.0)
        output_min = _vector(getattr(controller, "output_min", None), 7, -0.05)
        output_max = _vector(getattr(controller, "output_max", None), 7, 0.05)
        output_span = np.maximum(output_max - output_min, 1e-8)
        normalized = input_min + (delta_q - output_min) * (
            (input_max - input_min) / output_span
        )
        return np.clip(normalized, input_min, input_max)

    def step(self, absolute_action: np.ndarray) -> np.ndarray:
        action = np.asarray(absolute_action, dtype=np.float64)
        if action.shape != (8,):
            raise ValueError(f"Expected absolute 8D joint action, got {action.shape}")

        physical_target = action[:7].copy()
        physical_target[6] += machine_bias_rad(self.absolute_machine)
        normalized_delta = self.inverse_controller_scale(
            physical_target - self.joint_qpos()
        )
        controller_action = np.concatenate((normalized_delta, action[7:8]))
        return super().step(controller_action)


def calibrate_reference_state_program(
    source_machine: Any,
    source_xy: np.ndarray,
    seed: int,
    random_start_offsets_deg: np.ndarray,
    targets: np.ndarray,
    closures: np.ndarray,
    phases: list[str],
):
    """Create a successful source-native program from the common physical pose."""

    nominal_command_perturbation = np.asarray(
        random_start_offsets_deg, dtype=np.float64
    ).copy()

    # Keep the reset command inside its declared +/-20 degree range. The source
    # simulator is then aligned to the shared nominal physical reference pose;
    # this alignment is planning-only and is never applied to target replay.
    source_reset_offsets = nominal_command_perturbation.copy()
    env = SourceNativeAbsoluteJointEnv(
        source_machine,
        source_xy,
        seed,
        source_reset_offsets,
    )
    env.align_source_to_nominal_reference()
    reference_qpos = env.joint_qpos().copy()
    source_native_initial_qpos = reference_qpos.copy()
    source_native_initial_qpos[6] -= machine_bias_rad(source_machine)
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
            zip(targets, closures, phases)
        ):
            if phase in OMITTED_PHASES:
                continue
            phase_endpoint = index == len(phases) - 1 or phases[index + 1] != phase
            phase_waypoint_index = phase_waypoint_counts.get(phase, 0)
            phase_waypoint_counts[phase] = phase_waypoint_index + 1
            if (
                phase in MOTION_PHASES
                and not phase_endpoint
                and phase_waypoint_index % MOTION_WAYPOINT_STRIDE != 0
            ):
                continue

            fixed_duration = phase in FIXED_DURATION_PHASES
            if phase == "settle":
                max_substeps = POST_RELEASE_SETTLE_REPEAT
            elif fixed_duration:
                max_substeps = 1
            elif phase_endpoint:
                max_substeps = PHASE_ENDPOINT_MAX_SUBSTEPS.get(phase, 12)
            else:
                max_substeps = PHASE_INTERMEDIATE_MAX_SUBSTEPS.get(phase, 8)

            for _ in range(max_substeps):
                current_qpos = env.joint_qpos()
                physical_command_target = np.asarray(target, dtype=np.float64).copy()
                if phase in GAIN_COMPENSATED_PHASES:
                    response_gain = max(
                        float(source_machine.joint6_command_response_gain), 1e-6
                    )
                    physical_command_target[6] = current_qpos[6] + (
                        target[6] - current_qpos[6]
                    ) / response_gain
                source_command = physical_command_target.copy()
                source_command[6] -= machine_bias_rad(source_machine)
                gripper_command = 2.0 * float(closure) - 1.0
                absolute_action = np.concatenate(
                    (source_command, np.asarray([gripper_command], dtype=np.float64))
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
        if hasattr(env, "close"):
            env.close()
        else:
            env.env.close()

    if not bool(source_outcome.get("success", False)):
        raise RuntimeError(
            f"Source program failed its own dynamics validation: "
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
            "reference_machine": "nominal_joint6_bias_0deg_gain_1",
            "nominal_command_perturbation_deg_joint4_5_6": (
                nominal_command_perturbation.tolist()
            ),
            "source_reset_offsets_deg_joint4_5_6": source_reset_offsets.tolist(),
            "reference_physical_joint_qpos_rad": reference_qpos.tolist(),
            "source_native_initial_joint_state_rad": (
                source_native_initial_qpos.tolist()
            ),
            "source_final_joint_qpos_rad": final_qpos.tolist(),
            "source_program_frames": len(published_actions),
            "motion_phase_waypoint_stride": MOTION_WAYPOINT_STRIDE,
            "joint6_gain_compensated_phases": sorted(GAIN_COMPENSATED_PHASES),
            "omitted_phases": sorted(OMITTED_PHASES),
            "post_release_settle_frames": 10 * POST_RELEASE_SETTLE_REPEAT,
        },
    )


def replay_and_record(
    actual_machine: Any,
    program: Any,
    source_xy: np.ndarray,
    seed: int,
    random_start_offsets_deg: np.ndarray,
) -> dict[str, Any]:
    SourceNativeAbsoluteJointEnv.last_initial_record = None
    source_bias_deg = float(program.source_machine.joint6_initial_offset_deg)
    source_native_start_offsets = np.asarray(
        random_start_offsets_deg, dtype=np.float64
    ).copy()
    source_native_start_offsets[2] -= source_bias_deg

    # The base reset remains within the sampled +/-20 degree command range. Before
    # frame zero, reinterpret the source-native initial state with target dynamics.
    SourceNativeAbsoluteJointEnv.replay_initial_joint6_shift_deg = -source_bias_deg
    try:
        rollout = OriginalReplayProgram(
            actual_machine,
            program,
            source_xy,
            seed,
            random_start_offsets_deg,
        )
    finally:
        SourceNativeAbsoluteJointEnv.replay_initial_joint6_shift_deg = 0.0
    target_initial = SourceNativeAbsoluteJointEnv.last_initial_record
    REPLAY_RECORDS.append(
        {
            "target_machine_id": actual_machine.machine_id,
            "source_machine_id": program.source_machine.machine_id,
            "nominal_initial_command_perturbation_deg_joint4_5_6": np.asarray(
                random_start_offsets_deg, dtype=np.float64
            ).tolist(),
            "source_native_initial_offsets_deg_joint4_5_6": (
                source_native_start_offsets.tolist()
            ),
            "reference_physical_joint_qpos_rad": program.source_metrics[
                "reference_physical_joint_qpos_rad"
            ],
            "target_interpreted_source_initial_state": target_initial,
            "published_action_format": (
                "[absolute_joint0..6_target_rad_in_source_coordinates, "
                "absolute_gripper]"
            ),
            "published_action_sequence": program.published_actions.tolist(),
            "phase_sequence": program.phases,
        }
    )
    return rollout


def selected_output_dir() -> Path:
    if "--output-dir" in sys.argv:
        return Path(sys.argv[sys.argv.index("--output-dir") + 1]).resolve()
    return OUTPUT_DEFAULT


def main() -> None:
    install_bddl_override()
    bank.RandomStartJointPnPEnv = SourceNativeAbsoluteJointEnv
    bank.calibrate_program = calibrate_reference_state_program
    bank.replay_program = replay_and_record
    bank.CONFIG_PATH = CONFIG_PATH
    bank.OUTPUT_DEFAULT = OUTPUT_DEFAULT
    bank.main()

    output_dir = selected_output_dir()
    sidecar = {
        "schema_version": "ttt4dynamics.reference_state_action_bank_demo.v1",
        "semantics": {
            "reference_start": (
                "nominal machine executes q_nominal + sampled last-three-joint "
                "command perturbation"
            ),
            "source_planning": (
                "all candidate dynamics are physically initialized at the same "
                "nominal reference pose"
            ),
            "target_start": (
                "target dynamics interprets each candidate source-native first "
                "state; first-frame physical pose therefore varies by source"
            ),
            "replay": "source-native full sequence, open loop, no correction",
        },
        "rollouts": REPLAY_RECORDS,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "reference_state_action_bank_manifest.json").write_text(
        json.dumps(sidecar, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
