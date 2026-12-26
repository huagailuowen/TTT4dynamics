#!/usr/bin/env python3
"""Measure native MuJoCo contact impulses without changing event80 physics."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[1]
SOURCE = REPO / "scripts/collect_libero_push_box_gravity_event80_exact_15env_2026-11-07_hai-machine.py"
ROOT = REPO / "outputs/pushbox/gravity_event80_contact_impulse_diagnosis_2026-11-07_hai-machine"


def main():
    if ROOT.exists():
        raise FileExistsError(ROOT)
    ROOT.mkdir(parents=True)
    spec = importlib.util.spec_from_file_location("contact_diagnostic_event80", SOURCE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    settings = json.loads((REPO / "configs/libero_push_box_gravity_event80_exact_15env_2026-11-07_hai-machine.json").read_text())
    settings.update(gravity_application_scope="world_global", control_policy="original_feedback_and_actual_event")
    module.write_json(ROOT / "config_used.json", settings)
    collector = module.Collector(settings, ROOT / "actual_lerobot", ROOT)
    original_prepare = collector.base.preposition_fixed_start

    def prepare(env):
        result = original_prepare(env)
        context = collector.current
        context["diagnostic_env"] = env
        sim = env.inner_env.sim
        context["native_dt_s"] = float(sim.model.opt.timestep)
        obj = env.inner_env.get_object(env.case.box_name)
        joint = obj.joints[-1]
        body_id = sim.model.body_name2id(obj.root_body)
        context["mass_kg"] = float(sim.model.body_mass[body_id])
        context["diagnostic_joint"] = joint
        context["target_geom_ids"] = {i for i in range(sim.model.ngeom) if (sim.model.geom_id2name(i) or "").startswith(env.case.box_name + "_")}
        context["native_contacts"] = []
        return result

    collector.base.preposition_fixed_start = prepare
    # Discover the concrete simulator class from the unmodified environment constructor.
    # The wrapper calls its original step exactly once and never alters model/data arrays.
    from robosuite.utils.binding_utils import MjSim
    original_step = MjSim.step
    captures = []

    def observe_step(sim):
        result = original_step(sim)
        context = collector.current
        if context is None or not context.get("recording") or "diagnostic_env" not in context:
            return result
        if context["diagnostic_env"].inner_env.sim is not sim:
            return result
        frame = len(context["records"])
        if not 68 <= frame <= 86:
            return result
        contacts = []
        table_force_x_abs = table_normal_z_abs = robot_force_x_abs = 0.0
        for i in range(int(sim.data.ncon)):
            c = sim.data.contact[i]
            pair = {int(c.geom1), int(c.geom2)}
            if not pair.intersection(context["target_geom_ids"]):
                continue
            names = [sim.model.geom_id2name(int(g)) or "" for g in (c.geom1, c.geom2)]
            force = np.zeros(6)
            mujoco.mj_contactForce(sim.model._model, sim.data._data, i, force)
            world = np.asarray(c.frame).reshape(3, 3).T @ force[:3]
            table = any(n in ("table_collision", "main_table_collision") for n in names)
            robot = any(any(word in n.lower() for word in ("robot", "gripper", "finger")) for n in names)
            if table:
                table_force_x_abs += abs(float(world[0]))
                table_normal_z_abs += abs(float(world[2]))
            elif robot:
                robot_force_x_abs += abs(float(world[0]))
            contacts.append({"names": names, "table": table, "robot": robot,
                             "force_world_from_contact_frame_N": world.tolist(),
                             "normal_force_N": float(force[0]), "friction": np.asarray(c.friction).astype(float).tolist(),
                             "position": np.asarray(c.pos).astype(float).tolist()})
        velocity = np.asarray(sim.data.get_joint_qvel(context["diagnostic_joint"])).astype(float)
        context["native_contacts"].append({
            "control_frame": frame, "time_s": float(sim.data.time), "vx_mps": float(velocity[0]),
            "box_xyz": np.asarray(sim.data.get_joint_qpos(context["diagnostic_joint"]))[:3].astype(float).tolist(),
            "table_force_x_abs_N": table_force_x_abs, "table_normal_z_abs_N": table_normal_z_abs,
            "robot_force_x_abs_N": robot_force_x_abs, "contacts": contacts,
            "actuator_force": np.asarray(sim.data.actuator_force).astype(float).tolist(),
        })
        return result

    MjSim.step = observe_step
    original_episode = collector.episode

    def capture_episode(kind, environment, action, reference=None):
        # The last native step retains the context before the public episode method clears it.
        nonlocal captures
        captured_context = {}
        old_prepare = collector.base.preposition_fixed_start

        def remember(env):
            value = old_prepare(env)
            captured_context["context"] = collector.current
            return value

        collector.base.preposition_fixed_start = remember
        try:
            packet = original_episode(kind, environment, action, reference=reference)
        finally:
            collector.base.preposition_fixed_start = old_prepare
        context = captured_context["context"]
        capture = {"kind": kind, "native_dt_s": context["native_dt_s"], "mass_kg": context["mass_kg"],
                   "contacts": context["native_contacts"], "episode": packet["row"]}
        captures.append(capture)
        module.write_json(ROOT / f"{kind}_native_contacts.json", capture)
        return packet

    try:
        environment = collector.environment_rows[14]
        action = next(a for a in collector.configured_actions if a["action_id"] == 9)
        reference = capture_episode("reference", environment, action)
        actual = capture_episode("actual", environment, action, reference)
        report = collector.compare(reference, actual)
        module.write_json(ROOT / "comparison.json", report)
        summary = []
        for capture in captures:
            rows = capture["contacts"]
            dt = capture["native_dt_s"]
            for frame in range(70, 78):
                values = [r for r in rows if r["control_frame"] == frame]
                if not values:
                    raise RuntimeError("No native contact samples captured; simulator instrumentation is invalid")
                summary.append({"kind": capture["kind"], "frame": frame, "native_steps": len(values),
                                "vx_first": values[0]["vx_mps"], "vx_last": values[-1]["vx_mps"],
                                "robot_x_abs_impulse_Ns": dt * sum(r["robot_force_x_abs_N"] for r in values),
                                "table_x_abs_impulse_Ns": dt * sum(r["table_force_x_abs_N"] for r in values),
                                "table_normal_impulse_Ns": dt * sum(r["table_normal_z_abs_N"] for r in values),
                                "robot_contact_native_steps": sum(any(c["robot"] for c in r["contacts"]) for r in values)})
        module.write_json(ROOT / "contact_impulse_summary.json", summary)
        module.write_json(ROOT / "progress.json", {"stage": "diagnostic_complete", "formal_dataset_complete": False})
        for row in summary:
            print("NATIVE_IMPULSE " + json.dumps(row), flush=True)
    finally:
        MjSim.step = original_step


if __name__ == "__main__":
    main()
