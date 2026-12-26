#!/usr/bin/env python3
"""Render a video-only asymmetric carrying-beam lifting experiment."""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import math
import shutil
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont


REPO_ROOT = Path(__file__).resolve().parents[1]
BOUNDARY_COLLECTOR = (
    REPO_ROOT
    / "scripts/collect_libero_two_box_mass_friction_boundary_3mass_3friction_9action_lerobot_2026-07-18_hai-machine.py"
)
OBJECT_XML = REPO_ROOT / "assets/asymmetric_carrying_beam_2026-07-21_hai-machine.xml"
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "data/mass_balance/demos/asymmetric_carrying_beam_multi_lift_video_demo_2026-07-21_hai-machine"
)
LOAD_NAME = "asymmetric_carrying_beam_1"
LEFT_MASS_KG = 0.18
RIGHT_MASS_KG = 0.72
BEAM_MASS_KG = 0.12
END_OFFSET_M = 0.120
TOTAL_MASS_KG = LEFT_MASS_KG + RIGHT_MASS_KG + BEAM_MASS_KG
COM_OFFSET_M = (
    -LEFT_MASS_KG * END_OFFSET_M + RIGHT_MASS_KG * END_OFFSET_M
) / TOTAL_MASS_KG
SUPPORT_OFFSETS_M = (-0.10, -0.04, 0.0, COM_OFFSET_M, 0.11)
FPS = 20
CAMERA_RESOLUTION = 320


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render asymmetric carrying-beam lift-point videos.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=20260721)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def register_custom_object() -> None:
    import re

    from libero.libero.envs.base_object import register_object
    from robosuite.models.objects import MujocoXMLObject

    @register_object
    class AsymmetricCarryingBeam(MujocoXMLObject):
        def __init__(self, name: str = "asymmetric_carrying_beam"):
            super().__init__(
                str(OBJECT_XML),
                name=name,
                joints=[dict(type="free", damping="0.0005")],
                obj_type="all",
                duplicate_collision_geoms=False,
            )
            self.category_name = "_".join(
                re.sub(r"([A-Z])", r" \1", self.__class__.__name__).split()
            ).lower()
            self.rotation = (0.0, 0.0)
            self.rotation_axis = "z"
            self.object_properties = {"vis_site_names": {}}


def write_bddl(output: Path) -> Path:
    bddl_dir = output / "bddl"
    bddl_dir.mkdir(parents=True, exist_ok=True)
    path = bddl_dir / "lift_the_asymmetric_carrying_beam.bddl"
    path.write_text(
        """(define (problem LIBERO_Tabletop_Manipulation)
  (:domain robosuite)
  (:language lift the asymmetric carrying beam with a narrow support board)
    (:regions
      (carrying_beam_init_region
          (:target main_table)
          (:ranges ((-0.0520 -0.0020 -0.0480 0.0020)))
          (:yaw_rotation ((0.0 0.0)))
      )
      (dummy_goal_region
          (:target main_table)
          (:ranges ((0.3000 -0.0600 0.3400 -0.0200)))
          (:rgba (0.0 0.0 0.0 0.0))
      )
    )

  (:fixtures
    main_table - table
  )

  (:objects
    asymmetric_carrying_beam_1 - asymmetric_carrying_beam
  )

  (:obj_of_interest
    asymmetric_carrying_beam_1
  )

  (:init
    (On asymmetric_carrying_beam_1 main_table_carrying_beam_init_region)
  )

  (:goal
    (And (On asymmetric_carrying_beam_1 main_table_dummy_goal_region))
  )
)
""",
        encoding="utf-8",
    )
    return path


def obs_image(obs: dict[str, Any]) -> np.ndarray:
    return np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]).astype(np.uint8)


def font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default()


def add_label(frame: np.ndarray, title: str, subtitle: str) -> np.ndarray:
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image, "RGBA")
    draw.rounded_rectangle((8, 8, image.width - 8, 58), radius=8, fill=(12, 18, 22, 205))
    draw.text((18, 13), title, font=font(18), fill=(255, 255, 255, 255))
    draw.text((18, 36), subtitle, font=font(13), fill=(215, 229, 226, 255))
    return np.asarray(image)


def write_video(path: Path, frames: list[np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(
        path,
        fps=FPS,
        codec="libx264",
        ffmpeg_params=["-crf", "18", "-pix_fmt", "yuv420p"],
        macro_block_size=None,
    ) as writer:
        for frame in frames:
            writer.append_data(frame)


def geom_names(model: Any) -> list[str]:
    names = []
    for geom_id in range(int(model.ngeom)):
        try:
            value = model.geom_id2name(geom_id)
        except Exception:
            value = None
        names.append(value or "")
    return names


def configure_support_board(env: Any) -> dict[str, Any]:
    sim = env.inner_env.sim
    model = sim.model
    names = geom_names(model)
    pad_ids = [
        geom_id
        for geom_id, name in enumerate(names)
        if "finger1_pad_collision" in name or "finger2_pad_collision" in name
    ]
    if len(pad_ids) != 2:
        raise RuntimeError(f"Expected two Panda finger pad geoms, found {[(i, names[i]) for i in pad_ids]}")

    sim.forward()
    rotation = np.asarray(sim.data.geom_xmat[pad_ids[0]], dtype=np.float64).reshape(3, 3)
    vertical_axis = int(np.argmax(np.abs(rotation[2, :])))
    horizontal_axes = [axis for axis in range(3) if axis != vertical_axis]
    long_axis = max(horizontal_axes, key=lambda axis: abs(rotation[1, axis]))
    short_axis = next(axis for axis in horizontal_axes if axis != long_axis)
    sizes = np.full(3, 0.004, dtype=np.float64)
    sizes[long_axis] = 0.085
    sizes[short_axis] = 0.018
    sizes[vertical_axis] = 0.004

    for geom_id in pad_ids:
        model.geom_size[geom_id, :3] = sizes
        model.geom_rgba[geom_id] = np.asarray([0.04, 0.72, 0.72, 1.0], dtype=np.float64)
        model.geom_group[geom_id] = 1
        model.geom_contype[geom_id] = 1
        model.geom_conaffinity[geom_id] = 1
        model.geom_friction[geom_id] = np.asarray([1.4, 0.02, 0.0001], dtype=np.float64)
        if hasattr(model, "geom_rbound"):
            model.geom_rbound[geom_id] = float(np.linalg.norm(sizes))
        if hasattr(model, "geom_aabb"):
            model.geom_aabb[geom_id, :3] = 0.0
            model.geom_aabb[geom_id, 3:6] = sizes
    sim.forward()

    centers = np.asarray([sim.data.geom_xpos[geom_id] for geom_id in pad_ids], dtype=np.float64)
    eef = np.asarray(env._last_obs["robot0_eef_pos"], dtype=np.float64)
    board_center = np.mean(centers, axis=0)
    board_axis = rotation[:, long_axis].copy()
    board_axis[2] = 0.0
    board_axis /= np.linalg.norm(board_axis)
    beam_axis = rotation[:, short_axis].copy()
    beam_axis[2] = 0.0
    beam_axis /= np.linalg.norm(beam_axis)
    return {
        "pad_geom_ids": pad_ids,
        "pad_geom_names": [names[geom_id] for geom_id in pad_ids],
        "sizes_half_extent_m": sizes.tolist(),
        "eef_to_board_center": (board_center - eef).tolist(),
        "board_axis_xy": board_axis.tolist(),
        "beam_axis_xy": beam_axis.tolist(),
    }


def object_instance(env: Any) -> Any:
    return env.inner_env.get_object(LOAD_NAME)


def place_load(env: Any, beam_axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    obj = object_instance(env)
    joint = obj.joints[-1]
    sim = env.inner_env.sim
    qpos = np.asarray(sim.data.get_joint_qpos(joint), dtype=np.float64).copy()
    qpos[0] = -0.05
    qpos[1] = 0.0
    yaw = math.atan2(float(beam_axis[1]), float(beam_axis[0]))
    qpos[3:7] = np.asarray([math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)])
    sim.data.set_joint_qpos(joint, qpos)
    sim.data.set_joint_qvel(joint, np.zeros(6, dtype=np.float64))
    sim.forward()
    return qpos[:3].copy(), qpos[3:7].copy()


def load_state(env: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    obj = object_instance(env)
    joint = obj.joints[-1]
    sim = env.inner_env.sim
    qpos = np.asarray(sim.data.get_joint_qpos(joint), dtype=np.float64)
    qvel = np.asarray(sim.data.get_joint_qvel(joint), dtype=np.float64)
    return qpos[:3].copy(), qpos[3:7].copy(), qvel.copy()


def quat_rotation_matrix(quat: np.ndarray) -> np.ndarray:
    w, x, y, z = [float(value) for value in quat]
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def beam_tilt_degrees(quat: np.ndarray) -> float:
    beam_axis = quat_rotation_matrix(quat)[:, 0]
    return math.degrees(math.asin(float(np.clip(abs(beam_axis[2]), 0.0, 1.0))))


def move_to(
    env: Any,
    target_xyz: np.ndarray,
    *,
    steps: int,
    frames: list[np.ndarray],
    tilts: list[float],
    max_action: float,
) -> None:
    for _ in range(int(steps)):
        eef = np.asarray(env._last_obs["robot0_eef_pos"], dtype=np.float64)
        action = env._cartesian_action(
            eef,
            np.asarray(target_xyz, dtype=np.float64),
            1.0,
            max_action=float(max_action),
            position_gain=4.0,
        )
        obs, _, _, _ = env.step(action)
        frames.append(obs_image(obs))
        _, quat, _ = load_state(env)
        tilts.append(beam_tilt_degrees(quat))


def hold(env: Any, *, steps: int, frames: list[np.ndarray], tilts: list[float]) -> None:
    for _ in range(int(steps)):
        action = np.zeros(7, dtype=np.float64)
        action[-1] = 1.0
        obs, _, _, _ = env.step(action)
        frames.append(obs_image(obs))
        _, quat, _ = load_state(env)
        tilts.append(beam_tilt_degrees(quat))


def run_case(
    base_demo: Any,
    bddl_file: Path,
    *,
    support_offset_m: float,
    seed: int,
) -> dict[str, Any]:
    from ttt4dynamics.push_box_libero import LiberoPushBoxCase, LiberoPushBoxEnv

    case = LiberoPushBoxCase(
        case_id=f"asymmetric_beam_lift_{support_offset_m:+.3f}",
        friction_mu=0.65,
        bddl_file=str(bddl_file),
        box_name=LOAD_NAME,
        max_steps=420,
        camera_resolution=CAMERA_RESOLUTION,
        pusher_gripper=1.0,
        controller_output_scale=4.0,
    )
    env = LiberoPushBoxEnv(case, repo_root=REPO_ROOT, seed=seed)
    frames: list[np.ndarray] = []
    tilts: list[float] = []
    try:
        env.reset()
        for _ in range(12):
            action = np.zeros(7, dtype=np.float64)
            action[-1] = 1.0
            env.step(action)
        board = configure_support_board(env)
        beam_axis = np.asarray(board["beam_axis_xy"], dtype=np.float64)
        board_axis = np.asarray(board["board_axis_xy"], dtype=np.float64)
        load_xyz, load_quat = place_load(env, beam_axis)
        hold(env, steps=16, frames=frames, tilts=tilts)

        eef_to_board = np.asarray(board["eef_to_board_center"], dtype=np.float64)
        support_xy = load_xyz[:2] + float(support_offset_m) * beam_axis[:2]
        entry_xy = support_xy - 0.22 * board_axis[:2]
        low_board_z = float(load_xyz[2] + 0.036)
        high_board_z = float(load_xyz[2] + 0.145)

        def eef_target(board_xy: np.ndarray, board_z: float) -> np.ndarray:
            desired_board = np.asarray([board_xy[0], board_xy[1], board_z], dtype=np.float64)
            return desired_board - eef_to_board

        move_to(
            env,
            eef_target(entry_xy, high_board_z),
            steps=35,
            frames=frames,
            tilts=tilts,
            max_action=0.16,
        )
        move_to(
            env,
            eef_target(entry_xy, low_board_z),
            steps=35,
            frames=frames,
            tilts=tilts,
            max_action=0.12,
        )
        move_to(
            env,
            eef_target(support_xy, low_board_z),
            steps=38,
            frames=frames,
            tilts=tilts,
            max_action=0.10,
        )
        hold(env, steps=10, frames=frames, tilts=tilts)
        move_to(
            env,
            eef_target(support_xy, high_board_z),
            steps=58,
            frames=frames,
            tilts=tilts,
            max_action=0.10,
        )
        hold(env, steps=64, frames=frames, tilts=tilts)
        final_xyz, final_quat, final_qvel = load_state(env)
        body_id = int(env.inner_env.sim.model.body_name2id(f"{LOAD_NAME}_main"))
        compiled_mass = float(env.inner_env.sim.model.body_mass[body_id])
    finally:
        env.close()

    return {
        "support_offset_m": float(support_offset_m),
        "distance_from_com_m": float(support_offset_m - COM_OFFSET_M),
        "frames": frames,
        "frame_count": len(frames),
        "max_tilt_degrees": float(max(tilts)),
        "final_tilt_degrees": float(tilts[-1]),
        "initial_load_xyz_m": load_xyz.tolist(),
        "initial_load_quat_wxyz": load_quat.tolist(),
        "final_load_xyz_m": final_xyz.tolist(),
        "final_load_quat_wxyz": final_quat.tolist(),
        "final_load_qvel": final_qvel.tolist(),
        "compiled_body_mass_kg": compiled_mass,
        "support_board": board,
    }


def comparison_frames(results: list[dict[str, Any]]) -> list[np.ndarray]:
    rows, columns = 2, 3
    frame_count = max(len(result["labeled_frames"]) for result in results)
    blank = np.full((CAMERA_RESOLUTION, CAMERA_RESOLUTION, 3), 24, dtype=np.uint8)
    output = []
    for frame_index in range(frame_count):
        cells = []
        for result in results:
            frames = result["labeled_frames"]
            cells.append(frames[min(frame_index, len(frames) - 1)])
        while len(cells) < rows * columns:
            cells.append(blank)
        output.append(
            np.concatenate(
                [
                    np.concatenate(cells[row * columns : (row + 1) * columns], axis=1)
                    for row in range(rows)
                ],
                axis=0,
            )
        )
    return output


def main() -> None:
    args = parse_args()
    output = args.output.resolve()
    if output.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output already exists: {output}")
        shutil.rmtree(output)
    output.mkdir(parents=True)

    boundary = load_module(BOUNDARY_COLLECTOR, "load_balance_boundary_bootstrap_hai_machine")
    base_collector = boundary.load_module(
        boundary.BASE_COLLECTOR, "load_balance_base_collector_hai_machine"
    )
    base_demo = base_collector.load_collision_demo()
    register_custom_object()
    bddl_file = write_bddl(output)
    videos_dir = output / "videos"
    videos_dir.mkdir()

    results = []
    for index, offset in enumerate(SUPPORT_OFFSETS_M):
        result = run_case(base_demo, bddl_file, support_offset_m=offset, seed=int(args.seed) + index)
        title = f"support {offset * 100.0:+.1f} cm"
        subtitle = f"COM {COM_OFFSET_M * 100.0:+.1f} cm | max tilt {result['max_tilt_degrees']:.1f} deg"
        labeled = [add_label(frame, title, subtitle) for frame in result.pop("frames")]
        result["labeled_frames"] = labeled
        video_path = videos_dir / f"{index + 1:02d}_lift_at_{offset * 100.0:+05.1f}cm.mp4"
        write_video(video_path, labeled)
        result["video"] = str(video_path)
        results.append(result)
        print(
            f"case {index + 1}/{len(SUPPORT_OFFSETS_M)} support={offset * 100:+.1f}cm "
            f"max_tilt={result['max_tilt_degrees']:.1f}deg video={video_path}",
            flush=True,
        )

    comparison_path = videos_dir / "00_all_lift_points_comparison.mp4"
    write_video(comparison_path, comparison_frames(results))
    for result in results:
        result.pop("labeled_frames")
    summary = {
        "created_at": dt.datetime.now().isoformat(),
        "artifact_type": "video_demo_only_not_a_training_dataset",
        "description": "One rigid carrying beam with visually identical end loads and hidden asymmetric masses, lifted at five support positions.",
        "left_end_mass_kg": LEFT_MASS_KG,
        "right_end_mass_kg": RIGHT_MASS_KG,
        "beam_mass_kg": BEAM_MASS_KG,
        "theoretical_com_offset_m": COM_OFFSET_M,
        "support_offsets_m": list(SUPPORT_OFFSETS_M),
        "support_tool": "Panda finger pad collision geoms expanded into a rigid narrow support board; no per-frame teleportation",
        "comparison_video": str(comparison_path),
        "cases": results,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"comparison={comparison_path}", flush=True)


if __name__ == "__main__":
    main()
