"""Shared primitive tableware builders for FR3 tasks."""

import json
from pathlib import Path

import numpy as np
import sapien

from env.fr3_table_env import rgba

YCB_ROOT = Path(__file__).resolve().parents[2] / "fr3_assets/data/assets/mani_skill2_ycb"
with (YCB_ROOT / "info_pick_v0.json").open() as file:
    YCB_MODELS = json.load(file)


def ycb_half_extents(cfg):
    metadata = YCB_MODELS[cfg["asset_id"]]
    scale = np.broadcast_to(np.asarray(cfg["scale"], dtype=float), 3)
    return (np.asarray(metadata["bbox"]["max"]) - np.asarray(metadata["bbox"]["min"])) * scale / 2


def build_ycb(scene, cfg, name, body_type="dynamic"):
    model_dir = YCB_ROOT / "models" / cfg["asset_id"]
    if not model_dir.is_dir():
        raise FileNotFoundError(f"missing vendored YCB asset: {model_dir}")
    scale = np.broadcast_to(np.asarray(cfg["scale"], dtype=float), 3).tolist()
    builder = scene.create_actor_builder()
    builder.add_multiple_convex_collisions_from_file(
        filename=str(model_dir / "collision.ply"), scale=scale
    )
    material = None
    if cfg.get("color") is not None:
        material = sapien.render.RenderMaterial(base_color=rgba(cfg["color"]))
    builder.add_visual_from_file(
        filename=str(model_dir / "textured.obj"), scale=scale, material=material
    )
    builder.initial_pose = sapien.Pose(p=[0.0, -2.0, 0.1])
    return builder.build_kinematic(name=name) if body_type == "kinematic" else builder.build(name=name)


def build_cylinder(scene, name, radius, half_height, color, body_type="dynamic"):
    builder = scene.create_actor_builder()
    material = sapien.render.RenderMaterial(base_color=rgba(color))
    upright = sapien.Pose(q=[np.sqrt(0.5), 0.0, np.sqrt(0.5), 0.0])
    builder.add_cylinder_collision(pose=upright, radius=radius, half_length=half_height)
    builder.add_cylinder_visual(pose=upright, radius=radius, half_length=half_height, material=material)
    builder.initial_pose = sapien.Pose(p=[0.0, -2.0, 0.1])
    return builder.build_kinematic(name=name) if body_type == "kinematic" else builder.build(name=name)


def build_bowl(scene, cfg, name="bowl"):
    builder = scene.create_actor_builder()
    if "asset_id" in cfg:
        extent = ycb_half_extents(cfg)
        radius = float(cfg.get("collision_radius", max(extent[:2])))
        half_height = float(extent[2])
        scale = np.broadcast_to(np.asarray(cfg["scale"], dtype=float), 3).tolist()
        model_dir = YCB_ROOT / "models" / cfg["asset_id"]
        ycb_material = None
        if cfg.get("color") is not None:
            ycb_material = sapien.render.RenderMaterial(base_color=rgba(cfg["color"]))
        builder.add_visual_from_file(
            filename=str(model_dir / "textured.obj"), scale=scale, material=ycb_material
        )
        material = None
    else:
        radius = cfg["radius"]
        half_height = cfg["half_height"]
        material = sapien.render.RenderMaterial(base_color=rgba(cfg["color"]))
    wall = cfg["wall_thickness"]
    bottom = cfg["bottom_thickness"]
    sides = cfg.get("wall_segments", 12)
    physical_material = sapien.physx.PhysxMaterial(
        cfg.get("static_friction", 0.5), cfg.get("dynamic_friction", 0.5), 0.0
    )
    density = cfg.get("density", 1000)
    bottom_pose = sapien.Pose(p=[0.0, 0.0, -half_height + bottom / 2])
    upright = sapien.Pose(
        p=bottom_pose.p, q=[np.sqrt(0.5), 0.0, np.sqrt(0.5), 0.0]
    )
    builder.add_cylinder_collision(
        pose=upright, radius=radius, half_length=bottom / 2,
        material=physical_material, density=density,
    )
    if material is not None:
        builder.add_cylinder_visual(pose=upright, radius=radius, half_length=bottom / 2, material=material)
    segment_half = (radius - wall / 2) * np.tan(np.pi / sides)
    for angle in np.linspace(0, 2 * np.pi, sides, endpoint=False):
        position = [(radius - wall / 2) * np.cos(angle), (radius - wall / 2) * np.sin(angle), 0.0]
        pose = sapien.Pose(
            p=position, q=[np.cos(angle / 2), 0.0, 0.0, np.sin(angle / 2)]
        )
        half_size = [wall / 2, segment_half, half_height]
        builder.add_box_collision(
            pose=pose, half_size=half_size, material=physical_material, density=density
        )
        if material is not None:
            builder.add_box_visual(pose=pose, half_size=half_size, material=material)
    builder.initial_pose = sapien.Pose(p=[0.0, -2.0, 0.1])
    return builder.build(name=name)


def build_fork(scene, cfg, name="fork"):
    builder = scene.create_actor_builder()
    if "asset_id" in cfg:
        extent = ycb_half_extents(cfg)
        length = float(2 * extent[0])
        width = float(2 * extent[1])
        scale = np.broadcast_to(np.asarray(cfg["scale"], dtype=float), 3).tolist()
        model_dir = YCB_ROOT / "models" / cfg["asset_id"]
        material = None
        override = None
        if cfg.get("color") is not None:
            override = sapien.render.RenderMaterial(base_color=rgba(cfg["color"]))
        builder.add_visual_from_file(
            filename=str(model_dir / "textured.obj"), scale=scale, material=override
        )
    else:
        length = cfg["length"]
        width = cfg["width"]
        material = sapien.render.RenderMaterial(base_color=rgba(cfg["color"]))
    half_t = cfg["thickness"] / 2
    handle_half_t = cfg["handle_thickness"] / 2
    head_length = length * 0.32
    handle_length = length - head_length
    parts = [
        ([handle_length / 2, cfg["handle_width"] / 2, handle_half_t], [-head_length / 2, 0.0, 0.0])
    ]
    for y in np.linspace(
        -width / 2 + cfg["tine_width"] / 2,
        width / 2 - cfg["tine_width"] / 2,
        4,
    ):
        parts.append(
            ([head_length / 2, cfg["tine_width"] / 2, half_t],
             [handle_length / 2, float(y), half_t - handle_half_t])
        )
    for half_size, position in parts:
        pose = sapien.Pose(p=position)
        builder.add_box_collision(pose=pose, half_size=half_size)
        if material is not None:
            builder.add_box_visual(pose=pose, half_size=half_size, material=material)
    builder.initial_pose = sapien.Pose(p=[0.0, -2.2, 0.1])
    return builder.build(name=name)
