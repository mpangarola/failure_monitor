"""Furniture-style cabinet materials and physically matching decorative geometry."""

import sapien
from env.fr3_table_env import rgba


def panel(builder, half, center, color, roughness=0.55, metallic=0.0):
    material = sapien.render.RenderMaterial(
        base_color=rgba(color), roughness=roughness, metallic=metallic
    )
    pose = sapien.Pose(p=center)
    builder.add_box_collision(pose=pose, half_size=half, density=500)
    builder.add_box_visual(pose=pose, half_size=half, material=material)


def cabinet(root, tray):
    walnut = [0.24, 0.115, 0.055]
    edge = [0.16, 0.065, 0.027]
    interior = [0.76, 0.70, 0.57]
    # Compact walnut carcass; the top sits just above the loaded cube's swept volume.
    for x in [-0.108, 0.108]:
        panel(root, [0.008, 0.11, 0.05], [x, 0, 0.05], walnut)
    panel(root, [0.116, 0.11, 0.008], [0, 0, 0.108], walnut)
    panel(root, [0.116, 0.008, 0.05], [0, 0.118, 0.05], edge)
    panel(root, [0.10, 0.10, 0.004], [0, 0, 0.004], edge)
    # Light tray interior provides contrast against the blue block.
    panel(tray, [0.095, 0.10, 0.006], [0, 0, 0.012], interior)
    for x in [-0.095, 0.095]:
        panel(tray, [0.006, 0.10, 0.025], [x, 0, 0.043], interior)
    panel(tray, [0.10, 0.006, 0.025], [0, 0.10, 0.043], interior)
    panel(tray, [0.10, 0.008, 0.040], [0, -0.10, 0.047], walnut)
    # A real connected pull: two dark stand-offs and a satin brass grip.
    for x in [-0.018, 0.018]:
        panel(
            tray,
            [0.005, 0.010, 0.006],
            [x, -0.117, 0.055],
            [0.12, 0.10, 0.08],
            0.3,
            0.7,
        )
    panel(
        tray, [0.025, 0.012, 0.012], [0, -0.13, 0.055], [0.56, 0.40, 0.18], 0.28, 0.75
    )
