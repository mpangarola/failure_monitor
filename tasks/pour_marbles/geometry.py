"""Generate a convex, tapered wall segment from the configured bowl dimensions."""

import hashlib
import json
import os
from pathlib import Path
import tempfile
import numpy as np


def wall_mesh(cfg):
    dimensions = {
        key: cfg[key]
        for key in (
            "radius",
            "base_radius",
            "half_height",
            "wall_thickness",
            "wall_segments",
        )
    }
    key = hashlib.sha256(json.dumps(dimensions, sort_keys=True).encode()).hexdigest()[
        :16
    ]
    root = Path(__file__).resolve().parents[2] / "outputs" / "bowl_geometry"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"wall_{key}.obj"
    if path.exists():
        return str(path)
    r, base, h, w, n = (
        dimensions[k]
        for k in (
            "radius",
            "base_radius",
            "half_height",
            "wall_thickness",
            "wall_segments",
        )
    )
    if not 0 < w < base <= r or h <= 0 or n < 8:
        raise ValueError("Invalid tapered bowl dimensions")
    vertices = []
    for z, outer in [(-h, base), (h, r)]:
        for radius in [outer - w, outer]:
            for a in [-np.pi / n, np.pi / n]:
                vertices.append([radius * np.cos(a), radius * np.sin(a), z])
    faces = [
        (0, 2, 3, 1),
        (4, 5, 7, 6),
        (0, 1, 5, 4),
        (2, 6, 7, 3),
        (0, 4, 6, 2),
        (1, 3, 7, 5),
    ]
    content = "".join("v " + " ".join(map(str, v)) + "\n" for v in vertices) + "".join(
        "f " + " ".join(str(i + 1) for i in f) + "\n" for f in faces
    )
    with tempfile.NamedTemporaryFile(mode="w", dir=root, delete=False) as f:
        f.write(content)
        temporary = f.name
    os.replace(temporary, path)
    return str(path)


def visual_mesh(cfg, segments=96):
    """Smooth render mesh of the whole bowl: its (r, z) profile -- outer wall, rim, inner wall, floor, underside --
    revolved, each surface with its own normals, so walls shade round instead of as flat panels. Collision keeps the
    convex wall segments of wall_mesh."""
    r, base, h, w, floor = (cfg[k] for k in ("radius", "base_radius", "half_height", "wall_thickness", "bottom_thickness"))
    key = hashlib.sha256(json.dumps([r, base, h, w, floor, segments]).encode()).hexdigest()[:16]
    root = Path(__file__).resolve().parents[2] / "outputs" / "bowl_geometry"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"visual_{key}.obj"
    if path.exists():
        return str(path)
    # surfaces as (r, z) polylines, ordered so that the outward normal is on the left of the direction of travel
    surfaces = [[(0.0, -h), (base, -h)],                              # underside
                [(base, -h), (r, h)],                                  # outer wall
                [(r, h), (r - w, h)],                                  # rim
                [(r - w, h), (base - w, -h + floor)],                  # inner wall
                [(base - w, -h + floor), (0.0, -h + floor)]]           # floor
    angles = np.linspace(0.0, 2 * np.pi, segments, endpoint=False)
    vertices, normals, faces = [], [], []
    for surface in surfaces:
        (r0, z0), (r1, z1) = surface
        d = np.array([r1 - r0, z1 - z0]); n = np.array([d[1], -d[0]]) / np.linalg.norm(d)  # right-hand normal
        start = len(vertices)
        for rr, zz in surface:
            for a in angles:
                vertices.append([rr * np.cos(a), rr * np.sin(a), zz])
                normals.append([n[0] * np.cos(a), n[0] * np.sin(a), n[1]])
        for i in range(segments):
            j = (i + 1) % segments
            a, b, c, e = start + i, start + j, start + segments + j, start + segments + i
            faces.append((a, b, c, e))
    lines = [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in vertices]
    lines += [f"vn {x:.6f} {y:.6f} {z:.6f}" for x, y, z in normals]
    lines += ["f " + " ".join(f"{i + 1}//{i + 1}" for i in face) for face in faces]
    with tempfile.NamedTemporaryFile(mode="w", dir=root, delete=False) as f:
        f.write("\n".join(lines) + "\n")
        temporary = f.name
    os.replace(temporary, path)
    return str(path)
