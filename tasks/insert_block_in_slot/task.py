"""Shape sorter: put each piece on the table into the hole of its own shape. One to three same-colored pieces (of a
cube, a cylinder, a triangular prism and a "+" cross) and, in a row, the holes for them plus sometimes empty ones
(square, round, triangular, "+"), all turned to random angles: each piece has to be picked out, turned to its hole (a
4 cm cube clears the 5 cm square hole only within about 14 degrees, the prism and the cross within about 10) and
lowered in. The cylinder also fits the square hole, so a piece can go into the wrong hole."""

import hashlib
import itertools
import os
import tempfile
from pathlib import Path

import numpy as np
import sapien
import torch
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose

from env.fr3_table_env import CONFIG as ENV_CONFIG, FRONT_TABLE_TOP_Z, load_task_config, rgba
from tasks.replacement_common import ReplacementEnv, actor

CONFIG = load_task_config(__file__)

PIECES = ("cube", "cylinder", "prism", "cross")  # piece k goes into slot k
SLOTS = ("square", "round", "triangle", "plus")
SYMMETRY = (np.pi / 2, None, 2 * np.pi / 3, np.pi / 2)  # turn that maps each piece (and its hole) onto itself; None: round


def prism_mesh(side, height):
    """Convex OBJ of an upright triangular prism (equilateral, edge `side`, corners at 90, 210 and 330 degrees),
    centred on its centroid."""
    root = Path(__file__).resolve().parents[2] / "outputs" / "shape_geometry"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"prism_{hashlib.sha256(f'{side}_{height}'.encode()).hexdigest()[:12]}.obj"
    if not path.exists():
        r = side / np.sqrt(3)
        corners = [(r * np.cos(a), r * np.sin(a)) for a in np.deg2rad([90, 210, 330])]
        lines = [f"v {x:.6f} {y:.6f} {z:.6f}" for z in (-height / 2, height / 2) for x, y in corners]
        lines += ["f 1 3 2", "f 4 5 6", "f 1 2 5 4", "f 2 3 6 5", "f 3 1 4 6"]
        with tempfile.NamedTemporaryFile(mode="w", dir=root, delete=False) as f:
            f.write("\n".join(lines) + "\n")
        os.replace(f.name, path)
    return str(path)


def yaw_quaternions(yaw):
    zero = torch.zeros_like(yaw)
    return torch.stack([torch.cos(yaw / 2), zero, zero, torch.sin(yaw / 2)], dim=1)


@register_env("InsertBlockInSlot-v1", max_episode_steps=CONFIG["episode"]["max_episode_steps"])
class InsertBlockInSlotEnv(ReplacementEnv):
    """Success: every piece on the table rests inside the hole of its own shape, released and still. Stage: pieces
    inserted (0-3). Events: `wrong_hole`, a piece inside another shape's hole; `on_rim`, a piece released and resting
    on top of a box (jammed or misaligned)."""

    config = CONFIG
    event_keys = ("wrong_hole", "on_rim")

    def _load_scene(self, options):
        super()._load_scene(options)
        cfg = self.config["objects"]
        hole, wall, half_h = cfg["hole_half_size"], cfg["wall_thickness"], cfg["box_height"] / 2
        side = hole + wall / 2
        # Square box: four walls around the hole; the table is the floor of every box.
        square = actor(self, "square_box", [
            ([wall / 2, hole + wall, half_h], [side, 0, half_h]),
            ([wall / 2, hole + wall, half_h], [-side, 0, half_h]),
            ([hole, wall / 2, half_h], [0, side, half_h]),
            ([hole, wall / 2, half_h], [0, -side, half_h]),
        ], cfg["box_color"], static=True)
        self.slots = [square, self.round_box(cfg, half_h), self.triangle_box(cfg, half_h), self.plus_box(cfg, half_h)]
        p = cfg["piece"]
        material = sapien.render.RenderMaterial(base_color=rgba(cfg["piece_color"]))
        self.pieces = []
        for name in PIECES:
            builder = self.scene.create_actor_builder()
            if name == "cube":
                builder.add_box_collision(half_size=[p["half_height"]] * 3, density=500)
                builder.add_box_visual(half_size=[p["half_height"]] * 3, material=material)
            elif name == "cylinder":
                upright = sapien.Pose(q=[np.sqrt(0.5), 0.0, np.sqrt(0.5), 0.0])
                builder.add_cylinder_collision(upright, radius=p["radius"], half_length=p["half_height"], density=500)
                builder.add_cylinder_visual(upright, radius=p["radius"], half_length=p["half_height"], material=material)
            elif name == "prism":
                mesh = prism_mesh(p["prism_side"], 2 * p["half_height"])
                builder.add_convex_collision_from_file(mesh, density=500)
                builder.add_visual_from_file(mesh, material=material)
            else:
                for arm in ([p["cross_half_length"], p["cross_half_width"], p["half_height"]],
                            [p["cross_half_width"], p["cross_half_length"], p["half_height"]]):
                    builder.add_box_collision(half_size=arm, density=500)
                    builder.add_box_visual(half_size=arm, material=material)
            builder.initial_pose = sapien.Pose(p=[0.0, -2.0, 0.1])
            self.pieces.append(builder.build(name=f"{name}_piece"))
        zeros = lambda: torch.zeros((self.num_envs, len(SLOTS)), dtype=torch.bool, device=self.device)
        self.piece_active, self.slot_active = zeros(), zeros()
        self.task_objects = tuple((s, cfg["slot_radius_bound"]) for s in self.slots)

    def round_box(self, cfg, half_h):
        """Ring of convex wall segments around a round hole of radius round_hole_radius."""
        from tasks.pour_marbles.geometry import visual_mesh, wall_mesh

        r, w = cfg["round_hole_radius"] + cfg["wall_thickness"], cfg["wall_thickness"]
        ring = dict(radius=r, base_radius=r, half_height=half_h, wall_thickness=w, wall_segments=32, bottom_thickness=0.001)
        builder = self.scene.create_actor_builder()
        lift = sapien.Pose(p=[0, 0, half_h])
        mesh = wall_mesh(ring)
        for angle in np.linspace(0, 2 * np.pi, 32, endpoint=False):
            builder.add_convex_collision_from_file(mesh, pose=lift * sapien.Pose(q=[np.cos(angle / 2), 0, 0, np.sin(angle / 2)]))
        builder.add_visual_from_file(visual_mesh(ring), pose=lift, material=sapien.render.RenderMaterial(base_color=rgba(cfg["box_color"])))
        builder.initial_pose = sapien.Pose(p=[0.0, -2.0, 0.1])
        return builder.build_kinematic(name="round_box")

    def triangle_box(self, cfg, half_h):
        """Three walls around an equilateral hole of edge triangle_hole_side (corners at 90, 210, 330 degrees)."""
        s, t = cfg["triangle_hole_side"], cfg["wall_thickness"]
        inradius, length = s / (2 * np.sqrt(3)), s + 2 * np.sqrt(3) * t
        builder = self.scene.create_actor_builder()
        material = sapien.render.RenderMaterial(base_color=rgba(cfg["box_color"]))
        for normal in np.deg2rad([-90.0, 30.0, 150.0]):
            pose = sapien.Pose(p=[(inradius + t / 2) * np.cos(normal), (inradius + t / 2) * np.sin(normal), half_h],
                               q=[np.cos(normal / 2), 0, 0, np.sin(normal / 2)])
            builder.add_box_collision(pose, half_size=[t / 2, length / 2, half_h])
            builder.add_box_visual(pose, half_size=[t / 2, length / 2, half_h], material=material)
        builder.initial_pose = sapien.Pose(p=[0.0, -2.0, 0.1])
        return builder.build_kinematic(name="triangle_box")

    def plus_box(self, cfg, half_h):
        """A square block with a "+" hole (arms plus_hole_half_length long, plus_hole_half_width wide): four corner
        blocks between the arms and four caps closing the arm ends."""
        a, w, t = cfg["plus_hole_half_length"], cfg["plus_hole_half_width"], cfg["wall_thickness"]
        h = a + t
        corner, cap = (h - w) / 2, (h + w) / 2
        parts = [([corner, corner, half_h], [sx * cap, sy * cap, half_h]) for sx in (-1, 1) for sy in (-1, 1)]
        parts += [([w, t / 2, half_h], [0, sy * (a + t / 2), half_h]) for sy in (-1, 1)]
        parts += [([t / 2, w, half_h], [sx * (a + t / 2), 0, half_h]) for sx in (-1, 1)]
        return actor(self, "plus_box", parts, cfg["box_color"], static=True)

    def in_hole(self, slot, piece):
        """(B,) mask: piece standing on the table inside the hole of slot k (an active slot)."""
        cfg = self.config["objects"]
        local = (self.slots[slot].pose.inv() * self.pieces[piece].pose).p
        flat = local[:, :2]
        if SLOTS[slot] == "square":
            within = (flat.abs() < cfg["hole_half_size"]).all(dim=1)
        elif SLOTS[slot] == "round":
            within = flat.norm(dim=1) < cfg["round_hole_radius"]
        elif SLOTS[slot] == "triangle":
            within = flat.norm(dim=1) < cfg["triangle_hole_side"] / np.sqrt(3)
        else:
            a, w = cfg["plus_hole_half_length"], cfg["plus_hole_half_width"]
            x, y = flat[:, 0].abs(), flat[:, 1].abs()
            within = ((x < a) & (y < w)) | ((x < w) & (y < a))
        return within & (local[:, 2] < cfg["piece"]["half_height"] + 0.005) & self.slot_active[:, slot]

    def _initialize_episode(self, env_idx, options):
        super()._initialize_episode(env_idx, options)
        cfg, rand = self.config["objects"], self.config["randomization"]
        bound, piece_bound = cfg["slot_radius_bound"], cfg["piece"]["radius_bound"]
        layouts = []
        for index in env_idx.tolist():
            rng = self._batched_episode_rng[index]
            for _ in range(1000):
                # 1-3 pieces; their holes plus, up to 3, randomly some empty ones, in a row in random order.
                # Which pieces cycle with the episode seed: the count runs through piece_count, and for each count
                # through all its combinations, so consecutive seeds give every piece and every count equally often.
                seed, counts = int(self._episode_seed[index]), rand["piece_count"]
                combos = list(itertools.combinations(range(len(PIECES)), counts[seed % len(counts)]))
                pieces = list(combos[(seed // len(counts)) % len(combos)])
                count = int(rng.randint(len(pieces), rand["max_boxes"] + 1))
                slots = pieces + [k for k in rng.permutation(len(SLOTS)).tolist() if k not in pieces][: count - len(pieces)]
                order = rng.permutation(slots).tolist()
                yaw = np.deg2rad(rng.uniform(-rand["box_yaw_degrees"], rand["box_yaw_degrees"]))
                if count == 1:
                    center = np.array([rng.uniform(*rand["box_x"]), rng.uniform(*rand["box_y"])])
                else:
                    center = np.array([rng.uniform(*rand["row_x"]), rng.uniform(*rand["row_y"])])
                along = np.array([np.cos(yaw), np.sin(yaw)])
                slot_xy = {k: center + along * (i - (count - 1) / 2) * rand["slot_spacing"] for i, k in enumerate(order)}
                # Pieces clear of every box and far enough apart for the open fingers.
                placed = {}
                for k in pieces:
                    for _ in range(200):
                        xy = np.array([rng.uniform(*rand["piece_x"]), rng.uniform(*rand["piece_y"])])
                        if (min(np.linalg.norm(xy - q) for q in slot_xy.values()) >= bound + piece_bound + rand["min_distance"]
                                and all(np.linalg.norm(xy - q) >= rand["piece_gap"] for q in placed.values())):
                            placed[k] = xy
                            break
                if len(placed) == len(pieces):
                    break
            else:
                raise ValueError("no slot/piece layout fits; check the randomization config")
            layouts.append((slot_xy, yaw, placed))
        n = len(env_idx)
        ground = ENV_CONFIG["ground"]["altitude"]
        half = cfg["piece"]["half_height"]
        yaws = torch.tensor([layout[1] for layout in layouts], dtype=torch.float32, device=self.device)
        slot_active = torch.zeros((n, len(SLOTS)), dtype=torch.bool)
        piece_active = torch.zeros((n, len(PIECES)), dtype=torch.bool)
        for k in range(len(SLOTS)):
            slot_p = torch.tensor([[3.0 + 0.3 * k, -3.0, ground]] * n)  # unused boxes and pieces parked off the table
            piece_p = torch.tensor([[-2.5 - 0.2 * k, 3.5, ground + half]] * n)
            for row, (slot_xy, _, placed) in enumerate(layouts):
                if k in slot_xy:
                    slot_p[row] = torch.tensor([*slot_xy[k], FRONT_TABLE_TOP_Z])
                    slot_active[row, k] = True
                if k in placed:
                    piece_p[row] = torch.tensor([*placed[k], FRONT_TABLE_TOP_Z + half])
                    piece_active[row, k] = True
            self.slots[k].set_pose(Pose.create_from_pq(p=slot_p.to(self.device), q=yaw_quaternions(yaws)))
            piece_yaw = self._uniform(env_idx, -np.pi, np.pi).to(self.device)
            self.pieces[k].set_pose(Pose.create_from_pq(p=piece_p.to(self.device), q=yaw_quaternions(piece_yaw)))
            self.pieces[k].set_linear_velocity(torch.zeros((n, 3), device=self.device))
            self.pieces[k].set_angular_velocity(torch.zeros((n, 3), device=self.device))
        self.slot_active[env_idx] = slot_active.to(self.device)
        self.piece_active[env_idx] = piece_active.to(self.device)

    def _measure(self):
        cfg = self.config["objects"]
        top, half = cfg["box_height"], cfg["piece"]["half_height"]
        n = len(PIECES)
        inserted = torch.stack([self.in_hole(k, k) for k in range(n)], dim=1) & self.piece_active
        wrong = torch.stack([self.in_hole(j, k) & self.piece_active[:, k] for k in range(n) for j in range(n) if j != k],
                            dim=1).any(dim=1)
        released = torch.stack([self.released(p) for p in self.pieces], dim=1)
        still = torch.stack([self.still(p) for p in self.pieces], dim=1)
        on_box = torch.stack([torch.stack([((p.pose.p - s.pose.p)[:, :2].norm(dim=1) < cfg["slot_radius_bound"])
                                           & self.slot_active[:, j] for j, s in enumerate(self.slots)], dim=1).any(dim=1)
                              for p in self.pieces], dim=1)
        high = torch.stack([p.pose.p[:, 2] > FRONT_TABLE_TOP_Z + top for p in self.pieces], dim=1)
        lifted = torch.stack([p.pose.p[:, 2] > FRONT_TABLE_TOP_Z + half + 0.02 for p in self.pieces], dim=1)
        fell = torch.stack([p.pose.p[:, 2] < FRONT_TABLE_TOP_Z - 0.03 for p in self.pieces], dim=1)
        done = (inserted | ~self.piece_active).all(dim=1)
        return dict(
            ready=done & (released | ~self.piece_active).all(dim=1) & (still | ~self.piece_active).all(dim=1),
            stage=inserted.sum(dim=1).int(),
            pieces=self.piece_active.sum(dim=1),
            pieces_inserted=inserted.sum(dim=1),
            slots=self.slot_active.sum(dim=1),
            piece_lifted=(lifted & self.piece_active).any(dim=1),
            wrong_hole=wrong,
            on_rim=(on_box & high & released & still & self.piece_active).any(dim=1),
            off_table=(fell & self.piece_active).any(dim=1),
        )


def solve(planner, mode=None):
    """Each piece in turn (cube, cylinder, prism, cross): grip it near its top (the cube across two faces, the prism
    across a face and the opposite edge, the cross across the ends of one arm), lift it above the boxes, turn it the smallest way onto its hole, lower it
    demo.insert_depth into the hole, release (the fingers stay above the walls) and lift. With demo.look_steps it first
    pauses above the hole and re-aims from the piece's measured pose."""
    from scipy.spatial.transform import Rotation
    from tasks.failure_solvers import row
    from tasks.generate_demos import CLOSED, OPEN, make_pose, rotation, top_down, wrap

    env = planner.base
    cfg, demo = env.config["objects"], env.config["demo"]
    half, top = cfg["piece"]["half_height"], FRONT_TABLE_TOP_Z + cfg["box_height"]
    yaw_of = lambda actor: rotation(actor.pose.sp).as_euler("xyz")[2]
    active = row(env.piece_active)
    for k in range(len(PIECES)):
        if not active[k]:
            continue
        piece, slot = env.pieces[k], env.slots[k]
        start = row(piece.pose.p)
        # Fingers across two cube faces; for the prism along an altitude (a face and the opposite edge).
        grip = {0: wrap(yaw_of(piece), np.pi / 2), 1: 0.0, 2: wrap(yaw_of(piece) + np.pi / 2, np.pi / 3),
                3: wrap(yaw_of(piece), np.pi / 2)}[k]
        hand = top_down(grip)
        grasp_z = start[2] + half - demo["grasp_depth"]
        planner.speed = planner.max_speed
        planner.move_to(make_pose([*start[:2], grasp_z + 0.10], hand), max_steps=20, pos_tol=0.006)
        planner.speed = planner.contact_speed
        planner.move_to(make_pose([*start[:2], grasp_z], hand), max_steps=20, pos_tol=0.003)
        planner.set_gripper(CLOSED, steps=6)
        planner.speed = planner.max_speed
        tcp, held = planner.tcp(), row(piece.pose.p)
        above = top + demo["carry_clearance"] + half + (tcp.p[2] - held[2])  # TCP height with the piece above the boxes
        planner.move_to(make_pose([*tcp.p[:2], above], hand), max_steps=10, pos_tol=0.01)
        turn = 0.0 if SYMMETRY[k] is None else wrap(yaw_of(slot) - yaw_of(piece), SYMMETRY[k])
        spin = Rotation.from_euler("z", turn)
        tcp, held = planner.tcp(), row(piece.pose.p)
        offset = spin.apply(tcp.p - held)  # TCP relative to the piece centre after the turn
        goal = np.array([*row(slot.pose.p)[:2], 0.0]) + offset
        hand = spin * rotation(tcp)
        planner.move_to(make_pose([*goal[:2], above], hand), max_steps=20, pos_tol=0.004)
        if demo.get("look_steps"):
            # Look into the hole, then re-aim from the piece's measured pose (it can shift in the grasp while carried).
            planner.idle(demo["look_steps"])
            tcp, held = planner.tcp(), row(piece.pose.p)
            turn = 0.0 if SYMMETRY[k] is None else wrap(yaw_of(slot) - yaw_of(piece), SYMMETRY[k])
            spin = Rotation.from_euler("z", turn)
            offset = spin.apply(tcp.p - held)
            goal = np.array([*row(slot.pose.p)[:2], 0.0]) + offset
            hand = spin * rotation(tcp)
            planner.move_to(make_pose([*goal[:2], above], hand), max_steps=20, pos_tol=0.003)
        planner.speed = planner.contact_speed
        release_z = top - demo["insert_depth"] + half + offset[2]
        planner.move_to(make_pose([*goal[:2], release_z], hand), max_steps=20, pos_tol=0.003)
        planner.set_gripper(OPEN, steps=6)
        planner.move_to(make_pose([*goal[:2], release_z + 0.10], hand), max_steps=10, pos_tol=0.01)
    planner.speed = planner.max_speed
    return planner.idle(until_success=True)
