"""Pour marbles from a cup into a wide bowl and return the cup to its pad."""

import numpy as np
import sapien
import torch

from env.fr3_table_env import CONFIG as ENV_CONFIG, FRONT_TABLE_TOP_Z, load_task_config, rgba
from mani_skill.utils import common
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose
from tasks.failure_env import FailureTaskEnv, on_table

CONFIG = load_task_config(__file__)


def hex_points(radius, spacing):
    """Centers of a hexagonal grid with the given spacing that lie inside a circle of the given radius."""
    points = []
    for row in range(-int(radius / spacing) - 1, int(radius / spacing) + 2):
        y = row * spacing * np.sqrt(3) / 2
        for col in range(-int(radius / spacing) - 2, int(radius / spacing) + 3):
            x = (col + 0.5 * (row % 2)) * spacing
            if x * x + y * y <= radius * radius:
                points.append((x, y))
    return sorted(points, key=lambda p: p[0] ** 2 + p[1] ** 2)


def flat(v):
    """Unit horizontal part of a 3-vector."""
    return np.array([v[0], v[1], 0.0]) / np.linalg.norm(v[:2])


def lowest_rim_direction(turn):
    """Horizontal direction, in the upright cup's frame, of the rim point that is lowest after the cup turns by the
    scipy Rotation `turn`: the rim point r (r . z = 0) minimizing z . (R r) lies along -(R^T z) projected flat."""
    return -flat(turn.inv().apply([0.0, 0.0, 1.0]))


def build_bowl(scene, cfg, color, name):
    """Flared ceramic vessel: one smooth render mesh, convex wall segments plus a base disc for collision, and a
    grip tab only if cfg has handle_half_size."""
    from tasks.pour_marbles.geometry import visual_mesh, wall_mesh

    builder = scene.create_actor_builder()
    material = sapien.render.RenderMaterial(base_color=rgba(color), roughness=0.35, metallic=0.0)
    physical = sapien.physx.PhysxMaterial(cfg["static_friction"], cfg["dynamic_friction"], 0.0)
    h, floor, sides = cfg["half_height"], cfg["bottom_thickness"], cfg["wall_segments"]
    upright = sapien.Pose(p=[0.0, 0.0, -h + floor / 2], q=[np.sqrt(0.5), 0.0, np.sqrt(0.5), 0.0])
    builder.add_cylinder_collision(pose=upright, radius=cfg["base_radius"], half_length=floor / 2, material=physical, density=cfg["density"])
    mesh = wall_mesh(cfg)
    for angle in np.linspace(0, 2 * np.pi, sides, endpoint=False):
        pose = sapien.Pose(q=[np.cos(angle / 2), 0., 0., np.sin(angle / 2)])
        builder.add_convex_collision_from_file(mesh, pose=pose, material=physical, density=cfg["density"])
    builder.add_visual_from_file(visual_mesh(cfg), material=material)
    if "handle_half_size" in cfg:
        handle = sapien.Pose(p=[0., -cfg["handle_offset"], .015])
        half = cfg["handle_half_size"]
        builder.add_box_collision(pose=handle, half_size=half, material=physical, density=cfg["density"])
        builder.add_box_visual(pose=handle, half_size=half, material=material)
        # A short connector joins the grip tab to the rim.
        connector = sapien.Pose(p=[0., -(cfg["radius"] + cfg["handle_offset"])/2, .015])
        builder.add_box_collision(pose=connector, half_size=[.014,(cfg["handle_offset"]-cfg["radius"])/2 + .003,.007], material=physical, density=cfg["density"])
        builder.add_box_visual(pose=connector, half_size=[.014,(cfg["handle_offset"]-cfg["radius"])/2 + .003,.007], material=material)
    builder.initial_pose = sapien.Pose(p=[0.0, -2.0, 0.1])
    actor = builder.build(name=name)
    # Torsional friction at the finger pads, so two pad contacts do not act as a hinge for the poured cup.
    for body in actor._bodies:
        for shape in body.get_collision_shapes():
            shape.set_patch_radius(cfg["patch_radius"])
            shape.set_min_patch_radius(cfg["patch_radius"])
    return actor


@register_env("PourMarbles-v1", max_episode_steps=CONFIG["episode"]["max_episode_steps"])
class PourMarblesFR3Env(FailureTaskEnv):
    """All marbles end inside the target bowl and the source bowl stands upright on its square, released.

    Constructor kwargs: min_marbles / max_marbles bound the marble count drawn per episode (default from config);
    reset(options={"num_marbles": n}) forces it. Fail: a marble lands outside both cups, a cup tips over, or timeout;
    failure_onset_step is the first step a marble rests outside the cups (or the cup tipped).
    """

    config = CONFIG
    PARAMS = dict(min_marbles=CONFIG["objects"]["min_marbles"], max_marbles=CONFIG["objects"]["max_marbles"])

    def _load_scene(self, options: dict):
        super()._load_scene(options)
        cfg = self.config["objects"]
        cup = cfg["cup"]
        self.cup_radius, self.cup_half_height = cup["radius"], cup["half_height"]
        self.cup_inner_radius = cup["radius"] - cup["wall_thickness"]
        self.cup_floor = cup["bottom_thickness"]
        self.source = build_bowl(self.scene, cup, cfg["source_color"], "source_bowl")
        self.target_cfg = cfg.get("target_bowl", cup)
        self.target_half_height = self.target_cfg["half_height"]
        self.target = build_bowl(self.scene, self.target_cfg, cfg["target_color"], "target_bowl")
        builder = self.scene.create_actor_builder()
        builder.add_box_visual(half_size=[cfg["pad_half_size"], cfg["pad_half_size"], 0.0005],
                               material=sapien.render.RenderMaterial(base_color=rgba(cfg["pad_color"])))
        builder.initial_pose = sapien.Pose(p=[0.0, -2.0, 0.1])
        self.pad = builder.build_kinematic(name="cup_pad")
        r = cfg["marble_radius"]
        material = sapien.physx.PhysxMaterial(cfg["marble_friction"], cfg["marble_friction"], 0.0)
        self.marbles = []
        for i in range(self.max_marbles):
            builder = self.scene.create_actor_builder()
            builder.add_sphere_collision(radius=r, material=material, density=cfg["marble_density"])
            builder.add_sphere_visual(radius=r, material=sapien.render.RenderMaterial(base_color=rgba(cfg["marble_color"])))
            builder.initial_pose = sapien.Pose(p=[*self._parked_xy(i), ENV_CONFIG["ground"]["altitude"] + r])
            self.marbles.append(builder.build(name=f"marble_{i}"))
        self.slots = hex_points(cup["base_radius"] - cup["wall_thickness"] - r - 0.0015, 2 * r + 0.0015)
        zeros = lambda dtype=torch.bool, fill=0: torch.full((self.num_envs,), fill, dtype=dtype, device=self.device)
        self.active = torch.zeros((self.num_envs, self.max_marbles), dtype=torch.bool, device=self.device)
        self.pad_xy = torch.zeros((self.num_envs, 2), device=self.device)
        self.spill_step = zeros(torch.int32, -1)
        self.tipped_step = zeros(torch.int32, -1)
        self.task_objects = ((self.source, self.cup_radius), (self.target, self.target_cfg["radius"]))

    def _parked_xy(self, i):
        x, y = self.config["objects"]["parked_xy"]
        return [x - 0.05 * i, y]

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)
        cfg, rand = self.config["objects"], self.config["randomization"]
        b = len(env_idx)
        self.spill_step[env_idx] = -1
        self.tipped_step[env_idx] = -1
        pad = max(cfg["pad_half_size"], self.cup_radius + .045)
        source_xy, target_xy = torch.zeros((b, 2)), torch.zeros((b, 2))
        for row, index in enumerate(common.to_numpy(env_idx).tolist()):
            one = np.array([index])
            for _ in range(50):  # a source near a corner can leave no room for the target: draw the pair again
                source = self._sample_workspace_xy(one, valid=lambda xy, idx: self._table_clear(xy, pad))
                distance = lambda xy: torch.linalg.norm(xy - source, axis=1)
                try:
                    back = -source[0] / torch.linalg.norm(source[0])  # the hand comes in radially, from the robot side
                    along = lambda xy: ((xy - source) @ back).clamp(0.0, 0.3)
                    corridor = lambda xy: torch.linalg.norm(xy - source - along(xy)[:, None] * back, axis=1)
                    target = self._sample_workspace_xy(one, valid=lambda xy, idx: self._table_clear(
                        xy, self.target_cfg["radius"] + .045) & (distance(xy) >= rand["min_cup_distance"]) & (
                        distance(xy) <= rand["max_cup_distance"]) & (corridor(xy) > self.config["demo"]["target_clearance"]))
                    break
                except RuntimeError:
                    continue
            else:
                raise RuntimeError("no source/target bowl pair fits; check the pour_marbles randomization config")
            source_xy[row], target_xy[row] = source[0], target[0]
        forced = self._option(options, "num_marbles", env_idx)
        # Marble count cycles with the episode seed, so consecutive seeds cover every count equally.
        span = self.max_marbles - self.min_marbles + 1
        counts = [int(f) if f is not None else self.min_marbles + int(self._episode_seed[i]) % span
                  for f, i in zip(forced, common.to_numpy(env_idx).tolist())]
        active = torch.zeros((b, self.max_marbles), dtype=torch.bool)
        for row, n in enumerate(counts):
            active[row, :n] = True
        self.active[env_idx] = active.to(self.device)
        z0 = FRONT_TABLE_TOP_Z
        with torch.device(self.device):
            source_xy, target_xy = source_xy.to(self.device), target_xy.to(self.device)
            for cup, xy in ((self.source, source_xy), (self.target, target_xy)):
                half_height = self.cup_half_height if cup is self.source else self.target_half_height
                p = torch.full((b, 3), z0 + half_height)
                p[:, :2] = xy
                yaw = torch.atan2(xy[:,1], xy[:,0]) - np.pi/2
                q = torch.stack([torch.cos(yaw/2), torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw/2)],dim=1)
                cup.set_pose(Pose.create_from_pq(p=p,q=q))
                cup.set_linear_velocity(torch.zeros((b, 3)))
                cup.set_angular_velocity(torch.zeros((b, 3)))
            self.pad_xy[env_idx] = source_xy
            pad = torch.full((b, 3), z0 + 0.0006)
            pad[:, :2] = source_xy
            self.pad.set_pose(Pose.create_from_pq(p=pad))
            r = cfg["marble_radius"]
            per_layer = len(self.slots)
            for i, marble in enumerate(self.marbles):
                layer, slot = divmod(i, per_layer)
                p = torch.zeros((b, 3))
                p[:, :2] = source_xy + torch.tensor(self.slots[slot], dtype=torch.float32)
                p[:, 2] = z0 + self.cup_floor + r + 0.001 + layer * (2 * r + 0.002)
                parked = torch.tensor([*self._parked_xy(i), ENV_CONFIG["ground"]["altitude"] + r])
                p = torch.where(active[:, i:i + 1].to(self.device), p, parked)
                marble.set_pose(Pose.create_from_pq(p=p))
                marble.set_linear_velocity(torch.zeros((b, 3)))
                marble.set_angular_velocity(torch.zeros((b, 3)))
        self._place_distractors(env_idx)

    def marbles_in(self, cup, positions):
        """(B, N) mask of marble centers inside the cup, in the cup's own frame."""
        local = (positions - cup.pose.p[:, None, :]) @ cup.pose.to_transformation_matrix()[:, :3, :3]
        radial = torch.linalg.norm(local[..., :2], dim=-1)
        cfg = self.config["objects"]["cup"] if cup is self.source else self.target_cfg
        h = cfg["half_height"]
        fraction = ((local[...,2] + h) / (2*h)).clamp(0.,1.)
        inner = cfg["base_radius"] - cfg["wall_thickness"] + fraction * (cfg["radius"] - cfg["base_radius"])
        inner = inner * np.cos(np.pi/cfg["wall_segments"])
        return (radial <= inner - self.config["success"]["inside_margin"]) & (
            local[..., 2] >= -h) & (local[..., 2] <= h)

    @staticmethod
    def tilt(actor):
        """Angle in degrees between the actor's z axis and world up."""
        up = actor.pose.to_transformation_matrix()[:, 2, 2]
        return torch.rad2deg(torch.arccos(up.clamp(-1.0, 1.0)))

    def _measure(self):
        tol, cfg = self.config["success"], self.config["objects"]
        positions = torch.stack([m.pose.p for m in self.marbles], dim=1)
        speeds = torch.stack([torch.linalg.norm(m.linear_velocity, dim=1) for m in self.marbles], dim=1)
        in_target = self.marbles_in(self.target, positions) & self.active
        in_source = self.marbles_in(self.source, positions) & self.active
        r = cfg["marble_radius"]
        low = positions[..., 2] < FRONT_TABLE_TOP_Z + 3 * r
        off = ~on_table(positions[..., :2].reshape(-1, 2)).reshape(self.num_envs, -1) | low
        spilled = self.active & ~in_target & ~in_source & off & (speeds < 0.5)
        source_xy = self.source.pose.p[:, :2]
        bottom = self.source.pose.p[:, 2] - self.cup_half_height
        on_pad = ((source_xy - self.pad_xy).abs() <= cfg["pad_half_size"]).all(dim=1) & ((bottom - FRONT_TABLE_TOP_Z).abs() < 0.005)
        released = self.agent.finger_contact_force(self.source) < tol["release_contact_force"]
        source_tilt, target_tilt = self.tilt(self.source), self.tilt(self.target)
        return dict(
            num_marbles=self.active.sum(dim=1),
            marbles_in_target=in_target.sum(dim=1),
            marbles_in_source=in_source.sum(dim=1),
            marbles_spilled=spilled.sum(dim=1),
            is_grasped=self.agent.is_grasping(self.source),
            is_released=released,
            source_on_pad=on_pad,
            source_upright=source_tilt <= tol["upright_degrees"],
            source_tilt_deg=source_tilt,
            target_tilt_deg=target_tilt,
            cup_tipped=((source_tilt > tol["fail_tilt_degrees"]) & released) | (target_tilt > tol["fail_tilt_degrees"]),
        )

    def _track(self, state, step):
        self.spill_step = torch.where((state["marbles_spilled"] > 0) & (self.spill_step < 0), step, self.spill_step)
        self.tipped_step = torch.where(state["cup_tipped"] & (self.tipped_step < 0), step, self.tipped_step)

    def _outcome(self, state, step):
        # Stacked marbles jitter in PhysX, so "at rest" is the success hold (hold_steps in a row), not a speed test.
        ready = (state["marbles_in_target"] == state["num_marbles"]) & state["source_on_pad"] & state["source_upright"] & (
            state["is_released"])
        timeout = step >= self.config["episode"]["max_episode_steps"]
        fail = (self.spill_step >= 0) | (self.tipped_step >= 0) | (timeout & ~ready)
        onset = torch.where(self.spill_step >= 0, self.spill_step, torch.where(self.tipped_step >= 0, self.tipped_step, step))
        return ready, fail, onset

    def _get_obs_extra(self, info):
        obs = super()._get_obs_extra(info)
        if self.obs_mode_struct.use_state:
            obs["source_pose"] = self.source.pose.raw_pose
            obs["target_pose"] = self.target.pose.raw_pose
        return obs


def solve(planner, mode=None):
    """Side-grasp the source cup along the radial direction, lift it beside the target, roll the wrist about the
    approach axis (the last joint, so the arm never reconfigures) so the cup turns around its lip held over the
    target in one continuous motion while the marbles run out, roll back the same way, set the cup down on its pad
    and back away. The roll direction turns the mouth toward the target bowl, so it follows from the visible scene."""
    from scipy.spatial.transform import Rotation
    from tasks.failure_solvers import row, side_grasp
    from tasks.generate_demos import CLOSED, OPEN, make_pose, sweep

    env = planner.base
    demo = env.config["demo"]
    r, h, r_in = env.cup_radius, env.cup_half_height, env.cup_inner_radius
    table, target_top = FRONT_TABLE_TOP_Z, FRONT_TABLE_TOP_Z + 2 * env.target_half_height
    cup, target = row(env.source.pose.p), row(env.target.pose.p)
    theta = np.deg2rad(demo["pour_degrees"])
    up = np.array([0.0, 0.0, 1.0])

    # Points of the cup (both rims) and of the hand (finger tips, palm, wrist) in the hand frame at the grasp, so the
    # pour can keep all of them above the target bowl.
    rim = [np.array([r * np.cos(a), r * np.sin(a), z]) for a in np.linspace(0, 2 * np.pi, 16, endpoint=False) for z in (-h, h)]
    # FR3 hand in the TCP frame (y: finger axis, z: approach): the housing is about 20 x 7 cm from the flange (10.3 cm
    # behind the TCP) to the finger base, the open fingers reach the TCP.
    hand_points = [np.array([x, y, z]) for x in (-0.035, 0.035) for y in (-0.10, 0.0, 0.10) for z in (-0.045, -0.103)]
    hand_points += [np.array([x, y, 0.0]) for x in (-0.012, 0.012) for y in (-0.045, 0.045)]

    def pour_pose(hand, cup_in_hand, side, angle, fraction):
        """TCP pose with the cup rolled by side * angle about the approach axis, its lip (the rim point lowest at the
        full roll) carried from beside the target to above the target center (horizontally by min(1, 2 fraction)),
        and the whole cup and hand demo.bowl_clearance above the target bowl's rim, so nothing touches the bowl."""
        axis = hand.apply(up)
        full = Rotation.from_rotvec(axis * side * theta)
        # e: the rim point that ends lowest (the lip); d: where the mouth points after the full roll.
        e, d = lowest_rim_direction(full), flat(full.apply(up))
        lip_in_hand = cup_in_hand + hand.inv().apply(e * r_in + [0, 0, h])
        start = target[:2] - d[:2] * (2 * r + 0.015 - r_in)
        end = target[:2] - d[:2] * demo["lip_offset"]
        rot = Rotation.from_rotvec(axis * side * angle) * hand
        lip = start + (end - start) * min(1.0, 2 * fraction)
        body = [rot.apply(cup_in_hand + hand.inv().apply(q)) for q in rim] + [rot.apply(q) for q in hand_points]
        z = target_top + demo["bowl_clearance"] - min(q[2] for q in body)
        return make_pose([*(lip - rot.apply(lip_in_hand)[:2]), z], rot)

    grasp = np.array([*cup[:2], table + demo["grasp_height"]])
    radial = np.arctan2(cup[1], cup[0])
    hand = side_grasp(np.array([np.cos(radial), np.sin(radial)]), np.deg2rad(demo["grasp_pitch_degrees"]))
    approach = hand.apply(up)
    mouth = lambda side: flat(Rotation.from_rotvec(approach * side * theta).apply(up))
    side = 1.0 if mouth(1.0) @ (target - cup) >= mouth(-1.0) @ (target - cup) else -1.0
    planner.labels["pour_side"] = side
    behind = grasp - approach * demo["approach_distance"]
    planner.move_to(make_pose(behind + [0, 0, 0.12], hand), max_steps=10, pos_tol=0.01, rot_tol=0.08)
    planner.move_to(make_pose(behind + [0, 0, 0.03], hand), max_steps=20, pos_tol=0.006, rot_tol=0.05)
    planner.speed = planner.contact_speed
    planner.move_to(make_pose(behind, hand), max_steps=20, pos_tol=0.004)
    planner.move_to(make_pose(grasp, hand), max_steps=40, pos_tol=0.003)
    planner.set_gripper(CLOSED, steps=6)
    planner.speed = planner.max_speed
    tcp = planner.tcp()
    cup_in_hand = hand.inv().apply(row(env.source.pose.p) - tcp.p)
    lift_z = target_top + demo["carry_clearance"] + h + (tcp.p[2] - row(env.source.pose.p)[2])
    planner.move_to(make_pose([*tcp.p[:2], lift_z], hand), max_steps=10)
    planner.move_to(pour_pose(hand, cup_in_hand, side, 0.0, 0.0), max_steps=20, rot_tol=0.05)
    # One continuous roll out to theta and one back, each with a single smooth speed profile: slow enough that the
    # marbles run out while the cup turns, and no stops on the way.
    roll = lambda angle: pour_pose(hand, cup_in_hand, side, angle, angle / theta)
    sweep(planner, roll, theta, demo["pour_speed"], demo["pour_acceleration"], settle=0)
    sweep(planner, lambda s: roll(theta - s), theta, demo["pour_speed"], demo["pour_acceleration"], settle=0)
    planner.move_to(make_pose([*grasp[:2], lift_z], hand), max_steps=20)
    planner.speed = planner.contact_speed
    planner.move_to(make_pose(grasp + [0, 0, demo["release_height"]], hand), max_steps=15, pos_tol=0.004)
    planner.set_gripper(OPEN, steps=6)
    planner.move_to(make_pose(behind, hand), max_steps=10)
    planner.speed = planner.max_speed
    planner.move_to(make_pose(behind + [0, 0, 0.1], hand), max_steps=10)
    return planner.idle(until_success=True)
