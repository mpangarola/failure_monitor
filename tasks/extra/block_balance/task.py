"""BlockBalance: single-arm DuoBench block_balance. Put the beam on the fulcrum cube, then one block on each side so
the beam stays level. The blocks look alike but one is several times heavier, so the order and lever arms depend on
weights the robot has to feel."""

import numpy as np
import sapien
import torch

from env.fr3_table_env import FRONT_TABLE_TOP_Z, load_task_config, rgba
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.actor import Actor
from mani_skill.utils.structs.pose import Pose
from tasks.failure_env import FailureTaskEnv, on_table

CONFIG = load_task_config(__file__)
GRAVITY = 9.81


@register_env("BlockBalance-v1", max_episode_steps=CONFIG["episode"]["max_episode_steps"])
class BlockBalanceFR3Env(FailureTaskEnv):
    """Success: the beam rests level on the fulcrum, each block stands on the beam on opposite sides of the fulcrum
    (at least min_lever from its center along the beam), nothing touches the gripper and everything is still.

    Masses and the block size are drawn per episode (the scene is rebuilt on every reset): one block is light, the
    other heavy, and which color is heavy is random; both blocks are cubes of the same edge (randomization.block_size),
    so they still look alike. reset(options={"light_mass": m, "heavy_mass": m, "heavy_block": 0 or 1}) forces them.
    A heavy block only stays level close to the middle, a light one balances far out: blind placements tip often.
    Fail: the beam tilts past fail_tilt_degrees after it was set on the fulcrum, a block falls off the beam, the
    fulcrum tips, or timeout. obs["extra"]["arm_torque"] holds the arm joint torques a policy (or the scripted solver,
    see felt_mass) uses to feel a held object's weight.
    """

    config = CONFIG

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("reconfiguration_freq", 1)
        super().__init__(*args, **kwargs)

    def _box(self, half_size, color, mass, name, friction):
        """One box actor; half_size is shared, or a list with one half size per env (built per scene, then merged)."""
        per_env = isinstance(half_size, list) and isinstance(half_size[0], list)
        parts = []
        for index in range(self.num_envs if per_env else 1):
            half = half_size[index] if per_env else half_size
            builder = self.scene.create_actor_builder()
            material = sapien.physx.PhysxMaterial(friction, friction, 0.0)
            builder.add_box_collision(half_size=half, material=material, density=mass / (8 * np.prod(half)))
            builder.add_box_visual(half_size=half, material=sapien.render.RenderMaterial(base_color=rgba(color)))
            builder.initial_pose = sapien.Pose(p=[0.3 * index, -2.0 - len(self._boxes) * 0.2, 0.1])
            if per_env:
                builder.set_scene_idxs([index])
            parts.append(builder.build(name=f"{name}_{index}" if per_env else name))
        self._boxes.append(name)
        actor = Actor.merge(parts, name) if per_env else parts[0]
        # Torsional friction, so the two finger pads do not act as a hinge for a heavy block.
        for body in actor._bodies:
            for shape in body.get_collision_shapes():
                shape.set_patch_radius(self.config["objects"]["patch_radius"])
                shape.set_min_patch_radius(self.config["objects"]["patch_radius"])
        return actor

    @staticmethod
    def _set_masses(actor, masses):
        """Per-env masses (inertia scaled with them), set before the GPU system is initialized."""
        for body, mass in zip(actor._bodies, masses):
            scale = mass / body.mass
            body.mass = float(mass)
            body.inertia = np.asarray(body.inertia) * scale

    def _load_scene(self, options: dict):
        super()._load_scene(options)
        cfg = self.config["objects"]
        self._boxes = []
        mu = cfg["friction"]
        self.fulcrum_half = cfg["fulcrum_half_size"]
        self.beam_half = np.asarray(cfg["beam_half_size"])
        rand = self.config["randomization"]
        edges = [float(self._batched_episode_rng[i].uniform(*rand["block_size"])) for i in range(self.num_envs)]
        halves = [[edge / 2] * 3 for edge in edges]
        self.block_half = torch.tensor(halves, device=self.device)  # (num_envs, 3)
        self.fulcrum = self._box([self.fulcrum_half] * 3, cfg["fulcrum_color"], cfg["fulcrum_mass"], "fulcrum", mu)
        self.beam = self._box(self.beam_half, cfg["beam_color"], cfg["beam_mass"], "beam", mu)
        self.blocks = [self._box(halves, color, 0.1, f"block_{color}", mu) for color in cfg["block_colors"]]
        options = options or {}
        light, heavy, which = [], [], []
        for i in range(self.num_envs):
            rng = self._batched_episode_rng[i]
            light.append(options.get("light_mass") or float(rng.uniform(*cfg["light_mass"])))
            heavy.append(options.get("heavy_mass") or float(rng.uniform(*cfg["heavy_mass"])))
            which.append(int(options["heavy_block"]) if options.get("heavy_block") is not None else int(rng.randint(0, 2)))
        masses = np.array([[h if w == k else l for k in range(2)] for l, h, w in zip(light, heavy, which)])
        for k, block in enumerate(self.blocks):
            self._set_masses(block, masses[:, k])
        self.block_masses = torch.tensor(masses, dtype=torch.float32, device=self.device)
        self.heavy_block = torch.tensor(which, device=self.device)
        zeros = lambda dtype=torch.bool, fill=0: torch.full((self.num_envs,), fill, dtype=dtype, device=self.device)
        self.beam_was_on = zeros()
        self.block_was_on = torch.zeros((self.num_envs, 2), dtype=torch.bool, device=self.device)
        self.tip_step = zeros(torch.int32, -1)
        self.task_objects = ((self.fulcrum, self.fulcrum_half * np.sqrt(2)), (self.beam, self.beam_half[0]),
                             *((block, rand["block_size"][1] / np.sqrt(2)) for block in self.blocks))

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)
        rand = self.config["randomization"]
        b = len(env_idx)
        self.beam_was_on[env_idx] = False
        self.block_was_on[env_idx] = False
        self.tip_step[env_idx] = -1
        fx, fy = rand["fulcrum_x"], rand["fulcrum_y"]
        fulcrum_xy = self._uniform(env_idx, [fx[0], fy[0]], [fx[1], fy[1]], (2,))
        far = lambda xy, others, d: torch.stack([torch.linalg.norm(xy - o, axis=1) >= d for o in others]).all(0)
        beam_yaw = self._uniform(env_idx, -np.deg2rad(rand["beam_yaw_degrees"]), np.deg2rad(rand["beam_yaw_degrees"]))
        beam_extent = self._yawed_extent(self.beam_half[0], self.beam_half[1], beam_yaw)
        beam_xy = self._sample_workspace_xy(env_idx, valid=lambda xy, idx: self._table_clear(xy, beam_extent[idx]) & far(
            xy, [fulcrum_xy[idx]], rand["min_beam_distance"]))
        # The beam will lie on the fulcrum along the tangent; keep the blocks clear of that segment and the hand.
        tangent = torch.stack([-fulcrum_xy[:, 1], fulcrum_xy[:, 0]], dim=1) / torch.linalg.norm(fulcrum_xy, dim=1, keepdim=True)

        spawn_axis = torch.stack([torch.cos(beam_yaw), torch.sin(beam_yaw)], dim=1)

        def segment_distance(xy, center, axis):
            """Distance from xy to the beam's center line (half length beam_half[0]) at center along axis."""
            rel = xy - center
            along = (rel * axis).sum(dim=1).clamp(-self.beam_half[0], self.beam_half[0])
            return torch.linalg.norm(rel - along[:, None] * axis, dim=1)

        def clear_of_beam(xy, idx):
            return (segment_distance(xy, fulcrum_xy[idx], tangent[idx]) >= rand["block_beam_clearance"]) & (
                segment_distance(xy, beam_xy[idx], spawn_axis[idx]) >= rand["min_block_beam_distance"])

        block_xy = []
        for _ in self.blocks:
            block_xy.append(self._sample_workspace_xy(env_idx, valid=lambda xy, idx: self._table_clear(
                xy, rand["block_size"][1] / np.sqrt(2)) & clear_of_beam(xy, idx) & (
                far(xy, [p[idx] for p in block_xy], rand["min_block_distance"]) if block_xy else True)))
        z0 = FRONT_TABLE_TOP_Z
        with torch.device(self.device):
            def place(actor, xy, half_z, yaw_degrees, yaw=None):
                p = torch.zeros((b, 3))
                p[:, :2] = xy.to(self.device)
                p[:, 2] = z0 + half_z
                if yaw is None:
                    q = self._yaw_quaternions(env_idx, np.deg2rad(yaw_degrees))
                else:
                    zero = torch.zeros_like(yaw)
                    q = torch.stack([torch.cos(yaw / 2), zero, zero, torch.sin(yaw / 2)], dim=1).to(self.device)
                actor.set_pose(Pose.create_from_pq(p=p, q=q))
                actor.set_linear_velocity(torch.zeros((b, 3)))
                actor.set_angular_velocity(torch.zeros((b, 3)))

            place(self.fulcrum, fulcrum_xy, self.fulcrum_half, 0.0)
            place(self.beam, beam_xy, self.beam_half[2], None, beam_yaw)
            for block, xy in zip(self.blocks, block_xy):
                place(block, xy, self.block_half[env_idx, 2], rand["block_yaw_degrees"])

    def arm_torque(self):
        """Arm joint drive torques K (q_target - q) - D dq, like the FR3's measured joint torques. The robot's own
        gravity is compensated, so in a still hold they are J^T of the held object's weight."""
        arm = self.agent.controller.controllers["arm"]
        q, dq = self.agent.robot.get_qpos()[:, :7], self.agent.robot.get_qvel()[:, :7]
        target = getattr(arm, "_target_qpos", None)
        target = q if target is None else target[:, :7]
        k, d = (torch.as_tensor(np.broadcast_to(v, (7,)), dtype=q.dtype, device=q.device) for v in (arm.config.stiffness, arm.config.damping))
        return k * (target - q) - d * dq

    @staticmethod
    def tilt(actor):
        up = actor.pose.to_transformation_matrix()[:, 2, 2]
        return torch.rad2deg(torch.arccos(up.clamp(-1.0, 1.0)))

    def lever(self, actor):
        """Signed distance of the actor's center from the fulcrum center along the beam axis."""
        axis = self.beam.pose.to_transformation_matrix()[:, :3, 0]
        return ((actor.pose.p - self.fulcrum.pose.p) * axis).sum(dim=1)

    def _measure(self):
        tol = self.config["success"]
        touching = lambda a, b: torch.linalg.norm(self.scene.get_pairwise_contact_forces(a, b), dim=1) > tol["contact_force"]
        beam_on = touching(self.beam, self.fulcrum)
        on_beam = torch.stack([touching(block, self.beam) for block in self.blocks], dim=1)
        low = torch.stack([block.pose.p[:, 2] < FRONT_TABLE_TOP_Z + self.block_half[:, 2] + 0.01 for block in self.blocks], dim=1)
        levers = torch.stack([self.lever(block) for block in self.blocks], dim=1)
        held = torch.stack([self.agent.finger_contact_force(a) for a in (self.beam, *self.blocks)], dim=1).amax(dim=1)
        actors = (self.beam, *self.blocks)
        still = torch.stack([self.is_static(a, tol["linear_velocity"], tol["angular_velocity"]) for a in actors], dim=1).all(dim=1)
        positions = torch.stack([a.pose.p for a in (self.fulcrum, *actors)], dim=1)
        off = ~on_table(positions[..., :2].reshape(-1, 2)).reshape(self.num_envs, -1).any(dim=1) | (
            positions[..., 2] < FRONT_TABLE_TOP_Z - 0.02).any(dim=1)
        beam_tilt = self.tilt(self.beam)
        return dict(
            beam_on_fulcrum=beam_on,
            blocks_on_beam=on_beam.sum(dim=1),
            block_on_beam=on_beam,
            block_low=low,
            lever_0=levers[:, 0],
            lever_1=levers[:, 1],
            opposite_sides=(levers[:, 0] * levers[:, 1] < 0) & (levers.abs() >= tol["min_lever"]).all(dim=1),
            beam_tilt_deg=beam_tilt,
            fulcrum_tilt_deg=self.tilt(self.fulcrum),
            is_released=held < tol["release_contact_force"],
            is_static=still,
            off_table=off,
            heavy_block=self.heavy_block.clone(),
            mass_0=self.block_masses[:, 0],
            mass_1=self.block_masses[:, 1],
        )

    def _track(self, state, step):
        self.beam_was_on |= state["beam_on_fulcrum"] & state["is_released"]
        self.block_was_on |= state["block_on_beam"] & state["is_released"][:, None]
        tol = self.config["success"]
        tipped = self.beam_was_on & state["is_released"] & (state["beam_tilt_deg"] > tol["fail_tilt_degrees"])
        fell = (self.block_was_on & state["block_low"]).any(dim=1)
        bad = tipped | fell | (state["fulcrum_tilt_deg"] > tol["fail_tilt_degrees"]) | state["off_table"]
        self.tip_step = torch.where(bad & (self.tip_step < 0), step, self.tip_step)

    def _outcome(self, state, step):
        tol = self.config["success"]
        ready = state["beam_on_fulcrum"] & (state["blocks_on_beam"] == 2) & state["opposite_sides"] & (
            state["beam_tilt_deg"] <= tol["level_degrees"]) & ~state["block_low"].any(dim=1) & state["is_released"] & state["is_static"]
        timeout = step >= self.config["episode"]["max_episode_steps"]
        fail = (self.tip_step >= 0) | (timeout & ~ready)
        return ready, fail, torch.where(self.tip_step >= 0, self.tip_step, step)

    def _get_obs_extra(self, info):
        obs = super()._get_obs_extra(info)
        obs["arm_torque"] = self.arm_torque()
        if self.obs_mode_struct.use_state:
            obs["fulcrum_pose"] = self.fulcrum.pose.raw_pose
            obs["beam_pose"] = self.beam.pose.raw_pose
            obs["block_poses"] = torch.cat([block.pose.raw_pose for block in self.blocks], dim=1)
        return obs


def felt_mass(planner):
    """Mass held by the hand from the joint torques: solve tau = J^T [F; M] for the end-link wrench by least squares
    and return F_z / g. J is a finite-difference Jacobian of the CPU kinematic model (end link position and rotation)."""
    from scipy.spatial.transform import Rotation
    from tasks.failure_solvers import row
    from tasks.generate_demos import cpu_kinematics

    env = planner.base
    kinematics = cpu_kinematics(planner)
    model, link = kinematics.pmodel, kinematics.end_link_idx
    q = row(env.agent.robot.get_qpos())[:7].astype(np.float64)

    def pose(q):
        model.compute_forward_kinematics(q)
        return model.get_link_pose(link)

    base, eps, jacobian = pose(q), 1e-6, np.zeros((6, 7))
    for j in range(7):
        moved = q.copy()
        moved[j] += eps
        p = pose(moved)
        jacobian[:3, j] = (p.p - base.p) / eps
        turn = Rotation.from_quat(p.q[[1, 2, 3, 0]]) * Rotation.from_quat(base.q[[1, 2, 3, 0]]).inv()
        jacobian[3:, j] = turn.as_rotvec() / eps
    # A weight is a vertical force plus a horizontal moment (r x F has no z part): fit only F_z, M_x, M_y, which
    # stays well conditioned near wrist singularities where the full 6-D wrench fit amplifies torque noise.
    wrench = np.linalg.lstsq(jacobian[[2, 3, 4]].T, row(env.arm_torque()).astype(np.float64), rcond=None)[0]
    return wrench[0] / GRAVITY


def worst_margin(levers, masses, beam_mass, beam_offset, half_width):
    """Smallest distance of the center of mass to the fulcrum's edge over a grid of (first, second) block masses, for
    blocks at levers (first, second) (None = not placed yet). Positive means the beam stays level for every mass."""
    first, second = (np.asarray(m, dtype=float)[:, None, None] for m in np.meshgrid(*masses, indexing="ij"))
    moment, total = beam_mass * beam_offset, beam_mass
    for lever, mass in zip(levers, (first, second)):
        if lever is not None:
            moment, total = moment + mass * lever, total + mass
    return float(np.min(half_width - np.abs(moment / total)))


def first_levers(sides, other_sides, masses, beam_mass, beam_offset, half_width, margin):
    """Levers for the first block that keep `margin` alone and still leave an opposite-side lever for the second block,
    for every mass in the grids `masses` = (first, second). sides / other_sides map +1 / -1 to each block's candidate
    levers on that side."""
    return [x for side in (1.0, -1.0) for x in sides[side]
            if worst_margin((x, None), masses, beam_mass, beam_offset, half_width) >= margin
            and second_levers(x, other_sides[-side], masses, beam_mass, beam_offset, half_width, margin)]


def second_levers(first, candidates, masses, beam_mass, beam_offset, half_width, margin):
    """Candidate levers for the second block that keep `margin` with the first block at lever `first`."""
    return [x for x in candidates if worst_margin((first, x), masses, beam_mass, beam_offset, half_width) >= margin]


def mass_band(felt, class_range, error):
    """Masses consistent with a felt weight: felt +- error(felt), clipped to the block's class range."""
    low, high = max(class_range[0], felt - error(felt)), min(class_range[1], felt + error(felt))
    return np.linspace(*((low, high) if low <= high else class_range), 5)


def solve(planner, mode=None):
    """Set the beam on the fulcrum, then pick a random block, feel its weight (arm joint torques) and put it on a random
    side at a random lever that is safe for that weight and leaves room to balance the other block; then feel the
    second block and put it on the other side at a random lever where the moments balance. A heavy block may only go
    near the middle, a light one anywhere. mode="blind" skips the feel (every block is taken as light), which tips the
    beam when a heavy block lands far out."""
    from scipy.spatial.transform import Rotation
    from tasks.failure_solvers import row
    from tasks.generate_demos import CLOSED, OPEN, make_pose, rotation, top_down, wrap

    env = planner.base
    block_half = row(env.block_half)
    demo, tol = env.config["demo"], env.config["success"]
    table = FRONT_TABLE_TOP_Z
    carry_z = table + demo["carry_height"]
    yaw_of = lambda actor: rotation(actor.pose.sp).as_euler("xyz")[2]

    def closest_yaw(yaw, period):
        """yaw shifted by multiples of period to be nearest the hand's current yaw."""
        current = rotation(planner.tcp()).as_euler("xyz")[2]
        return current + wrap(yaw - current, period)

    def pick(actor, grasp_z, yaw):
        p = actor.pose.sp.p
        hand = top_down(yaw)
        planner.move_to(make_pose([*p[:2], carry_z], hand), max_steps=20, pos_tol=0.006)
        planner.speed = planner.contact_speed
        planner.move_to(make_pose([*p[:2], grasp_z], hand), max_steps=30, pos_tol=0.003)
        planner.set_gripper(CLOSED, steps=6)
        planner.speed = planner.max_speed
        return hand

    def feel(hand):
        """Lift, hold still and weigh the held object from the arm joint torques."""
        p = planner.tcp().p
        planner.move_to(make_pose([*p[:2], p[2] + demo["heft_height"]], hand), max_steps=10)
        planner.idle(demo["heft_settle_steps"])
        masses = []
        for _ in range(demo["heft_steps"]):
            planner.idle(1)
            masses.append(felt_mass(planner))
        return float(np.mean(masses))

    def finger_yaw():
        axis = rotation(planner.tcp()).apply([0.0, 1.0, 0.0])
        return np.arctan2(axis[1], axis[0])

    def put(actor, center, fingers):
        """Carry the held actor so its center lands at `center` with the finger axis at yaw `fingers` (mod pi),
        release gently and lift away. The actor is taken as upright in the hand: only its offset and yaw carry."""
        tcp, pose = planner.tcp(), actor.pose.sp
        turn = Rotation.from_euler("z", wrap(fingers - finger_yaw(), np.pi))
        hand = turn * rotation(tcp)
        target = np.asarray(center) + turn.apply(tcp.p - pose.p)
        planner.move_to(make_pose([*tcp.p[:2], carry_z], rotation(tcp)), max_steps=10, pos_tol=0.01)
        planner.move_to(make_pose([*target[:2], carry_z], hand), max_steps=20, pos_tol=0.005)
        planner.speed = planner.contact_speed
        planner.move_to(make_pose(target, hand), max_steps=30, pos_tol=0.002)
        planner.set_gripper(demo["release_width"], steps=demo["release_steps"])
        planner.move_to(make_pose(target + [0, 0, 0.05], hand), max_steps=10)
        planner.speed = planner.max_speed

    def set_down(actor, xy, z, hand):
        planner.speed = planner.contact_speed
        planner.move_to(make_pose([*xy, z + 0.003], hand), max_steps=20, pos_tol=0.003)
        planner.set_gripper(OPEN, steps=6)
        planner.move_to(make_pose([*xy, z + 0.06], hand), max_steps=10)
        planner.speed = planner.max_speed

    # 1. Beam onto the fulcrum, its axis tangential so both ends stay reachable.
    fulcrum = env.fulcrum.pose.sp.p
    beam_top = env.beam.pose.sp.p[2] + env.beam_half[2]
    hand = pick(env.beam, beam_top - demo["beam_grasp_depth"], closest_yaw(yaw_of(env.beam) + np.pi / 2, np.pi))
    labels = planner.labels
    tangent = np.arctan2(fulcrum[0], -fulcrum[1])
    put(env.beam, [*fulcrum[:2], table + 2 * env.fulcrum_half + env.beam_half[2] + demo["beam_clearance"]], tangent + np.pi / 2)

    # 2. Blocks are held with the fingers along the beam, so the hand's narrow side faces the beam.
    cfg = env.config["objects"]
    ranges = {False: cfg["light_mass"], True: cfg["heavy_mass"]}
    threshold = (cfg["light_mass"][1] + cfg["heavy_mass"][0]) / 2
    error = lambda m: demo["feel_error"][0] * m + demo["feel_error"][1]
    margin = demo["com_margin"]
    block_yaw = lambda block: tangent + wrap(yaw_of(block) - tangent, np.pi / 2)
    grasp_z = table + block_half[2] + demo["block_grasp_offset"]
    reach = env.beam_half[0] - block_half[0] - 0.005
    rng = np.random.default_rng([int(env._episode_seed[planner.idx]), 0xBA1A])

    def beam_frame():
        beam = env.beam.pose.sp
        axis = rotation(beam).apply([1.0, 0.0, 0.0])
        return beam, axis, float((beam.p - env.fulcrum.pose.sp.p) @ axis)

    def lever_point(lever):
        beam, axis, offset = beam_frame()
        return beam.p + axis * (lever - offset) + [0, 0, env.beam_half[2] + block_half[2] + demo["place_clearance"]]

    def sides(heavy):
        """Candidate levers per side for a block of this class, inside the beam (the light one is planned further out:
        releasing it can drag it ~1.5 cm inward)."""
        low = tol["min_lever"] + demo["lever_slack"][int(heavy)]
        offset = beam_frame()[2]
        return {side: side * np.linspace(low, reach + side * offset, 30) for side in (1.0, -1.0)}

    def heft(k):
        hand = pick(env.blocks[k], grasp_z, block_yaw(env.blocks[k]))
        felt = feel(hand)
        heavy = felt > threshold and mode != "blind"  # blind takes every block for a light one
        return hand, felt, heavy

    labels = planner.labels
    first = int(rng.integers(2))
    hand, felt, heavy = heft(first)
    band = mass_band(felt, ranges[heavy], error)
    others = np.linspace(*ranges[not heavy], 5)
    options = first_levers(sides(heavy), sides(not heavy), (band, others), cfg["beam_mass"], beam_frame()[2],
                           env.fulcrum_half, margin)
    if not options:
        # A heavy block with no safe lever on its own: set it back and start with the other one.
        xy = env.blocks[first].pose.sp.p[:2].copy()
        set_down(env.blocks[first], xy, grasp_z, hand)
        first = 1 - first
        hand, felt, heavy = heft(first)
        band = mass_band(felt, ranges[heavy], error)
        others = np.linspace(*ranges[not heavy], 5)
        options = first_levers(sides(heavy), sides(not heavy), (band, others), cfg["beam_mass"], beam_frame()[2],
                               env.fulcrum_half, margin)
    first_lever = float(rng.choice(options)) if options else float(sides(heavy)[1.0][0])
    labels.update(first_block=first, felt_first=felt, first_heavy=bool(heavy), first_options=len(options))
    put(env.blocks[first], lever_point(first_lever), yaw_of(env.beam))

    # 3. Second block on the other side, where the moments balance for every mass consistent with what was felt.
    second = 1 - first
    _, axis, offset = beam_frame()
    placed = float((env.blocks[first].pose.sp.p - env.fulcrum.pose.sp.p) @ axis)
    hand, felt2, _ = heft(second)
    band2 = mass_band(felt2, ranges[not heavy], error)
    candidates = sides(not heavy)[-np.sign(placed)]
    options = second_levers(placed, candidates, (band, band2), cfg["beam_mass"], offset, env.fulcrum_half, margin)
    score = lambda x: worst_margin((placed, x), (band, band2), cfg["beam_mass"], offset, env.fulcrum_half)
    second_lever = float(rng.choice(options)) if options else float(max(candidates, key=score))
    labels.update(felt_second=felt2, levers=[first_lever, second_lever], second_options=len(options))
    put(env.blocks[second], lever_point(second_lever), yaw_of(env.beam))
    planner.move_to(make_pose(planner.tcp().p + [0, 0, 0.1], rotation(planner.tcp())), max_steps=10)
    return planner.idle(until_success=True)
