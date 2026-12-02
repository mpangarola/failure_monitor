"""Load a passive prismatic drawer, then push its front closed."""

import numpy as np
import sapien
import torch
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose
from env.fr3_table_env import FRONT_TABLE_TOP_Z, load_task_config
from tasks.replacement_common import ReplacementEnv, actor

CONFIG = load_task_config(__file__)


@register_env("LoadDrawerAndClose-v1", max_episode_steps=CONFIG["episode"]["max_episode_steps"])
class LoadDrawerAndCloseEnv(ReplacementEnv):
    config = CONFIG
    # Events: `lost_contents`, the loaded block out of the drawer again; `block_dropped`, the block carried (lifted
    # 4 cm in the grasp) and then lying released on the table, not in the drawer.
    event_keys = ("lost_contents", "block_dropped")

    @staticmethod
    def showcase_pose(seconds):
        # A fixed three-quarter view stays in front of the room walls throughout the task.
        from mani_skill.utils import sapien_utils

        return sapien_utils.look_at([0.65, -0.10, 0.80], [0.0, 0.50, 0.05])

    def _load_scene(self, options):
        super()._load_scene(options)
        builder = self.scene.create_articulation_builder()
        builder.set_name("loading_drawer")
        root = builder.create_link_builder()
        root.set_name("cabinet")
        tray = builder.create_link_builder(root)
        tray.set_name("tray")
        tray.set_joint_name("slide")
        axis = sapien.Pose(q=[np.sqrt(0.5), 0, 0, -np.sqrt(0.5)])
        tray.set_joint_properties(
            "prismatic", [[0, 0.16]], axis, axis, friction=0.2, damping=2.0
        )
        from tasks.load_drawer_and_close.appearance import cabinet

        cabinet(root, tray)
        builder.set_initial_pose(sapien.Pose(p=[0, 0.63, FRONT_TABLE_TOP_Z]))
        self.drawer = builder.build(fix_root_link=True)
        self.tray = self.drawer.links_map["tray"]
        self.block = actor(self, "block", [([0.02] * 3, [0, 0, 0])], "blue")
        # for distractor placement only: the block and the cabinet with its full drawer travel
        self.task_objects = ((self.block, 0.03), (self.drawer, 0.3))

    def _initialize_episode(self, env_idx, options):
        super()._initialize_episode(env_idx, options)
        if not hasattr(self, "block_carried"):
            self.block_carried = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.block_carried[env_idx] = False
        cfg = self.config["randomization"]
        cabinet_positions, block_positions, cabinet_yaws = [], [], []
        for index in env_idx.tolist():
            rng = self._batched_episode_rng[index]
            center = np.array(
                [rng.uniform(*cfg["cabinet_x"]), rng.uniform(*cfg["cabinet_y"])]
            )
            # Cabinet turned about z (0 in training: no draw, so the default episodes are unchanged).
            limit = np.deg2rad(cfg.get("cabinet_yaw_degrees", 0.0))
            yaw = float(rng.uniform(-limit, limit)) if limit > 0 else 0.0
            to_cabinet = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
            if not bool(
                self._table_clear(
                    torch.tensor((center + [0.0, -0.088])[None]),
                    [0.116, 0.214],
                    cfg["table_edge_margin"],
                )[0]
            ):
                raise ValueError(
                    "Cabinet/full drawer travel exceeds the configured table edge margin"
                )
            # Bounds enclose cabinet, tray, pull and its complete 160 mm travel.
            # Minkowski expansion by cube half-size makes this a surface-to-surface distance.
            for _ in range(1024):
                xy = np.array(
                    [rng.uniform(*cfg["block_x"]), rng.uniform(*cfg["block_y"])]
                )
                gap = self.sweep_clearance(center + to_cabinet @ (xy - center), center)  # in the cabinet frame
                if gap >= cfg["block_sweep_clearance"] and bool(
                    self._table_clear(
                        torch.tensor(xy[None]), 0.02, cfg["table_edge_margin"]
                    )[0]
                ):
                    break
            else:
                raise ValueError(
                    "No block spawn satisfies drawer sweep clearance; check randomization bounds"
                )
            cabinet_positions.append([*center, FRONT_TABLE_TOP_Z])
            cabinet_yaws.append(yaw)
            block_positions.append([*xy, FRONT_TABLE_TOP_Z + 0.02])
        self.drawer.set_pose(
            Pose.create_from_pq(
                p=torch.tensor(
                    cabinet_positions, device=self.device, dtype=torch.float32
                ),
                q=torch.tensor(
                    [[np.cos(y / 2), 0.0, 0.0, np.sin(y / 2)] for y in cabinet_yaws], device=self.device, dtype=torch.float32
                ),
            )
        )
        if not hasattr(self, "cabinet_yaw"):
            self.cabinet_yaw = torch.zeros(self.num_envs, device=self.device)
        self.cabinet_yaw[env_idx] = torch.tensor(cabinet_yaws, device=self.device, dtype=torch.float32)
        self.drawer.set_qpos(
            self._uniform(env_idx, *cfg["initial_opening"], (1,)).to(self.device)
        )
        self.drawer.set_qvel(torch.zeros((len(env_idx), 1), device=self.device))
        yaw = self._uniform(env_idx, -np.deg2rad(cfg["block_yaw_degrees"]), np.deg2rad(cfg["block_yaw_degrees"]))
        zero = torch.zeros_like(yaw)
        self.block.set_pose(
            Pose.create_from_pq(
                p=torch.tensor(block_positions, device=self.device, dtype=torch.float32),
                q=torch.stack([torch.cos(yaw / 2), zero, zero, torch.sin(yaw / 2)], dim=1).to(self.device),
            )
        )
        self.block.set_linear_velocity(
            torch.zeros((len(env_idx), 3), device=self.device)
        )
        self.block.set_angular_velocity(
            torch.zeros((len(env_idx), 3), device=self.device)
        )
        self._place_distractors(env_idx)

    @staticmethod
    def sweep_clearance(block_xy, cabinet_xy):
        """Conservative block-to-complete-drawer-sweep gap in metres (fixed yaw)."""
        low = np.asarray(cabinet_xy) + [-0.116, -0.302] - 0.02
        high = np.asarray(cabinet_xy) + [0.116, 0.126] + 0.02
        return float(
            np.linalg.norm(np.maximum(np.maximum(low - block_xy, block_xy - high), 0.0))
        )

    def _measure(self):
        q = self.drawer.get_qpos()[:, 0]
        relative = self.tray.pose.inv() * self.block.pose
        p = relative.p
        extent = 0.02 * relative.to_transformation_matrix()[:, :3, :3].abs().sum(dim=2)
        loaded = (
            (p[:, 0].abs() + extent[:, 0] < 0.089)
            & (p[:, 1].abs() + extent[:, 1] < 0.094)
            & ((p[:, 2] - 0.038).abs() < 0.008)
            & self.upright(self.block)
        )
        closed = q < 0.008
        clear = (self.agent.tcp.pose.p - self.tray.pose.p).norm(dim=1) > 0.17
        ready = (
            loaded
            & closed
            & self.still(self.block)
            & self.released(self.block)
            & clear
            & (self.drawer.get_qvel()[:, 0].abs() < 0.01)
        )
        return dict(
            ready=ready,
            stage=torch.where(
                loaded & closed, 3, torch.where(loaded, 2, (q > 0.13).int())
            ),
            drawer_opening=q,
            drawer_velocity=self.drawer.get_qvel()[:, 0],
            block_grasped=self.agent.is_grasping(self.block),
            hand_clear=clear,
            block_loaded=loaded,
            block_dropped=getattr(self, "block_carried", torch.zeros_like(loaded)) & ~loaded & self.still(self.block)
            & self.released(self.block) & (self.block.pose.p[:, 2] < FRONT_TABLE_TOP_Z + 0.03),
            lost_contents=(self.stage_ever >= 2)
            & ~loaded
            & self.still(self.block)
            & self.released(self.block),
            drawer_closed=closed,
            off_table=self.block.pose.p[:, 2] < FRONT_TABLE_TOP_Z - 0.03,
        )


    def _track(self, state, step):
        super()._track(state, step)
        self.block_carried |= state["block_grasped"] & (self.block.pose.p[:, 2] > FRONT_TABLE_TOP_Z + 0.06)


HANDLE = np.array([0.0, -0.13, 0.055])  # pull grip in the tray frame


def solve(planner, mode=None):
    """Grasp the pull and open the drawer to demo.open_to, put the block inside, then push the pull's front face with
    the closed fingers until the drawer is at demo.close_to, back off and lift. The pull sticks out past the cabinet
    top, so the pushing hand stays clear of the cabinet even with the drawer shut."""
    from tasks.failure_solvers import row
    from tasks.generate_demos import CLOSED, OPEN, make_pose, top_down
    from tasks.replacement_solvers import transfer

    env = planner.base
    demo = env.config["demo"]
    hand = top_down(0.0)
    # The pull is gripped with the hand tilted about x, so its housing clears the cabinet top above a shut drawer.
    from scipy.spatial.transform import Rotation
    pull_hand = Rotation.from_euler("x", demo["pull_tilt_degrees"], degrees=True) * hand
    handle = lambda q=None: row(env.drawer.pose.p) + HANDLE + [0, -(row(env.drawer.get_qpos())[0] if q is None else q), 0]

    def away(hand, back=0.04):
        """Back off toward the robot by `back`, then lift."""
        planner.move_to(make_pose(planner.tcp().p + [0, -back, 0], hand), max_steps=10, pos_tol=0.01)
        planner.speed = planner.max_speed
        planner.move_to(make_pose(planner.tcp().p + [0, 0, 0.10], hand), max_steps=10, pos_tol=0.01)

    # 1. Open: grasp the pull and carry it to open_to (short of the 0.16 m travel), release.
    planner.move_to(make_pose(handle() + [0, 0, 0.10], pull_hand), max_steps=20, pos_tol=0.006)
    planner.move_to(make_pose(handle() + [0, 0, 0.03], pull_hand), max_steps=20, pos_tol=0.004)
    planner.speed = planner.contact_speed
    planner.move_to(make_pose(handle(), pull_hand), max_steps=20, pos_tol=0.003)
    planner.set_gripper(CLOSED, steps=6)
    planner.move_to(make_pose(handle(demo["open_to"]), pull_hand), max_steps=20, pos_tol=0.005)
    planner.set_gripper(OPEN, steps=6)
    away(pull_hand, back=0.08)  # the tilted fingers must be well clear of the pull before lifting
    # 2. Load the block.
    from tasks.generate_demos import rotation, wrap
    block_yaw = wrap(rotation(env.block.pose.sp).as_euler("xyz")[2], np.pi / 2)  # fingers square to the cube's faces
    transfer(planner, env.block, row(env.tray.pose.p) + np.array([0, -0.025, 0.041]), yaw=block_yaw, place_yaw=0.0)
    # 3. Close: closed fingers in front of the pull, then push it in.
    front = lambda q=None: handle(q) + [0, -demo["push_offset"], 0]
    planner.move_to(make_pose(front() + [0, 0, 0.10], hand), max_steps=20, pos_tol=0.006)
    planner.set_gripper(CLOSED, steps=2)
    planner.move_to(make_pose(front() + [0, 0, 0.03], hand), max_steps=20, pos_tol=0.004)
    planner.speed = planner.contact_speed
    planner.move_to(make_pose(front(), hand), max_steps=20, pos_tol=0.003)
    planner.move_to(make_pose(front(demo["close_to"]), hand), max_steps=20, pos_tol=0.005)
    away(hand)
    return planner.idle(until_success=True)
