"""Stack two cubes and lower an open-sided bridge over them."""

import torch
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose
from env.fr3_table_env import FRONT_TABLE_TOP_Z, load_task_config
from tasks.replacement_common import ReplacementEnv, actor, place

CONFIG = load_task_config(__file__)


@register_env("StackAndCover-v1", max_episode_steps=3000)
class StackAndCoverEnv(ReplacementEnv):
    config = CONFIG
    event_keys = ("stack_collapsed",)

    def _load_scene(self, options):
        super()._load_scene(options)
        self.base_cube = actor(self, "base", [([0.02] * 3, [0, 0, 0])], "blue")
        self.top_cube = actor(self, "top", [([0.02] * 3, [0, 0, 0])], "yellow")
        self.bridge = actor(
            self,
            "bridge",
            [
                ([0.008, 0.045, 0.055], [-0.058, 0, 0.055]),
                ([0.008, 0.045, 0.055], [0.058, 0, 0.055]),
                ([0.066, 0.045, 0.008], [0, 0, 0.118]),
                ([0.018, 0.018, 0.015], [0, 0, 0.141]),
            ],
            "white",
        )
        self.zone = actor(
            self, "zone", [([0.045, 0.045, 0.0005], [0, 0, 0])], "red", True
        )

    def _initialize_episode(self, env_idx, options):
        super()._initialize_episode(env_idx, options)
        # Independent modest shifts preserve a collision-free approach corridor.
        shift = self._uniform(env_idx, -0.015, 0.015, (2,)).to(self.device)
        self.goal = getattr(
            self, "goal", torch.zeros((self.num_envs, 2), device=self.device)
        )
        self.goal[env_idx] = torch.tensor([0.0, 0.49], device=self.device) + shift
        for obj, xy, z in [
            (self.base_cube, [-0.16, 0.40], 0.02),
            (self.top_cube, [0.15, 0.40], 0.02),
            (self.bridge, [0.18, 0.59], 0.0),
            (self.zone, [0, 0.49], 0.001),
        ]:
            place(self, obj, xy, z, env_idx)
        p = self.zone.pose.p.clone()
        p[env_idx, :2] = self.goal[env_idx]
        self.zone.set_pose(Pose.create_from_pq(p=p[env_idx]))

    def _measure(self):
        a, b, c = self.base_cube, self.top_cube, self.bridge
        in_zone = (a.pose.p[:, :2] - self.goal).norm(dim=1) < 0.015
        stacked = ((b.pose.p - a.pose.p)[:, :2].norm(dim=1) < 0.012) & (
            (b.pose.p[:, 2] - a.pose.p[:, 2] - 0.04).abs() < 0.006
        )
        local = c.pose.inv() * b.pose
        inside = (
            (local.p[:, 0].abs() < 0.026)
            & (local.p[:, 1].abs() < 0.021)
            & (local.p[:, 2] > 0.04)
            & (local.p[:, 2] < 0.09)
        )
        seated = (c.pose.p[:, 2] - FRONT_TABLE_TOP_Z).abs() < 0.005
        stable = self.still(a) & self.still(b) & self.still(c)
        ready = (
            in_zone
            & stacked
            & inside
            & seated
            & stable
            & self.upright(a)
            & self.upright(b)
            & self.upright(c)
            & self.released(a)
            & self.released(b)
            & self.released(c)
        )
        return dict(
            ready=ready,
            stage=in_zone.int()
            + (in_zone & stacked).int()
            + (in_zone & stacked & inside & seated).int(),
            stack_stable=stacked & self.still(a) & self.still(b),
            stack_collapsed=(self.stage_ever >= 2)
            & ~stacked
            & self.still(b)
            & self.released(b),
            base_in_zone=in_zone,
            top_grasped=self.agent.is_grasping(b),
            bridge_grasped=self.agent.is_grasping(c),
            bridge_contains_stack=inside,
            stack_xy_error=(b.pose.p - a.pose.p)[:, :2].norm(dim=1),
            bridge_xy_error=(c.pose.p - a.pose.p)[:, :2].norm(dim=1),
            bridge_seated=seated,
            off_table=(
                torch.stack([o.pose.p[:, 2] for o in (a, b, c)])
                < FRONT_TABLE_TOP_Z - 0.03
            ).any(0),
        )


def solve(planner, mode=None):
    from tasks.replacement_solvers import transfer
    from tasks.failure_solvers import row
    from env.fr3_table_env import FRONT_TABLE_TOP_Z as z

    env = planner.base
    goal = row(env.goal)
    transfer(planner, env.base_cube, [*goal, z + 0.023])
    transfer(planner, env.top_cube, [*goal, z + 0.063])
    transfer(
        planner, env.bridge, [*goal, z + 0.003], grasp_offset=0.141, clearance=0.24
    )
    return planner.idle(until_success=True)
