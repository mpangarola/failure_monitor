"""Nest three cups by size: the medium cup into the large one, then the small cup into the medium one. Their sizes,
not the instruction, give the order."""

import numpy as np
import torch
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose

from env.fr3_table_env import FRONT_TABLE_TOP_Z, load_task_config
from tasks.pour_marbles.task import build_bowl
from tasks.replacement_common import ReplacementEnv

CONFIG = load_task_config(__file__)
SIZES = ("large", "medium", "small")


@register_env("NestCups-v1", max_episode_steps=CONFIG["episode"]["max_episode_steps"])
class NestCupsEnv(ReplacementEnv):
    """Success: small inside medium inside large, each resting on the floor of the next, all upright, released and
    still. Stages: 1 a cup lifted, 2 one pair nested, 3 all three nested. Event `cup_tipped`: a released cup lying over."""

    config = CONFIG
    event_keys = ("cup_tipped",)

    def _load_scene(self, options):
        super()._load_scene(options)
        cups = self.config["objects"]["cups"]
        for size in SIZES:
            setattr(self, size, build_bowl(self.scene, cups[size], cups[size]["color"], f"{size}_cup"))
        self.task_objects = tuple((getattr(self, s), cups[s]["radius"]) for s in SIZES)

    def _initialize_episode(self, env_idx, options):
        super()._initialize_episode(env_idx, options)
        cups, rand = self.config["objects"]["cups"], self.config["randomization"]
        layouts = []
        for index in env_idx.tolist():
            rng = self._batched_episode_rng[index]
            for _ in range(1000):
                xy = [np.array([rng.uniform(*rand["x"]), rng.uniform(*rand["y"])]) for _ in SIZES]
                gaps = [np.linalg.norm(xy[i] - xy[j]) - cups[SIZES[i]]["radius"] - cups[SIZES[j]]["radius"]
                        for i in range(3) for j in range(i + 1, 3)]
                if min(gaps) >= rand["min_gap"]:
                    break
            else:
                raise ValueError("no cup layout satisfies min_gap; check the randomization config")
            layouts.append(xy)
        n = len(env_idx)
        for k, size in enumerate(SIZES):
            p = torch.zeros((n, 3), device=self.device)
            p[:, :2] = torch.tensor(np.array([layout[k] for layout in layouts]), dtype=torch.float32, device=self.device)
            p[:, 2] = FRONT_TABLE_TOP_Z + cups[size]["half_height"]
            cup = getattr(self, size)
            cup.set_pose(Pose.create_from_pq(p=p))
            cup.set_linear_velocity(torch.zeros((n, 3), device=self.device))
            cup.set_angular_velocity(torch.zeros((n, 3), device=self.device))
        self._place_distractors(env_idx)

    def nested(self, inner, outer):
        """inner cup standing on the floor of outer and inside its cavity."""
        cups = self.config["objects"]["cups"]
        i, o = cups[inner], cups[outer]
        rel = getattr(self, inner).pose.p - getattr(self, outer).pose.p
        room = o["radius"] - o["wall_thickness"] - i["radius"] + 0.003
        floor = -o["half_height"] + o["bottom_thickness"] + i["half_height"]
        return (rel[:, :2].norm(dim=1) <= room) & ((rel[:, 2] - floor).abs() < 0.008)

    def _measure(self):
        cups = [getattr(self, s) for s in SIZES]
        upright = torch.stack([self.upright(c) for c in cups], dim=1).all(dim=1)
        released = torch.stack([self.released(c) for c in cups], dim=1).all(dim=1)
        still = torch.stack([self.still(c) for c in cups], dim=1).all(dim=1)
        medium_in, small_in = self.nested("medium", "large"), self.nested("small", "medium")
        lifted = torch.stack([c.pose.p[:, 2] > FRONT_TABLE_TOP_Z + self.config["objects"]["cups"][s]["half_height"] + 0.02
                              for c, s in zip(cups, SIZES)], dim=1).any(dim=1)
        tipped = torch.stack([(c.pose.to_transformation_matrix()[:, 2, 2] < np.cos(np.deg2rad(45))) & self.released(c)
                              & self.still(c) for c in cups], dim=1).any(dim=1)
        pairs = medium_in.int() + (small_in & medium_in).int()
        return dict(
            ready=medium_in & small_in & upright & released & still,
            stage=torch.where(pairs > 0, pairs + 1, lifted.int()),
            medium_in_large=medium_in,
            small_in_medium=small_in,
            small_in_large=self.nested("small", "large"),
            cup_tipped=tipped,
            off_table=torch.stack([c.pose.p[:, 2] < FRONT_TABLE_TOP_Z - 0.03 for c in cups], dim=1).any(dim=1),
        )


def solve(planner, mode=None):
    """Medium into large, then small into medium: grip each cup across its rim from above, carry it with its bottom
    demo.carry_clearance above the other cups, lower it demo.insert_depth into the next cup and release (the fingers
    stay above that cup's rim), lift away."""
    from tasks.failure_solvers import row
    from tasks.generate_demos import CLOSED, OPEN, make_pose, top_down

    env = planner.base
    cups, demo = env.config["objects"]["cups"], env.config["demo"]
    hand = top_down(0.0)

    def top(size):
        return row(getattr(env, size).pose.p)[2] + cups[size]["half_height"]

    def nest(inner, outer):
        cup = row(getattr(env, inner).pose.p)
        grasp_z = top(inner) - demo["grasp_depth"]
        planner.speed = planner.max_speed
        planner.move_to(make_pose([*cup[:2], grasp_z + 0.10], hand), max_steps=20, pos_tol=0.006)
        planner.speed = planner.contact_speed
        planner.move_to(make_pose([*cup[:2], grasp_z], hand), max_steps=20, pos_tol=0.003)
        planner.set_gripper(CLOSED, steps=6)
        planner.speed = planner.max_speed
        below = planner.tcp().p[2] - (row(getattr(env, inner).pose.p)[2] - cups[inner]["half_height"])  # TCP above cup bottom
        highest = max(top(s) for s in SIZES if s != inner)
        carry = highest + demo["carry_clearance"] + below
        planner.move_to(make_pose([*planner.tcp().p[:2], carry], hand), max_steps=10, pos_tol=0.01)
        goal = row(getattr(env, outer).pose.p)
        # Carry the cup, not the TCP, over the outer cup: the fingers center it only along their closing axis, and
        # the 4-6 mm of room per side does not absorb the few mm it can sit off the TCP along the other one.
        in_hand = row(getattr(env, inner).pose.p)[:2] - planner.tcp().p[:2]
        planner.move_to(make_pose([*(goal[:2] - in_hand), carry], hand), max_steps=20, pos_tol=0.004)
        error = goal[:2] - row(getattr(env, inner).pose.p)[:2]
        above = planner.tcp().p[:2] + error
        planner.move_to(make_pose([*above, carry], hand), max_steps=20, pos_tol=0.002)
        planner.speed = planner.contact_speed
        release = top(outer) - demo["insert_depth"] + below
        planner.move_to(make_pose([*above, release], hand), max_steps=20, pos_tol=0.003)
        planner.set_gripper(OPEN, steps=6)
        planner.move_to(make_pose([*above, release + 0.10], hand), max_steps=10, pos_tol=0.01)

    nest("medium", "large")
    nest("small", "medium")
    return planner.idle(until_success=True)
