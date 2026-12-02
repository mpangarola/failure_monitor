"""Canonical top-grasp transfers with explicit lift, translate, descend and withdrawal."""

import numpy as np


def transfer(planner, obj, destination, grasp_offset=0.0, clearance=0.16, yaw=0.0, place_yaw=None):
    from tasks.generate_demos import make_pose, top_down, CLOSED, OPEN
    from env.fr3_table_env import FRONT_TABLE_TOP_Z

    # yaw: the hand angle about vertical for the grasp (e.g. square to a turned cube); place_yaw (default yaw): for
    # carrying and placing, e.g. 0 so the wide hand fits between walls.
    hand = top_down(yaw)
    p = obj.pose.sp.p.copy() + [0, 0, grasp_offset]
    high = max(
        FRONT_TABLE_TOP_Z + clearance, p[2] + 0.08, destination[2] + grasp_offset + 0.08
    )
    planner.move_to(make_pose([*p[:2], high], hand))
    planner.move_to(make_pose(p + [0, 0, 0.035], hand))
    planner.speed = planner.contact_speed
    planner.move_to(make_pose(p, hand), pos_tol=0.002)
    planner.set_gripper(CLOSED, steps=8)
    offset = planner.tcp().p - obj.pose.sp.p
    planner.speed = planner.max_speed
    planner.move_to(make_pose([*p[:2], high], hand))
    target = np.asarray(destination) + offset
    hand = top_down(yaw if place_yaw is None else place_yaw)
    planner.move_to(make_pose([*target[:2], high], hand))
    planner.move_to(make_pose(target + [0, 0, 0.035], hand))
    planner.speed = planner.contact_speed
    planner.move_to(make_pose(target, hand), pos_tol=0.002)
    planner.set_gripper(OPEN, steps=8)
    planner.move_to(make_pose(target + [0, 0, 0.035], hand))
    planner.speed = planner.max_speed
    planner.move_to(make_pose(target + [0, 0, 0.10], hand))
