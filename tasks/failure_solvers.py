"""Scripted solvers, perturbation modes and a batched episode runner for the failure-labelled tasks."""

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from env.fr3_table_env import FRONT_TABLE_TOP_Z
from tasks.generate_demos import (
    CLOSED, OPEN, BatchStepper, CartesianPlanner, _worker, make_pose, rotation, slice_info, top_down, wrap,
)


def row(tensor):
    """This solver thread's entry of a per-env tensor."""
    return tensor[getattr(_worker, "idx", 0)].cpu().numpy()


def side_grasp(direction, pitch):
    """Hand rotation approaching along the horizontal unit direction, tilted down by pitch, fingers horizontal."""
    approach = np.array([direction[0] * np.cos(pitch), direction[1] * np.cos(pitch), -np.sin(pitch)])
    fingers = np.array([direction[1], -direction[0], 0.0])
    return Rotation.from_matrix(np.stack([np.cross(fingers, approach), fingers, approach], axis=1))


class Limits:
    """Temporarily replace the planner's speed, acceleration and jerk limits, scaled like a time-scaled path."""

    def __init__(self, planner, speed, acceleration, jerk, scale=1.0):
        self.planner = planner
        self.values = dict(speed=speed * scale, max_acceleration=acceleration * scale**2, max_jerk=jerk * scale**3)

    def __enter__(self):
        self.saved = {key: getattr(self.planner, key) for key in self.values}
        for key, value in self.values.items():
            setattr(self.planner, key, value)

    def __exit__(self, *_):
        for key, value in self.saved.items():
            setattr(self.planner, key, value)


def replay(planner, actions):
    """Execute recorded actions open loop, with no feedback at all, then hold the last one until success or the
    time limit (the recorded run may have ended on a success the replay reaches later or never)."""
    for action in [*actions, *[actions[-1]] * 100000]:
        if planner.done:
            break
        terminated, truncated, planner.info = planner.step(np.asarray(action, dtype=np.float32))
        planner._stepped(terminated, truncated)
    return planner.info


def solve_carry_stack(planner, mode=None):
    """Side-grasp the box, lift, carry it over the shelf, lower, release and back away.

    Modes: None and low_friction run this closed-loop plan (low_friction only changes the env's friction range);
    replay is handled by run_batch from a recorded demo's actions.
    """
    env = planner.base
    demo = env.config["demo"]
    h = env.box_half_size
    box = env.box.pose.sp
    radial = np.arctan2(box.p[1], box.p[0])
    nearest = radial - wrap(radial - rotation(box).as_euler("xyz")[2], np.pi / 2)
    # Grip the face nearest the radial direction. For a few box poses an arm joint reaches its limit on the way in and
    # the fingers stop short (pushing the box): then back off over the box and grip a neighboring face instead.
    for face in (nearest, nearest + np.pi / 2, nearest - np.pi / 2):
        box = env.box.pose.sp
        direction = np.array([np.cos(face), np.sin(face)])
        hand = side_grasp(direction, np.deg2rad(demo["grasp_pitch_degrees"]))
        approach = hand.apply([0.0, 0.0, 1.0])
        # Stop the fingertips short of the box center so the hand stays clear of a tall cube on top.
        grasp = box.p + [*(-direction * demo["grasp_depth_offset"]), demo["grasp_height_offset"]]
        planner.move_to(make_pose(grasp - approach * demo["approach_distance"] + [0, 0, 0.03], hand), max_steps=30, rot_tol=0.05)
        planner.speed = planner.contact_speed
        planner.move_to(make_pose(grasp - approach * demo["approach_distance"], hand), pos_tol=0.004)
        planner.move_to(make_pose(grasp, hand), pos_tol=0.002)
        if np.linalg.norm(planner.tcp().p - grasp) < 0.005:
            break
        planner.labels["grasp_retries"] = planner.labels.get("grasp_retries", 0) + 1
        planner.move_to(make_pose(planner.tcp().p - approach * demo["approach_distance"], hand), pos_tol=0.01)
        planner.speed = planner.max_speed
        planner.move_to(make_pose(planner.tcp().p + [0, 0, 0.10], hand), pos_tol=0.01)
    planner.set_gripper(CLOSED)
    planner.speed = planner.max_speed
    # Turn the hand about the vertical so it reaches the shelf radially, like it reached the box.
    shelf = row(env.shelf_xy)
    turn = Rotation.from_euler("z", wrap(np.arctan2(shelf[1], shelf[0]) - face, 2 * np.pi))
    carry_hand = turn * hand
    tcp_to_box = turn.apply(planner.tcp().p - env.box.pose.sp.p)
    to_shelf = turn.apply([*direction, 0.0])[:2]
    shelf_z = float(row(env.shelf_top_z))
    carry_z = shelf_z + h + demo["carry_clearance"] + demo["grasp_height_offset"]
    target = np.array([*(shelf - to_shelf * demo["place_offset_toward_robot"]), shelf_z + h + 0.003])
    with Limits(planner, demo["carry_speed"], demo["carry_acceleration_m_s2"], demo["carry_jerk_m_s3"], env.carry_speed_scale):
        planner.move_to(make_pose([*planner.tcp().p[:2], carry_z], hand))
        planner.move_to(make_pose([*(target + tcp_to_box)[:2], carry_z], carry_hand))
    hand = carry_hand
    approach = hand.apply([0.0, 0.0, 1.0])
    planner.speed = planner.contact_speed
    planner.move_to(make_pose(target + tcp_to_box, hand), pos_tol=0.002)
    planner.set_gripper(OPEN, steps=8)
    retreat = planner.tcp().p - approach * demo["approach_distance"]
    planner.move_to(make_pose(retreat, hand))
    planner.speed = planner.max_speed
    planner.move_to(make_pose(retreat + [0, 0, 0.08], hand))
    return planner.idle(40, until_success=True)


def solve_slide_puck(planner, mode=None):
    """One push with the closed gripper: carry the puck for (1 - slide_fraction) of the distance at the release speed
    that slides it the rest of the way, stop, lift and hold still. The env's push_angle_offset_deg rotates the push."""
    env = planner.base
    demo = env.config["demo"]
    puck = env.puck.pose.sp.p[:2]
    target = row(env.target_xy)
    distance = np.linalg.norm(target - puck)
    angle = np.arctan2(*(target - puck)[::-1]) + np.deg2rad(float(row(env.push_angle_offset)))
    u = np.array([np.cos(angle), np.sin(angle)])
    slide = demo["slide_fraction"] * distance
    release_speed = np.sqrt(slide / demo["slide_gain"])
    a, b = demo["release_speed_ratio"]
    speed = (-a + np.sqrt(a * a + 4 * b * release_speed)) / (2 * b) * env.push_speed_scale
    contact = env.puck_radius + demo["finger_offset"]
    start = puck - u * (contact + demo["run_up"])
    release = puck + u * (distance - slide + demo["carry_lag_seconds"] * speed) - u * contact
    hand = top_down(wrap(angle + np.pi / 2, np.pi))
    z = FRONT_TABLE_TOP_Z + demo["push_height"]
    planner.set_gripper(CLOSED, steps=2)
    planner.move_to(make_pose([*start, z + 0.06], hand), max_steps=30)
    planner.speed = planner.contact_speed
    planner.move_to(make_pose([*start, z], hand), pos_tol=0.002)
    planner.labels["push_start_step"] = planner.steps
    planner.speed = speed
    planner.move_to(make_pose([*release, z], hand), max_steps=0)
    planner.speed = planner.max_speed
    planner.move_to(make_pose([*release, z + demo["retract_height"]], hand), max_steps=10)
    return planner.idle(until_success=True)


def episode_rng(planner, salt):
    """Solver choices drawn from the episode seed, so a seed and mode always give the same episode."""
    return np.random.default_rng([int(planner.base._episode_seed[planner.idx]), salt])


def hold(planner):
    """Hold the current pose until the time limit."""
    planner.target = planner.tcp()
    return planner.idle()


def solve_blocks(planner, mode=None):
    """Pick the cube nearest the hand, place it in the next free bin slot, repeat until none is left.

    Modes: drop opens the gripper mid-transport for one random cube so it lands outside the bin and is never retried
    (the env times the drop from the grasp ending outside the bin); early_stop holds still after k < N placements;
    stall hovers over the next cube without grasping after k < N placements. For early_stop and stall the solver
    records failure_onset_step (first hold step, first hover step) and its random choices in planner.labels.
    """
    env = planner.base
    demo = env.config["demo"]
    h = env.cube_half_size
    ids = np.flatnonzero(row(env.active))  # the active cubes (random colors)
    n = len(ids)
    rng = episode_rng(planner, 0xB10C)
    # early_stop and stall act after at least one placement when there is more than one cube.
    k = int(rng.integers(0, n)) if mode == "drop" or n == 1 else int(rng.integers(1, n))
    labels = planner.labels
    if mode in ("early_stop", "stall"):
        labels["stop_after"] = k
    if mode == "drop":
        labels["drop_cube_rank"] = k
    center = row(env.bin_xy)
    slots = [center + demo["slot_offset"] * np.array(s) for s in ((-1, -1), (1, -1), (-1, 1), (1, 1), (0, -1), (0, 1))]
    placed = 0
    done = set()
    for rank in range(n):
        if mode in ("early_stop", "stall") and rank == k:
            if mode == "early_stop":
                labels["failure_onset_step"] = planner.steps + 1
                return hold(planner)
            remaining = [i for i in ids if i not in done]
            cube = env.cubes[min(remaining, key=lambda i: np.linalg.norm(env.cubes[i].pose.sp.p[:2] - planner.tcp().p[:2]))].pose.sp
            grasp = top_down(wrap(rotation(cube).as_euler("xyz")[2], np.pi / 2))
            high, low = demo["stall_heights"]
            planner.move_to(make_pose(cube.p + [0, 0, high], grasp))
            labels["failure_onset_step"] = planner.steps + 1
            while not planner.done:
                planner.move_to(make_pose(cube.p + [0, 0, low], grasp), max_steps=5)
                planner.move_to(make_pose(cube.p + [0, 0, high], grasp), max_steps=5)
            return planner.info
        remaining = [i for i in ids if i not in done]
        index = min(remaining, key=lambda i: np.linalg.norm(env.cubes[i].pose.sp.p[:2] - planner.tcp().p[:2]))
        done.add(index)
        cube = env.cubes[index].pose.sp
        grasp = top_down(wrap(rotation(cube).as_euler("xyz")[2], np.pi / 2))
        planner.set_gripper(OPEN, steps=2) if planner.gripper != OPEN else None
        planner.move_to(make_pose(cube.p + [0, 0, 0.05], grasp), max_steps=30)
        planner.speed = planner.contact_speed
        planner.move_to(make_pose(cube.p, grasp), pos_tol=0.002)
        planner.set_gripper(CLOSED, steps=4)
        planner.speed = planner.max_speed
        planner.move_to(make_pose([*cube.p[:2], demo["carry_height"]], grasp), max_steps=10)
        if mode == "drop" and rank == k:
            away = cube.p[:2] - center
            gap = np.linalg.norm(away)
            drop = center + away / gap * min(gap, demo["drop_distance"])
            planner.move_to(make_pose([*drop, demo["carry_height"]], grasp), max_steps=5)
            labels["drop_command_step"] = planner.steps + 1
            planner.set_gripper(OPEN, steps=6)
            continue
        slot = slots[placed]
        placed += 1
        place_z = env.bin_floor_z + h + demo["release_clearance"]
        planner.move_to(make_pose([*slot, place_z + 0.04], grasp))
        planner.speed = planner.contact_speed
        planner.move_to(make_pose([*slot, place_z], grasp), pos_tol=0.003)
        planner.set_gripper(demo["release_width"], steps=4)
        planner.speed = planner.max_speed
        planner.move_to(make_pose([*slot, demo["carry_height"]], grasp), max_steps=5)
        if planner.done:
            return planner.info
    return planner.idle(until_success=True)


def solve_bowl(planner, mode=None):
    """Top-down pick and place into the bowl from waypoints fixed at the start; labels["close_action"] is the index of
    the first closing action. The displaced variant replays these actions open loop (see run_batch)."""
    env = planner.base
    demo = env.config["demo"]
    h = env.cube_half_size
    cube = env.cube.pose.sp
    bowl = env.bowl.pose.sp.p
    grasp = top_down(wrap(rotation(cube).as_euler("xyz")[2], np.pi / 2))
    place = np.array([*bowl[:2], bowl[2] - env.bowl_half_height + env.bowl_floor + h + demo["release_clearance"]])
    planner.move_to(make_pose(cube.p + [0, 0, 0.06], grasp), max_steps=30)
    planner.speed = planner.contact_speed
    planner.move_to(make_pose(cube.p, grasp), pos_tol=0.002)
    planner.labels["close_action"] = planner.steps
    planner.set_gripper(CLOSED, steps=4)
    planner.speed = planner.max_speed
    planner.move_to(make_pose([*cube.p[:2], demo["carry_height"]], grasp), max_steps=10)
    planner.move_to(make_pose(place + [0, 0, 0.05], grasp))
    planner.speed = planner.contact_speed
    planner.move_to(make_pose(place, grasp), pos_tol=0.003)
    planner.set_gripper(OPEN, steps=4)
    planner.speed = planner.max_speed
    planner.move_to(make_pose([*place[:2], demo["carry_height"]], grasp), max_steps=10)
    return planner.idle(until_success=True)


def solve_load_and_move_plate(planner, mode=None):
    """Place the cube on the plate, pinch the rim, lift the loaded plate, carry it over the zone and set it down."""
    env = planner.base
    demo = env.config["demo"]
    h = env.block_half_size
    block = env.block.pose.sp
    plate = env.plate.pose.sp.p
    zone = row(env.zone_xy)
    hand = top_down(wrap(rotation(block).as_euler("xyz")[2], np.pi / 2))
    place_z = plate[2] - env.plate_half_height + env.plate_floor + h + demo["block_release_clearance"]
    planner.move_to(make_pose(block.p + [0, 0, 0.06], hand), max_steps=30)
    planner.speed = planner.contact_speed
    planner.move_to(make_pose(block.p, hand), pos_tol=0.002)
    planner.set_gripper(CLOSED, steps=3)
    planner.speed = planner.max_speed
    planner.move_to(make_pose([*block.p[:2], demo["carry_height"]], hand))
    planner.move_to(make_pose([*plate[:2], place_z + 0.05], hand))
    planner.speed = planner.contact_speed
    planner.move_to(make_pose([*plate[:2], place_z], hand), pos_tol=0.003)
    planner.set_gripper(OPEN, steps=4)
    planner.speed = planner.max_speed
    with Limits(planner, demo["empty_transition_speed"], demo["empty_transition_acceleration_m_s2"],
                demo["empty_transition_jerk_m_s3"]):
        planner.move_to(make_pose([*plate[:2], demo["carry_height"]], hand))
    if planner.done:
        return planner.info

    plate = env.plate.pose.sp.p
    # The fingers straddle one radial cross-section of the outer rim.
    rim = np.array([plate[0] + env.plate_radius - demo["rim_grasp_depth"], plate[1], plate[2]])
    hand = top_down(0.0)
    with Limits(planner, demo["empty_transition_speed"], demo["empty_transition_acceleration_m_s2"],
                demo["empty_transition_jerk_m_s3"]):
        planner.move_to(make_pose(rim + [0, 0, 0.065], hand))
    planner.speed = planner.contact_speed
    planner.move_to(make_pose(rim + [0, 0, 0.002], hand), pos_tol=0.003)
    planner.set_gripper(CLOSED, steps=2)
    delta = zone - plate[:2]
    lift = demo["plate_lift_height"]
    with Limits(planner, demo["plate_carry_speed"], demo["plate_carry_acceleration_m_s2"], demo["plate_carry_jerk_m_s3"]):
        planner.move_to(make_pose(rim + [0, 0, 0.002 + lift], hand))
        planner.move_to(make_pose(rim + [*delta, 0.002 + lift], hand))
        planner.move_to(make_pose(rim + [*delta, 0.004], hand), pos_tol=0.003)
    planner.set_gripper(OPEN, steps=4)
    planner.speed = planner.max_speed
    planner.move_to(make_pose(rim + [*delta, 0.08], hand))
    return planner.idle(15, until_success=True)


SOLVERS = {
    "carry_stack_to_shelf": solve_carry_stack,
    "slide_puck_to_target": solve_slide_puck,
    "put_blocks_in_bin": solve_blocks,
    "place_block_in_bowl": solve_bowl,
    "load_and_move_plate": solve_load_and_move_plate,
}


def pause_schedule(length, fraction, rng, max_pauses=3):
    """Split round(fraction * length) hold steps into 1..max_pauses pauses before random actions of a length-step run."""
    total = int(round(fraction * length))
    if total == 0:
        return {}
    count = int(rng.integers(1, max_pauses + 1))
    cuts = np.sort(rng.choice(np.arange(1, total), size=min(count - 1, total - 1), replace=False)) if total > 1 else []
    sizes = np.diff(np.concatenate([[0], cuts, [total]])).astype(int)
    starts = np.sort(rng.choice(np.arange(1, max(2, length - 20)), size=len(sizes), replace=False))
    return {int(start): int(size) for start, size in zip(starts, sizes)}


def failure_onset(task, record, mode=None):
    """Episode failure onset: the solver's label for the C modes without a physical event, else the env's."""
    if task == "put_blocks_in_bin" and mode in ("early_stop", "stall"):
        return int(record["labels"]["failure_onset_step"])
    return int(record["final"]["failure_onset_step"])


def run_batch(env, seeds, solve, options=None, pauses=None, on_step=None, keep_infos=True):
    """Reset env on seeds and run solve(planner, row) in every env; return one record per seed.

    Terminations from fail are ignored so failed episodes play out to the solver's end (or the time limit). pauses
    maps a row to {action index: hold steps}: before that solver action the previous action is repeated, which holds
    the current target. A record holds the per-step infos (infos[0] is the reset; only the last one with
    keep_infos=False), the actions, the per-step pause_active flags, the solver's labels and the final info.
    """
    base = env.unwrapped
    n = base.num_envs
    seeds = list(seeds)
    padded = seeds + [seeds[-1]] * (n - len(seeds))
    options = {key: list(value) + [value[-1]] * (n - len(value)) if isinstance(value, list) else value
               for key, value in (options or {}).items()}
    obs, _ = env.reset(seed=padded if n > 1 else padded[0], options=options)
    info = {key: value.cpu() if torch.is_tensor(value) else value for key, value in base.get_info().items()}
    records = [dict(seed=seed, infos=[slice_info(info, row)], actions=[], pause_active=[], labels={})
               for row, seed in enumerate(seeds)]

    def stepped(obs, info, actions, rows):
        rows = [row for row in rows if row < len(seeds)]
        for row in rows:
            if not keep_infos:
                records[row]["infos"].clear()
            records[row]["infos"].append(slice_info(info, row))
            records[row]["actions"].append(actions[row].copy())
        if on_step is not None:
            on_step(obs, info, actions, rows)

    if on_step is not None:
        on_step(obs, info, None, list(range(len(seeds))))
    stepper = BatchStepper(env, stepped)

    def work(row):
        if row >= len(seeds):
            return
        step = stepper.step_fn(row)
        schedule = dict((pauses or {}).get(row, {}))
        record = records[row]
        count = 0

        def keep_going(action):
            nonlocal count
            for _ in range(schedule.pop(count, 0)):
                held = record["actions"][-1] if record["actions"] else action
                record["pause_active"].append(True)
                terminated, truncated, step_info = step(held)
                if truncated.any():
                    return step_info["success"].clone(), truncated, step_info
            count += 1
            record["pause_active"].append(False)
            terminated, truncated, step_info = step(action)
            return step_info["success"].clone(), truncated, step_info

        planner = CartesianPlanner(env, row, keep_going, record["infos"][-1])
        planner.labels = record["labels"]
        solve(planner, row)

    stepper.run(work)
    for record in records:
        record["final"] = record["infos"][-1]
    return records
