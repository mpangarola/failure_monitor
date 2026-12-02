"""Run the OFT simulation helpers one control step at a time in the evaluation recorder."""
import torch
from greenlet import getcurrent, greenlet

from tasks.generate_demos import CartesianPlanner, OPEN, solve_drag
from policies.openvla_oft.insert_assist import insert_held


class Assistance:
    def __init__(self, env, task):
        self.env = env
        self.task = task
        self.initial = True
        self.routine = None

    def push(self, planner):
        solve_drag(planner, cube_actor=planner.base.base_cube, finish=False)
        if not planner.done and planner.info["subgoal_in_zone"].item():
            planner.set_gripper(OPEN)

    def action(self, feedback):
        if self.routine is None:
            if self.task == "sort_then_stack" and self.initial:
                routine = self.push
            elif self.task == "insert_block_in_slot" and feedback is not None:
                base = self.env.unwrapped
                for k in base.piece_active[0].nonzero().flatten().tolist():
                    if base.agent.is_grasping(base.pieces[k]).item() and not base.in_hole(k, k).item():
                        break
                else:
                    return None
                def routine(planner):
                    insert_held(planner, k)
            else:
                return None
            self.initial = False

            def run():
                planner = CartesianPlanner(self.env, step=getcurrent().parent.switch)
                routine(planner)

            self.routine = greenlet(run)
            action = self.routine.switch()
        else:
            action = self.routine.switch(feedback)
        if self.routine.dead:
            self.routine = None
            return None
        return torch.as_tensor(action, device=self.env.unwrapped.device).reshape(1, -1)
