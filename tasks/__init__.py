"""Register the FR3 tabletop tasks with ManiSkill."""

from tasks.extra.clear_table.task import ClearTableFR3Env
from tasks.extra.ball_valve.task import BallValveFR3Env
from tasks.extra.ball_valve_ring.task import BallValveRingFR3Env
from tasks.extra.button_cover.task import ButtonCoverFR3Env
from tasks.extra.circuit_breaker.task import CircuitBreakerFR3Env
from tasks.extra.drawer.task import DrawerFR3Env
from tasks.extra.drag_cube_to_zone.task import DragCubeToZoneFR3Env
from tasks.extra.drag_two_cubes_to_zones.task import DragTwoCubesToZonesFR3Env
from tasks.extra.gate_valve_large.task import GateValveLargeFR3Env
from tasks.extra.gate_valve_small.task import GateValveSmallFR3Env
from tasks.extra.key_lock.task import KeyLockFR3Env
from tasks.extra.lift_peg_upright.task import LiftPegUprightFR3Env
from tasks.extra.light_bulb.task import LightBulbFR3Env
from tasks.extra.peg_insertion.task import PegInsertionFR3Env
from tasks.extra.place_banana_on_plate.task import PlaceBananaOnPlateFR3Env
from tasks.extra.set_table.task import SetTableFR3Env
from tasks.extra.shock_absorber.task import ShockAbsorberFR3Env
from tasks.sort_then_stack.task import SortThenStackFR3Env
from tasks.extra.stack_cube.task import StackCubeFR3Env
from tasks.extra.stack_cube_colored.task import StackCubeColoredFR3Env
from tasks.extra.thread_m8.task import ThreadM8FR3Env
from tasks.extra.thread_m30.task import ThreadM30FR3Env
from tasks.carry_stack_to_shelf.task import CarryStackToShelfFR3Env
from tasks.extra.slide_puck_to_target.task import SlidePuckToTargetFR3Env
from tasks.put_blocks_in_bin.task import PutBlocksInBinFR3Env
from tasks.extra.place_block_in_bowl.task import PlaceBlockInBowlFR3Env
from tasks.pour_marbles.task import PourMarblesFR3Env
from tasks.extra.block_balance.task import BlockBalanceFR3Env
from tasks.extra.load_and_move_plate.task import LoadAndMovePlateFR3Env

TASKS = {
    "ball_valve": "BallValveFR3-v1",
    "ball_valve_ring": "BallValveRingFR3-v1",
    "button_cover": "ButtonCoverFR3-v1",
    "circuit_breaker": "CircuitBreakerFR3-v1",
    "clear_table": "ClearTableFR3-v1",
    "drawer": "DrawerFR3-v1",
    "gate_valve_large": "GateValveLargeFR3-v1",
    "gate_valve_small": "GateValveSmallFR3-v1",
    "key_lock": "KeyLockFR3-v1",
    "light_bulb": "LightBulbFR3-v1",
    "peg_insertion": "PegInsertionFR3-v1",
    "shock_absorber": "ShockAbsorberFR3-v1",
    "thread_m8": "ThreadM8FR3-v1",
    "thread_m30": "ThreadM30FR3-v1",
    "stack_cube_colored": "StackCubeColoredFR3-v1",
    "stack_cube": "StackCubeFR3-v1",
    "lift_peg_upright": "LiftPegUprightFR3-v1",
    "place_banana_on_plate": "PlaceBananaOnPlateFR3-v1",
    "drag_cube_to_zone": "DragCubeToZoneFR3-v1",
    "sort_then_stack": "SortThenStackFR3-v1",
    "drag_two_cubes_to_zones": "DragTwoCubesToZonesFR3-v1",
    "set_table": "SetTableFR3-v1",
}
ENV_CLASSES = {
    "ball_valve": BallValveFR3Env,
    "ball_valve_ring": BallValveRingFR3Env,
    "button_cover": ButtonCoverFR3Env,
    "circuit_breaker": CircuitBreakerFR3Env,
    "clear_table": ClearTableFR3Env,
    "drawer": DrawerFR3Env,
    "gate_valve_large": GateValveLargeFR3Env,
    "gate_valve_small": GateValveSmallFR3Env,
    "key_lock": KeyLockFR3Env,
    "light_bulb": LightBulbFR3Env,
    "peg_insertion": PegInsertionFR3Env,
    "shock_absorber": ShockAbsorberFR3Env,
    "thread_m8": ThreadM8FR3Env,
    "thread_m30": ThreadM30FR3Env,
    "stack_cube_colored": StackCubeColoredFR3Env,
    "stack_cube": StackCubeFR3Env,
    "lift_peg_upright": LiftPegUprightFR3Env,
    "place_banana_on_plate": PlaceBananaOnPlateFR3Env,
    "drag_cube_to_zone": DragCubeToZoneFR3Env,
    "sort_then_stack": SortThenStackFR3Env,
    "drag_two_cubes_to_zones": DragTwoCubesToZonesFR3Env,
    "set_table": SetTableFR3Env,
}

# Failure-labelled tasks; their solvers, perturbation modes and videos live in tasks/failure_solvers.py and
# tasks/failure_videos.py rather than generate_demos.py.
FAILURE_TASKS = {
    "carry_stack_to_shelf": "CarryStackToShelf-v1",
    "slide_puck_to_target": "SlidePuckToTarget-v1",
    "put_blocks_in_bin": "PutBlocksInBin-v1",
    "place_block_in_bowl": "PlaceBlockInBowl-v1",
    "load_and_move_plate": "LoadAndMovePlate-v1",
}
FAILURE_ENV_CLASSES = {
    "carry_stack_to_shelf": CarryStackToShelfFR3Env,
    "slide_puck_to_target": SlidePuckToTargetFR3Env,
    "put_blocks_in_bin": PutBlocksInBinFR3Env,
    "place_block_in_bowl": PlaceBlockInBowlFR3Env,
    "load_and_move_plate": LoadAndMovePlateFR3Env,
}

TASKS.update(FAILURE_TASKS)
ENV_CLASSES.update(FAILURE_ENV_CLASSES)

# Single-arm versions of DuoBench tasks; scripted solvers live in their task.py, videos in tasks/duobench_videos.py.
TASKS.update({"pour_marbles": "PourMarbles-v1", "block_balance": "BlockBalance-v1"})
ENV_CLASSES.update({"pour_marbles": PourMarblesFR3Env, "block_balance": BlockBalanceFR3Env})

from tasks.load_drawer_and_close.task import LoadDrawerAndCloseEnv
from tasks.stack_and_cover.task import StackAndCoverEnv
TASKS.update({'load_drawer_and_close': 'LoadDrawerAndClose-v1', 'stack_and_cover': 'StackAndCover-v1'})
ENV_CLASSES.update({'load_drawer_and_close': LoadDrawerAndCloseEnv, 'stack_and_cover': StackAndCoverEnv})
from tasks.insert_block_in_slot.task import InsertBlockInSlotEnv
TASKS.update({"insert_block_in_slot": "InsertBlockInSlot-v1"})
ENV_CLASSES.update({"insert_block_in_slot": InsertBlockInSlotEnv})
from tasks.nest_cups.task import NestCupsEnv
TASKS.update({"nest_cups": "NestCups-v1"})
ENV_CLASSES.update({"nest_cups": NestCupsEnv})
