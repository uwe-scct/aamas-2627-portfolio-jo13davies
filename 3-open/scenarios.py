"""Maps and scenarios used for the demos, GIFs and evaluation."""

from warehouse_env import Warehouse, Slot
from negotiation import BotSpec, Task

BLUE, ORANGE = "#2b6cb0", "#dd6b20"


# ---------------------------------------------------------------------------
# Maps
# ---------------------------------------------------------------------------
def corridor_map():
    """Two rooms joined by a ONE-tile corridor with two passing bays."""
    rows = ["###############",
            "#S..##.#.##..S#",
            "#.............#",
            "#S..#######..S#",
            "###############"]
    slots = [Slot("L1", (1, 1), (2, 1)), Slot("L2", (1, 3), (2, 3)),
             Slot("R1", (13, 1), (12, 1)), Slot("R2", (13, 3), (12, 3))]
    return Warehouse(rows, slots, "corridor")


def plus_map():
    """A 4-way intersection of one-tile aisles with a shelf at the end of each arm."""
    rows = ["####S####",
            "####.####",
            "####.####",
            "####.####",
            "S.......S",
            "####.####",
            "####.####",
            "####.####",
            "####S####"]
    slots = [Slot("N", (4, 0), (4, 1)), Slot("S", (4, 8), (4, 7)),
             Slot("W", (0, 4), (1, 4)), Slot("E", (8, 4), (7, 4))]
    return Warehouse(rows, slots, "intersection")


def lane_slots(lane_x, y_top, y_bottom):
    """Slots on both sides of a dead-end lane. depth 1 = nearest the aisle."""
    slots = []
    for y in range(y_top, y_bottom + 1):
        depth = y_bottom - y + 1
        slots.append(Slot(f"L{depth}", (lane_x - 1, y), (lane_x, y)))
        slots.append(Slot(f"R{depth}", (lane_x + 1, y), (lane_x, y)))
    return slots


def dead_end_map():
    """One shelf block with a 1-tile dead-end lane (depth 4) opening onto a wide aisle."""
    rows = ["###########",
            "#SSSS.SSSS#",
            "#SSSS.SSSS#",
            "#SSSS.SSSS#",
            "#SSSS.SSSS#",
            "#.........#",
            "#.........#",
            "#.D.....D.#",
            "###########"]
    return Warehouse(rows, lane_slots(5, 1, 4), "dead-end lane")


def big_warehouse_map():
    """Three dead-end lanes, a 3-wide aisle and two depots. Used for the random experiments."""
    shelf_row = "#SS.SSS.SSS.SS#"
    aisle = "#" + "." * 13 + "#"
    rows = ["#" * 15] + [shelf_row] * 4 + [aisle, aisle, "#.D.....D.....#", "#" * 15]
    slots = []
    for lane in (3, 7, 11):
        slots += [Slot(f"x{lane}-{s.name}", s.shelf, s.access) for s in lane_slots(lane, 1, 4)]
    return Warehouse(rows, slots, "big warehouse")


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------
def pick(env, slot, dwell=2):
    return Task(f"pick {slot}", env.slots[slot].access, dwell, slot)


def scenario_corridor():
    env = corridor_map()
    bots = [BotSpec("Bot 1", BLUE, (4, 2), [pick(env, "R1")]),
            BotSpec("Bot 2", ORANGE, (10, 2), [pick(env, "L1")])]
    return env, bots


def scenario_intersection():
    env = plus_map()
    bots = [BotSpec("Bot 1", BLUE, (1, 4), [pick(env, "E")], priority=1),
            BotSpec("Bot 2", ORANGE, (4, 1), [pick(env, "S")], priority=3)]
    return env, bots


def scenario_dead_end():
    env = dead_end_map()
    bots = [BotSpec("Bot 1", BLUE, (5, 5), [pick(env, "L2"), Task("drop-off", (2, 7), 1)]),
            BotSpec("Bot 2", ORANGE, (4, 5), [pick(env, "R4"), Task("drop-off", (8, 7), 1)])]
    return env, bots


SCENARIOS = {
    "01_naive_collision": dict(
        build=scenario_corridor, mode="naive",
        title="Scenario 1: naive A* - robots ignore each other"),
    "02_corridor_game_theory": dict(
        build=scenario_corridor, mode="auction",
        title="Scenario 2: head-on in a 1-tile corridor"),
    "03_intersection_priority": dict(
        build=scenario_intersection, mode="auction",
        title="Scenario 3: crossing at an intersection (Bot 2 is urgent)"),
    "04_dead_end_lane": dict(
        build=scenario_dead_end, mode="auction",
        title="Scenario 4: who enters the dead-end lane first?"),
}
