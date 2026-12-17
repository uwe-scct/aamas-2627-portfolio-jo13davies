"""Run with pytest, or plain:  python tests/test_open_task.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np
from warehouse_env import Warehouse, Slot
from space_time_astar import SpaceTimeAStar, Reservations
from negotiation import RightOfWayPlanner, first_conflict
import game_theory as gt
import scenarios as sc


def open_room():
    return Warehouse(["#####", "#...#", "#...#", "#...#", "#####"], name="room")


# ---- environment -----------------------------------------------------------
def test_shelves_and_walls_block_but_slots_have_access_cells():
    env = sc.dead_end_map()
    assert env.get_neighbours((5, 5)) == [(5, 4), (6, 5), (5, 6), (4, 5)]
    assert not env.is_floor((4, 3))               # shelf
    assert env.slots["L2"].access == (5, 3)       # a specific slot has a specific access cell


# ---- space-time A* ---------------------------------------------------------
def test_plain_astar_is_shortest_manhattan():
    p = SpaceTimeAStar(open_room()).find_path((1, 1), (3, 3))
    assert len(p) - 1 == 4 and p[0] == (1, 1) and p[-1] == (3, 3)


def test_waits_when_blocked_and_never_enters_reserved_cell():
    env = Warehouse(["#####", "#...#", "#####"])
    res = Reservations.from_paths([(2, 1), (2, 1), (3, 1)])  # someone sits on (2,1) at t=0,1
    p = SpaceTimeAStar(env).find_path((1, 1), (3, 1), reservations=res)
    assert all((pos, t) not in res.vertex for t, pos in enumerate(p))
    assert p[-1] == (3, 1)


def test_head_on_swap_is_forbidden():
    other = [(2, 1), (1, 1)]                                   # other goes (2,1)->(1,1)
    # bare 1-tile corridor: the only way through is a swap, so there is NO legal plan
    bare = Warehouse(["####", "#..#", "####"])
    assert SpaceTimeAStar(bare).find_path((1, 1), (2, 1), reservations=Reservations.from_paths(other)) is None
    # with a passing bay above (1,1) a legal plan exists and it never swaps / shares a cell
    bay = Warehouse(["#.##", "#..#", "####"])
    p = SpaceTimeAStar(bay).find_path((1, 1), (2, 1), reservations=Reservations.from_paths(other))
    assert p is not None and first_conflict(p, other) is None


def test_dwell_ticks_must_also_be_free():
    env = Warehouse(["#####", "#...#", "#####"])
    res = Reservations.from_paths([(3, 1)] * 2 + [(3, 1)] * 2)  # someone on the goal for t=0..3
    p = SpaceTimeAStar(env).find_path((1, 1), (3, 1), dwell=2, reservations=res)
    assert len(p) - 1 >= 4 + 2                                  # arrives after t=3, then dwells 2


def test_conflict_detection():
    assert first_conflict([(0, 0), (1, 0)], [(2, 0), (1, 0)])["type"] == "vertex"
    assert first_conflict([(0, 0), (1, 0)], [(1, 0), (0, 0)])["type"] == "swap"
    assert first_conflict([(0, 0), (1, 0)], [(1, 0), (2, 0)]) is None   # following is legal


# ---- game theory (checked against the lecture's games) ---------------------
def test_prisoners_dilemma_has_single_equilibrium():
    # slide 16-17: C/D with (3,3),(0,5),(5,0),(1,1)  -> (D,D)
    U1 = np.array([[3, 0], [5, 1]])
    U2 = np.array([[3, 5], [0, 1]])
    assert gt.pure_nash(U1, U2) == [(1, 1)]


def test_matching_pennies_has_only_mixed_equilibrium():
    U1 = np.array([[1, -1], [-1, 1]])
    U2 = -U1
    assert gt.pure_nash(U1, U2) == []
    m = gt.mixed_nash(U1, U2)
    assert abs(m["p"] - .5) < 1e-9 and abs(m["q"] - .5) < 1e-9


def test_right_of_way_game_is_chicken():
    U1, U2 = gt.build_right_of_way_game(2, 6, crash=200, standoff=2)
    assert sorted(gt.pure_nash(U1, U2)) == [(gt.GO, gt.YIELD), (gt.YIELD, gt.GO)]
    m = gt.mixed_nash(U1, U2)
    assert m["standoff_prob"] > .9 and m["crash_prob"] < .01


def test_vickrey_pays_second_price_and_breaks_ties_by_credits():
    r = gt.vickrey_right_of_way({"a": 2, "b": 6}, {"a": 10, "b": 10}, ["a", "b"])
    assert (r["winner"], r["price"]) == ("b", 2)
    r = gt.vickrey_right_of_way({"a": 3, "b": 3}, {"a": 7, "b": 13}, ["a", "b"])
    assert r["winner"] == "b" and r["tie_break"] == "credits"
    r = gt.vickrey_right_of_way({"a": 3, "b": 3}, {"a": 10, "b": 10}, ["a", "b"])
    assert r["winner"] == "a" and r["tie_break"] == "id"


# ---- whole scenarios -------------------------------------------------------
def run(key, mode=None):
    spec = sc.SCENARIOS[key]
    env, bots = spec["build"]()
    return RightOfWayPlanner(env, mode or spec["mode"]).solve(bots)


def test_naive_crashes_negotiation_does_not():
    assert run("01_naive_collision").metrics["crashed"]
    for k in ("02_corridor_game_theory", "03_intersection_priority", "04_dead_end_lane"):
        o = run(k)
        assert not o.metrics["crashed"] and not o.deadlock and o.conflict is not None


def test_urgent_robot_wins_the_intersection():
    assert run("03_intersection_priority").game["winner"] == "Bot 2"


def test_deep_slot_robot_goes_first_in_dead_end_lane():
    o = run("04_dead_end_lane")
    assert o.game["winner"] == "Bot 2"
    assert o.metrics["weighted_delay"] < run("04_dead_end_lane", "fixed").metrics["weighted_delay"]


def test_repeated_ties_alternate():
    env, bots = sc.scenario_corridor()
    pl = RightOfWayPlanner(env, "auction")
    winners = [pl.solve(bots).game["winner"] for _ in range(4)]
    assert winners == ["Bot 1", "Bot 2", "Bot 1", "Bot 2"]


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for f in fns:
        f()
        print("PASS", f.__name__)
    print(f"{len(fns)} tests passed")
