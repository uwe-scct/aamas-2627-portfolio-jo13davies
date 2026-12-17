"""
Two-robot negotiation
=====================

Pipeline (all robots run this, it is deterministic so they all reach the same answer):

1. PLAN     each robot plans its full task list with plain A* (ignoring the other).
2. BROADCAST robots share their planned paths (intent sharing).
3. PREDICT  compare the two paths tick by tick. Vertex conflict = same cell, same
            tick. Swap conflict = trading places head-on.
4. VALUE    for each robot: "how many extra ticks would I lose if I yield?",
            found by really re-planning with space-time A* around the other's path.
            bid_i = priority_i x extra_ticks_i
5. GAME     build the Chicken payoff matrix, find its Nash equilibria.
6. AUCTION  sealed-bid Vickrey auction picks which equilibrium is played.
7. REPLAN   the loser re-plans around the winner's reserved path. The result is
            conflict-free by construction.

Modes (for comparison in the evaluation):
    "naive"    steps 1 only. Robots ignore each other and may crash.
    "fixed"    steps 1-3, then Bot 1 always wins (fixed priority, no game).
    "auction"  the full pipeline above.
"""

from collections import defaultdict
from dataclasses import dataclass, field

from space_time_astar import SpaceTimeAStar, Reservations
import game_theory as gt


# --------------------------------------------------------------------------
# Data classes
# --------------------------------------------------------------------------
@dataclass
class Task:
    label: str
    goal: tuple          # cell the robot must stand on
    dwell: int = 1       # ticks it must stay there (picking / dropping)
    slot: str = None     # name of the shelf slot, if any


@dataclass
class BotSpec:
    name: str
    color: str
    start: tuple
    tasks: list
    priority: float = 1.0


@dataclass
class Plan:
    path: list                                   # position at each tick, index = tick
    windows: list = field(default_factory=list)  # [(t_arrive, t_end, Task)]

    @property
    def end(self):
        return len(self.path) - 1


@dataclass
class Outcome:
    mode: str
    bots: list
    plain: dict            # name -> Plan (independent A*)
    final: dict            # name -> Plan (after negotiation)
    conflict: dict = None  # first predicted conflict between the plain plans
    game: dict = None
    crash: dict = None     # physical collision when the final plans are executed
    deadlock: bool = False
    metrics: dict = field(default_factory=dict)


# --------------------------------------------------------------------------
# Conflict detection
# --------------------------------------------------------------------------
def first_conflict(p, q):
    """First vertex or swap conflict between two paths (index = tick), or None."""
    for t in range(max(len(p), len(q))):
        if t < len(p) and t < len(q):
            if p[t] == q[t]:
                return {"type": "vertex", "t": t, "cell": p[t]}
            if (t + 1 < len(p) and t + 1 < len(q) and p[t] != p[t + 1]
                    and p[t] == q[t + 1] and p[t + 1] == q[t]):
                return {"type": "swap", "t": t, "cells": (p[t], p[t + 1])}
    return None


def describe_conflict(c):
    if c is None:
        return "no conflict"
    if c["type"] == "vertex":
        return f"both want cell {c['cell']} at t={c['t']}"
    return f"head-on swap {c['cells'][0]}<->{c['cells'][1]} at t={c['t']}->{c['t'] + 1}"


# --------------------------------------------------------------------------
# The planner
# --------------------------------------------------------------------------
class RightOfWayPlanner:
    def __init__(self, env, mode="auction", crash_cost=200.0, standoff=2.0,
                 start_credits=10.0, cap=150.0):
        assert mode in ("naive", "fixed", "auction")
        self.env = env
        self.mode = mode
        self.crash_cost = crash_cost
        self.standoff = standoff
        self.cap = cap                       # cap on "I can never get through" bids
        self.astar = SpaceTimeAStar(env)
        self.credits = defaultdict(lambda: start_credits)  # persists across episodes

    # one robot, whole task list, one reservation table
    def plan_chain(self, bot, reservations=None):
        path, windows = [bot.start], []
        for task in bot.tasks:
            t = len(path) - 1
            seg = self.astar.find_path(path[-1], task.goal, t0=t, dwell=task.dwell,
                                       reservations=reservations)
            if seg is None:
                return None
            arrive = t + len(seg) - 1 - task.dwell
            windows.append((arrive, arrive + task.dwell, task))
            path.extend(seg[1:])
        return Plan(path, windows)

    def solve(self, bots):
        assert len(bots) == 2, "this demo negotiates exactly two robots"
        a, b = bots
        names = [a.name, b.name]
        plain = {x.name: self.plan_chain(x) for x in bots}
        if any(p is None for p in plain.values()):
            raise RuntimeError("a robot has no path even when alone")
        conflict = first_conflict(plain[a.name].path, plain[b.name].path)
        out = Outcome(self.mode, bots, plain, dict(plain), conflict)

        if self.mode != "naive" and conflict is not None:
            self._resolve(out, names)

        # what actually happens when the robots drive their final plans?
        out.crash = first_conflict(out.final[a.name].path, out.final[b.name].path)
        out.metrics = self._metrics(out)
        return out

    # ---- steps 4-7 ----------------------------------------------------------
    def _resolve(self, out, names):
        bots = {x.name: x for x in out.bots}
        alt, delay, value = {}, {}, {}
        for me, other in ((names[0], names[1]), (names[1], names[0])):
            res = Reservations.from_paths(out.plain[other].path)
            alt[me] = self.plan_chain(bots[me], res)
            if alt[me] is None:
                delay[me] = float("inf")
                value[me] = self.cap
            else:
                delay[me] = alt[me].end - out.plain[me].end
                value[me] = min(bots[me].priority * delay[me], self.cap)

        U_i, U_j = gt.build_right_of_way_game(value[names[0]], value[names[1]],
                                              self.crash_cost, self.standoff)
        game = {
            "names": names, "delay": delay, "bids": dict(value),
            "U": (U_i, U_j), "pure_ne": gt.pure_nash(U_i, U_j),
            "mixed": gt.mixed_nash(U_i, U_j),
        }

        if self.mode == "auction":
            v = gt.vickrey_right_of_way(value, self.credits, names)
            game["rule"] = "vickrey"
        else:  # fixed priority: first robot always wins, nothing is paid
            v = {"winner": names[0], "loser": names[1], "price": 0.0,
                 "tie": False, "tie_break": None}
            game["rule"] = "fixed"
        game.update(v)

        # if the chosen loser has no way to yield, swap roles; if neither can -> deadlock
        if alt[v["loser"]] is None:
            if alt[v["winner"]] is not None:
                game["winner"], game["loser"] = v["loser"], v["winner"]
                game["forced"] = True
            else:
                out.deadlock = True
                out.game = game
                return
        win, lose = game["winner"], game["loser"]
        out.final[lose] = alt[lose]
        out.final[win] = out.plain[win]
        if self.mode == "auction":
            self.credits[win] -= game["price"]
            self.credits[lose] += game["price"]
        game["credits_after"] = {n: self.credits[n] for n in names}
        out.game = game

    # ---- metrics --------------------------------------------------------------
    def _metrics(self, out):
        m = {"crashed": out.crash is not None, "deadlock": out.deadlock, "bots": {}}
        total = weighted = waits = 0
        for bot in out.bots:
            plan, plain = out.final[bot.name], out.plain[bot.name]
            delay = plan.end - plain.end
            idle = 0
            for t in range(len(plan.path) - 1):
                if plan.path[t] == plan.path[t + 1] and not any(a <= t < e for a, e, _ in plan.windows):
                    idle += 1
            m["bots"][bot.name] = {"finish": plan.end, "plain_finish": plain.end,
                                   "delay": delay, "wait_ticks": idle}
            total += delay
            weighted += bot.priority * delay
            waits += idle
        m.update(total_delay=total, weighted_delay=weighted, wait_ticks=waits,
                 makespan=max(out.final[b.name].end for b in out.bots))
        return m
