"""
Space-time A*  (your WS2 A* + a time dimension)
===============================================

Your worksheet A* searches over *positions*. That is enough for one robot, but
with two robots the cheapest route is not just "shortest in space": a robot may
need to WAIT, or duck into a side bay, so the other can pass.

Two changes turn A* into a multi-agent planner:

1. The search state is (position, time) instead of just position, and there is
   a 5th action: WAIT.
2. A *reservation table* lists (cell, time) pairs that are already taken by
   another robot, plus head-on swaps that are forbidden. A* simply refuses to
   expand into reserved states.

What stays the same as your code: f = g + h, a priority queue, Manhattan
heuristic (still admissible: waiting never makes the goal closer), the
`_heuristic_distance` / `_step_cost` / `find_path` structure.

What is improved: parent pointers instead of copying the whole path into every
queue entry (your TODO 3 does `path_to_current + [neighbour]`, which is
O(path length) per push).
"""

import heapq
import itertools
from dataclasses import dataclass, field


@dataclass
class Reservations:
    """Cells/moves another robot has already claimed, in absolute ticks."""
    vertex: set = field(default_factory=set)  # {(cell, t)}  somebody is in cell at tick t
    edge: set = field(default_factory=set)    # {(from, to, t)} moving from->to during t->t+1 is forbidden

    @classmethod
    def from_paths(cls, *paths):
        r = cls()
        for p in paths:
            r.add_path(p)
        return r

    def add_path(self, path):
        """Reserve everything a robot following `path` (index = tick) will do."""
        for t, pos in enumerate(path):
            self.vertex.add((pos, t))
            if t + 1 < len(path) and path[t + 1] != pos:
                # the other robot moves pos -> path[t+1]; the reverse move would be a head-on swap
                self.edge.add((path[t + 1], pos, t))


class SpaceTimeAStar:
    def __init__(self, env, heuristic="manhattan", horizon=120, wait_cost=1.01):
        self.env = env
        self.heuristic = heuristic
        self.horizon = horizon
        # waiting costs a hair more than moving, so ties prefer to keep moving
        self.wait_cost = wait_cost

    # -- same hooks as your AStarAgent ---------------------------------------
    def _step_cost(self, position):
        """Cost of entering a cell. Uniform 1.0 = optimise for time (throughput)."""
        return 1.0

    def _heuristic_distance(self, a, b):
        dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
        if self.heuristic == "manhattan":
            return dx + dy
        return (dx * dx + dy * dy) ** 0.5

    # -- the search -----------------------------------------------------------
    def find_path(self, start, goal, t0=0, dwell=0, reservations=None):
        """
        Cheapest conflict-free path start -> goal beginning at tick t0.

        `dwell`: the robot must then STAY on the goal for `dwell` more ticks
        (picking an item). Those ticks must also be conflict free.

        Returns a list of positions; index i is the position at tick t0 + i.
        The last `dwell` entries are the dwell ticks. Returns None if no path
        exists within the horizon.
        """
        res = reservations or Reservations()
        counter = itertools.count()
        h0 = self._heuristic_distance(start, goal)
        open_heap = [(h0, h0, next(counter), 0.0, start, t0)]
        best_g = {(start, t0): 0.0}
        parent = {}

        while open_heap:
            _, _, _, g, pos, t = heapq.heappop(open_heap)
            if g > best_g.get((pos, t), float("inf")):
                continue  # stale queue entry

            if pos == goal and self._can_dwell(goal, t, dwell, res):
                return self._reconstruct(parent, (pos, t)) + [goal] * dwell

            if t - t0 >= self.horizon:
                continue

            options = [(n, self._step_cost(n)) for n in self.env.get_neighbours(pos)]
            options.append((pos, self.wait_cost))  # WAIT
            for nxt, cost in options:
                if (nxt, t + 1) in res.vertex:
                    continue
                if nxt != pos and (pos, nxt, t) in res.edge:
                    continue
                ng = g + cost
                key = (nxt, t + 1)
                if ng < best_g.get(key, float("inf")):
                    best_g[key] = ng
                    parent[key] = (pos, t)
                    h = self._heuristic_distance(nxt, goal)
                    heapq.heappush(open_heap, (ng + h, h, next(counter), ng, nxt, t + 1))
        return None

    @staticmethod
    def _can_dwell(goal, t, dwell, res):
        return all((goal, t + k) not in res.vertex for k in range(1, dwell + 1))

    @staticmethod
    def _reconstruct(parent, key):
        path = [key[0]]
        while key in parent:
            key = parent[key]
            path.append(key[0])
        path.reverse()
        return path
