"""
Warehouse grid environment
==========================

A small, self-contained grid world that mimics the parts of the aamaslib
environment API that your WS2 A* agent relies on:

    env.grid                       -> list of rows, env.grid[y][x] is a symbol
    env.ACTION_DELTAS              -> [(0,-1),(1,0),(0,1),(-1,0)] = up,right,down,left
    env.get_neighbours(pos)        -> walkable 4-neighbours
    env.get_symbol_attribute(...)  -> reward lookup (used for A* step costs)

so it can be swapped for a `BaseGridEnvironment` subclass later.

Symbols
-------
'#'  wall   - impassable, nothing to interact with
'S'  shelf  - impassable, BUT a robot can interact with it from an *access cell*
'.'  floor  - walkable
'D'  depot  - walkable floor where robots drop off / finish
"""

from dataclasses import dataclass

ACTION_DELTAS = [(0, -1), (1, 0), (0, 1), (-1, 0)]  # up, right, down, left (same as aamaslib)

SYMBOLS = {
    "#": {"name": "wall", "reward": -10.0},
    "S": {"name": "shelf", "reward": -10.0},
    ".": {"name": "floor", "reward": -0.1},
    "D": {"name": "depot", "reward": -0.1},
}
WALKABLE = ".D"


@dataclass(frozen=True)
class Slot:
    """
    One specific storage slot on a shelf.

    A robot cannot enter the shelf cell. It must stand on this slot's *access
    cell* to use it. Planning to the access cell of the *specific* slot (not
    "the nearest shelf") is what the tutor feedback asked for.
    """
    name: str
    shelf: tuple   # (x, y) of the shelf cell
    access: tuple  # (x, y) of the floor cell the robot must stand on


class Warehouse:
    ACTION_DELTAS = ACTION_DELTAS

    def __init__(self, rows, slots=(), name=""):
        self.name = name
        self.grid = [list(r) for r in rows]
        assert len({len(r) for r in self.grid}) == 1, "all rows must be the same length"
        self.h = len(self.grid)
        self.w = len(self.grid[0])
        self.slots = {s.name: s for s in slots}
        for s in slots:
            assert self.symbol_at(s.shelf) == "S", f"slot {s.name}: shelf cell is not 'S'"
            assert self.is_floor(s.access), f"slot {s.name}: access cell is not floor"
            dx = abs(s.shelf[0] - s.access[0])
            dy = abs(s.shelf[1] - s.access[1])
            assert dx + dy == 1, f"slot {s.name}: access cell must touch the shelf"

    def in_bounds(self, pos):
        return 0 <= pos[0] < self.w and 0 <= pos[1] < self.h

    def symbol_at(self, pos):
        return self.grid[pos[1]][pos[0]]

    def is_floor(self, pos):
        return self.in_bounds(pos) and self.symbol_at(pos) in WALKABLE

    def get_neighbours(self, pos):
        x, y = pos
        out = []
        for dx, dy in ACTION_DELTAS:
            nxt = (x + dx, y + dy)
            if self.is_floor(nxt):
                out.append(nxt)
        return out

    def get_symbol_attribute(self, symbol, attribute, default=None):
        return SYMBOLS.get(symbol, {}).get(attribute, default)

    def get_action_space_size(self):
        return len(ACTION_DELTAS)

    def floor_cells(self):
        return [(x, y) for y in range(self.h) for x in range(self.w) if self.is_floor((x, y))]
