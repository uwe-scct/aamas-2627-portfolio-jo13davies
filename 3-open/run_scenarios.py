"""Render the four demo GIFs:  python run_scenarios.py"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from negotiation import RightOfWayPlanner, describe_conflict
from render import render_outcome
from scenarios import SCENARIOS


def main(only=None):
    out_dir = os.path.join(HERE, "gifs")
    os.makedirs(out_dir, exist_ok=True)
    for key, spec in SCENARIOS.items():
        if only and key not in only:
            continue
        env, bots = spec["build"]()
        outcome = RightOfWayPlanner(env, spec["mode"]).solve(bots)
        path = os.path.join(out_dir, key + ".gif")
        n = render_outcome(env, outcome, spec["title"], path)
        kb = os.path.getsize(path) // 1024
        print(f"{key}: {n} frames, {kb} KB | conflict: {describe_conflict(outcome.conflict)} "
              f"| crashed: {outcome.metrics['crashed']}")


if __name__ == "__main__":
    main(sys.argv[1:] or None)
