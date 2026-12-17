"""
Evaluation:  python evaluate.py

Experiment 1  Does negotiation help? 500 random 2-robot jobs in the big warehouse
              (3 dead-end lanes). Compare naive / fixed priority / auction.
Experiment 2  Repeated game: do tied robots take turns?
"""
import random
import statistics as st
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from negotiation import RightOfWayPlanner, BotSpec, Task
from scenarios import big_warehouse_map, scenario_corridor, BLUE, ORANGE

DEPOTS = [(2, 7), (8, 7)]


def random_bots(env, rng):
    aisle = [c for c in env.floor_cells() if c[1] in (5, 6, 7) and env.symbol_at(c) == "."]
    starts = rng.sample(aisle, 2)
    slots = rng.sample(sorted(env.slots), 2)
    bots = []
    for i, (color, name) in enumerate(((BLUE, "Bot 1"), (ORANGE, "Bot 2"))):
        s = env.slots[slots[i]]
        tasks = [Task(f"pick {s.name}", s.access, 2, s.name), Task("drop-off", rng.choice(DEPOTS), 1)]
        bots.append(BotSpec(name, color, starts[i], tasks, priority=rng.choice([1, 3])))
    return bots


def experiment_random(n=500, seed=0):
    env = big_warehouse_map()
    rng = random.Random(seed)
    rows = {"fixed": [], "auction": []}
    conflicts = deadlocks = auction_better = fixed_better = 0
    for _ in range(n):
        bots = random_bots(env, rng)
        naive = RightOfWayPlanner(env, "naive").solve(bots)
        if naive.conflict is None:
            continue
        conflicts += 1
        res = {m: RightOfWayPlanner(env, m).solve(bots) for m in ("fixed", "auction")}
        if any(r.deadlock or r.metrics["crashed"] for r in res.values()):
            deadlocks += 1
            continue
        for m, r in res.items():
            rows[m].append((r.metrics["weighted_delay"], r.metrics["total_delay"], r.metrics["makespan"]))
        wf, wa = res["fixed"].metrics["weighted_delay"], res["auction"].metrics["weighted_delay"]
        auction_better += wa < wf
        fixed_better += wf < wa
    return n, conflicts, deadlocks, rows, auction_better, fixed_better


def experiment_repeated(episodes=8):
    env, bots = scenario_corridor()
    planner = RightOfWayPlanner(env, "auction")  # credits persist between episodes
    log = []
    for ep in range(1, episodes + 1):
        o = planner.solve(bots)
        g = o.game
        log.append((ep, g["winner"], g["tie_break"], dict(g["credits_after"])))
    return log


def main():
    lines = []
    n, conflicts, dl, rows, ab, fb = experiment_random()
    lines += ["## Experiment 1: 500 random jobs in the 3-lane warehouse", "",
              f"* jobs where the independent A* plans conflict: **{conflicts}/{n}** ({conflicts / n:.0%})",
              f"* naive A* would crash in all {conflicts} of them",
              f"* unresolved deadlocks (either negotiation mode): {dl}", "",
              f"Over the {len(rows['auction'])} conflicting jobs that both negotiation modes solved:", "",
              "| policy | mean weighted delay | mean total delay (ticks) | mean makespan |",
              "|---|---|---|---|"]
    for m, label in (("fixed", "fixed priority (Bot 1 first)"), ("auction", "Vickrey auction")):
        w, t, mk = zip(*rows[m])
        lines.append(f"| {label} | {st.mean(w):.2f} | {st.mean(t):.2f} | {st.mean(mk):.2f} |")
    lines += ["", f"Auction strictly better than fixed priority in **{ab}** jobs, strictly worse in **{fb}**, "
                  "equal in the rest.", ""]

    lines += ["## Experiment 2: repeated head-on encounters, equal priority (credits persist)", "",
              "| episode | right-of-way winner | decided by | credits after |", "|---|---|---|---|"]
    for ep, w, tb, cr in experiment_repeated():
        lines.append(f"| {ep} | {w} | {tb or 'higher bid'} | " + ", ".join(f"{k}: {v:g}" for k, v in cr.items()) + " |")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.md"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
