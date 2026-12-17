# Open Task: two warehouse robots that negotiate right-of-way

Two robots work in a warehouse made of one-tile-wide aisles and dead-end shelf lanes.
Their shortest paths often collide. They have to decide **who yields**, and they do it
with game theory instead of a hard-coded rule.

```
python run_scenarios.py        # regenerates gifs/*.gif
python evaluate.py             # regenerates results.md
python tests/test_open_task.py # 14 tests (pytest also works)
```

Needs only `numpy`, `matplotlib`, `Pillow`.

---

## 1. The idea in five sentences

1. Each robot plans its own shortest route with **A\*** (your worksheet code).
2. Robots **share their plans** and compare them tick by tick, so they can *predict* a collision before it happens.
3. A predicted collision is modelled as a **Chicken game** (GO / YIELD). It has two good equilibria and nothing says which one to play.
4. A **Vickrey auction** picks the equilibrium: the robot that would lose most by yielding wins the right of way, and pays the other one as compensation.
5. The loser re-plans with **space-time A\***, which can WAIT or duck into a bay, so the new plan cannot collide.

---

## 2. How the robots "predict their pathfinding to prevent it"

A path is just a list: `path[t]` = the cell the robot is in at tick `t`.
Two paths conflict if, at some tick:

| conflict | meaning | check |
|---|---|---|
| **vertex** | same cell, same tick | `p[t] == q[t]` |
| **swap** | head-on, trading places | `p[t] == q[t+1]` and `p[t+1] == q[t]` |

Following one tick behind is allowed (`p[t+1] == q[t]` is fine), so robots can queue in a lane.

To avoid a conflict, A\* gets two upgrades (file `space_time_astar.py`):

* the search state is **(cell, time)** and there is a fifth action, **WAIT**;
* a **reservation table** lists `(cell, tick)` pairs and swaps already claimed by the other robot; A\* refuses to expand into them.

Everything else is your A\*: `f = g + h`, priority queue, Manhattan heuristic
(still admissible, because waiting never gets you closer to the goal).
One improvement: parent pointers instead of copying the path into every queue entry.

---

## 3. The game theory (mapped to the lecture)

### Normal-form game (`game_theory.py`)

When a conflict is predicted, each robot picks **GO** or **YIELD**.

|  | Bot j GO | Bot j YIELD |
|---|---|---|
| **Bot i GO** | (-200, -200) | (0, -b_j) |
| **Bot i YIELD** | (-b_i, 0) | (-2, -2) |

* **-200**: crash. **-2**: both hesitate (small standoff cost).
* **b_i = priority_i x extra ticks robot i loses if it yields.** The "extra ticks" are *measured* by really re-planning with space-time A\*, not guessed.

This is the **Game of Chicken** (anticoordination, slide 11):

* **Two pure Nash equilibria**: (GO, YIELD) and (YIELD, GO). Nobody gains by deviating alone.
* **One mixed equilibrium** (computed like matching pennies): each robot GOes with probability ~1%, so both freeze ~98% of the time. Randomising is a terrible way to share a corridor.
* The game does **not** say which equilibrium to play. This is the *equilibrium selection problem*.

### Sealed-bid Vickrey auction (slide 27)

* Each robot bids `b_i` (what yielding would cost it).
* Highest bid gets the right of way and **pays the second-highest bid** to the loser as compensation.
* In a Vickrey auction, **bidding your true value is the best strategy**, so a robot gains nothing by pretending to be more urgent.
* The auction picks the equilibrium with the **smallest total weighted delay**.

### Repeated game (slides 19-20)

If bids tie (same priority, symmetric situation), the robot with **more credits wins**.
Credits move with every payment, so after winning once you are poorer and the other
robot gets its turn: reciprocity, like tit-for-tat. See Experiment 2 below.

### Extensive form / commitment (slide 21)

Robots with an already-committed plan move first, and a later robot simply best-responds
around it. In this demo both robots plan at t=0, so the auction is used instead.

---

## 4. The four GIFs (`gifs/`)

Every GIF shows: **1** both A\* paths + the predicted conflict (red ring), **2** the payoff
matrix, **3** bids/winner (and the loser's new dashed path, with pause bars where it waits),
**4** the run, **5** a result summary.

| GIF | Situation | What to say |
|---|---|---|
| `01_naive_collision` | Head-on in a 1-tile corridor, plain A\* | Both shortest paths use the same cell at t=3. Nobody checks. **Collision.** |
| `02_corridor_game_theory` | Same corridor, with negotiation | Perfectly symmetric, so bids tie (3 vs 3). Bot 1 wins on id, pays Bot 2 3 credits. **Bot 2 ducks into the passing bay**, waits, and carries on. 3 ticks lost, no crash. |
| `03_intersection_priority` | Perpendicular crossing, Bot 2 is urgent (priority 3) | Both want the centre cell at t=3. Bids: 1x1=1 vs 3x1=3. Urgent Bot 2 goes; Bot 1 waits **one** tick. |
| `04_dead_end_lane` | Bot 1 wants a **shallow** slot (depth 2), Bot 2 a **deep** slot (depth 4) in the same dead-end lane | Intuition says "shallow bot goes first, it's closer". The numbers say the opposite: if Bot 2 yields it waits for Bot 1's whole visit (6 ticks), but if Bot 1 yields it only steps aside and **follows one tick behind** (2 ticks). The auction finds *deep-first* by itself. |

---

## 5. Results (`results.md`)

500 random jobs, two robots, 3-lane warehouse, random priorities (1 or 3), pick + drop-off tasks.

* In **47%** of jobs the independent A\* plans conflict, so naive A\* would crash.
* Neither negotiation mode deadlocked.

| policy | mean weighted delay | mean total delay (ticks) | mean makespan |
|---|---|---|---|
| fixed priority (Bot 1 always first) | 4.32 | 2.19 | 23.27 |
| Vickrey auction | **2.26** | **1.57** | **22.84** |

Auction is strictly better than fixed priority in 75 jobs and never worse.

**Honest reading:** "never worse" is not a surprise. With two robots the auction just
picks the cheaper of the two orderings, and fixed priority picks one of them blindly.
The meaningful number is *how much* it saves (about half the weighted delay), and that
it never needs a hard-coded rule.

Repeated head-on encounters with equal priority alternate winners: Bot 1, Bot 2, Bot 1, ... (credits 7/13 then 10/10).

---

## 6. How this answers the tutor feedback

| Feedback | What was done |
|---|---|
| Multiple robots and how they interact | 2 robots, intent sharing, conflict prediction, negotiation, space-time re-planning |
| Shortest path to a *specific* slot | `Slot` = shelf cell + one access cell. Tasks target `env.slots["R4"].access`, not "nearest shelf" |
| Improve on plain A\* | Space-time A\* with WAIT, reservation table, dwell time, parent pointers; checked equivalent to your A\* when nothing is reserved |
| Agent architecture / learning | Deliberative planner + negotiation layer. Credits are persistent state that changes future behaviour |
| Game theory | Normal-form Chicken, pure + mixed Nash, Vickrey auction, repeated-game turn-taking |
| More original | One-tile aisles, dead-end lanes, slot-specific goals, "who enters the lane first" result |

---

## 7. Limitations (say these before the examiners do)

* **Two robots only.** With *n* robots you would resolve conflicts pairwise in a loop, or use a method such as Conflict-Based Search. Pairwise greedy resolution is not globally optimal.
* **One decision per plan.** The loser yields for its *whole* plan from t=0 (prioritised planning), not just at the one conflict.
* **Honest, synchronised robots.** Planning is centralised in code; the "broadcast" is simulated. Truthful bidding being optimal matters if robots are self-interested; here it mostly shows the theory.
* **Parameters are chosen, not learned.** Crash cost (200) and standoff cost (2) are hand-set. They only affect which equilibria exist, not who wins.
* **Robots disappear when finished** (after the last task). A real warehouse needs a parking/return policy.
* **Fixed environment, no slip.** Your `environment.yaml` slip probability is not modelled here. It is an obvious extension: plan with a safety margin.
* **No shelf capacity yet.** Your S1 = S2 - L - H weight equation is the natural next layer: a slot can *reject* an item, and the robot must re-bid for another slot.
* `aamaslib` was not available, so `warehouse_env.py` is a stand-in with the same method names (`grid`, `get_neighbours`, `ACTION_DELTAS`, `get_symbol_attribute`).

## 8. Possible extensions (for the "ambitious" band)

1. **Two floors + one elevator**: model the elevator as a single shared cell that holds one robot per tick. The auction then decides elevator access, the most natural fit for the tutor's suggestion.
2. **Shelf capacity**: add your slot-capacity equation; a full slot triggers a replan to another slot.
3. **n robots**: pairwise resolution loop, or CBS.
4. **Learning**: learn each shelf's fullness or the aisle congestion and feed it into the A\* step cost (your Q-learning work, used where it makes sense).

## 9. Files

| file | role |
|---|---|
| `warehouse_env.py` | grid, shelves, slots with access cells |
| `space_time_astar.py` | A\* + time + WAIT + reservations |
| `game_theory.py` | payoff matrix, pure/mixed Nash, Vickrey auction |
| `negotiation.py` | predict conflict, build game, auction, re-plan, metrics (modes: `naive`, `fixed`, `auction`) |
| `scenarios.py` | maps and the four scenarios |
| `render.py`, `run_scenarios.py` | GIF generation (uses your `robot.png` / `wall.png`) |
| `evaluate.py`, `results.md` | experiments |
| `tests/test_open_task.py` | 14 tests |
