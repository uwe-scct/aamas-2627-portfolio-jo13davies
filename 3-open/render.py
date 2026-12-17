"""
GIF renderer
============

Turns an `Outcome` (see negotiation.py) into an annotated GIF:

    phase 1  INTENT   both robots show their plain-A* path; the predicted conflict is marked
    phase 2  GAME     payoff matrix, Nash equilibria
    phase 3  AUCTION  bids, winner, payment; the loser's re-planned path appears
    phase 4  RUN      robots drive the final plans (waits are marked with pause bars)
    phase 5  SUMMARY  delays / collisions

For the naive scenario only INTENT (without prediction) and RUN are shown, and the run
ends in a collision.
"""

import os
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import numpy as np
from PIL import Image, ImageDraw

import game_theory as gt
from negotiation import describe_conflict

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "assets")
CELL_PX = 64
SUBFRAMES = 4
FRAME_MS = 85


def _load_assets():
    robot = Image.open(os.path.join(ASSETS, "robot.png")).convert("RGBA")
    wall = Image.open(os.path.join(ASSETS, "wall.png")).convert("RGB")
    return robot, wall


def build_background(env, wall_img):
    """Static map (floor, shelves, depots, wall.png tiles) as one image."""
    W, H = env.w * CELL_PX, env.h * CELL_PX
    img = Image.new("RGB", (W, H), (246, 243, 236))
    d = ImageDraw.Draw(img)
    wall = wall_img.resize((CELL_PX, CELL_PX))
    for y in range(env.h):
        for x in range(env.w):
            sym = env.grid[y][x]
            x0, y0 = x * CELL_PX, y * CELL_PX
            x1, y1 = x0 + CELL_PX - 1, y0 + CELL_PX - 1
            if sym == "#":
                img.paste(wall, (x0, y0))
            elif sym == "S":
                d.rectangle((x0 + 2, y0 + 2, x1 - 2, y1 - 2), fill=(205, 168, 108), outline=(130, 98, 52), width=2)
                d.line((x0 + 6, y0 + CELL_PX // 2, x1 - 6, y0 + CELL_PX // 2), fill=(150, 116, 66), width=2)
                d.line((x0 + CELL_PX // 2, y0 + 6, x0 + CELL_PX // 2, y1 - 6), fill=(150, 116, 66), width=1)
            elif sym == "D":
                d.rectangle((x0, y0, x1, y1), fill=(214, 238, 214), outline=(160, 198, 160))
                d.text((x0 + CELL_PX // 2 - 3, y0 + CELL_PX // 2 - 5), "D", fill=(70, 120, 70))
            else:
                d.rectangle((x0, y0, x1, y1), outline=(228, 223, 210))
    return np.asarray(img)


# ---------------------------------------------------------------------------
# Derived data about an outcome
# ---------------------------------------------------------------------------
def pos_at(path, t):
    return path[t] if t < len(path) else None


def status_at(plan, t):
    """('moving'|'waiting'|'working'|'done', label)"""
    path = plan.path
    for a, e, task in plan.windows:
        if a <= t < e:
            return "working", task.label
    if t >= len(path) - 1:
        return "done", ""
    if path[t] != path[t + 1]:
        return "moving", ""
    return "waiting", ""


def build_events(outcome):
    """tick -> list of human-readable events, from the final plans."""
    ev = {}
    for bot in outcome.bots:
        plan = outcome.final[bot.name]
        prev = None
        for t in range(len(plan.path)):
            st = status_at(plan, t)
            if st != prev:
                text = None
                if st[0] == "waiting":
                    text = f"{bot.name} waits (yielding)"
                elif st[0] == "working":
                    text = f"{bot.name} starts: {st[1]}"
                elif st[0] == "done":
                    text = f"{bot.name} finished"
                elif st[0] == "moving" and prev and prev[0] == "waiting":
                    text = f"{bot.name} moves on"
                if text:
                    ev.setdefault(t, []).append((bot.color, text))
            prev = st
    return ev


def crash_info(outcome):
    c = outcome.crash
    if not c:
        return None
    if c["type"] == "vertex":
        return {"freeze_t": c["t"] - 1, "point": c["cell"], "type": "vertex"}
    a, b = c["cells"]
    return {"freeze_t": c["t"], "point": ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2), "type": "swap"}


# ---------------------------------------------------------------------------
# Renderer
# ---------------------------------------------------------------------------
class Renderer:
    def __init__(self, env, outcome, title):
        self.env, self.o, self.title = env, outcome, title
        self.robot, wall = _load_assets()
        self.bg = build_background(env, wall)
        self.events = build_events(outcome)
        self.crash = crash_info(outcome)
        self.o.plain_paths = {b.name: outcome.plain[b.name].path for b in outcome.bots}
        self.fig = plt.figure(figsize=(11.5, 6.0), dpi=80)
        self.ax = self.fig.add_axes([0.01, 0.02, 0.57, 0.88])
        self.px = self.fig.add_axes([0.60, 0.02, 0.39, 0.88])
        rh = 0.82
        self.sprite_h, self.sprite_w = rh, rh * self.robot.width / self.robot.height
        self.sprite = np.asarray(self.robot)
        self.frames, self.durations = [], []

    # ----- map layer --------------------------------------------------------
    def _draw_map(self, positions, paths=None, from_t=0, conflict_marker=None,
                  crash=None, t_label=None, working=None):
        ax, env = self.ax, self.env
        ax.clear()
        ax.imshow(self.bg, extent=(0, env.w, env.h, 0), zorder=0, interpolation="nearest")
        ax.set_xlim(0, env.w)
        ax.set_ylim(env.h, 0)
        ax.set_aspect("equal")
        ax.axis("off")

        # task targets: shelf slot outline + flag on the access cell (faded once done)
        for bot in self.o.bots:
            plan = self.o.final[bot.name]
            for a, e, task in plan.windows:
                done = t_label is not None and t_label > e
                alpha = 0.25 if done else 1.0
                if task.slot:
                    sx, sy = env.slots[task.slot].shelf
                    ax.add_patch(Rectangle((sx + .04, sy + .04), .92, .92, fill=False,
                                           ec=bot.color, lw=3, alpha=alpha, zorder=2))
                    ax.text(sx + .5, sy + .5, task.slot, ha="center", va="center", fontsize=8,
                            color=bot.color, fontweight="bold", alpha=alpha, zorder=3)
                gx, gy = task.goal
                ax.add_patch(Rectangle((gx + .06, gy + .06), .88, .88, fill=False, ec=bot.color,
                                       lw=1.6, ls=":", alpha=alpha, zorder=2))

        # planned paths (dashed) with pause bars at planned waits
        if paths:
            for i, bot in enumerate(self.o.bots):
                path = paths[bot.name]
                off = -0.07 if i == 0 else 0.07
                pts = path[from_t:]
                if len(pts) > 1:
                    ax.plot([p[0] + .5 + off for p in pts], [p[1] + .5 + off for p in pts],
                            ls="--", lw=2.2, color=bot.color, alpha=.75, zorder=4)
                plan = self.o.final[bot.name] if paths is not self.o.plain_paths else self.o.plain[bot.name]
                for t in range(from_t, len(path) - 1):
                    if path[t] == path[t + 1] and not any(a <= t < e for a, e, _ in plan.windows):
                        x, y = path[t]
                        for dx in (.30, .55):
                            ax.add_patch(Rectangle((x + dx, y + .08 + (0 if i == 0 else .0)), .12, .30,
                                                   color=bot.color, zorder=6, ec="white", lw=.8))

        if conflict_marker:
            cx, cy = conflict_marker["xy"]
            ax.add_patch(Circle((cx + .5, cy + .5), .55, fill=False, ec="#e53e3e", lw=3.5, zorder=7))
            ax.text(cx + .5, cy - .12, conflict_marker["label"], ha="center", va="bottom",
                    fontsize=10, color="#e53e3e", fontweight="bold", zorder=8,
                    bbox=dict(fc="white", ec="#e53e3e", boxstyle="round,pad=0.2", alpha=.95))

        # robots
        for i, bot in enumerate(self.o.bots):
            p = positions.get(bot.name)
            if p is None:
                continue
            x, y = p
            ax.add_patch(Circle((x + .5, y + .5), .46, fc=bot.color, ec=bot.color, alpha=.30, lw=0, zorder=9))
            ax.add_patch(Circle((x + .5, y + .5), .46, fill=False, ec=bot.color, lw=3, zorder=9))
            ax.imshow(self.sprite, extent=(x + .5 - self.sprite_w / 2, x + .5 + self.sprite_w / 2,
                                           y + .5 + self.sprite_h / 2, y + .5 - self.sprite_h / 2), zorder=10)
            ax.add_patch(Circle((x + .2, y + .2), .17, fc="white", ec=bot.color, lw=2, zorder=11))
            ax.text(x + .2, y + .2, bot.name[-1], ha="center", va="center", fontsize=9,
                    fontweight="bold", color=bot.color, zorder=12)
            if working and working.get(bot.name):
                ax.add_patch(Rectangle((x + .68, y + .08), .22, .22, fc="#c99a56", ec="#7a5a2b", lw=1.5, zorder=12))
        ax.set_xlim(0, env.w)
        ax.set_ylim(env.h, 0)

        if crash:
            cx, cy = crash["point"]
            cx, cy = cx + .5, cy + .5
            ax.plot([cx - .35, cx + .35], [cy - .35, cy + .35], color="#e53e3e", lw=7, zorder=13)
            ax.plot([cx - .35, cx + .35], [cy + .35, cy - .35], color="#e53e3e", lw=7, zorder=13)
            ax.text(env.w / 2, 0.55, "COLLISION - both robots blocked", ha="center", va="center",
                    fontsize=15, color="white", fontweight="bold", zorder=14,
                    bbox=dict(fc="#e53e3e", ec="none", boxstyle="round,pad=0.35"))
        if t_label is not None:
            ax.text(0.01, 0.01, f"t = {int(t_label)}", transform=ax.transAxes, fontsize=13, fontweight="bold",
                    va="bottom", ha="left", color="#2d3748", zorder=15,
                    bbox=dict(fc="white", ec="#cbd5e0", boxstyle="round,pad=0.25", alpha=.9))

    # ----- panel layer ------------------------------------------------------
    def _text(self, y, s, size=9.5, color="#2d3748", weight="normal", x=0.02, family=None, wrap=None):
        ax = self.px
        if wrap:
            lines = textwrap.wrap(s, wrap)
        else:
            lines = [s]
        for ln in lines:
            ax.text(x, y, ln, fontsize=size, color=color, fontweight=weight, va="top", ha="left",
                    family=family or "DejaVu Sans")
            y -= size * 0.0036 + 0.012
        return y

    def _panel_base(self, phase_title=None, sub=None):
        ax = self.px
        ax.clear()
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        ax.add_patch(Rectangle((0, 0), 1, 1, fc="#f7fafc", ec="#cbd5e0", lw=1.2, transform=ax.transAxes))
        y = 0.975
        if phase_title:
            y = self._text(y, phase_title, 12, "#1a365d", "bold")
        if sub:
            y = self._text(y - 0.005, sub, 9, "#4a5568", wrap=56)
        return y - 0.012

    def _bot_cards(self, y, status=None, credits=None):
        for bot in self.o.bots:
            self.px.add_patch(Rectangle((0.02, y - 0.034), 0.035, 0.034, fc=bot.color, ec="none"))
            head = f"{bot.name}   priority {bot.priority:g}"
            if credits is not None:
                head += f"   credits {credits[bot.name]:g}"
            self.px.text(0.07, y, head, fontsize=9.5, fontweight="bold", color=bot.color, va="top")
            y -= 0.045
            line = "tasks: " + " -> ".join(t.label for t in bot.tasks)
            self.px.text(0.07, y, line, fontsize=8.5, color="#4a5568", va="top")
            y -= 0.04
            if status is not None:
                self.px.text(0.07, y, status[bot.name], fontsize=8.5, color="#2d3748", va="top", style="italic")
                y -= 0.04
            y -= 0.012
        return y

    def _draw_matrix(self, y_top, game, chosen=None):
        ax = self.px
        names = game["names"]
        U_i, U_j = game["U"]
        colors = {b.name: b.color for b in self.o.bots}
        x0, cw, ch = 0.20, 0.38, 0.085
        ax.text(x0 + cw, y_top, names[1] + " chooses", ha="center", va="top", fontsize=9,
                fontweight="bold", color=colors[names[1]])
        y_hdr = y_top - 0.038
        for c, a in enumerate(gt.ACTION_NAMES):
            ax.text(x0 + cw * (c + .5), y_hdr, a, ha="center", va="top", fontsize=9, fontweight="bold")
        y_rows = y_hdr - 0.03
        ax.text(0.02, y_rows - ch, names[0] + "\nchooses", ha="left", va="center", fontsize=8.5,
                fontweight="bold", color=colors[names[0]])
        for r, rname in enumerate(gt.ACTION_NAMES):
            ax.text(0.185, y_rows - ch * (r + .5), rname, ha="right", va="center", fontsize=9, fontweight="bold")
            for c in range(2):
                ne = (r, c) in game["pure_ne"]
                fc = "#c6f6d5" if ne else "#ffffff"
                if (r, c) == (gt.GO, gt.GO):
                    fc = "#fed7d7"
                ec, lw = "#a0aec0", 1.2
                if chosen == (r, c):
                    ec, lw = "#d69e2e", 4
                ax.add_patch(Rectangle((x0 + cw * c, y_rows - ch * (r + 1)), cw, ch, fc=fc, ec=ec, lw=lw))
                ax.text(x0 + cw * (c + .5), y_rows - ch * (r + .5), f"({U_i[r, c]:.0f}, {U_j[r, c]:.0f})",
                        ha="center", va="center", fontsize=10, family="monospace")
        return y_rows - 2 * ch - 0.02

    # ----- frame capture ----------------------------------------------------
    def _snap(self, ms):
        self.fig.canvas.draw()
        arr = np.asarray(self.fig.canvas.buffer_rgba())[:, :, :3]
        self.frames.append(Image.fromarray(arr))
        self.durations.append(ms)

    # ----- phases -----------------------------------------------------------
    def phase_intent(self):
        o = self.o
        start = {b.name: o.plain[b.name].path[0] for b in o.bots}
        marker = None
        if o.mode == "naive":
            y = self._panel_base("Naive: independent A*",
                                 "Each robot runs the plain A* from the worksheet to its own slot and "
                                 "ignores the other. Nobody shares or checks plans.")
            y = self._bot_cards(y)
            self._text(y - 0.01, "Both shortest paths happen to use the same single-tile corridor "
                       "at the same moment...", 9.5, "#c53030", wrap=54)
        else:
            c = o.conflict
            if c:
                xy = c["cell"] if c["type"] == "vertex" else (
                    (c["cells"][0][0] + c["cells"][1][0]) / 2, (c["cells"][0][1] + c["cells"][1][1]) / 2)
                marker = {"xy": xy, "label": f"t={c['t']}"}
            y = self._panel_base("STEP 1 - share intent, predict",
                                 "Each robot plans its shortest route with A* and BROADCASTS it. "
                                 "Comparing the two plans tick-by-tick predicts the future:")
            y = self._text(y, "Predicted conflict: " + describe_conflict(c), 10.5, "#c53030", "bold", wrap=48)
            y = self._text(y - 0.01, "If both just follow their plans they crash. Is there a "
                           "cheaper way to share the space than one robot giving up everything?",
                           9.5, wrap=54)
            self._bot_cards(y - 0.02)
        self._draw_map(start, paths=self.o.plain_paths, conflict_marker=marker, t_label=0)
        self._snap(3200)

    def phase_game(self):
        o, g = self.o, self.o.game
        if not g:
            return
        start = {b.name: o.plain[b.name].path[0] for b in o.bots}
        c = o.conflict
        marker = {"xy": c["cell"] if c["type"] == "vertex" else c["cells"][0], "label": f"t={c['t']}"}

        # frame A: the game
        y = self._panel_base("STEP 2 - right-of-way game (Chicken)",
                             "Payoffs = negative cost. Yielding costs a robot its priority x extra ticks; "
                             "GO/GO is a crash.")
        y = self._draw_matrix(y, g)
        y = self._text(y, "Green = pure Nash equilibrium: one robot goes, the other yields.", 9, "#276749", wrap=56)
        mx = g["mixed"]
        if mx:
            y = self._text(y - 0.005,
                           f"Mixed equilibrium: each GOes with prob ~{mx['p']:.0%}, so the robots "
                           f"freeze {mx['standoff_prob']:.0%} of the time. Bad.", 9, "#744210", wrap=56)
        self._text(y - 0.01, "Nothing in the game says WHO should yield. "
                   "We need a coordination device -> an auction.", 9.5, "#1a365d", "bold", wrap=52)
        self._draw_map(start, paths=self.o.plain_paths, conflict_marker=marker, t_label=0)
        self._snap(4200)

        # frame B: the auction / rule and the re-plan
        win, lose = g["winner"], g["loser"]
        chosen = (gt.GO if g["names"][0] == win else gt.YIELD,
                  gt.GO if g["names"][1] == win else gt.YIELD)
        if g["rule"] == "vickrey":
            y = self._panel_base("STEP 3 - Vickrey (2nd-price) auction",
                                 "bid = priority x ticks lost if I yield. Truthful bidding is the best "
                                 "strategy in a Vickrey auction.")
        else:
            y = self._panel_base("STEP 3 - fixed priority rule",
                                 "No game, no bids: Bot 1 always has the right of way.")
        y = self._draw_matrix(y, g, chosen=chosen)
        if g["rule"] == "vickrey":
            for b in o.bots:
                d = g["delay"][b.name]
                dtxt = "blocked" if d == float("inf") else f"{d:g} ticks"
                y = self._text(y, f"{b.name}: lose {dtxt} x priority {b.priority:g} -> bid {g['bids'][b.name]:g}",
                               9.5, b.color, "bold", wrap=56)
            msg = f"{win} wins and pays {g['price']:g} credits to {lose} (2nd price) as compensation."
            if g["tie"]:
                why = {"credits": "more credits (it yielded before - its turn)", "id": "lower id"}[g["tie_break"]]
                msg = f"TIE in bids -> {win} wins on {why}. " + msg
            y = self._text(y - 0.005, msg, 9.5, "#1a365d", "bold", wrap=54)
        else:
            y = self._text(y, f"{win} goes first, {lose} yields "
                           f"({g['delay'][lose]:g} ticks lost; the other order would lose "
                           f"{g['delay'][win]:g}).", 9.5, "#1a365d", "bold", wrap=54)
        self._text(y - 0.005, f"STEP 4: {lose} re-plans with space-time A* around {win}'s reserved "
                   "path (dashes). It may WAIT or duck into a bay: the result cannot collide.", 9, wrap=56)
        final_paths = {b.name: o.final[b.name].path for b in o.bots}
        self._draw_map(start, paths=final_paths, conflict_marker=marker, t_label=0)
        self._snap(5200)

    def phase_run(self):
        o = self.o
        names = [b.name for b in o.bots]
        final = {n: o.final[n].path for n in names}
        T = max(len(p) for p in final.values())
        ct = self.crash["freeze_t"] if self.crash else None
        last_t = ct if ct is not None else T - 1
        log = []

        def panel(t):
            heading = "RUN - robots execute their plans" if o.mode != "naive" else "RUN - no negotiation"
            y = self._panel_base(heading)
            status = {}
            for b in o.bots:
                s, label = status_at(o.final[b.name], t)
                status[b.name] = {"moving": "moving", "waiting": "waiting (yielding)",
                                  "working": label, "done": "delivered"}[s]
                if self.crash and t >= ct:
                    status[b.name] = "BLOCKED - collision"
            credits = o.game["credits_after"] if (o.game and "credits_after" in o.game) else None
            y = self._bot_cards(y, status, credits)
            y = self._text(y, "Event log", 10, "#1a365d", "bold")
            for col, txt in log[-6:]:
                y = self._text(y, txt, 9, col)

        for t in range(0, last_t + 1):
            if t == 0:
                for col, txt in self.events.get(0, []):
                    log.append((col, f"t=0  {txt}"))
            if t == last_t and ct is None:
                break
            if t == 0:
                pos = {n: pos_at(final[n], 0) for n in names}
                panel(0)
                self._draw_map(pos, paths=final, from_t=0, t_label=0,
                               working={n: status_at(o.final[n], 0)[0] == "working" for n in names})
                self._snap(900)
            if t == last_t:
                break
            for k in range(1, SUBFRAMES + 1):
                f = k / SUBFRAMES
                pos = {}
                for n in names:
                    a, b = pos_at(final[n], t), pos_at(final[n], t + 1)
                    if a is None:
                        pos[n] = None
                    elif b is None:
                        pos[n] = a if f < 1 else None
                    else:
                        pos[n] = (a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f)
                tl = t + (1 if k == SUBFRAMES else 0)
                if k == SUBFRAMES:
                    for col, txt in self.events.get(t + 1, []):
                        log.append((col, f"t={t + 1}  {txt}"))
                panel(tl)
                self._draw_map(pos, paths=final, from_t=tl, t_label=tl,
                               working={n: status_at(o.final[n], tl)[0] == "working" for n in names})
                self._snap(FRAME_MS)

        if self.crash:  # bots lurch towards each other then stop
            t = ct
            for k in range(1, 4):
                f = 0.16 * k
                pos = {}
                for n in names:
                    a = pos_at(final[n], t)
                    b = pos_at(final[n], t + 1)
                    if self.crash["type"] == "vertex":
                        b = pos_at(final[n], t + 1)
                    pos[n] = a if (a is None or b is None) else (a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f)
                panel(t)
                self._draw_map(pos, paths=None, t_label=t)
                self._snap(FRAME_MS)
            log.append(("#c53030", f"t={t + 1}  COLLISION - {describe_conflict(o.crash)}"))
            panel(t)
            self._draw_map(pos, paths=None, t_label=t, crash=self.crash)
            self._snap(2200)

    def phase_summary(self):
        o, m = self.o, self.o.metrics
        label = {"naive": "Naive A*", "fixed": "Fixed priority", "auction": "Game theory (auction)"}[o.mode]
        y = self._panel_base(f"Result: {label}")
        if m["crashed"]:
            y = self._text(y, "Collision. Neither robot finishes its task. In a real warehouse this is a "
                           "blocked aisle and a stopped line.", 10.5, "#c53030", "bold", wrap=48)
        else:
            y = self._text(y, "No collision. Both robots finish.", 11, "#276749", "bold")
            for b in o.bots:
                bm = m["bots"][b.name]
                y = self._text(y - 0.005, f"{b.name}: done at t={bm['finish']} (alone: t={bm['plain_finish']}), "
                               f"delay {bm['delay']}, waited {bm['wait_ticks']} ticks", 9.5, b.color, "bold", wrap=56)
            y = self._text(y - 0.01, f"Total weighted delay: {m['weighted_delay']:g}   |   makespan: t={m['makespan']}",
                           10, "#1a365d", "bold", wrap=56)
            g = o.game
            if g and g["rule"] == "vickrey":
                y = self._text(y - 0.01, f"Credits after: " + ", ".join(
                    f"{k} {v:g}" for k, v in g["credits_after"].items()), 9.5, "#4a5568")
        final = {b.name: o.final[b.name].path for b in o.bots}
        end_pos = {b.name: None for b in o.bots}
        if m["crashed"]:
            ct = self.crash["freeze_t"]
            end_pos = {n: pos_at(p, ct) for n, p in final.items()}
        self._draw_map(end_pos, crash=self.crash, t_label=None)
        self._snap(3000)

    def save(self, path):
        pal = [f.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in self.frames]
        pal[0].save(path, save_all=True, append_images=pal[1:], duration=self.durations,
                    loop=0, optimize=False, disposal=2)
        plt.close(self.fig)


def render_outcome(env, outcome, title, out_path):
    r = Renderer(env, outcome, title)
    r.fig.text(0.012, 0.955, title, fontsize=13.5, fontweight="bold", color="#1a365d", va="center")
    r.phase_intent()
    if outcome.mode != "naive":
        r.phase_game()
    r.phase_run()
    r.phase_summary()
    r.save(out_path)
    return len(r.frames)
