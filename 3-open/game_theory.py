"""
Game theory for two robots that want the same space at the same time
====================================================================

Everything here maps to a concept from the Game Theory lecture:

* Normal-form game ............ `build_right_of_way_game`
* Pure / mixed Nash equilibria  `pure_nash`, `mixed_nash`
* Chicken (anticoordination) ... the structure of the game below
* Sealed-bid Vickrey auction ... `vickrey_right_of_way`

The game
--------
When two planned paths collide, each robot chooses GO or YIELD.

              Bot j GO          Bot j YIELD
Bot i GO      (-C, -C)          (0, -b_j)
Bot i YIELD   (-b_i, 0)         (-s, -s)

C   crash cost (huge)
b_i weighted delay robot i suffers if IT yields  (= priority_i x extra ticks)
s   small standoff cost when both hesitate

That is Chicken: two pure equilibria (one goes, one yields) and a wasteful mixed one.
Nothing in the game itself says WHICH robot should yield. That is the
equilibrium selection problem, which is what the auction solves.
"""

import numpy as np

GO, YIELD = 0, 1
ACTION_NAMES = ("GO", "YIELD")


def build_right_of_way_game(b_i, b_j, crash=200.0, standoff=2.0):
    """Return payoff matrices (U_i, U_j) indexed [action_i, action_j]."""
    U_i = np.array([[-crash, 0.0],
                    [-b_i, -standoff]])
    U_j = np.array([[-crash, -b_j],
                    [0.0, -standoff]])
    return U_i, U_j


def pure_nash(U_i, U_j):
    """All pure-strategy Nash equilibria: nobody gains by deviating alone."""
    eq = []
    for a in (GO, YIELD):
        for b in (GO, YIELD):
            i_best = U_i[a, b] >= U_i[1 - a, b]
            j_best = U_j[a, b] >= U_j[a, 1 - b]
            if i_best and j_best:
                eq.append((a, b))
    return eq


def mixed_nash(U_i, U_j):
    """
    Fully mixed equilibrium of a 2x2 game: each player randomises so the
    OTHER is indifferent (same trick as the matching-pennies slides).

    Returns dict with p (prob i plays GO), q (prob j plays GO), the chance
    of a crash and the chance of a mutual standoff - or None if none exists.
    """
    den_q = U_i[0, 0] - U_i[0, 1] - U_i[1, 0] + U_i[1, 1]
    den_p = U_j[0, 0] - U_j[1, 0] - U_j[0, 1] + U_j[1, 1]
    if den_q == 0 or den_p == 0:
        return None
    q = (U_i[1, 1] - U_i[0, 1]) / den_q   # j's prob of GO that makes i indifferent
    p = (U_j[1, 1] - U_j[1, 0]) / den_p   # i's prob of GO that makes j indifferent
    if not (0 < p < 1 and 0 < q < 1):
        return None
    return {"p": float(p), "q": float(q),
            "crash_prob": float(p * q),
            "standoff_prob": float((1 - p) * (1 - q))}


def vickrey_right_of_way(bids, credits, order):
    """
    Sealed-bid second-price (Vickrey) auction for the right of way.

    bid_i = what yielding would cost me. Bidding your true value is a
    dominant strategy, so robots have no incentive to exaggerate urgency.
    The winner pays the SECOND-highest bid, paid to the loser as
    compensation for the delay. Ties go to the robot with more credits
    (it yielded more often before, so it is "its turn": reciprocity as in
    tit-for-tat), then to the lower id.
    """
    ranked = sorted(order, key=lambda n: (-bids[n], -credits[n], order.index(n)))
    winner, loser = ranked[0], ranked[1]
    tie = abs(bids[winner] - bids[loser]) < 1e-9
    tie_break = None
    if tie:
        tie_break = "credits" if credits[winner] != credits[loser] else "id"
    return {"winner": winner, "loser": loser, "price": float(bids[loser]),
            "tie": tie, "tie_break": tie_break}
