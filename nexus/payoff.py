"""Static analysis of the lane: where is the creep line, and who can reach it?

Answers the question the whole experiment rests on -- at a given jet share and a
given budget, what is the best allocation available, and how much better is it
than week-0 doctrine? If the answer is "doctrine is fine", there is no gradient
for the loop to descend and nothing to detect.
"""
import numpy as np
from . import engine as E
from .sim import doctrine


def steady_intercept(alloc, jet_share, budget, attrition, nights=40, seed=0):
    """Intercept rate at the stock that `budget` sustains under `alloc`."""
    rng = np.random.default_rng(seed)
    stock = E.buy(np.zeros((E.NB, E.NZ)), alloc, budget / attrition)
    L = K = 0.0
    unit = jet_share * E.COST_AIRFRAME[1] + (1 - jet_share) * E.COST_AIRFRAME[0]
    for _ in range(nights):
        n = E.ru_budget(E.NIGHTS // 2) / unit
        nj, np_ = int(round(n * jet_share)), int(round(n * (1 - jet_share)))
        stock = E.decay(stock, attrition)
        stock = E.buy(stock, alloc, budget)
        o = E.resolve_night(stock, np.array([np_, nj]), rng)
        L += o["launched"].sum(); K += o["kills"].sum()
    return K / max(L, 1.0)


def best_alloc(jet_share, budget, attrition, iters=1500, seed=0):
    """Coarse random search over the 9-simplex for the best sustainable build."""
    rng = np.random.default_rng(seed)
    best, ba = -1, None
    for i in range(iters):
        a = rng.dirichlet(np.ones(9) * (0.35 if i % 2 else 1.5)).reshape(E.NB, E.NZ)
        v = steady_intercept(a, jet_share, budget, attrition, nights=14, seed=7)
        if v > best:
            best, ba = v, a
    return best, ba
