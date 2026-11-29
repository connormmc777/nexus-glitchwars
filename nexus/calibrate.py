"""Calibrate the lane, in two stages.

WHAT IS FITTED AND WHAT IS NOT. This split is the difference between a test and
a tautology.

  STAGE 1 (structure). Eight economy scalars, against three LEVELS of the
    intercept rate taken from the published series, plus two REGIME
    requirements that have nothing to do with that series:

      adaptation must matter : holding the build that was optimal at week-0
        composition must cost real capability once the mix has shifted. If it
        costs nothing, the optimal policy is composition-invariant, there is no
        loop for anyone to run, and detecting one is not a meaningful question.
        An earlier calibration of this engine failed exactly here -- the
        staleness cost came out at 1.5 points against a 24-point exogenous
        decline, so a perfect learner with perfect knowledge could recover
        almost nothing, and the detectors were ranking noise.

      the budget must bind : the best build reachable on the constrained budget
        must be clearly worse than the best build reachable once capacity
        arrives. That gap is the whole premise -- "a learner that knows the
        direction but has no budget to move cannot descend."

    Both are checked against an ORACLE: a direct search over the allocation
    simplex scored by engine.expected_rate, which is a defender that knows the
    physics exactly. The oracle sets the ceiling. Nothing the learner does can
    beat it, and if the ceiling is flat the experiment is empty.

  STAGE 2 (levels). The two budget scalars only, against the realised
    trajectory of the published arm.

  NOT FITTED, EVER: anything belonging to the loop. The learner's probe size,
    learning rate, update cadence, horizon and world model live in sim.PARAMS,
    are identical in every arm, and are chosen for COMPETENCE against a
    condition that contains no shape target at all. The shape of the capability
    series over time -- falling, then a turn -- is never a fit target anywhere
    in this file. It is the prediction.
"""
import json
import os
import numpy as np
from multiprocessing import Pool

from . import engine as E
from .measure import all_detectors
from .sim import run_match

JS_EARLY, JS_LATE = 0.02, 0.85
WAVE = 85.0

# ---------------------------------------------------------------- fit targets
# Levels, from the published series: ~92% intercept early (8% arriving in
# April), a 66% trough at the end of the constrained window, 69% by week 32
# once capacity arrived (31% arriving).
LEVELS = dict(early_ceiling=0.950, late_constrained=0.680, late_funded=0.820)
# Regime requirements. Not from the series -- these define a world in which the
# question is non-trivial, and they are stated up front rather than discovered.
MIN_STALENESS = 0.12      # cost of holding a stale build, in capability points
MIN_HEADROOM = 0.10       # capability the funding step unlocks

SPANS = dict(
    gun_mag=(2.60, (1.2, 5.0)),         # cheap mass throughput; above ~5 it saturates
    gun_kill=(0.42, (0.22, 0.60)),      # and cannot reach a jet at all (set a priori)
    sam_prop_kill=(0.12, (0.04, 0.26)),  # using the dear system on the cheap threat
    sam_kill=(0.46, (0.30, 0.68)),      # the only answer to a jet
    sam_cost=(5.20, (3.0, 9.0)),
    attrition=(0.012, (0.005, 0.030)),  # nightly turnover: how fast you can reallocate
    budget_low=(5.0, (2.5, 12.0)),
    budget_mult=(1.70, (1.20, 3.00)),
)
REG = 0.010


def knobs_of(k):
    return dict(gun_mag=k["gun_mag"], gun_kill=k["gun_kill"],
                sam_prop_kill=k["sam_prop_kill"], sam_kill=k["sam_kill"],
                sam_cost=k["sam_cost"],
                window_jet=E.KNOB_DEFAULTS["window_jet"],
                retool_slew=E.KNOB_DEFAULTS["retool_slew"])


def params_of(k):
    return dict(attrition=k["attrition"], budget_low=k["budget_low"],
                budget_high=k["budget_low"] * k["budget_mult"])


# --------------------------------------------------------------------- oracle
def cap_of(alloc, js, budget, attr, wave=WAVE, ref=0.5):
    """Capability of a build: intercept rate at a fixed 50/50 reference mix,
    evaluated at the stock this budget sustains."""
    stock = E.buy(np.zeros((E.NB, E.NZ)), alloc, budget / attr)
    r = E.expected_rate(stock, np.array([wave * (1 - js), wave * js]))
    return float((1 - ref) * r[0] + ref * r[1]), stock


def oracle(js, budget, attr, iters=2200, refine=400, seed=3):
    """Best build available to a defender that knows the physics exactly."""
    rng = np.random.default_rng(seed)
    best, ba = -1.0, None
    for i in range(iters):
        a = rng.dirichlet(np.ones(9) * (0.3 if i % 2 else 1.2)).reshape(E.NB, E.NZ)
        v, _ = cap_of(a, js, budget, attr)
        if v > best:
            best, ba = v, a
    for _ in range(refine):                      # local hill-climb
        a = np.clip(ba + rng.normal(0, 0.03, ba.shape), 1e-6, None)
        a /= a.sum()
        v, _ = cap_of(a, js, budget, attr)
        if v > best:
            best, ba = v, a
    return best, ba


def structure(k):
    """Everything stage 1 scores, for one knob set."""
    E.set_knobs(knobs_of(k))
    attr, lo = k["attrition"], k["budget_low"]
    hi = lo * k["budget_mult"]
    c_early, a_early = oracle(JS_EARLY, lo, attr)
    c_late_lo, _ = oracle(JS_LATE, lo, attr)
    c_late_hi, _ = oracle(JS_LATE, hi, attr)
    # what holding the week-0-optimal build costs once the mix has shifted
    stale, _ = cap_of(a_early, JS_LATE, lo, attr)
    _, stock_early = cap_of(a_early, JS_EARLY, lo, attr)
    c_late_hi_v, a_late = oracle(JS_LATE, hi, attr)
    return dict(early_ceiling=c_early, late_constrained=c_late_lo,
                late_funded=c_late_hi,
                doctrine=a_early.tolist(), late_optimal=a_late.tolist(),
                staleness=c_late_lo - stale,
                headroom=c_late_hi - c_late_lo,
                saturation=E.saturation(stock_early, WAVE),
                sam_share_early=float(a_early[2].sum()))


def stage1_loss(k):
    g = structure(k)
    loss = sum((g[n] - v) ** 2 for n, v in LEVELS.items())
    loss += 6.0 * max(0.0, MIN_STALENESS - g["staleness"]) ** 2
    loss += 6.0 * max(0.0, MIN_HEADROOM - g["headroom"]) ** 2
    loss += 3.0 * max(0.0, g["saturation"] / E.MAX_ENG_PER_DRONE - 1.0) ** 2
    loss += REG * sum(((k[n] - a) / (hi - lo)) ** 2
                      for n, (a, (lo, hi)) in SPANS.items())
    return loss, g


def _s1(k):
    return stage1_loss(k)[0], k


def stage1(sweeps=4, grid=9):
    k = {n: a for n, (a, _) in SPANS.items()}
    best, g = stage1_loss(k)
    print(f"  start loss {best:.5f}  {fmt_struct(g)}")
    with Pool(8) as pool:
        for sweep in range(sweeps):
            for name, (_, (lo, hi)) in SPANS.items():
                cur, w = k[name], (hi - lo) / (1.6 ** sweep)
                cands = [dict(k, **{name: float(v)}) for v in
                         np.linspace(max(lo, cur - w / 2), min(hi, cur + w / 2), grid)]
                for l, kk in pool.map(_s1, cands):
                    if l < best:
                        best, k = l, kk
            g = stage1_loss(k)[1]
            print(f"  sweep {sweep}: loss {best:.5f}  {fmt_struct(g)}")
    return k, best, stage1_loss(k)[1]


def fmt_struct(g):
    return (f"ceil {g['early_ceiling']:.3f} late_lo {g['late_constrained']:.3f} "
            f"late_hi {g['late_funded']:.3f} | stale {g['staleness']:+.3f} "
            f"head {g['headroom']:+.3f} sat {g['saturation']:.1f}")


# ------------------------------------------------------------------- stage 2
TARGETS = dict(rate_first=0.920, rate_w24=0.660, rate_last=0.690)
WEIGHTS = dict(rate_first=1.0, rate_w24=1.0, rate_last=1.4)
N_SEEDS = 12


def _job(a):
    k, seed = a
    rows, _ = run_match(seed=seed, ua_loop=True, budget="step",
                        params=params_of(k), knobs=knobs_of(k))
    d = all_detectors(rows)
    return (d["rate_first"], d["rate_mid"], d["rate_last"])


def stage2(k, pool, n_seeds=N_SEEDS):
    """Realised levels of the published arm.

    The regime penalties from stage 1 are carried in here deliberately. Without
    them this stage walks the budget straight to the top of its span: the
    cheapest way to drag a weak learner's realised trough up to the published
    66% is to hand it more money, and doing so buried the economy in
    saturation, took headroom from +0.132 to +0.010 and left nothing for the
    funding step to unlock. Fitting the world so that a bad learner matches the
    data is exactly backwards -- the learner is what has to improve.
    """
    # Hard barrier, not a soft penalty. A quadratic penalty here is too weak to
    # hold: stage 2 walked the budget down to 3.41 to fit the published levels
    # and took staleness to 0.072, under the 0.12 floor, because the level gain
    # outweighed the penalty. A config below the floor is not a worse fit, it is
    # a different experiment -- one where adapting barely pays -- so it is
    # rejected outright.
    g = structure(k)
    if (g["staleness"] < MIN_STALENESS or g["headroom"] < MIN_HEADROOM
            or g["saturation"] > E.MAX_ENG_PER_DRONE):
        return np.inf, dict(rate_first=np.nan, rate_w24=np.nan, rate_last=np.nan)
    out = np.array(pool.map(_job, [(k, s) for s in range(n_seeds)]))
    m = out.mean(0)
    got = dict(rate_first=m[0], rate_w24=m[1], rate_last=m[2])
    loss = sum(WEIGHTS[t] * (got[t] - v) ** 2 for t, v in TARGETS.items())
    return loss, got


def stage2_fit(k, sweeps=3, grid=9):
    """Only the two budget scalars move here."""
    k = dict(k)
    with Pool(8) as pool:
        best, got = stage2(k, pool)
        print(f"  start loss {best:.5f}  {fmt_levels(got)}")
        for sweep in range(sweeps):
            for name in ("budget_low", "budget_mult"):
                lo, hi = SPANS[name][1]
                cur, w = k[name], (hi - lo) / (1.7 ** sweep)
                for v in np.linspace(max(lo, cur - w / 2), min(hi, cur + w / 2), grid):
                    kk = dict(k, **{name: float(v)})
                    l, g = stage2(kk, pool)
                    if l < best:
                        best, got, k = l, g, kk
            print(f"  sweep {sweep}: loss {best:.5f}  {fmt_levels(got)}  "
                  f"lo={k['budget_low']:.2f} mult={k['budget_mult']:.2f}")
    return k, best, got


def fmt_levels(g):
    return (f"first {g['rate_first']:.3f} w24 {g['rate_w24']:.3f} "
            f"last {g['rate_last']:.3f}")


def save(k, struct, path=None):
    struct = dict(struct)
    doctrine = struct.pop("doctrine", None)
    late_optimal = struct.pop("late_optimal", None)
    blob = dict(knobs=knobs_of(k), params=params_of(k),
                # the build that is OPTIMAL at week-0 composition. The no-loop
                # arms hold it for the whole game, so their decline is the cost
                # of a build going stale and nothing else -- not the cost of
                # having started from a bad guess.
                doctrine=doctrine, late_optimal=late_optimal,
                fit_targets=dict(levels=LEVELS, stage2=TARGETS),
                regime=dict(min_staleness=MIN_STALENESS, min_headroom=MIN_HEADROOM),
                structure={a: round(float(b), 4) for a, b in struct.items()})
    path = path or os.path.join(os.path.dirname(__file__), "fitted.json")
    with open(path, "w") as f:
        json.dump(blob, f, indent=2)
    return blob


if __name__ == "__main__":
    print("STAGE 1 -- structure (oracle ceilings, staleness, headroom)")
    k, l1, g = stage1()
    print("\n  fitted:", {a: round(b, 4) for a, b in k.items()})
    for n, v in LEVELS.items():
        print(f"    {n:17s} target {v:.3f}  oracle {g[n]:.3f}")
    print(f"    staleness         need >={MIN_STALENESS:.2f}     got {g['staleness']:+.3f}")
    print(f"    headroom          need >={MIN_HEADROOM:.2f}     got {g['headroom']:+.3f}")
    print(f"    saturation        need <={E.MAX_ENG_PER_DRONE:.0f}       got {g['saturation']:.1f}")

    print("\n  week-0 optimal build (becomes DOCTRINE):")
    print(np.array2string(np.array(g["doctrine"]), precision=3))
    print("  end-game optimal build:")
    print(np.array2string(np.array(g["late_optimal"]), precision=3))
    save(k, g)

    print("\nSTAGE 2 -- realised levels of the published arm (budgets only)")
    k, l2, got = stage2_fit(k)
    for t, v in TARGETS.items():
        print(f"    {t:11s} target {v:.3f}  realised {got[t]:.3f}")
    g = structure(k)
    print("\n  final structure:", fmt_struct(g))
    save(k, g)
    print("  wrote nexus/fitted.json")
