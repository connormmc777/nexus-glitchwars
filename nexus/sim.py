"""One match of Nexus Glitchwars. Neither side ever controls a unit."""
import json
import os
import numpy as np
from . import engine as E
from .nets import MLP, PerturbationLearner, RunningLinear, softmax, pretrain_to_schedule
from .learner import Defender, P_IN

# ------------------------------------------------------------------ doctrine
# The week-0 correct answer: propellers are the whole threat, so buy cheap guns
# forward. Held forever by an open-loop defender. It is not a stupid build --
# it is the right build for a wave that no longer exists.
# Fallback only; the real one is computed by calibrate.py as the build that is
# OPTIMAL at week-0 composition and stored in fitted.json. That matters for what
# the no-loop arms mean. If doctrine were merely a bad guess, the loop's gains
# would mostly be the gains from fixing a bad guess, and the experiment would be
# about starting badly rather than about adapting to a threat that changes.
_DOCTRINE_FALLBACK = np.array([
    [0.22, 0.30, 0.18],
    [0.06, 0.10, 0.06],
    [0.02, 0.03, 0.03],
])
_DOCTRINE_FALLBACK = _DOCTRINE_FALLBACK / _DOCTRINE_FALLBACK.sum()

# Learner hyper-parameters. These are the LOOP, not the economy, and they are
# held fixed across every arm -- the loop and no-loop arms differ only in
# whether the loop's update is ever called.
# Chosen for COMPETENCE, never against the published shape. policy_lr in
# particular was 5.0 in an earlier version, which drove the allocation to a
# corner of the simplex every week: with the true physics handed to it, that
# policy scored 0.78 where the same policy at lr 0.3 scores 0.94. A loop tuned
# to self-destruct is not evidence about loops.
PARAMS = dict(budget_low=5.0, budget_high=8.265, attrition=0.012,
              sigma=0.10, policy_lr=0.3, policy_steps=5, model_lr=0.03,
              replay=48, optimism=0.10, horizon=8, trust=1.0)

_FITTED = os.path.join(os.path.dirname(__file__), "fitted.json")


def fitted():
    """The economy scalars calibrate.py fitted to the published levels.

    Split deliberately: `knobs` are engine physics (applied per process),
    `params` are the two budget levels. Everything about the LEARNER stays in
    PARAMS above and is never fitted to the series -- if the loop's own
    hyper-parameters were tuned to reproduce the published shape, the shape
    would stop being evidence of anything.
    """
    if os.path.exists(_FITTED):
        with open(_FITTED) as f:
            return json.load(f)
    return dict(knobs=dict(E.KNOB_DEFAULTS), params={})


def ua_obs(hist, stock, budget, night):
    """What the defender can see at the start of a week. Note the first three
    entries: the error signal, evaluated nightly, by target type."""
    if hist:
        last = hist[-E.NIGHTS_PER_WEEK:]
        lp = sum(h["launched"][0] for h in last)
        lj = sum(h["launched"][1] for h in last)
        kp = sum(h["kills"][0] for h in last)
        kj = sum(h["kills"][1] for h in last)
        r_p, r_j = kp / max(lp, 1.0), kj / max(lj, 1.0)
        r = (kp + kj) / max(lp + lj, 1.0)
        share = lj / max(lp + lj, 1.0)
        wave = (lp + lj) / len(last) / 150.0
    else:
        r_p = r_j = r = share = 0.0
        wave = 0.5
    st = stock.flatten()
    st = st / max(st.sum(), 1e-9)
    return np.concatenate([[r_p, r_j, r, share, wave], st,
                           [budget / 150.0, night / E.NIGHTS, 1.0]])


def doctrine():
    """The week-0 correct answer: the optimal build against a wave that is
    almost all propellers. Held forever by an open-loop defender. It is not a
    stupid build -- it is the right build for a wave that no longer exists."""
    d = fitted().get("doctrine")
    if d is None:
        return _DOCTRINE_FALLBACK.copy()
    a = np.array(d, float)
    return a / a.sum()


def run_match(seed=0, ua_loop=True, ru_loop=False, budget="step", step_week=24,
              shuffle_signal=False, params=None, knobs=None,
              oracle_model=False, model="structured"):
    """
    ua_loop        : does the defender's loop run? (error signal -> reallocation)
    ru_loop        : does the attacker's? (default no -- that is the premise)
    budget         : 'low' | 'high' | 'step'  (when capacity arrives)
    shuffle_signal : loop intact, error signal destroyed. Falsification control.
    """
    fit = fitted()
    # Applied per process: engine constants are module-level and mutated here,
    # so a Pool worker has to do this before its first match.
    E.set_knobs(dict(fit["knobs"], **(knobs or {})))
    P = dict(PARAMS)
    P.update(fit.get("params", {}))
    P.update(params or {})       # explicit overrides win; duplicate keys are fine
    rng = np.random.default_rng(seed)
    DOCTRINE = doctrine()

    # ---- the attacker's network.
    # Open loop: a 2-input net, time and bias only. It has no input channel for
    # last night's intercept rate, so it cannot react to one. Its weights were
    # fitted offline, before the first night, to a tooling plan.
    if ru_loop:
        # starts ON the tooling plan, then adapts -- so the only difference from
        # the open-loop attacker is that its weights keep moving
        ru_net = MLP(P_IN, 24, 2, rng)
        for _ in range(4000):
            w = int(rng.integers(0, E.WEEKS))
            x = np.concatenate([rng.uniform(0, 1, 5), rng.dirichlet(np.ones(9)),
                                [rng.uniform(0, 1), w / E.WEEKS, 1.0]])
            pr = softmax(ru_net.forward(x))[1]
            er = pr - E.planned_jet_share(w)
            ru_net.step(ru_net.backward(-er * np.array([-pr * (1 - pr), pr * (1 - pr)])), 0.05)
        ru = PerturbationLearner(ru_net, sigma=0.30, lr=1.5)
    else:
        ru_net = MLP(2, 24, 2, rng)
        pretrain_to_schedule(ru_net, E.planned_jet_share, 4000, E.WEEKS, rng)
        ru = PerturbationLearner(ru_net)

    # ---- the defender's two networks (world model + policy), identical shapes
    # in both arms, same doctrine start. Only `closed_loop` differs.
    ua = Defender(rng, DOCTRINE, P["budget_low"], closed_loop=ua_loop,
                  sigma=P["sigma"], policy_lr=P["policy_lr"],
                  policy_steps=P["policy_steps"], model_lr=P["model_lr"],
                  replay=P["replay"], optimism=P["optimism"],
                  horizon=P["horizon"], trust=P["trust"],
                  oracle_model=oracle_model, model=model)

    sw = {"low": None, "high": None, "step": step_week}[budget]
    lo = {"low": P["budget_low"], "high": P["budget_high"], "step": P["budget_low"]}[budget]
    hi = {"low": P["budget_low"], "high": P["budget_high"], "step": P["budget_high"]}[budget]

    stock = E.buy(np.zeros((E.NB, E.NZ)), DOCTRINE, lo / P["attrition"])
    expect = RunningLinear(4)          # the defender's own composition model
    hist, rows, pool = [], [], []
    alloc, jet_share = DOCTRINE.copy(), E.planned_jet_share(0)
    commanded = jet_share
    wave_est = 100.0

    for night in range(E.NIGHTS):
        week = night // E.NIGHTS_PER_WEEK

        # ------------------------------------------------- weekly decision cycle
        if night % E.NIGHTS_PER_WEEK == 0:
            budget_now = E.ua_budget(night, sw, lo, hi)

            if week > 0 and ru_loop:
                last = hist[-E.NIGHTS_PER_WEEK:]
                lw = sum(h["launched"].sum() for h in last)
                kw = sum(h["kills"].sum() for h in last)
                sw_obs = sum(h["launched"][1] for h in last) / max(lw, 1.0)
                r_week = kw / max(lw, 1.0)
                feat = np.array([1.0, sw_obs, sw_obs ** 2, lw / 7 / 150.0])
                pred = expect.predict(feat)
                expect.observe(feat, r_week)
                sig = r_week if pred is None else (r_week - pred)
                pool.append(sig)
                ru.update(-(rng.choice(pool) if shuffle_signal else sig))

            o = ua_obs(hist, stock, budget_now, night)
            alloc = ua.decide(o, stock.flatten(), budget_now * E.NIGHTS_PER_WEEK,
                              wave_est, jet_share, P["attrition"], week=week)

            zr, _ = ru.act(o if ru_loop else np.array([week / E.WEEKS, 1.0]),
                           rng, frozen=not ru_loop)
            # The net COMMANDS a mix; plant converts toward it at its own rate.
            # The attacker's latency lives here, in the gap between the two.
            commanded = float(softmax(zr)[1])
            jet_share = E.slew(jet_share, commanded)

            stock = E.buy(stock, alloc, budget_now * E.NIGHTS_PER_WEEK)

        # ------------------------------------------------------- the wave spawns
        B = E.ru_budget(night)
        unit = jet_share * E.COST_AIRFRAME[1] + (1 - jet_share) * E.COST_AIRFRAME[0]
        n_total = (B / unit) * rng.lognormal(0, 0.16)
        n_jet, n_prop = int(round(n_total * jet_share)), int(round(n_total * (1 - jet_share)))
        wave_est = 0.7 * wave_est + 0.3 * (n_jet + n_prop)

        stock = E.decay(stock, P["attrition"])
        out = E.resolve_night(stock, np.array([n_prop, n_jet]), rng)
        hist.append(out)

        # the nightly error signal reaches the defender's loop
        if shuffle_signal and len(hist) > 8:
            fake = hist[int(rng.integers(0, len(hist) - 1))]
            ua.observe_night(stock.flatten(), out["launched"], fake["kills"],
                             fake["zt_kills"])
        else:
            ua.observe_night(stock.flatten(), out["launched"], out["kills"],
                             out["zt_kills"])

        rows.append(dict(
            night=night, week=week,
            # ---- OBSERVABLES: what an OSINT analyst can count ----
            launched_prop=n_prop, launched_jet=n_jet,
            kills_prop=float(out["kills"][0]), kills_jet=float(out["kills"][1]),
            arrived=float(out["arrived"].sum()),
            zone_kills=[round(float(v), 2) for v in out["zone_kills"]],
            # ---- HIDDEN: ground truth, for validating detectors only ----
            h_jet_share=jet_share, h_jet_commanded=commanded,
            h_budget=budget_now,
            h_alloc_sam=float(alloc[2].sum()), h_stock_sam=float(stock[2].sum()),
            h_alloc=[round(float(v), 4) for v in alloc.flatten()],
            h_stock=[round(float(v), 2) for v in stock.flatten()],
            h_model_updates=ua.model_updates, h_policy_updates=ua.policy_updates,
        ))

    return rows, dict(ua_loop=ua_loop, ru_loop=ru_loop, budget=budget,
                      step_week=sw, shuffle_signal=shuffle_signal, seed=seed)
