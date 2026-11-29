"""Is the defender's own decision variable identified by its error signal?

The loop sees the intercept rate every night. The question is not whether that
is a lot of observations -- it is whether those observations contain enough
variation in ITS OWN ALLOCATION to tell it what a DIFFERENT allocation would
have produced. That counterfactual is the only thing it needs in order to
reallocate, and it is not the thing the error signal is rich in.

This module produces the three numbers that answer it:

  1. the effective rank of the defender's 9-channel decision history
  2. the world model's accuracy ON the build it held vs OFF it
  3. the cosine similarity between the gradient the loop computes and the truth

Run:  python -m nexus.identify
"""
import numpy as np

from . import engine as E
from . import learner as L
from .learner import Defender, world_features, MAG, EXPO
from .sim import PARAMS, doctrine, fitted, ua_obs


def _setup(seed=0, model="blackbox", overrides=None):
    fit = fitted()
    E.set_knobs(fit["knobs"])
    P = dict(PARAMS)
    P.update(fit["params"])
    P.update(overrides or {})
    rng = np.random.default_rng(seed)
    D = doctrine()
    ua = Defender(rng, D, P["budget_low"], closed_loop=True, sigma=P["sigma"],
                  policy_lr=P["policy_lr"], policy_steps=P["policy_steps"],
                  model_lr=P["model_lr"], replay=P["replay"],
                  optimism=P["optimism"], horizon=P["horizon"],
                  trust=P["trust"], model=model)
    stock = E.buy(np.zeros((E.NB, E.NZ)), D, P["budget_low"] / P["attrition"])
    return rng, P, ua, stock


def replay(seed=0, model="blackbox", overrides=None):
    """One match, keeping the learner, its stock history and its gradients."""
    rng, P, ua, stock = _setup(seed, model, overrides)
    js, hist = 0.0, []
    feats, stocks, cos = [], [], []
    for night in range(E.NIGHTS):
        week = night // E.NIGHTS_PER_WEEK
        if night % E.NIGHTS_PER_WEEK == 0:
            b = E.ua_budget(night, 24, P["budget_low"], P["budget_high"])
            o = ua_obs(hist, stock, b, night)
            # the gradient the loop is about to act on, vs the true one,
            # both at the CURRENT policy point
            z = ua.P.forward(o)
            a = L.softmax(z)
            jsf = ua.forecast_share(week)
            if ua.S is not None:
                ua.S.refit()
            g_m = ua._grad_through_model(z, stock.flatten(), b * 7, 85.0, jsf,
                                         P["attrition"])
            g_t = ua._oracle_grad(a, stock.flatten(), b * 7, 85.0, jsf,
                                  P["attrition"])
            g_t = a * (g_t - float(a @ g_t))
            den = np.linalg.norm(g_m) * np.linalg.norm(g_t)
            cos.append(float(g_m @ g_t / den) if den > 1e-12 else np.nan)
            alloc = ua.decide(o, stock.flatten(), b * 7, 85.0, js,
                              P["attrition"], week=week)
            stock = E.buy(stock, alloc, b * 7)
        js = E.slew(js, E.planned_jet_share(week))
        unit = js * E.COST_AIRFRAME[1] + (1 - js) * E.COST_AIRFRAME[0]
        n = E.ru_budget(night) / unit
        nj, npr = int(round(n * js)), int(round(n * (1 - js)))
        stock = E.decay(stock, P["attrition"])
        out = E.resolve_night(stock, np.array([npr, nj]), rng)
        hist.append(out)
        ua.observe_night(stock.flatten(), out["launched"], out["kills"],
                         out["zt_kills"])
        feats.append(np.log1p(MAG * EXPO * stock.flatten()
                              / max(out["launched"].sum(), 1)))
        stocks.append(stock.copy())
    return ua, np.array(feats), stocks, np.array(cos)


def rank_report(F):
    """How many directions the defender's own build actually moved in."""
    sd = F.std(0)
    sv = np.linalg.svd(F - F.mean(0), compute_uv=False)
    return dict(sd=sd, sv=sv / sv[0],
                eff_rank=int((sv / sv[0] > 0.05).sum()),
                cond=float(sv[0] / max(sv[-1], 1e-12)))


def manifold_report(ua, stocks, wave=70.0, js=0.80, shift=0.40, every=6,
                    start=150):
    """Model accuracy on the build it held, vs on the build it is considering.

    The off-manifold probe is the move the policy actually wants late in the
    game: take 40% of the cheap mass channel and spend it on the jet answer.
    """
    w = np.array([1 - js, js])
    launched = np.array([wave * (1 - js), wave * js])

    def model(st):
        if ua.S is not None:
            return ua.S.rate(st, launched)
        return L._sig(ua.W.forward(world_features(st.flatten(), wave, js)))

    on, off, sign_ok, n = [], [], 0, 0
    for i in range(start, len(stocks), every):
        st = stocks[i]
        m, t = model(st), E.expected_rate(st, launched)
        on.append(np.abs(m - t))
        st2 = st.copy()
        moved = st2[0].sum() * shift
        st2[0] *= (1 - shift)
        st2[2, 1] += moved * E.COST_BATTERY[0] / E.COST_BATTERY[2]
        m2, t2 = model(st2), E.expected_rate(st2, launched)
        off.append(np.abs(m2 - t2))
        sign_ok += int(np.sign((m2 - m) @ w) == np.sign((t2 - t) @ w))
        n += 1
    return dict(on=np.array(on).mean(0), off=np.array(off).mean(0),
                sign_ok=sign_ok, n=n)


def main(seed=0):
    for model in ("blackbox", "structured"):
        print(f"\n{'=' * 66}\nDEFENDER MODEL CLASS: {model}")
        ua, F, stocks, cos = replay(seed, model)
        r = rank_report(F)
        print("\n-- variation in the defender's own 9 decision channels")
        print("   per-channel sd of log-engagements:",
              np.array2string(r["sd"], precision=3))
        print("   singular values:", np.array2string(r["sv"], precision=4))
        print(f"   effective rank (sv > 5% of top): {r['eff_rank']} of 9")
        print(f"   condition number: {r['cond']:.3g}")

        m = manifold_report(ua, stocks)
        print("\n-- model accuracy, on the build held vs the build considered")
        print(f"   MAE on-manifold  : prop {m['on'][0]:.3f}  jet {m['on'][1]:.3f}")
        print(f"   MAE off-manifold : prop {m['off'][0]:.3f}  jet {m['off'][1]:.3f}")
        print(f"   counterfactual direction correct in "
              f"{m['sign_ok']}/{m['n']} checks")

        c = cos[np.isfinite(cos)]
        print("\n-- gradient the loop acts on, vs the true gradient")
        print(f"   cosine similarity: mean {c.mean():+.3f}   "
              f"weeks 0-11 {c[:12].mean():+.3f}   "
              f"12-23 {c[12:24].mean():+.3f}   24+ {c[24:].mean():+.3f}")
        print(f"   positively aligned in {np.mean(c > 0) * 100:.0f}% of weeks")

        if ua.S is not None:
            print("\n-- estimated kill probabilities vs truth")
            print("   true:", np.array2string(E.KILL.flatten(), precision=3))
            print("   est :", np.array2string(ua.S.kill().flatten(), precision=3))
            print(f"   mean abs error: {np.abs(ua.S.kill() - E.KILL).mean():.3f}")


if __name__ == "__main__":
    main()
