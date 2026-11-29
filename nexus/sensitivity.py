"""Two sensitivity checks aimed at the two claims that carry the most weight.

1. Does the residual-break detector need the error SIGNAL, or does it only
   detect adaptive behaviour of any kind? Arm F keeps the whole loop and
   destroys the signal. If F still trips the detector, the detector is
   measuring "this side is varying its build", not "this side is in closed
   loop" -- a weaker claim than it sounds.

2. "Zero sign reversals" is the entire basis for calling the attacker's loop
   open. It is also the statistic most exposed to how smooth your series is:
   on a noisy series, reversals appear from nothing. So: how much observation
   noise does it survive?
"""
import json
import numpy as np
from multiprocessing import Pool
from .sim import run_match
from .measure import weekly, composition_residual, piecewise, sign_reversals
from .experiment import auc

SEEDS = 60


def _run(job):
    kind, seed = job
    kw = dict(A=dict(ua_loop=True, budget="step"),
              F=dict(ua_loop=True, budget="step", shuffle_signal=True),
              C=dict(ua_loop=False, budget="low"),
              RU_open=dict(ua_loop=True, budget="step"),
              RU_loop=dict(ua_loop=True, budget="step", ru_loop=True))[kind]
    rows, _ = run_match(seed=seed, **kw)
    wk = weekly(rows)
    resid, _ = composition_residual(wk)
    return kind, seed, dict(
        delta_slope=piecewise(resid)["delta_slope"],
        break_week=piecewise(resid)["break_week"],
        jet_share=[w["jet_share"] for w in wk],
        rate_last=float(np.mean([w["rate"] for w in wk[-3:]])),
    )


def main(out="results/sensitivity.json"):
    jobs = [(k, s) for k in ("A", "F", "C", "RU_loop") for s in range(SEEDS)]
    with Pool(8) as p:
        res = p.map(_run, jobs)
    g = {}
    for k, s, d in res:
        g.setdefault(k, []).append(d)

    ds = {k: np.array([d["delta_slope"] for d in v]) for k, v in g.items()}
    signal_test = dict(
        A_delta_slope=float(ds["A"].mean()),
        F_delta_slope=float(ds["F"].mean()),
        C_delta_slope=float(ds["C"].mean()),
        auc_A_vs_C=auc(ds["A"], ds["C"]),
        auc_F_vs_C=auc(ds["F"], ds["C"]),
        auc_A_vs_F=auc(ds["A"], ds["F"]),
        A_rate_last=float(np.mean([d["rate_last"] for d in g["A"]])),
        F_rate_last=float(np.mean([d["rate_last"] for d in g["F"]])),
        C_rate_last=float(np.mean([d["rate_last"] for d in g["C"]])),
    )
    # how much of the loop's benefit survives destroying the error signal?
    span = signal_test["A_rate_last"] - signal_test["C_rate_last"]
    signal_test["frac_gain_without_signal"] = float(
        (signal_test["F_rate_last"] - signal_test["C_rate_last"]) / span) if span else np.nan

    # ---- 2. reversal counting vs observation noise
    rng = np.random.default_rng(0)
    noise_rows = []
    for sd in (0.0, 0.0025, 0.005, 0.01, 0.02, 0.04):
        op, lp = [], []
        for d in g["RU_open"] if "RU_open" in g else g["A"]:
            x = np.array(d["jet_share"]) + rng.normal(0, sd, len(d["jet_share"]))
            op.append(sign_reversals(np.clip(x, 0, 1), tol=0.004))
        for d in g["RU_loop"]:
            x = np.array(d["jet_share"]) + rng.normal(0, sd, len(d["jet_share"]))
            lp.append(sign_reversals(np.clip(x, 0, 1), tol=0.004))
        a = auc(lp, op)
        noise_rows.append(dict(noise_sd=sd, open_loop_reversals=float(np.mean(op)),
                               closed_loop_reversals=float(np.mean(lp)),
                               auc=float(max(a, 1 - a))))

    blob = dict(signal_test=signal_test, reversal_noise=noise_rows, seeds=SEEDS)
    with open(out, "w") as f:
        json.dump(blob, f, indent=2)
    return blob


if __name__ == "__main__":
    b = main()
    print("DOES THE DETECTOR NEED THE ERROR SIGNAL?")
    st = b["signal_test"]
    for k in ("A_delta_slope", "F_delta_slope", "C_delta_slope", "auc_A_vs_C",
              "auc_F_vs_C", "auc_A_vs_F"):
        print(f"  {k:18s} {st[k]:+.4f}")
    print(f"  final intercept   loop {st['A_rate_last']:.3f}  "
          f"scrambled {st['F_rate_last']:.3f}  none {st['C_rate_last']:.3f}")
    print(f"  share of the loop's gain that needs NO error signal: "
          f"{st['frac_gain_without_signal']*100:.0f}%")
    print("\nREVERSAL COUNTING vs OBSERVATION NOISE")
    print("  noise_sd  open-loop revs  closed-loop revs   AUC")
    for r in b["reversal_noise"]:
        print(f"   {r['noise_sd']:.4f}      {r['open_loop_reversals']:5.1f}"
              f"           {r['closed_loop_reversals']:5.1f}        {r['auc']:.3f}")
