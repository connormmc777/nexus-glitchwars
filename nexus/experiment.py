"""The hypothesis test.

H1  A closed feedback loop leaves a fingerprint in observables that an open
    loop does not.
H2  The fingerprint survives a period in which the loop has a correct error
    signal but no budget to act on it.
H3  A break in the composition-adjusted residual is evidence of LEARNING
    specifically, and not of the funding step that happens at the same time.

H3 is the one that matters, and it is the one with a control arm aimed
straight at it: arm D has no loop at all and gets the same money at the same
week. If arm D produces the same break, the break does not evidence a loop.
"""
import json
import numpy as np
from multiprocessing import Pool
from .sim import run_match
from .measure import all_detectors

ARMS = {
    # name                 loop   budget   model / signal      what it isolates
    "A_loop_step":      dict(ua_loop=True,  budget="step"),
    "B_loop_funded":    dict(ua_loop=True,  budget="high"),
    "C_noloop_flat":    dict(ua_loop=False, budget="low"),
    "D_noloop_step":    dict(ua_loop=False, budget="step"),
    "E_both_loop":      dict(ua_loop=True,  budget="step", ru_loop=True),
    "F_loop_scrambled": dict(ua_loop=True,  budget="step", shuffle_signal=True),
    "G_noloop_funded":  dict(ua_loop=False, budget="high"),
    # model class of the defender's loop. Same error signal, same policy, same
    # budget -- only what it is allowed to assume about its own physics differs.
    "H_blackbox_step":  dict(ua_loop=True,  budget="step", model="blackbox"),
    "I_oracle_step":    dict(ua_loop=True,  budget="step", oracle_model=True),
}

ARM_DOC = {
    "A_loop_step": "loop runs; capacity arrives week 24 (the published case)",
    "B_loop_funded": "loop runs, funded from week 1 (no constraint)",
    "C_noloop_flat": "no loop, flat funding (pure null)",
    "D_noloop_step": "NO loop, same funding step at week 24 (confound control)",
    "E_both_loop": "both sides close the loop",
    "F_loop_scrambled": "loop intact, error signal destroyed (falsification)",
    "G_noloop_funded": "no loop, funded throughout",
    "H_blackbox_step": "loop runs, but fits a black box to lane-level outcomes",
    "I_oracle_step": "loop runs with the true physics (ceiling, diagnostic)",
}

# Arms whose defender runs a closed loop on a REAL error signal. F is excluded
# deliberately: its loop is intact and its signal is destroyed, so counting it
# as a loop would be assuming the thing the falsification arm exists to test.
LOOP_ARMS = ["A_loop_step", "B_loop_funded", "E_both_loop"]
NOLOOP_ARMS = ["C_noloop_flat", "D_noloop_step", "G_noloop_funded"]

N_SEEDS = 40


def _one(job):
    arm, seed = job
    rows, meta = run_match(seed=seed, **ARMS[arm])
    d = all_detectors(rows)
    wk = d.pop("weekly")
    return arm, seed, d, (rows, wk)


def auc(pos, neg):
    """Probability a random positive outranks a random negative (Mann-Whitney)."""
    pos = np.asarray([p for p in pos if np.isfinite(p)])
    neg = np.asarray([n for n in neg if np.isfinite(n)])
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(pos) * len(neg)))


def main(n_seeds=N_SEEDS, out="results/experiment.json"):
    jobs = [(a, s) for a in ARMS for s in range(n_seeds)]
    with Pool(8) as p:
        res = p.map(_one, jobs)

    by_arm = {a: [] for a in ARMS}
    traces = {}
    series = {}
    for arm, seed, d, (rows, wk) in res:
        by_arm[arm].append(d)
        if seed == 0:
            traces[arm] = rows
        series.setdefault(arm, []).append(dict(
            rate=[w["rate"] for w in wk],
            jet_share=[w["jet_share"] for w in wk],
            wave=[w["wave"] for w in wk],
            rate_prop=d["rate_prop"], rate_jet=d["rate_jet"],
            cap=d["cap"], resid=d["resid"]))

    def col(arm, path):
        out_ = []
        for d in by_arm[arm]:
            v = d
            for k in path:
                v = v[k]
            out_.append(v)
        return np.array(out_, dtype=float)

    stats = {}
    for arm in ARMS:
        stats[arm] = dict(
            doc=ARM_DOC[arm],
            rate_first=float(col(arm, ["rate_first"]).mean()),
            rate_w24=float(np.nanmean(col(arm, ["rate_mid"]))),
            rate_last=float(col(arm, ["rate_last"]).mean()),
            slope_pre=float(col(arm, ["D1_broken_trend", "slope_pre"]).mean()),
            slope_post=float(col(arm, ["D1_broken_trend", "slope_post"]).mean()),
            break_week_med=float(np.median(col(arm, ["D1_broken_trend", "break_week"]))),
            break_hit_24=float(np.mean(np.abs(col(arm, ["D1_broken_trend", "break_week"]) - 24) <= 3)),
            F_med=float(np.median(col(arm, ["D1_broken_trend", "F"]))),
            reversals_jet=float(col(arm, ["D2_reversals_jet"]).mean()),
            reversals_resid=float(col(arm, ["D2_reversals_resid"]).mean()),
            ec_beta=float(np.nanmean(col(arm, ["D3_error_correction", "beta"]))),
            ec_beta_sd=float(np.nanstd(col(arm, ["D3_error_correction", "beta"]))),
            shock_recovery=float(np.nanmean(col(arm, ["D4_shock", "recovery"]))),
            shock_recovery_sd=float(np.nanstd(col(arm, ["D4_shock", "recovery"]))),
            # D0 family: composition held fixed exactly, no regression
            cap_slope_constrained=float(np.nanmean(col(arm, ["D0_cap_slope_constrained"]))),
            cap_slope_funded=float(np.nanmean(col(arm, ["D0_cap_slope_funded"]))),
            cap_slope_funded_sd=float(np.nanstd(col(arm, ["D0_cap_slope_funded"]))),
            cap_level_early=float(np.nanmean(col(arm, ["D0_cap_level_early"]))),
            cap_level_pre=float(np.nanmean(col(arm, ["D0_cap_level_pre"]))),
            cap_level_end=float(np.nanmean(col(arm, ["D0_cap_level_end"]))),
            cap_break_med=float(np.median(col(arm, ["D0_cap_broken_trend", "break_week"]))),
            cap_break_hit_24=float(np.mean(
                np.abs(col(arm, ["D0_cap_broken_trend", "break_week"]) - 24) <= 3)),
            jet_slope_constrained=float(np.nanmean(col(arm, ["D0_jet_slope_constrained"]))),
            jet_slope_funded=float(np.nanmean(col(arm, ["D0_jet_slope_funded"]))),
            tradeoff=float(np.nanmean(col(arm, ["D5_tradeoff"]))),
            tradeoff_sd=float(np.nanstd(col(arm, ["D5_tradeoff"]))),
            tradeoff_funded=float(np.nanmean(col(arm, ["D5_tradeoff_funded"]))),
        )

    # ---- detection power: can each statistic tell a loop from no loop?
    LOOP, NOLOOP = LOOP_ARMS, NOLOOP_ARMS
    def pooled(arms, path):
        return np.concatenate([col(a, path) for a in arms])

    # NAIVE_SIGN is the direction you would predict from first principles
    # before running anything: "a learner's residual rises", "a loop corrects
    # so it mean-reverts", "a loop oscillates so it reverses sign often", "a
    # loop absorbs shocks". Reporting the naive AUC next to the empirical one
    # is the point -- three of these four priors are wrong, and wrong in a way
    # that would make an analyst confidently call a loop where there is none.
    power = {}
    for name, path, naive in [
        # D0 family first: these are the detectors that control composition
        # exactly, and they are the ones that work.
        ("D0_cap_delta_slope", ["D0_cap_delta_slope"], +1),
        ("D0_cap_slope_funded", ["D0_cap_slope_funded"], +1),
        ("D0_cap_level_end", ["D0_cap_level_end"], +1),
        ("D5_tradeoff", ["D5_tradeoff"], -1),
        ("D1_delta_slope", ["D1_broken_trend", "delta_slope"], +1),
        ("D1_F", ["D1_broken_trend", "F"], +1),
        ("D2_reversals_resid", ["D2_reversals_resid"], +1),
        ("D3_error_correction", ["D3_error_correction", "beta"], -1),
        ("D4_shock_recovery", ["D4_shock", "recovery"], +1),
    ]:
        a, b = pooled(LOOP, path), pooled(NOLOOP, path)
        au = auc(a * naive, b * naive)
        power[name] = dict(
            auc_naive_sign=au,
            auc_best_sign=max(au, 1 - au) if np.isfinite(au) else np.nan,
            sign_inverted=bool(np.isfinite(au) and au < 0.5),
            loop_mean=float(np.nanmean(a)), noloop_mean=float(np.nanmean(b)),
        )

    # ---- H2: does the fingerprint survive the constrained window?
    #      arm A, weeks 0-23 (loop running, no budget) vs the same weeks of arm C
    def window_power(path, sign, arms_p, arms_n):
        return auc(pooled(arms_p, path) * sign, pooled(arms_n, path) * sign)

    # H2: inside weeks 0-23 the loop is running on a correct error signal with
    # no budget to act. Is it still detectable in that window alone?
    def best_auc(path, p_arms, n_arms):
        a = auc(pooled(p_arms, path), pooled(n_arms, path))
        return float(max(a, 1 - a)) if np.isfinite(a) else np.nan

    h2 = dict(
        # the detectors that control composition exactly, inside weeks 0-23
        cap_constrained_slope=best_auc(["D0_cap_slope_constrained"],
                                       ["A_loop_step"], ["C_noloop_flat"]),
        cap_constrained_level=best_auc(["D0_cap_level_pre"],
                                       ["A_loop_step"], ["C_noloop_flat"]),
        cap_early_level=best_auc(["D0_cap_level_early"],
                                 ["A_loop_step"], ["C_noloop_flat"]),
        tradeoff=best_auc(["D5_tradeoff"], ["A_loop_step"], ["C_noloop_flat"]),
        A_cap_early=float(np.nanmean(col("A_loop_step", ["D0_cap_level_early"]))),
        C_cap_early=float(np.nanmean(col("C_noloop_flat", ["D0_cap_level_early"]))),
        A_cap_pre=float(np.nanmean(col("A_loop_step", ["D0_cap_level_pre"]))),
        C_cap_pre=float(np.nanmean(col("C_noloop_flat", ["D0_cap_level_pre"]))),
        A_cap_slope_constrained=float(np.nanmean(col("A_loop_step", ["D0_cap_slope_constrained"]))),
        C_cap_slope_constrained=float(np.nanmean(col("C_noloop_flat", ["D0_cap_slope_constrained"]))),
        A_tradeoff=float(np.nanmean(col("A_loop_step", ["D5_tradeoff"]))),
        C_tradeoff=float(np.nanmean(col("C_noloop_flat", ["D5_tradeoff"]))),
        constrained_window_slope=best_auc(["W_constrained", "slope"],
                                          ["A_loop_step"], ["C_noloop_flat"]),
        constrained_window_ec=best_auc(["W_constrained", "error_correction", "beta"],
                                       ["A_loop_step"], ["C_noloop_flat"]),
        constrained_window_shock=best_auc(["W_constrained", "shock", "recovery"],
                                          ["A_loop_step"], ["C_noloop_flat"]),
        constrained_window_break=best_auc(["W_constrained", "broken_trend", "delta_slope"],
                                          ["A_loop_step"], ["C_noloop_flat"]),
        full_game_break=best_auc(["D1_broken_trend", "delta_slope"],
                                 ["A_loop_step"], ["C_noloop_flat"]),
        A_slope_constrained=float(col("A_loop_step", ["W_constrained", "slope"]).mean()),
        A_slope_funded=float(np.nanmean(col("A_loop_step", ["W_funded", "slope"]))),
        C_slope_constrained=float(col("C_noloop_flat", ["W_constrained", "slope"]).mean()),
        C_slope_funded=float(np.nanmean(col("C_noloop_flat", ["W_funded", "slope"]))),
    )

    # ---- H3: is the break at week 24 the loop, or the money?
    h3 = dict(
        # the money-vs-learning test, on the exact-composition detector
        cap_A_slope_funded=float(np.nanmean(col("A_loop_step", ["D0_cap_slope_funded"]))),
        cap_D_slope_funded=float(np.nanmean(col("D_noloop_step", ["D0_cap_slope_funded"]))),
        cap_C_slope_funded=float(np.nanmean(col("C_noloop_flat", ["D0_cap_slope_funded"]))),
        cap_auc_A_vs_D_funded=auc(col("A_loop_step", ["D0_cap_slope_funded"]),
                                  col("D_noloop_step", ["D0_cap_slope_funded"])),
        cap_A_break_hit_24=stats["A_loop_step"]["cap_break_hit_24"],
        cap_D_break_hit_24=stats["D_noloop_step"]["cap_break_hit_24"],
        cap_C_break_hit_24=stats["C_noloop_flat"]["cap_break_hit_24"],
        cap_B_break_hit_24=stats["B_loop_funded"]["cap_break_hit_24"],
        cap_A_break_med=stats["A_loop_step"]["cap_break_med"],
        cap_D_break_med=stats["D_noloop_step"]["cap_break_med"],
        cap_B_break_med=stats["B_loop_funded"]["cap_break_med"],
        A_loop_step_break_hit=stats["A_loop_step"]["break_hit_24"],
        D_noloop_step_break_hit=stats["D_noloop_step"]["break_hit_24"],
        C_noloop_flat_break_hit=stats["C_noloop_flat"]["break_hit_24"],
        A_delta_slope=float(col("A_loop_step", ["D1_broken_trend", "delta_slope"]).mean()),
        D_delta_slope=float(col("D_noloop_step", ["D1_broken_trend", "delta_slope"]).mean()),
        auc_A_vs_D_delta_slope=auc(col("A_loop_step", ["D1_broken_trend", "delta_slope"]),
                                   col("D_noloop_step", ["D1_broken_trend", "delta_slope"])),
        auc_A_vs_D_shock=auc(col("A_loop_step", ["D4_shock", "recovery"]),
                             col("D_noloop_step", ["D4_shock", "recovery"])),
        # does the detected break LOCATION mark the week the money arrived?
        A_break_week_med=float(np.median(col("A_loop_step", ["D1_broken_trend", "break_week"]))),
        D_break_week_med=float(np.median(col("D_noloop_step", ["D1_broken_trend", "break_week"]))),
        B_break_week_med=float(np.median(col("B_loop_funded", ["D1_broken_trend", "break_week"]))),
    )

    # ---- falsification: loop present, signal destroyed
    falsif = dict(
        F_shock_recovery=stats["F_loop_scrambled"]["shock_recovery"],
        A_shock_recovery=stats["A_loop_step"]["shock_recovery"],
        C_shock_recovery=stats["C_noloop_flat"]["shock_recovery"],
        auc_A_vs_F_shock=auc(col("A_loop_step", ["D4_shock", "recovery"]),
                             col("F_loop_scrambled", ["D4_shock", "recovery"])),
        F_rate_last=stats["F_loop_scrambled"]["rate_last"],
        F_cap_slope_funded=stats["F_loop_scrambled"]["cap_slope_funded"],
        A_cap_slope_funded=stats["A_loop_step"]["cap_slope_funded"],
        F_cap_level_end=stats["F_loop_scrambled"]["cap_level_end"],
        A_cap_level_end=stats["A_loop_step"]["cap_level_end"],
        C_cap_level_end=stats["C_noloop_flat"]["cap_level_end"],
        auc_A_vs_F_cap_funded=auc(col("A_loop_step", ["D0_cap_slope_funded"]),
                                  col("F_loop_scrambled", ["D0_cap_slope_funded"])),
        F_tradeoff=stats["F_loop_scrambled"]["tradeoff"],
    )

    # ---- model class: same signal, same policy, different assumptions
    model_class = {a: dict(cap_end=stats[a]["cap_level_end"],
                           rate_last=stats[a]["rate_last"],
                           cap_slope_funded=stats[a]["cap_slope_funded"])
                   for a in ("A_loop_step", "H_blackbox_step", "I_oracle_step",
                             "C_noloop_flat", "D_noloop_step", "F_loop_scrambled")}

    blob = dict(n_seeds=n_seeds, arms=stats, power=power, H2=h2, H3=h3,
                falsification=falsif, model_class=model_class)
    with open(out, "w") as f:
        json.dump(blob, f, indent=2)
    with open("results/traces.json", "w") as f:
        json.dump(traces, f)
    # seed-mean weekly series per arm: what the charts are drawn from
    def mean_of(arm, key):
        return np.nanmean(np.array([s[key] for s in series[arm]], float), axis=0).tolist()
    bands = {a: {k: mean_of(a, k) for k in
                 ("rate", "jet_share", "wave", "rate_prop", "rate_jet", "cap", "resid")}
             for a in series}
    with open("results/series.json", "w") as f:
        json.dump(bands, f)
    return blob


if __name__ == "__main__":
    b = main()
    print(json.dumps({k: v for k, v in b.items() if k != "arms"}, indent=2))
    print("\nDETECTOR POWER  (loop arms vs no-loop arms)")
    for k, v in b["power"].items():
        print(f"  {k:22s} naive AUC {v['auc_naive_sign']:.3f}  best {v['auc_best_sign']:.3f}"
              f"  {'<-- PRIOR SIGN IS WRONG' if v['sign_inverted'] else ''}")
    print("\nARMS  (cap = intercept rate at a fixed 50/50 composition)")
    for a, s in b["arms"].items():
        print(f"  {a:18s} rate {s['rate_first']:.2f}->{s['rate_w24']:.2f}->{s['rate_last']:.2f}"
              f" | cap {s['cap_level_early']:.2f}/{s['cap_level_pre']:.2f}/{s['cap_level_end']:.2f}"
              f" | cap slope {100*s['cap_slope_constrained']:+.2f}->{100*s['cap_slope_funded']:+.2f} pts/wk"
              f" | brk {s['cap_break_med']:.0f} hit24 {s['cap_break_hit_24']:.2f}"
              f" | tradeoff {s['tradeoff']:+.2f}")
