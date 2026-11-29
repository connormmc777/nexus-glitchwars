"""The detectors. OBSERVABLES ONLY.

Everything in here is computed from three counted quantities per night:
how many airframes were launched, how many were of each class, and how many
were intercepted. No access to either side's internals -- the same position an
OSINT analyst is in. Anything prefixed h_ in the sim rows is ground truth and
is used ONLY to score the detectors, never as an input to them.
"""
import numpy as np


def weekly(rows):
    """Aggregate nightly counts to the weekly series an analyst would publish."""
    W = max(r["week"] for r in rows) + 1
    out = []
    for w in range(W):
        s = [r for r in rows if r["week"] == w]
        lp = sum(r["launched_prop"] for r in s)
        lj = sum(r["launched_jet"] for r in s)
        kp = sum(r["kills_prop"] for r in s)
        kj = sum(r["kills_jet"] for r in s)
        L = lp + lj
        out.append(dict(week=w, launched=L, killed=kp + kj,
                        rate=(kp + kj) / max(L, 1.0),
                        jet_share=lj / max(L, 1.0),
                        wave=L / len(s),
                        # by target type -- the post says the error signal is
                        # evaluated "by location and by target type", so these
                        # are observable, and they make the regression in
                        # composition_residual unnecessary (see capability).
                        rate_prop=kp / max(lp, 1.0) if lp > 0 else np.nan,
                        rate_jet=kj / max(lj, 1.0) if lj > 0 else np.nan,
                        n_prop=lp, n_jet=lj))
    return out


def ols(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta


def composition_residual(wk, degree=2, include_wave=True):
    """Intercept rate net of composition: observed, minus what the
    propeller-to-jet mix alone predicts.

    This is the quantity the hypothesis is about. If the defence is learning,
    it rises. Fitted over the whole window, so the residual is mean-zero by
    construction -- only its SHAPE carries information.
    """
    s = np.array([w["jet_share"] for w in wk])
    r = np.array([w["rate"] for w in wk])
    cols = [np.ones_like(s)] + [s ** k for k in range(1, degree + 1)]
    if include_wave:
        v = np.array([w["wave"] for w in wk])
        cols.append((v - v.mean()) / (v.std() + 1e-9))
    X = np.column_stack(cols)
    beta = ols(X, r)
    return r - X @ beta, beta


# ------------------------------------------- D0: composition held fixed exactly
def capability(wk, ref=0.5, min_n=20):
    """Intercept rate at a FIXED reference composition.

        C_t = (1-ref) * r_prop,t + ref * r_jet,t

    This is what the composition-adjusted residual is trying to estimate, done
    without a regression. Because the overall rate decomposes exactly as
    R_t = (1-s_t) r_prop,t + s_t r_jet,t, evaluating the per-type rates at a
    composition that never changes removes the attacker's mix completely. No
    functional form, no fitted coefficients, nothing to misspecify.

    It matters that this is available. composition_residual() has to assume a
    shape for rate-vs-mix, and when that shape is wrong the misfit lands in the
    residual and is indistinguishable from learning: in this engine a quadratic
    fit books a +5-point "improvement" over the first ten weeks purely because
    the true curve is flatter than a quadratic at a low jet share. Fitting a
    curve through a composition you only observe once per week throws away the
    type-level counts that make the adjustment exact.

    Weeks with too few airframes of a class to estimate its rate are carried
    forward -- an unobserved rate is not a zero.
    """
    rp = np.array([w["rate_prop"] if w["n_prop"] >= min_n else np.nan for w in wk])
    rj = np.array([w["rate_jet"] if w["n_jet"] >= min_n else np.nan for w in wk])
    for a in (rp, rj):
        for i in range(len(a)):
            if not np.isfinite(a[i]):
                a[i] = a[i - 1] if i else np.nan
        # a leading run of unobserved weeks back-fills from the first estimate
        first = next((v for v in a if np.isfinite(v)), np.nan)
        a[~np.isfinite(a)] = first
    return (1 - ref) * rp + ref * rj, rp, rj


# ----------------------------------------------------- D1: broken-trend fit
def piecewise(resid, min_seg=5):
    """Least-squares two-segment fit with a searched breakpoint.

    Reports slope before, slope after, and the break. This is the test the
    original claim rests on: 24 weeks falling, then a turn upward.
    """
    n = len(resid)
    t = np.arange(n, dtype=float)
    best = None
    for b in range(min_seg, n - min_seg):
        X = np.column_stack([np.ones(n), t, np.maximum(t - b, 0.0)])
        beta = ols(X, resid)
        sse = float(np.sum((resid - X @ beta) ** 2))
        if best is None or sse < best[0]:
            best = (sse, b, beta)
    sse, b, beta = best
    X1 = np.column_stack([np.ones(n), t])
    b1 = ols(X1, resid)
    sse1 = float(np.sum((resid - X1 @ b1) ** 2))
    # F test: does the break earn its two extra parameters?
    df1, df2 = 2, n - 3
    F = ((sse1 - sse) / df1) / (sse / df2) if sse > 0 else 0.0
    return dict(break_week=b, slope_pre=float(beta[1]),
                slope_post=float(beta[1] + beta[2]),
                delta_slope=float(beta[2]), F=float(F),
                r2=1 - sse / max(float(np.sum((resid - resid.mean()) ** 2)), 1e-12))


# -------------------------------------------- D2: reversals in the attacker's ramp
def sign_reversals(series, tol=0.0):
    """How many times the weekly change flips sign.

    A system responding to feedback oscillates: it probes, overshoots, corrects.
    A clean monotonic ramp is tooling locked in long before, executing on
    schedule. `tol` deadbands the count so measurement noise alone does not
    manufacture reversals -- without it this statistic mostly measures the
    smoothness of your own series.
    """
    d = np.diff(np.asarray(series, float))
    d = d[np.abs(d) > tol]
    if len(d) < 2:
        return 0
    return int(np.sum(np.sign(d[1:]) != np.sign(d[:-1])))


# ----------------------------------------- D3: error-correction (the loop itself)
def error_correction(resid, lag=1):
    """Regress this week's CHANGE in residual on last week's LEVEL.

    A closed negative-feedback loop corrects: a week that came in below its own
    trend is followed by a move back up, so beta < 0 and large in magnitude.
    An open loop has no such relation.

    Caveat that matters: mean reversion appears from measurement noise alone
    (Nickell bias), so beta < 0 is NOT by itself evidence of a loop. This
    statistic is only interpretable against the no-loop arm run with the same
    noise structure, which is why the experiment includes one.
    """
    x = np.asarray(resid, float)
    y = np.diff(x)[lag - 1:]
    xl = x[:len(x) - lag][:len(y)]
    y = y[:len(xl)]
    X = np.column_stack([np.ones_like(xl), xl])
    beta = ols(X, y)
    yhat = X @ beta
    ss = float(np.sum((y - y.mean()) ** 2))
    hl = np.nan
    if -1 < beta[1] < 0:
        hl = float(np.log(0.5) / np.log1p(beta[1]))
    return dict(beta=float(beta[1]),
                r2=1 - float(np.sum((y - yhat) ** 2)) / max(ss, 1e-12),
                half_life=hl)


# ------------------------------- D4: shock response at the attacker's retool steps
def shock_response(resid, shock_weeks, pre=3, bite=3, after=3):
    """The natural experiment: the attacker retools on a fixed quarterly cycle,
    which steps its composition. Each step is an exogenous shock to the
    defender.

    A closed loop absorbs the shock -- the residual dips, then recovers within
    its cycle time. An open loop takes the dip and keeps it.

    Deliberately level-based, not trough-based. An earlier version of this
    measured recovery as (max after trough - trough) / dip, and it ranked the
    NO-loop arms as recovering better, because taking a max over a window of a
    noisier series finds a higher max. Comparing three-week MEANS either side
    removes most of that bias. The lesson generalises: any recovery statistic
    built on an extremum rewards noise, and the open-loop arm is the noisier
    one.
    """
    x = np.asarray(resid, float)
    recov, dips = [], []
    for s in shock_weeks:
        if s - pre < 0 or s + bite + after > len(x):
            continue
        base = x[s - pre:s].mean()
        during = x[s:s + bite].mean()
        later = x[s + bite:s + bite + after].mean()
        dip = base - during
        if dip <= 1e-9:
            continue
        dips.append(float(dip))
        recov.append(float(np.clip((later - during) / dip, -2, 2)))
    return dict(n=len(recov),
                recovery=float(np.mean(recov)) if recov else np.nan,
                dip=float(np.mean(dips)) if dips else np.nan)


# ------------------------------- D5: the tradeoff a budget-bound learner makes
def tradeoff_coupling(rp, rj, until=24, min_pts=8):
    """Correlation between the weekly CHANGE in propeller performance and the
    weekly change in jet performance, inside the constrained window.

    This is the sharpest fingerprint in the file and the cheapest: no trend, no
    breakpoint, no fitted composition model. Just the sign of one correlation
    between two series an analyst already counts.

    The logic is budgetary rather than statistical. A defender whose money is
    fixed and whose stock turns over slowly cannot add the jet answer without
    giving up the cheap mass that handles propellers. So a learner under a
    binding constraint shows the two rates moving in OPPOSITE directions -- it
    is paying for one with the other, which is exactly what "knows the direction
    but cannot afford the step" looks like in observables.

    A defender that is not learning has nothing to trade. It holds its doctrine,
    its propeller rate sits flat near its ceiling, and whatever happens to its
    jet rate is the attacker's composition arriving, not a choice. So the
    correlation is near zero.

    Note this detector is only informative while the constraint binds. Once
    funded, the learner buys both and the correlation goes positive -- which is
    itself the signature of the constraint lifting.
    """
    a = np.diff(np.asarray(rp, float)[:until])
    b = np.diff(np.asarray(rj, float)[:until])
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    if len(a) < min_pts or a.std() < 1e-9 or b.std() < 1e-9:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def all_detectors(rows, shock_weeks=(8, 16, 24), constrained_until=24):
    wk = weekly(rows)
    resid, beta = composition_residual(wk)
    cap, rp, rj = capability(wk)
    capc, capf = cap[:constrained_until], cap[constrained_until:]
    def _slope(y):
        y = np.asarray(y, float)
        if len(y) < 3 or not np.all(np.isfinite(y)):
            return np.nan
        return float(ols(np.column_stack([np.ones(len(y)), np.arange(len(y))]), y)[1])
    # The constrained window: the loop is running and its error signal is
    # correct, but it has no budget to act on what the signal says. H2 asks
    # whether the loop is still detectable in here. The residual is fitted on
    # the WHOLE series first, as an analyst would, then sliced.
    rc = resid[:constrained_until]
    rf = resid[constrained_until:]
    return dict(
        W_constrained=dict(
            broken_trend=piecewise(rc, min_seg=4),
            error_correction=error_correction(rc),
            shock=shock_response(resid, [w for w in shock_weeks if w + 6 <= constrained_until]),
            slope=float(ols(np.column_stack([np.ones(len(rc)), np.arange(len(rc))]), rc)[1]),
        ),
        W_funded=dict(
            slope=float(ols(np.column_stack([np.ones(len(rf)), np.arange(len(rf))]), rf)[1])
            if len(rf) > 3 else np.nan,
        ),
        weekly=wk,
        resid=resid.tolist(),
        # D0: the exact-composition detector
        cap=cap.tolist(), rate_prop=rp.tolist(), rate_jet=rj.tolist(),
        D0_cap_broken_trend=piecewise(cap),
        D0_cap_slope_constrained=_slope(capc),
        D0_cap_slope_funded=_slope(capf),
        D0_cap_delta_slope=float(piecewise(cap)["delta_slope"]),
        D0_jet_slope_constrained=_slope(rj[:constrained_until]),
        D0_jet_slope_funded=_slope(rj[constrained_until:]),
        # levels, not trends: a slope over a window can rank a learner that
        # already harvested its easy gains BELOW a non-learner (see README)
        D0_cap_level_early=float(np.nanmean(cap[2:8])),
        D0_cap_level_pre=float(np.nanmean(cap[constrained_until - 4:constrained_until])),
        D0_cap_level_end=float(np.nanmean(cap[-4:])),
        D5_tradeoff=tradeoff_coupling(rp, rj, constrained_until),
        D5_tradeoff_funded=tradeoff_coupling(rp[constrained_until - 1:],
                                             rj[constrained_until - 1:], 99, min_pts=5),
        comp_beta=beta.tolist(),
        D1_broken_trend=piecewise(resid),
        D2_reversals_jet=sign_reversals([w["jet_share"] for w in wk], tol=0.004),
        D2_reversals_resid=sign_reversals(resid, tol=0.0),
        D3_error_correction=error_correction(resid),
        D4_shock=shock_response(resid, shock_weeks),
        rate_first=float(np.mean([w["rate"] for w in wk[:3]])),
        rate_mid=float(wk[24]["rate"]) if len(wk) > 24 else np.nan,
        rate_last=float(np.mean([w["rate"] for w in wk[-3:]])),
    )
