"""
Nexus Glitchwars -- one-lane attrition engine.

Nexus Wars rules, kept honest:
  * one lane, two bases, you never control a unit
  * you buy PRODUCTION and INCOME, never sorties
  * the wave spawns on a timer and walks itself
  * the creep line is where the two builds balance

Mapping to the air-defence problem:
  * RU buys airframes/night and a propeller->jet tech mix (production, not sorties)
  * UA buys interceptor stock in 3 types x 3 lane zones (production + positioning)
  * the "creep line" is the leakage share: the fraction of the wave that arrives
  * no nexus has hit points (see README honesty note) -- the score is leakage

Nothing in here learns. engine.py only resolves a night.
"""
import numpy as np

NIGHTS_PER_WEEK = 7
WEEKS = 32
NIGHTS = WEEKS * NIGHTS_PER_WEEK

# ---------------------------------------------------------------- lane geometry
ZONES = ("deep", "mid", "terminal")       # a drone transits 0 -> 1 -> 2 -> nexus
NZ = len(ZONES)

# ------------------------------------------------------------- attacker classes
PROP, JET = 0, 1
TARGETS = ("prop", "jet")
COST_AIRFRAME = np.array([1.0, 3.0])      # jets cost 3x: a fixed budget buys fewer

# Engagement-window factor by target class. A jet crosses a zone fast and high,
# so every battery gets proportionally fewer shots at it. This -- not armour --
# is why the wave got smaller while more of it arrived.
WINDOW = np.array([1.00, 0.95])    # fitted (calibrate.py)

# ------------------------------------------------------------- defender classes
BATTERIES = ("gun_ew", "idrone", "sam")
NB = len(BATTERIES)
COST_BATTERY = np.array([1.0, 2.0, 4.825])  # SAM is the only jet answer; fitted
MAGAZINE = np.array([13.85, 4.0, 2.0])    # engagements/battery/night; gun fitted
ATTRITION = 0.040                         # nightly expenditure/decay of stock

# single-shot kill probability [battery, target]
# A jet-powered drone at altitude and speed is not reachable by a machine gun,
# and an interceptor drone mostly cannot catch one. The specialisation is sharp
# on purpose: cheap mass answers propellers, and only the expensive system
# answers jets. That sharpness is what makes the budget bind on the ANSWER and
# not merely on the quantity.
KILL = np.array([
    [0.34, 0.010],   # gun_ew   : murders propellers, cannot reach a jet
    [0.24, 0.045],   # idrone   : the middle option, still outrun by jets
    [0.28, 0.430],   # sam      : the only real jet answer, and the dear one
])

# how much of a drone's exposure happens in each zone
ZONE_EXPOSURE = np.array([0.80, 1.00, 1.15])

MAX_ENG_PER_DRONE = 6.0   # you cannot usefully put 40 shots on one Shahed

# A share of every wave routes through geometry nobody is covering. No budget
# buys this away, which is why the intercept rate has a ceiling below 1.0.
LEAK_FLOOR = 0.05

# ------------------------------------------------------------------ RU schedule
# Russia's update latency is a factory retooling cycle. Two separate things are
# going on and the distinction is the whole reason the attacker's curve looks
# the way it does:
#
#   the DECISION is quarterly and discrete -- a tooling plan is committed, and
#   nothing that happens on any given night can revise it
#   the CONVERSION is continuous and rate-limited -- a line being retooled
#   shifts its mix a few points a week, because that is how fast plant actually
#   converts
#
# So the commanded share is a step function and the realised share is a smooth
# monotone ramp with slope changes at the quarter boundaries. That is what a
# locked-in plan looks like from the outside, and it is why the realised series
# has zero sign reversals without anybody smoothing anything. An earlier version
# of this file stepped the realised share directly, which crashed the intercept
# rate 30 points in a single week and put a spurious break in the residual at
# week 8. The break was an artefact of instantaneous retooling, not a finding.
RETOOL_WEEKS = (0, 8, 16, 24)
RETOOL_JETSHARE = (0.00, 0.26, 0.58, 0.80)

# Max weekly movement of the realised production mix. This single number IS the
# attacker's update latency: at 0.030/week a full propeller->jet conversion
# takes ~27 weeks, so the plan committed in quarter 1 is still arriving in
# quarter 4. Nothing the defender does that night can speed it up or slow it.
RETOOL_SLEW = 0.030


def planned_jet_share(week: int) -> float:
    """The tooling plan, locked long before the first night of the game."""
    s = RETOOL_JETSHARE[0]
    for w, v in zip(RETOOL_WEEKS, RETOOL_JETSHARE):
        if week >= w:
            s = v
    return s


def slew(current: float, target: float, rate: float = None) -> float:
    """Move the realised mix toward the commanded mix at the plant's own pace."""
    r = RETOOL_SLEW if rate is None else rate
    return float(current + np.clip(target - current, -r, r))


def ru_budget(night: int) -> float:
    """Airframe budget per night. ~100 airframes/night at an all-propeller mix
    (~3,000 a month), growing slowly."""
    return 100.0 * (1.0 + 0.55 * night / NIGHTS)


def ua_budget(night: int, step_week, base: float, stepped: float) -> float:
    """Allied funding. Exogenous -- income here is not automatic, it is sanctions,
    supply chains and allied appropriations. `step_week` is when capacity arrives."""
    if step_week is None:
        return stepped
    return base if (night // NIGHTS_PER_WEEK) < step_week else stepped


# ------------------------------------------------------------------- resolution
def resolve_night(stock: np.ndarray, launched: np.ndarray, rng) -> dict:
    """Walk one wave down the lane.

    stock    : (NB, NZ) interceptor stock, by battery type and zone
    launched : (2,) airframes launched tonight, [prop, jet]

    Returns per-class kills and the leakage that reaches the nexus.
    """
    launched = launched.astype(float)
    bypass = launched * LEAK_FLOOR          # flew where there was nothing
    alive = launched - bypass
    kills = np.zeros(2)
    zone_kills = np.zeros(NZ)               # where in the lane the wave died
    zt_kills = np.zeros((NZ, 2))            # ... and of which class

    for z in range(NZ):
        present = alive.sum()
        if present <= 0:
            break
        # Engagements available in this zone, shared across everything present.
        # This is the saturation term: a big wave dilutes every battery.
        eng = stock[:, z] * MAGAZINE * ZONE_EXPOSURE[z]
        per_drone = np.minimum(eng / max(present, 1.0), MAX_ENG_PER_DRONE)

        for t in (PROP, JET):
            if alive[t] <= 0:
                continue
            n = per_drone * WINDOW[t]                      # (NB,) shots per drone
            log_surv = float(np.sum(n * np.log1p(-KILL[:, t])))
            p_surv = float(np.exp(log_surv))
            # a non-finite stock can only arrive from a diverged learner; fail
            # loudly in the learner rather than silently sampling garbage here
            if not np.isfinite(p_surv):
                p_surv = 1.0
            p_surv = min(max(p_surv, 0.0), 1.0)
            survivors = rng.binomial(int(round(alive[t])), p_surv) if alive[t] >= 1 else 0.0
            kills[t] += alive[t] - survivors
            zone_kills[z] += alive[t] - survivors
            zt_kills[z, t] = alive[t] - survivors
            alive[t] = survivors

    return {
        "launched": launched,
        "kills": kills,
        "arrived": alive + bypass,
        "zone_kills": zone_kills,
        "zt_kills": zt_kills,
    }


def expected_zt(stock: np.ndarray, launched: np.ndarray,
                kill: np.ndarray) -> np.ndarray:
    """Expected kills broken out by zone and target type, shape (NZ, 2).

    This is the shape of the error signal the original claim describes -- "a
    loss function evaluated every single night, by location and by target
    type". It carries far more identifying information than the lane total: six
    numbers a night against known per-zone stock, rather than two.
    """
    launched = np.asarray(launched, float)
    alive = launched * (1.0 - LEAK_FLOOR)
    out = np.zeros((NZ, 2))
    for z in range(NZ):
        present = alive.sum()
        if present <= 0:
            break
        eng = stock[:, z] * MAGAZINE * ZONE_EXPOSURE[z]
        per_drone = np.minimum(eng / max(present, 1.0), MAX_ENG_PER_DRONE)
        for t in (PROP, JET):
            if alive[t] <= 0:
                continue
            n = per_drone * WINDOW[t]
            p_surv = float(np.exp(np.sum(n * np.log1p(-np.clip(kill[:, t], 1e-4, 0.97)))))
            k = alive[t] * (1.0 - p_surv)
            out[z, t] = k
            alive[t] -= k
    return out


def expected_rate_k(stock: np.ndarray, launched: np.ndarray,
                    kill: np.ndarray) -> np.ndarray:
    """expected_rate with the kill matrix supplied rather than taken from the
    module. The structured defender in learner.py knows this function -- it
    knows that an engagement is shots times a kill probability, that a big wave
    dilutes every battery, and that a jet crosses a zone faster -- and has to
    estimate only the six kill probabilities. That is a very different learning
    problem from fitting a free function of nine inputs, and the difference is
    the point of the comparison."""
    return expected_zt(stock, launched, kill).sum(0) / np.maximum(
        np.asarray(launched, float), 1e-9)


def expected_rate(stock: np.ndarray, launched: np.ndarray) -> np.ndarray:
    """Expected per-type intercept rate for this stock against this wave.

    The deterministic twin of resolve_night: same geometry, same saturation,
    no sampling. Used as the ORACLE world model in the identifiability test --
    a defender handed this function knows exactly what its stock is worth, so
    anything it then fails to do is a failure of the policy, not of learning.
    """
    return expected_rate_k(stock, launched, KILL)


def decay(stock: np.ndarray, rate: float = None) -> np.ndarray:
    return stock * (1.0 - (ATTRITION if rate is None else rate))


def buy(stock: np.ndarray, alloc: np.ndarray, budget: float) -> np.ndarray:
    """Spend `budget` across the 9 channels per the allocation simplex.

    alloc is (NB, NZ) and sums to 1. You buy production, so this adds to stock
    permanently (less attrition) -- it is not a per-night sortie purchase.
    """
    spend = alloc * budget
    units = spend / COST_BATTERY[:, None]
    return stock + units


# ------------------------------------------------------------------------ knobs
# The handful of scalars that calibrate.py is allowed to fit against the
# published series. Everything else above is set a priori. Kept in one place so
# a worker process can apply a fitted set before running a match -- the module
# constants are mutated in place, so this must be called per process.
KNOB_DEFAULTS = dict(gun_mag=2.60, gun_kill=0.42, sam_prop_kill=0.12,
                     sam_kill=0.46, sam_cost=5.20, window_jet=0.95,
                     retool_slew=0.030)


def set_knobs(k):
    """Apply a fitted knob set to this process's module constants."""
    global RETOOL_SLEW
    kk = dict(KNOB_DEFAULTS, **(k or {}))
    MAGAZINE[0] = kk["gun_mag"]
    WINDOW[1] = kk["window_jet"]
    COST_BATTERY[2] = kk["sam_cost"]
    KILL[0, 0] = kk["gun_kill"]        # cheap mass vs propellers
    KILL[2, 0] = kk["sam_prop_kill"]   # the dear system used on the cheap threat
    KILL[2, 1] = kk["sam_kill"]        # the only answer to a jet
    RETOOL_SLEW = kk["retool_slew"]
    return kk


def saturation(stock: np.ndarray, wave: float) -> float:
    """Engagements available per drone, lane-wide. If this is above
    MAX_ENG_PER_DRONE the marginal battery is worth nothing, and the economy
    has gone degenerate: whichever class has the most throughput per unit cost
    stops being the best buy against its own target, because its last units are
    firing into a cap.

    An earlier calibration drove gun throughput to 15 engagements/night, which
    put the cheap mass channel a factor of five into that cap. The consequence
    was not a small distortion. It made the expensive system the best marginal
    buy at EVERY composition, so the optimal build stopped depending on the mix
    at all, and an experiment about adapting to a changing mix had nothing left
    to be about. Checked explicitly in calibrate.py.
    """
    eng = float((stock * MAGAZINE[:, None] * ZONE_EXPOSURE[None, :]).sum())
    return eng / max(wave, 1.0)
