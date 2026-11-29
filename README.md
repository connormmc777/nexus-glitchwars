# Nexus Glitchwars

A one-lane Nexus Wars engine built to test one claim: that Ukraine's air defence
is running a closed feedback loop, that Russia's production is not, and that the
difference is visible in the nightly intercept series.

Two neural networks fight. Only one of them is ever allowed to learn from the
error signal, which is the whole experiment.

## The game

Nexus Wars rules, kept honestly:

* one lane, two bases, and **you never control a unit**
* you buy **production and income**, never sorties
* the wave spawns on a timer and walks itself down the lane
* the creep line is where the two builds balance, and it drifts toward whoever
  is losing

The mapping to the air-defence problem:

| Nexus Wars | here |
| --- | --- |
| the lane | 300 km of approach, three zones deep → mid → terminal |
| your build | 3 interceptor classes × 3 zones = 9 purchase channels |
| enemy build | airframes/night and a propeller→jet production mix |
| the creep line | the leakage share — what fraction of the wave arrives |
| income | allied funding, which is **exogenous** and steps once |

Where the analogy breaks, and the code says so: **no nexus here has hit
points.** The score is leakage, not structural damage. And income is not
automatic — it is sanctions, supply chains and appropriations, which is why the
defender's budget is a parameter of the scenario rather than something it earns.

## The two players

**The attacker is open loop, by construction.** Its network takes two inputs:
normalised time, and a bias. There is no input channel for last night's
intercept rate, so it cannot react to one even in principle. Its weights are
fitted offline, before the first night, to a tooling plan.

Two things then happen, and keeping them separate is what makes the attacker's
curve look right:

* the **decision** is quarterly and discrete — a plan is committed and no
  night's outcome revises it
* the **conversion** is continuous and rate-limited — plant shifts its mix about
  3 points a week, because that is how fast lines actually retool

So the commanded share is a step function and the realised share is a smooth
monotone ramp, 0 → 80% over 32 weeks, with **zero sign reversals** and no
smoothing applied anywhere. That is what a locked-in plan looks like from
outside. An earlier version stepped the realised share directly, which crashed
the intercept rate 30 points in one week and planted a spurious break in the
residual at week 8 — an artefact of instantaneous retooling, not a finding.

**The defender is closed loop.** It gets the three things the original argument
says a learner needs:

* an **error signal** — kills by zone and by target type, filed every night
* the **means to act** — a weekly purchase allocation over the 9 channels
* a **cycle shorter than the game** — it refits and reallocates every week

## What is fitted, and what is not

This split is the difference between a test and a tautology.

**Fitted** (`nexus/calibrate.py`), in two stages:

1. *Structure.* Eight economy scalars against three **levels** from the
   published series (92% intercept early, a 66% trough, 69% recovered), plus two
   **regime requirements** that have nothing to do with that series:
   * **adaptation must matter** — holding the build that was optimal at week-0
     composition must cost real capability once the mix has shifted
   * **the budget must bind** — the best build affordable on the constrained
     budget must be clearly worse than the best build affordable after the step

   Both are checked against an **oracle**: a direct search over the allocation
   simplex scored by the true physics. The oracle sets the ceiling, and if the
   ceiling is flat the experiment is empty.

2. *Levels.* The two budget scalars against the realised trajectory, with the
   regime requirements from stage 1 carried along as penalties so this stage
   cannot buy its way out of a weak learner.

**Never fitted:** anything belonging to the loop. Probe size, learning rate,
update cadence, planning horizon and model class live in `sim.PARAMS`, are
identical in every arm, and are chosen for competence against a condition with
no shape target in it. **The shape of the capability series over time — falling,
then a turn — is never a fit target.** It is the prediction.

## The detectors

Everything in `nexus/measure.py` is computed from three counted quantities per
night: how many airframes were launched, how many of each class, and how many
were intercepted. No access to either side's internals. Anything prefixed `h_`
in the simulation output is ground truth and is used only to score the
detectors, never as an input to them.

* **D0 — capability at fixed composition.** `C_t = ½·r_prop,t + ½·r_jet,t`.
  Because the overall rate decomposes exactly as
  `R_t = (1−s_t)·r_prop,t + s_t·r_jet,t`, evaluating the per-type rates at a
  composition that never changes removes the attacker's mix **completely** — no
  functional form, no fitted coefficients, nothing to misspecify.
* **D1 — broken trend in the composition-adjusted residual.** This is the
  published method: regress the rate on the mix, then read the residual.
* **D2 — sign reversals.** A system responding to feedback oscillates; a clean
  monotonic ramp is a plan executing on schedule.
* **D3 — error correction.** Does a week below trend get pulled back?
* **D4 — shock response** at the attacker's quarterly retool steps.
* **D5 — tradeoff coupling.** The correlation between weekly changes in
  propeller performance and jet performance inside the constrained window. A
  learner whose money is fixed cannot add the jet answer without giving up the
  cheap mass that handles propellers, so the two move in opposite directions. A
  defender that is not learning has nothing to trade.

**D0 and D1 are not equivalent, and the difference matters.** D1 has to assume a
shape for rate-versus-mix, and when that shape is wrong the misfit lands in the
residual and is indistinguishable from learning. In this engine a quadratic fit
books a **+5-point "improvement" over the first ten weeks** purely because the
true curve is flatter than a quadratic at low jet share. Fitting a curve through
a composition you observe once a week throws away the type-level counts that
make the adjustment exact.

## Running it

```bash
.venv/bin/python -m nexus.calibrate    # fit the economy, write nexus/fitted.json
```

```bash
.venv/bin/python -m nexus.experiment   # all arms over seeds, write results/
```
