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

## Results

40 seeds per arm. `cap` is the intercept rate at a **fixed 50/50 composition**,
so the attacker's mix is removed exactly rather than by regression.

### Model class decides whether the loop is worth running

Same error signal, same policy, same budget. Only what the defender is allowed
to assume about its own physics differs.

| defender | capability (end) | intercept (last 3 wk) |
| --- | --- | --- |
| frozen week-0 build, no loop | 0.649 | 0.475 |
| frozen build + the week-24 funding step | 0.684 | 0.531 |
| **black-box loop**, fitted to lane-level outcomes | **0.652** | 0.492 |
| **structured loop**, 6 estimated kill probabilities | **0.825** | 0.801 |
| true physics (oracle ceiling) | 0.834 | 0.825 |

The black-box loop buys nothing over standing still. `python -m nexus.identify`
shows why:

| | black-box | structured |
| --- | --- | --- |
| effective rank of its own 9-channel history | **2 of 9** | 5 of 9 |
| jet-rate error on the build it holds | 0.043 | 0.001 |
| jet-rate error on the build it is considering | **0.344** | **0.001** |
| gradient cosine vs truth | 0.221 | 0.814 |
| weeks positively aligned | 59% | 100% |
| kill matrix recovered (mean abs error) | — | 0.023 |

A nightly error signal identifies the **direction** of improvement (the
counterfactual sign was right in 13/13 checks for both) and not the
**magnitude**. Acting confidently on a correct direction with a wrong magnitude
finishes below never moving.

### The week-24 turn is the funding step, not the learning

| | loop + step (A) | NO loop + same step (D) |
| --- | --- | --- |
| break located within ±3 weeks of 24 | 0.30 | **0.53** |
| capability slope, funded window | +0.13 pts/wk | +0.04 pts/wk |
| AUC, A vs D on that slope | — | **0.55** (chance) |

A non-learner that simply gets richer reproduces the signature more reliably
than the learner does.

### Detector power against a no-loop control

| detector | AUC (best sign) | prior sign wrong? |
| --- | --- | --- |
| D0 capability **level** at end | **0.99** | |
| D1 composition-adjusted residual break | 0.69 | |
| D0 capability break magnitude | 0.55 | yes |
| D1 break F-statistic | 0.55 | |
| D5 tradeoff coupling | 0.59 | |
| D3 error correction | 0.58 | yes |
| D4 shock recovery | 0.54 | yes |
| D2 sign reversals in the residual | 0.53 | |

Only the **level** separates a loop from no loop, and a level requires a
counterfactual rather than a time series. Every trend, break, oscillation and
shock-response statistic is at or near chance — including the
composition-adjusted residual break, which is the method the original claim
rests on.

### The error signal contributes about a tenth of the gain

Destroy it (feed the loop a random past night's outcomes, change nothing else)
and capability falls from 0.825 to 0.806, against a no-loop baseline of 0.649 —
**1.9 of 17.6 points, about 11%.** The rest is structural knowledge plus
deliberate trialling.

## Corrections made along the way

Each of these invalidated a previous version's headline, and each is why the
code carries the comments it does.

1. **Instantaneous retooling** stepped the realised jet share directly, crashing
   the intercept rate 30 points in one week and planting a spurious residual
   break at week 8. Real plant converts at a rate; now the decision is quarterly
   and the conversion is slewed.
2. **The loop was cosmetic.** The exploration bonus was **103× the model
   gradient**, so the error signal contributed ~1% of the policy update. At zero
   exploration the learning arm scored identically to the no-loop arm (0.609 vs
   0.609). The original "detectable fingerprint" was the fingerprint of
   exploration.
3. **The economy had nothing to adapt to.** Staleness cost was 0.015 against a
   24-point exogenous decline, because inflated gun throughput saturated the
   per-drone engagement cap and made the expensive system the best marginal buy
   at every composition. Rebuilt with real specialisation: the week-0 optimum is
   67% guns forward, the end-game optimum is 59% SAM plus 38% interceptor drones.
4. **`policy_lr` was 5.0**, which drove the allocation to a corner of the
   simplex every week. Handed the *true* physics, that policy scored 0.78 where
   the same policy at 0.3 scores 0.94.

### Sign reversals: the one detector that works, and how fast it fails

Counting sign reversals in the attacker's weekly composition separates an open
loop from a closed one cleanly — and then degrades sharply with observation
noise, because noise manufactures reversals in a series that has none.

| noise added to the weekly share | open-loop reversals | closed-loop reversals | AUC |
| --- | --- | --- | --- |
| none | 0.0 | 3.2 | **0.96** |
| ±0.25 pp | 0.0 | 3.7 | 0.97 |
| ±0.5 pp | 0.2 | 4.7 | 0.96 |
| ±1 pp | 1.8 | 7.1 | 0.87 |
| ±2 pp | 8.4 | 11.2 | 0.73 |
| ±4 pp | 15.4 | 16.7 | 0.60 |

"Zero reversals over 32 weeks" is therefore strong evidence of an open loop
**conditional on the series being clean to about a percentage point**, and close
to worthless otherwise. Note this is reversals in the *attacker's composition*,
which works; reversals in the *residual* (D2 above, AUC 0.53) do not.

### How much of the loop's gain survives destroying its error signal

| measure | loop | signal scrambled | no loop | share of gain not needing the signal |
| --- | --- | --- | --- | --- |
| capability (end) | 0.825 | 0.806 | 0.649 | 89% |
| intercept rate (last 3 wk) | 0.803 | 0.730 | 0.475 | 78% |

Between a tenth and a fifth of the advantage is attributable to the nightly
error signal. The remainder is knowing the functional form of your own
engagements, plus deliberate trialling.

## A tension worth stating

Two things in this study pull against each other.

The calibration requires that adapting pays (staleness ≥ 0.12 capability points)
and that the budget binds (headroom ≥ 0.10). Separately, the published series
wants a trough at 66% recovering to 69%.

With a **competent** structured loop, those cannot both hold. Fitting the
published trough drives the budget low enough that staleness falls to 0.072,
under the floor — stage 2 found exactly that config, and the floor is now a hard
barrier rather than a penalty so it is rejected. At the config that does satisfy
the regime, the structured loop troughs at **0.80 against the observed 0.66**:
it outperforms the real defence.

The arms that trough near the observed 0.66 are the no-loop arms (0.61–0.62),
and they do not recover. So the real trajectory sits between this engine's
no-loop and competent-loop arms, and the engine cannot adjudicate which. Either
the real system is not running a well-identified loop, or this lane is easier
than the real one. Nothing here distinguishes those.
