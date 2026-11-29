# LinkedIn post

I built the Nexus Wars map from my last post. One lane, two bases, you never
control a unit. Then I put two neural networks in it, gave one of them a
feedback loop, and tried to detect that loop from the intercept series alone.

I could not. And the reason is not the one I argued.

**The build.** The attacker is open loop by construction, not by assumption: its
network takes two inputs, normalised time and a bias. There is no input channel
for last night's intercept rate, so it cannot react to one even in principle.
Its weights are fitted before the first night to a tooling plan. The decision is
quarterly; the conversion is rate-limited, a few points a week, because that is
how fast plant retools. The realised jet share comes out a smooth monotone ramp,
0 to 80% over 32 weeks, zero sign reversals, with nothing smoothed by me.

The defender gets all three things I said a learner needs: an error signal
(kills by zone and by target type, every night), the means to act (a weekly
purchase allocation over 3 interceptor classes × 3 zones), and a cycle shorter
than the game.

I calibrated the economy to three levels from the real series — 92% intercept
early, a 66% trough, 69% recovered — plus two requirements the series says
nothing about: holding a stale build has to cost real capability, and the budget
has to bind. Both checked against an oracle that knows the physics exactly. The
loop's own learning rate, probe size and horizon were never fitted to the shape
of anything. So the curve stayed a prediction.

**Finding 1. The week-24 turn is the money, not the learning.**

A defender with no loop at all, handed the same funding step, produces a
detected break at week 24 in 53% of runs. The learning defender: 30%. The
funded-window slopes are indistinguishable, AUC 0.55. I read that turn as a
learner finally able to descend. A non-learner that simply gets richer makes the
same mark, more often.

**Finding 2. Every dynamic fingerprint I proposed is near chance.**

Against a no-loop control: break magnitude 0.55. Oscillation count in the
residual 0.53. Error correction 0.58. Shock recovery 0.54. The
composition-adjusted residual break — my own method — 0.69, and 0.44 on a
second measurement with more seeds, which is to say chance.

One statistic separates them cleanly: the capability *level*, AUC 0.99. That
needs a counterfactual, not a time series. You cannot get it by staring at the
nightly rate, however long you stare.

**Finding 3. What makes a loop work is model class, not update latency.**

Same error signal, same policy, same budget. Capability at the end:

- frozen week-0 build, no loop — 0.649
- black-box loop fitted to lane-level outcomes — 0.652
- loop that knows the engagement physics and estimates six kill probabilities — 0.825
- true physics, the ceiling — 0.834

The black-box loop buys nothing over standing still, and the reason is
measurable. Its own allocation history spans an effective rank of 2 out of 9
channels. It is accurate about the build it is holding (jet-intercept error
0.001–0.04) and wrong about the build it is considering (0.344). Its gradient
sits at cosine 0.22 from the truth, positively aligned in 59% of weeks — barely
better than a coin. Give the same loop the functional form and it recovers the
kill matrix to 0.023, extrapolates off its own history at 0.001 error, and runs
at cosine 0.81, aligned in 100% of weeks.

**Finding 4. The nightly error signal contributes a fifth of it at most.**

Destroy it completely — feed the loop a random past night's outcomes, keep
everything else — and most of its advantage survives. Measured on capability it
loses 1.9 of 17.6 points (11%); measured on the final intercept rate, 22%. So
somewhere between a tenth and a fifth. The rest is structural knowledge of its
own systems, plus trialling things on purpose.

**Finding 5, and this one is the opposite of a correction.** Counting sign
reversals in the attacker's composition — the statistic I leaned on hardest —
is the single best detector in the study, and it holds up. Open loop: 0.0
reversals. Closed loop: 3.2. AUC 0.96.

But it is exactly as fragile as I guessed in the caveat. Add observation noise
to the weekly share and it decays fast: AUC 0.96 at ±0.5pp, 0.87 at ±1pp, 0.73
at ±2pp, 0.60 at ±4pp — where noise alone manufactures 15 reversals in a series
that truly has none. So "zero reversals over 32 weeks" is strong evidence of an
open loop *if* the series is clean to about a point, and nearly worthless if it
is not. My own smoothing was doing some of that work, and it is the one thing
in the original post I would now put a number on rather than a hedge.

**And one correction I owe.** My first version of this showed a beautiful
detectable fingerprint. Then I checked the magnitudes: the exploration bonus was
103× the model gradient, so the error signal was contributing about 1% of the
policy update. At zero exploration the learning arm scored identically to the
no-loop arm, to three decimals. I had been measuring the fingerprint of trying
things, not of feedback.

So: the asymmetry is real, but in this model it is not update latency. It is
whether you know what your own systems do. A nightly loss function tells you
which way to go and almost nothing about how far, and a loop that takes a
confident step on a correct direction with a wrong magnitude finishes below one
that never moved.

**Where this breaks, and the one that actually bites.** No arm in this study
reproduces the real trajectory. The published series troughs at 66% and recovers
to 69%. My competent structured loop troughs at 80% and ends at 80% — it
outperforms the real defence. The arms that do trough near 66% are the no-loop
ones, and they never recover. So the real series sits somewhere between my
no-loop arms and my loop arms, and my engine cannot say which. Read that either
way: the real system may not be running a well-identified loop, or my lane is
simply easier than the sky over Kyiv. I cannot distinguish those with this.

The rest of the usual: nine purchase channels and three zones is a toy next to
real air defence, the ceiling is defined by my own engine so "near-optimal"
means near-optimal in my world, and every detector AUC is measured against my
simulated no-loop control. They say what is detectable in this world, not what
is true over Ukraine.

Code, calibration and every number above, reproducible:
https://github.com/connormmc777/nexus-glitchwars

#Ukraine #AirDefence #DroneWarfare #Strategy #MachineLearning #OSINT
#SystemsThinking #Forecasting #DataAnalysis #DefenceAnalysis
