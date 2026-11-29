"""The defender's loop, and the defender's non-loop.

Both classes hold the SAME two networks with the same shapes. The only
difference is whether observe() does anything. That is the experiment.

The closed loop implements the three requirements literally:
  error signal : the nightly intercept rate, by zone and by target type,
                 fed to a world model as a supervised target every night
  means to act : gradients from that world model back through a policy net,
                 which emits the week's purchase allocation
  cycle        : one policy update per week, so update latency is ~1-2 weeks

It is model-based on purpose. A plain policy-gradient loop cannot work here and
that is not a coding detail, it is the finding: a 32-week game gives ~16
antithetic probes, the per-probe signal-to-noise is below 1, and the policy
random-walks into a corner of the simplex and performs WORSE than never
learning. A real air-defence staff does not random-walk either. It fits what
kills what from last night's engagement reports, then reallocates against the
fitted model. Same three ingredients, enough sample efficiency to actually run.
"""
import numpy as np
from . import engine as E  # noqa: F401  (engine physics, for the oracle arm)
from .nets import MLP, RunningLinear, softmax

W_IN = 12            # 9 channel exposures + jet share + wave size + bias
P_IN = 17
NCH = E.NB * E.NZ

COST = np.repeat(E.COST_BATTERY, E.NZ)                 # (9,)
MAG = np.repeat(E.MAGAZINE, E.NZ)                      # (9,)
EXPO = np.tile(E.ZONE_EXPOSURE, E.NB)                  # (9,)


def _logit(p, eps=1e-3):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def _sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def world_features(stock_flat, wave, jet_share):
    """Per-channel engagements available per drone -- the quantity that actually
    decides the night -- plus the composition the defender is facing."""
    n = MAG * EXPO * stock_flat / max(wave, 1.0)
    return np.concatenate([np.log1p(n), [jet_share, wave / 150.0, 1.0]])


class Defender:
    def __init__(self, rng, doctrine, budget_hint, closed_loop=True,
                 sigma=0.22, policy_lr=0.9, policy_steps=6, model_lr=0.08,
                 replay=32, replay_cap=2000, optimism=0.6, horizon=8,
                 trust=0.15, oracle_model=False, model="blackbox"):
        self.rng = rng
        self.closed = closed_loop
        self.sigma = sigma
        self.policy_lr = policy_lr
        self.policy_steps = policy_steps
        self.model_lr = model_lr
        self.replay = replay
        self.budget_hint = budget_hint
        # Procurement horizon, in weeks. A stock you buy this week is still
        # standing in two months, so the allocation has to be judged against
        # the threat that will be arriving THEN.
        #
        # This is the second thing an earlier version of this file got wrong.
        # It scored every candidate allocation against tonight's composition,
        # one week ahead. Judged that way the cheap mass channel always wins --
        # it buys the most engagements per unit of money against the wave
        # currently in the sky -- so the loop under-bought the jet answer
        # systematically and finished BELOW a defender that never learned at
        # all. A myopic learner is not a weak learner, it is a learner pointed
        # at the wrong question.
        self.horizon = horizon
        # Trust region: the most of this week's allocation the loop will move,
        # as a fraction, blended against what it did last week.
        #
        # This is not a numerical nicety, it is the finding that forced it. The
        # error signal identifies the DIRECTION of improvement very reliably --
        # the sign of the counterfactual was right in every check -- but it does
        # not identify the MAGNITUDE, because the defender's own allocation
        # history spans only about four of its nine channels, so the model is
        # extrapolating whenever it is asked about a build that was never held.
        # Measured: predicting the rate for the stock actually held is accurate
        # to 0.03, and predicting it for a 40% gun-to-SAM shift is wrong by
        # 0.22. A loop that takes a full step on a correct direction and a wrong
        # magnitude finishes BELOW a defender that never moved. Bounding the
        # step is what turns a correct direction into an improvement.
        self.trust = float(trust)
        self.prev_alloc = None
        # Online fit of the observed jet share against week, used to extrapolate
        # the composition over that horizon. Deliberately the simplest possible
        # forecast, and it only ever touches counted airframes.
        self.share_fit = RunningLinear(2)
        self.last_share = 0.0
        # The engagement records. "A loss function evaluated every single night,
        # by location and by target type" is a dataset, and the staff keeps it --
        # so the model is refitted on the whole history, not just last night.
        self.buf = []
        self.replay_cap = replay_cap
        self.optimism = optimism
        # How hard each channel has actually been exercised. A channel you have
        # never used is a channel whose effect you cannot have measured -- which
        # is the trap this defender has to climb out of. At week-0 doctrine the
        # jet answer is barely stocked, so the model learns "jets cannot be
        # stopped" and the gradient points away from the only thing that stops
        # them. Deliberate trialling is the escape, and it is what a staff does.
        self.exper = np.zeros(NCH)

        self.weeks_seen = 0
        self.W = MLP(W_IN, 24, 2, rng, scale=0.3)      # world model
        self.P = MLP(P_IN, 24, NCH, rng, scale=0.3)    # policy

        # Both arms start from the same week-0 doctrine, so the loop and no-loop
        # arms begin with an identical policy and identical capacity.
        self.doctrine_alloc = doctrine.flatten() / doctrine.sum()
        tgt = np.log(doctrine.flatten() + 1e-6)
        self.doctrine_logits = tgt - tgt.mean()
        for _ in range(4000):
            x = np.concatenate([rng.uniform(0, 1, 5), rng.dirichlet(np.ones(9)),
                                [rng.uniform(0, 1), rng.uniform(0, 1), 1.0]])
            z = self.P.forward(x)
            self.P.step(self.P.backward(-(z - self.doctrine_logits) * 0.4), 0.05)

        # Diagnostic arm only. With oracle_model the policy is handed the true
        # physics instead of a fitted world model, which separates two failures
        # that look identical in the output series: not being able to LEARN what
        # your stock is worth, and not being able to ACT on it once you know.
        # Never used in the reported arms.
        self.oracle_model = oracle_model
        # "blackbox"   : MLP fitted to lane-level outcomes (the default above)
        # "structured" : known engagement physics, six estimated kill probs
        # "oracle"     : true physics, diagnostic ceiling
        self.model = "oracle" if oracle_model else model
        self.S = StructuredModel(rng) if self.model == "structured" else None
        self.model_updates = 0
        self.policy_updates = 0

    # ------------------------------------------------------------ error signal
    def observe_night(self, stock_flat, launched, kills, zt_kills=None):
        """Tonight's loss, by target type. Called every single night."""
        if not self.closed:
            return
        wave = launched.sum()
        if wave < 1:
            return
        if self.S is not None:
            self.S.observe(stock_flat, launched,
                           zt_kills if zt_kills is not None else None)
        js = launched[1] / wave
        self.last_share = js
        x = world_features(stock_flat, wave, js)
        tgt = np.array([
            _logit(kills[0] / max(launched[0], 1.0)) if launched[0] >= 1 else 0.0,
            _logit(kills[1] / max(launched[1], 1.0)) if launched[1] >= 1 else 0.0,
        ])
        mask = np.array([launched[0] >= 1, launched[1] >= 1], float)
        self.exper += MAG * EXPO * stock_flat / max(wave, 1.0)
        self.buf.append((x, tgt, mask))
        if len(self.buf) > self.replay_cap:
            self.buf.pop(0)
        idx = self.rng.integers(0, len(self.buf), min(self.replay, len(self.buf)))
        for i in list(idx) + [len(self.buf) - 1]:
            xi, ti, mi = self.buf[i]
            pred = self.W.forward(xi)
            self.W.step(self.W.backward(-(pred - ti) * mi), self.model_lr)
        self.model_updates += 1

    # ----------------------------------------------------------- the reallocation
    def forecast_share(self, week):
        """Where the attacker's mix will be, `horizon` weeks from now.

        Linear extrapolation of the share the defender has actually counted.
        Against a monotone retooling ramp this is close enough, and being
        roughly right about the DIRECTION is what the decision turns on.
        """
        self.share_fit.observe(np.array([1.0, float(week)]), self.last_share)
        self.weeks_seen += 1
        p = self.share_fit.predict(np.array([1.0, float(week + self.horizon)]))
        if p is None:
            return self.last_share
        return float(np.clip(p, self.last_share, 0.95))

    def decide(self, obs, stock_flat, budget_week, wave, jet_share, attrition,
               week=0):
        """Emit this week's allocation over the 9 channels."""
        z = self.P.forward(obs if self.closed else
                           np.zeros(P_IN))              # open loop: no feedback input
        if not self.closed:
            z = self.doctrine_logits.copy()

        if self.closed and self.W is not None:
            js_f = self.forecast_share(week)
            if self.S is not None:
                self.S.refit()
            for _ in range(self.policy_steps):
                z = self.P.forward(obs)
                g_z = self._grad_through_model(z, stock_flat, budget_week, wave,
                                               js_f, attrition)
                self.P.step(self.P.backward(g_z), self.policy_lr)
            self.policy_updates += 1
            z = self.P.forward(obs)
            # probing: the loop has to vary its build to keep the model
            # identifiable. The visible wobble IS the loop, not noise on it.
            z = z + self.sigma * self.rng.normal(0, 1, z.shape)

        a = softmax(z)
        if self.closed:
            # move only `trust` of the way toward what the model recommends
            if self.prev_alloc is None:
                self.prev_alloc = self.doctrine_alloc.copy()
            a = (1 - self.trust) * self.prev_alloc + self.trust * a
            a = a / a.sum()
            self.prev_alloc = a.copy()
        return a.reshape(E.NB, E.NZ)

    def _oracle_grad(self, a, stock_flat, budget_week, wave, jet_share,
                     attrition, eps=2e-3, kill=None):
        """dJ/da from the true engine, by central differences. Diagnostic only."""
        d = (1 - attrition) ** 7
        h = max(int(self.horizon), 1)
        acc = (1 - d ** h) / max(1 - d, 1e-9)
        w = np.array([1 - jet_share, jet_share])
        launched = np.array([wave * (1 - jet_share), wave * jet_share])

        K = E.KILL if kill is None else kill

        def J(av):
            s_next = stock_flat * d ** h + av * (budget_week / COST) * acc
            r = E.expected_rate_k(s_next.reshape(E.NB, E.NZ), launched, K)
            return float(w @ r)

        g = np.zeros(NCH)
        for i in range(NCH):
            up, dn = a.copy(), a.copy()
            up[i] += eps
            dn[i] = max(dn[i] - eps, 0.0)
            g[i] = (J(up) - J(dn)) / max(up[i] - dn[i], 1e-12)
        return g

    def _grad_through_model(self, z, stock_flat, budget_week, wave, jet_share,
                            attrition):
        """dJ/dz where J is the model's predicted intercept rate after buying.

        chain: z -> softmax -> units bought -> next week's stock -> per-drone
        engagements -> world model -> predicted kill rates -> weighted rate.
        """
        a = softmax(z)
        if self.model == "structured":
            g = self._oracle_grad(a, stock_flat, budget_week, wave, jet_share,
                                  attrition, kill=self.S.kill())
            g = g / (float(np.sqrt(np.mean(g ** 2))) + 1e-12)
            trial = 1.0 / (1.0 + self.exper)
            g = g + self.optimism * trial / (float(np.sqrt(np.mean(trial ** 2))) + 1e-12)
            return a * (g - float(a @ g))
        if self.oracle_model:
            g = self._oracle_grad(a, stock_flat, budget_week, wave, jet_share,
                                  attrition)
            g = g / (float(np.sqrt(np.mean(g ** 2))) + 1e-12)
            trial = 1.0 / (1.0 + self.exper)
            g = g + self.optimism * trial / (float(np.sqrt(np.mean(trial ** 2))) + 1e-12)
            return a * (g - float(a @ g))
        # the stock this allocation leaves standing at the end of the horizon:
        # what survives of today's stock, plus `horizon` weeks of buying at `a`
        d = (1 - attrition) ** 7
        h = max(int(self.horizon), 1)
        acc = (1 - d ** h) / max(1 - d, 1e-9)
        s_next = stock_flat * d ** h + a * (budget_week / COST) * acc
        n = MAG * EXPO * s_next / max(wave, 1.0)
        x = np.concatenate([np.log1p(n), [jet_share, wave / 150.0, 1.0]])
        u = self.W.forward(x)
        r = _sig(u)
        w = np.array([1 - jet_share, jet_share])       # overall intercept rate
        self.W.backward(w * r * (1 - r))               # dJ/dx on self.W.gx
        dJ_dn = self.W.gx[:NCH] / (1.0 + n)
        d_n_da = MAG * EXPO / max(wave, 1.0) * budget_week / COST
        dJ_da = dJ_dn * d_n_da

        # ---- scale. This is where an earlier version of this file was wrong,
        # and wrong in the way that mattered most: it added the trial bonus
        # below straight onto dJ_da. But dJ_da is a derivative of a RATE with
        # respect to a SIMPLEX WEIGHT, so it comes out around 1e-3, while the
        # bonus was 0.35 -- a hundred times larger. The policy was therefore
        # driven ~99% by the bonus and ~1% by the error signal, and the whole
        # experiment measured the fingerprint of exploration rather than of
        # feedback. The giveaway was the falsification arm: destroying the error
        # signal left performance unchanged, because the signal was not doing
        # the work. Normalise both terms to unit RMS so the mixing weight means
        # what it says.
        def _unit(v):
            return v / (float(np.sqrt(np.mean(v ** 2))) + 1e-12)

        g = _unit(dJ_da)

        # Deliberate trialling, to break the cold start. You cannot measure the
        # effect of a channel you have never stocked: at week-0 doctrine the jet
        # answer is barely held, so the model learns "jets cannot be stopped"
        # and the gradient points away from the one thing that stops them. A
        # staff escapes this by trying things on purpose, so the learner does
        # too.
        #
        # It decays as 1/(1+exposure), and the decay is self-extinguishing for a
        # reason worth stating: a bonus that has gone UNIFORM across channels is
        # annihilated by the softmax projection on the next line, because that
        # projection removes any component common to all channels. So once every
        # channel has been exercised, the trial term stops steering by
        # construction and the error signal is left holding the wheel. Nothing
        # schedules that handover; it falls out of the geometry.
        trial = _unit(1.0 / (1.0 + self.exper))
        dJ_da = g + self.optimism * trial
        return a * (dJ_da - float(a @ dJ_da))          # softmax jacobian


class StructuredModel:
    """The model an air-defence staff actually runs.

    It does not fit a free function of the whole build to the lane-level
    intercept rate. It takes the engagement physics as KNOWN -- shots times a
    kill probability, saturation when the wave is large, a shorter window
    against something fast -- and estimates the only thing it does not know:
    how likely each of its systems is to kill each class of target. Six numbers.

    Why this is the interesting comparison. The black-box learner above has an
    accurate picture of the build it is already holding and an inaccurate one of
    every build it is not, because its own allocation history spans about four
    of nine channels; its gradient comes out roughly orthogonal to the truth.
    Six parameters inside a known functional form do not need the build to have
    varied in nine directions.

    Two details are load-bearing, and both were got wrong first time.

    It fits against kills BY ZONE AND BY TARGET TYPE, not against the lane
    total. That is the error signal the original claim actually describes, and
    it is six numbers a night against known per-zone stock instead of two. The
    lane total is nearly uninformative about which system did the killing.

    It REFITS the whole engagement history, rather than taking one gradient step
    per night. A single nightly step on a six-parameter fit moved the estimate
    by about 0.02 over the entire game -- the estimate never left its prior, and
    was identical whether the error signal was real or scrambled, which is to
    say the loop was not running at all. A staff does not take one step either;
    it refits the dataset.
    """

    def __init__(self, rng, prior=0.20, iters=80, step=0.09, batch=24,
                 cap=1600):
        # Starts uninformed: a staff at week 0 has engagement data on what it
        # has been using, not on what it has not.
        self.theta = np.full((E.NB, 2), _logit(prior))
        self.iters = iters
        self.step = step
        self.batch = batch
        self.buf = []
        self.cap = cap
        self.rng = rng
        self.updates = 0

    def kill(self):
        return _sig(self.theta)

    def rate(self, stock, launched):
        return E.expected_rate_k(stock, launched, self.kill())

    def observe(self, stock, launched, zt_kills):
        """File one night's engagement report. No fitting here."""
        if float(np.sum(launched)) < 1:
            return
        self.buf.append((np.array(stock, float).reshape(E.NB, E.NZ),
                         np.array(launched, float),
                         np.array(zt_kills, float)))
        if len(self.buf) > self.cap:
            self.buf.pop(0)

    def refit(self):
        """Re-estimate the six kill probabilities on the whole history."""
        if len(self.buf) < 6:
            return
        for _ in range(self.iters):
            idx = self.rng.integers(0, len(self.buf),
                                    min(self.batch, len(self.buf)))
            g = np.zeros_like(self.theta)
            for i in idx:
                g += self._grad(*self.buf[i])
            # normalised step, in logit units -- the raw gradient scale varies
            # by orders of magnitude between a saturated channel and an
            # unstocked one, and an unnormalised step leaves both unmoved
            n = float(np.sqrt(np.mean(g ** 2)))
            if n > 1e-12:
                self.theta -= self.step * g / n
                self.theta = np.clip(self.theta, _logit(0.002), _logit(0.95))
        self.updates += 1

    def _grad(self, stock, launched, zt_obs):
        """dSSE/dtheta, analytically, where SSE is over the zone x type kill
        rates.

        Derived rather than finite-differenced for speed: the honest
        finite-difference version needed two physics evaluations per parameter
        per sample, which came to millions of evaluations per match and made the
        experiment unrunnable. The one approximation is that the saturation
        term -- engagements shared across everything present in a zone -- is
        held fixed at its forward-pass value instead of being differentiated
        through. That is a one-step approximation, and it is appropriate here:
        this gradient is fitting six parameters, not backpropagating a policy.
        """
        k = np.clip(_sig(self.theta), 1e-4, 0.97)          # (NB, 2)
        A = np.asarray(launched, float) * (1.0 - E.LEAK_FLOOR)
        wave = max(float(np.sum(launched)), 1.0)

        # ---- forward pass: shots per drone, survival and kills, by zone
        n = np.zeros((E.NZ, E.NB, 2))
        S = np.ones((E.NZ, 2))
        pred = np.zeros((E.NZ, 2))
        alive = A.copy()
        for z in range(E.NZ):
            present = alive.sum()
            if present <= 0:
                break
            eng = stock[:, z] * E.MAGAZINE * E.ZONE_EXPOSURE[z]
            per = np.minimum(eng / max(present, 1.0), E.MAX_ENG_PER_DRONE)
            for t in (0, 1):
                n[z, :, t] = per * E.WINDOW[t]
                S[z, t] = float(np.exp(np.sum(n[z, :, t] * np.log1p(-k[:, t]))))
                pred[z, t] = alive[t] * (1.0 - S[z, t])
                alive[t] -= pred[z, t]

        # ---- survival accumulated ahead of each zone, and shots fired before it
        P = np.ones((E.NZ, 2))
        for z in range(1, E.NZ):
            P[z] = P[z - 1] * S[z - 1]
        cumn = np.zeros((E.NZ, E.NB, 2))
        for z in range(1, E.NZ):
            cumn[z] = cumn[z - 1] + n[z - 1]

        # ---- d pred[z,t] / d k[b,t]
        #   pred = A * P_z * (1 - S_z), with
        #   dP_z/dk = -P_z * cumn_z / (1-k)   and   dS_z/dk = -S_z * n_z / (1-k)
        resid = (pred - zt_obs) / wave                      # (NZ, 2)
        g = np.zeros_like(self.theta)
        for t in (0, 1):
            coef = (A[t] * P[:, t] / (1.0 - k[:, t])[None, :])   # (NZ, NB)
            dpred = coef * (S[:, t][:, None] * n[:, :, t]
                            - (1.0 - S[:, t])[:, None] * cumn[:, :, t])
            g[:, t] = 2.0 * (resid[:, t][:, None] / wave * dpred).sum(0)
        return g * k * (1.0 - k)                            # chain to log-odds
