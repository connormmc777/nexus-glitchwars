"""
Two neural networks of identical architecture. Only one of them ever gets an
update from the error signal. That asymmetry is the whole experiment.

To learn from a system you need three things: an error signal, the means to act
on it, and a cycle shorter than the game. The nets here differ only in whether
`update()` is ever called -- the architecture, the capacity and the input
features are the same on both sides.
"""
import numpy as np


class MLP:
    """obs -> tanh hidden -> logits. Hand-rolled so the update path is explicit."""

    def __init__(self, n_in, n_hid, n_out, rng, scale=0.5):
        self.W1 = rng.normal(0, scale / np.sqrt(n_in), (n_in, n_hid))
        self.b1 = np.zeros(n_hid)
        self.W2 = rng.normal(0, scale / np.sqrt(n_hid), (n_hid, n_out))
        self.b2 = np.zeros(n_out)

    @property
    def params(self):
        return [self.W1, self.b1, self.W2, self.b2]

    def forward(self, x):
        self._x = x
        self._h = np.tanh(x @ self.W1 + self.b1)
        return self._h @ self.W2 + self.b2

    def backward(self, g_out):
        """g_out: dObjective/dLogits. Returns grads in params order and also
        stores dObjective/dInput on self.gx, so one net's objective can be
        pushed back through another net's input."""
        gW2 = np.outer(self._h, g_out)
        gb2 = g_out
        gh = (self.W2 @ g_out) * (1.0 - self._h ** 2)
        gW1 = np.outer(self._x, gh)
        gb1 = gh
        self.gx = self.W1 @ gh
        return [gW1, gb1, gW2, gb2]

    def step(self, grads, lr, clip=5.0):
        """Gradient ascent with a global norm clip.

        The clip is not cosmetic. The world model is fitted online against
        logit targets, so a night with a near-zero or near-one intercept rate
        produces a large error, and a few of those in a row at a generous
        learning rate used to diverge the weights to overflow -- which then
        propagated as NaN into the stock and killed the match outright. Clipping
        the update keeps a bad night expensive rather than fatal.
        """
        n = float(np.sqrt(sum(float(np.sum(g ** 2)) for g in grads)))
        scale = min(1.0, clip / (n + 1e-12))
        for p, g in zip(self.params, grads):
            p += lr * scale * g

    def copy_from(self, other):
        for p, q in zip(self.params, other.params):
            p[...] = q


def softmax(z, temp=1.0):
    z = z / temp
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


class PerturbationLearner:
    """A closed loop: probe, measure, correct.

    Antithetic REINFORCE. The policy proposes an allocation; the loop perturbs
    it by +sigma*eps one cycle and -sigma*eps the next, then steps on the
    DIFFERENCE in the two measured intercept rates.

    Why antithetic and not a plain EMA baseline: the reward here is strongly
    non-stationary (the attacker's jet ramp drags the intercept rate down for
    32 straight weeks). Against a trend, reward-minus-baseline is dominated by
    the trend rather than by the probe, and the learner random-walks off its
    own doctrine -- it gets WORSE than not learning at all. Differencing a
    matched +/- pair cancels the trend to first order.

    It also means the loop leaves the fingerprint the hypothesis predicts: a
    system responding to feedback has to oscillate, because probing IS the
    mechanism. The visible wobble is not noise on top of the loop, it is the
    loop.
    """

    def __init__(self, net, sigma=0.35, lr=0.6, adv_beta=0.1):
        self.net = net
        self.sigma = sigma
        self.lr = lr
        self.adv_scale = None
        self.beta = adv_beta
        self._probe = None      # (eps, x, h, reward_plus) awaiting its mirror
        self._phase = 0         # 0 = send +eps, 1 = send -eps
        self.updates = 0

    def act(self, obs, rng, frozen=False):
        z = self.net.forward(obs)
        if frozen:
            return z, np.zeros_like(z)
        if self._phase == 0:
            eps = rng.normal(0, 1, z.shape)
            self._probe = [eps, self.net._x.copy(), self.net._h.copy(), None]
            self._phase = 1
            return z + self.sigma * eps, eps
        eps = self._probe[0]
        return z - self.sigma * eps, -eps

    def update(self, reward):
        """The error signal arrives, once per cycle."""
        if self._probe is None:
            return 0.0
        if self._probe[3] is None:          # that was the + probe; wait for -
            self._probe[3] = reward
            return 0.0
        eps, x, h, r_plus = self._probe
        adv = 0.5 * (r_plus - reward)       # the measured gradient along eps
        # scale-free step: normalise by the running magnitude of the signal, so
        # the learning rate does not have to be retuned as the game gets harder
        a = abs(adv)
        self.adv_scale = a if self.adv_scale is None else \
            (1 - self.beta) * self.adv_scale + self.beta * a
        adv_n = adv / max(self.adv_scale, 1e-6)
        self.net._x, self.net._h = x, h
        self.net.step(self.net.backward(adv_n * eps / max(self.sigma, 1e-6)), self.lr)
        self._probe, self._phase = None, 0
        self.updates += 1
        return adv


def pretrain_to_schedule(net, target_fn, n_steps, weeks, rng, lr=0.05):
    """Train a net OFFLINE, before the first night, to emit a fixed plan as a
    function of normalised time. Then freeze it.

    This is what an open loop actually looks like from the inside: a real network
    with real weights, executing a decision that was made in a previous quarter.
    It has no input channel for last night's intercept rate at all.
    """
    for _ in range(n_steps):
        w = int(rng.integers(0, weeks))
        x = np.array([w / weeks, 1.0])
        pred = net.forward(x)
        tgt = target_fn(w)
        # fit logit of the target share through a 2-logit softmax
        p = softmax(pred)[1]
        err = p - tgt
        g = -err * np.array([-p * (1 - p), p * (1 - p)])
        net.step(net.backward(g), lr)
    return net


class RunningLinear:
    """Online ridge regression. The defender's own expectation of what tonight's
    intercept rate *should* be, given the composition it is facing.

    This matters more than it looks. The reward is non-stationary: the attacker's
    jet ramp drags the intercept rate down for 32 weeks whatever the defender
    does. A loop that steps on the raw rate is mostly stepping on the attacker's
    tooling schedule. So the loop has to subtract the composition effect before
    it can see its own contribution -- which means the learner's internal error
    signal is the same composition-adjusted residual the outside observer in
    measure.py has to reconstruct. The defender is running the regression the
    analyst is trying to run.
    """

    def __init__(self, n, l2=1e-2):
        self.A = np.eye(n) * l2
        self.b = np.zeros(n)
        self.n = 0

    def predict(self, x):
        if self.n < 4:
            return None
        w = np.linalg.solve(self.A, self.b)
        return float(x @ w)

    def observe(self, x, y):
        self.A += np.outer(x, x)
        self.b += x * y
        self.n += 1
