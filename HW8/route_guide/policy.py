"""The trained route policy (numpy) and the RouteFollower that turns it into instructions.

POLICY = the behavior cloning network: an MLP trained in train_policy.py.
    input  9 features (features.FEATURES), standardized with the training mean / std
    hidden Linear(9 -> 64) ReLU -> Linear(64 -> 64) ReLU
    output Linear(64 -> K) softmax = P(route step k | what the IMU and tracker say)
It is a classifier: "which instruction should the person get right now". Its
labels were Hudson's taps on the /train page (the expert), including the
corrections he made while the model was guiding him (DAgger).

ROUTEFOLLOWER = the run-time guide. Asking the network every 0.25 s on its own
would flicker near a boundary, so the follower keeps a belief b(k) over the
route steps and moves it forward like a left-to-right hidden Markov model:
    predict  b(k) <- b(k)(1 - a_k - s_k) + b(k-1) a_(k-1) + b(k-2) s_(k-2)
             a_k = chance per tick of finishing step k (1 / its typical ticks in training)
             s_k = a small chance of skipping the next step (missed a short one)
    update   b(k) <- b(k) * (P(k | features) / prior(k)) ** TEMPERATURE, normalized
The network's output divided by the prior is (up to a constant) how likely the
features are on step k: Bayes' rule. The guide shows the most likely step.
"""

import json
import math

import numpy as np

import route as R
from features import N_FEATURES

TEMPERATURE = 0.7          # < 1: trust each single network answer a little less (neighbouring ticks aren't independent)
SKIP_FRACTION = 0.1        # s_k = SKIP_FRACTION * a_k
BELIEF_FLOOR = 1e-6
BACK_CONFIDENCE = 0.8      # the shown step only goes back if the belief in the earlier one is above this


class Policy:
    def __init__(self, model):
        self.model = model
        self.segments = model["route"]["segments"]
        self.K = len(self.segments)
        self.mean = np.asarray(model["mean"], dtype=float)
        self.std = np.asarray(model["std"], dtype=float)
        self.layers = [(np.asarray(L["w"], dtype=float), np.asarray(L["b"], dtype=float)) for L in model["layers"]]
        self.prior = np.asarray(model["prior"], dtype=float)
        self.seg_stats = model["seg_stats"]
        self.created = model.get("created")
        assert len(self.mean) == N_FEATURES, "model was trained with a different feature list"

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))

    def logits(self, x):
        h = (np.asarray(x, dtype=float) - self.mean) / self.std
        for i, (w, b) in enumerate(self.layers):
            h = w @ h + b
            if i < len(self.layers) - 1:
                h = np.maximum(h, 0.0)
        return h

    def probs(self, x):
        z = self.logits(x)
        e = np.exp(z - z.max())
        return e / e.sum()


class RouteFollower:
    def __init__(self, policy):
        self.p = policy
        K = policy.K
        ticks = np.array([max(2.0, s.get("ticks", 8.0)) for s in policy.seg_stats])
        self.a = np.clip(1.0 / ticks, 0.03, 0.5)
        self.a[-1] = 0.0                                   # "arrived" is the end
        self.s = SKIP_FRACTION * self.a
        self.s[-2:] = 0.0
        self.prior = np.maximum(policy.prior, 1e-3)
        self.reset()
        self.K = K

    def reset(self):
        self.b = np.zeros(self.p.K)
        self.b[0] = 1.0
        self.shown = 0
        self.entry_steps = {0: 0.0}
        self.last_probs = None

    def step(self, x):
        """One tick with a feature row -> instruction dict."""
        b, a, s = self.b, self.a, self.s
        pred = b * (1 - a - s)
        pred[1:] += b[:-1] * a[:-1]
        pred[2:] += b[:-2] * s[:-2]
        probs = self.p.probs(x)
        self.last_probs = probs
        like = (probs / self.prior) ** TEMPERATURE
        post = pred * like + BELIEF_FLOOR
        self.b = post / post.sum()
        best = int(np.argmax(self.b))
        if best > self.shown or (best < self.shown and self.b[best] > BACK_CONFIDENCE):
            self.shown = best
            self.entry_steps[best] = float(x[0])
        return self.instruction(float(x[0]))

    def instruction(self, steps_now):
        k = self.shown
        segs = self.p.segments
        seg = segs[k]
        remaining = None
        if seg["type"] in ("walk", "stairs"):
            typed = seg["count"]
            measured = self.p.seg_stats[k].get("steps") or typed
            done = steps_now - self.entry_steps.get(k, steps_now)
            remaining = int(max(1, math.ceil(typed - done * typed / max(1.0, measured))))
        nxt = segs[k + 1] if k + 1 < len(segs) else None
        return {
            "k": k, "K": len(segs),
            "type": seg["type"], "dir": seg.get("dir"),
            "icon": R.icon(seg),
            "text": R.text(seg, remaining),
            "next_text": ("Then: " + R.text(nxt)) if nxt else "",
            "next_icon": R.icon(nxt) if nxt else "",
            "remaining": remaining,
            "confidence": round(float(self.b[k]), 3),
            "progress": round(k / max(1, len(segs) - 1), 3),
            "arrived": seg["type"] == "arrive",
        }
