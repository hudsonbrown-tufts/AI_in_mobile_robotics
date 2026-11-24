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

PROGRESS GATE (added 2026-11-23, after it jumped ahead on the 18-stair flight):
going down 18 stairs and going down 6 stairs look the same to the network, so
on the long flight it often said "the 6 stairs". The belief then ran ahead:
first a skip over the whole flight (during a pause at the top), then tiny
belief in later steps that grew every tick the network favoured them. Now:
  - leaving the shown step k waits until a good part of it is done, measured
    since the guide entered it: steps (walks), steps or metres down / up
    (stairs). Below GATE_START of its typical size the chance of finishing is
    GATE_MIN times the usual; it opens fully at GATE_FULL. Turns aren't gated.
  - skipping a step is only allowed over a short turn (not over the 2-step
    landing between two flights: skipping that is exactly how it jumped ahead).
  - belief can't be more than one step ahead of the shown step (two over a
    skippable short one), so it can't quietly build up further along.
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
GATE_START = 0.5           # progress gate: below this fraction of a step's typical size ...
GATE_FULL = 0.85           # ... leaving it is GATE_MIN times as likely; fully open from here
GATE_MIN = 0.02            # not 0, so steady strong evidence can still move on (a step much shorter than usual)
SHORT_TICKS = 12           # a step this short (3 s) or shorter may be skipped over
HOLD_MAX_TICKS = 20        # the shown step is held at most this long (5 s) against a leading next step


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
    def __init__(self, policy, gate=True):
        self.p = policy
        self.gate = gate                                   # False = the old follower (for comparisons)
        K = policy.K
        ticks = np.array([max(2.0, s.get("ticks", 8.0)) for s in policy.seg_stats])
        self.a = np.clip(1.0 / ticks, 0.03, 0.5)
        self.a[-1] = 0.0                                   # "arrived" is the end
        self.s = SKIP_FRACTION * self.a
        self.s[-2:] = 0.0
        if gate:
            short = ticks <= SHORT_TICKS
            short &= np.array([s["type"] == "turn" for s in policy.segments])   # not a landing between flights
            self.s[:-1] *= short[1:]                       # s_k skips step k+1: only over a short one
        self.prior = np.maximum(policy.prior, 1e-3)
        self.reset()
        self.K = K

    def reset(self):
        self.b = np.zeros(self.p.K)
        self.b[0] = 1.0
        self.shown = 0
        self.entry_steps = {0: 0.0}
        self.entry_x = None                                # features when the shown step was entered
        self.last_probs = None
        self.last_gate = 1.0
        self.ahead_ticks = 0                               # ticks the next step has led while held

    def progress(self, k, x):
        """How much of route step k is done since the guide entered it, as a fraction of its typical size."""
        seg, st = self.p.segments[k], self.p.seg_stats[k]
        if self.entry_x is None or seg["type"] not in ("walk", "stairs"):
            return None
        d = x - self.entry_x
        typ_steps = st.get("steps") or seg.get("count") or 1.0
        done = d[0] / max(1.0, typ_steps)
        if seg["type"] == "stairs":
            col, key = (1, "up_m") if seg["dir"] == "up" else (2, "down_m")
            typ_m = st.get(key) or 0.0
            if typ_m > 0.1:
                done = max(done, d[col] / typ_m)
        return float(done)

    def step(self, x):
        """One tick with a feature row -> instruction dict."""
        x = np.asarray(x, dtype=float)
        if self.entry_x is None:
            self.entry_x = x.copy()
        b, a, s = self.b, self.a.copy(), self.s.copy()
        k = self.shown
        if self.gate:
            prog = self.progress(k, x)
            g = 1.0 if prog is None else float(np.clip((prog - GATE_START) / (GATE_FULL - GATE_START), GATE_MIN, 1.0))
            a[k] *= g
            s[k] *= g
            self.last_gate = g
        pred = b * (1 - a - s)
        pred[1:] += b[:-1] * a[:-1]
        pred[2:] += b[:-2] * s[:-2]
        probs = self.p.probs(x)
        self.last_probs = probs
        like = (probs / self.prior) ** TEMPERATURE
        post = pred * like + BELIEF_FLOOR
        if self.gate:
            # Belief only near the shown step: at most the next step ahead (two over a skippable turn),
            # one behind. Without the "behind" limit, the floor in far-back steps could win when the
            # network is sure of a step further ahead, and the guide jumped back to the start.
            reach = k + 1 + (1 if k + 1 < self.p.K and s[k] > 0 else 0)
            post[reach + 1:] = 0.0
            post[:max(0, k - 1)] = 0.0
        self.b = post / post.sum()
        best = int(np.argmax(self.b))
        if self.gate and best > k:
            # Hold the shown step until GATE_START of it is done. When the network is sure of a step
            # beyond the window, the leftover in the next one can still win (the landing between the
            # two flights did), so the belief alone isn't enough. A long lead (HOLD_MAX_TICKS) still
            # moves on, in case this step really is much shorter than in training.
            prog = self.progress(k, x)
            self.ahead_ticks += 1
            if prog is not None and prog < GATE_START and self.ahead_ticks < HOLD_MAX_TICKS:
                best = k
        else:
            self.ahead_ticks = 0
        if best > self.shown or (best < self.shown and self.b[best] > BACK_CONFIDENCE):
            self.ahead_ticks = 0
            self.shown = best
            self.entry_steps[best] = float(x[0])
            self.entry_x = x.copy()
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
