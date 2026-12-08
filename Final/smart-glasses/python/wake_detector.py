"""The trained "hey glasses" detector on the board (Stage 5.1 v2): numpy only.

Trained once on the laptop (Final/voice/wake/train_wake.py) on 803 synthetic LibriTTS voices, and
tested on 101 voices it never heard (results/wake_word.json). Here: the live wake_features.Stream
gives one 96-number embedding every 80 ms; the MLP scores the last 16 (about 1.3 s); it fires when
the score is >= threshold for `consec` steps in a row, then stays quiet for `refractory_s`.
"""

from collections import deque
from pathlib import Path

import numpy as np

import wake_features as WF

MODEL = Path(__file__).resolve().parent.parent / "wake_data" / "hey_glasses.npz"


def _ln(x, g, b):
    m, v = x.mean(-1, keepdims=True), x.var(-1, keepdims=True)
    return (x - m) / np.sqrt(v + 1e-5) * g + b


class WakeDetector:
    def __init__(self, path=MODEL, threads=1):
        p = dict(np.load(path))
        self.p = {k: v for k, v in p.items() if k not in ("threshold", "consec", "refractory_s")}
        self.threshold = float(p["threshold"])
        self.consec = int(p["consec"])
        self.refractory = int(float(p["refractory_s"]) * WF.RATE)
        self.stream = WF.Stream(WF.Featurizer(threads=threads))
        self.run = 0
        self.quiet_until = -1
        self.last_score = 0.0
        self.recent = deque(maxlen=40)            # the last ~3.2 s of scores, for the page's "best in the last 3 s"

    def peak(self):
        return max(self.recent) if self.recent else 0.0

    def score(self, win):
        p = self.p
        x = win.reshape(-1)
        x = np.maximum(_ln(p["l1_weight"] @ x + p["l1_bias"], p["n1_weight"], p["n1_bias"]), 0)
        x = np.maximum(_ln(p["l2_weight"] @ x + p["l2_bias"], p["n2_weight"], p["n2_bias"]), 0)
        z = float((p["l3_weight"] @ x + p["l3_bias"])[0])
        return 1 / (1 + np.exp(-z))

    def feed(self, audio):
        """int16 audio -> True if "hey glasses" was just detected."""
        fired = False
        for _ in self.stream.feed(audio):
            w = self.stream.window()
            if w is None:
                continue
            self.last_score = s = self.score(w)
            self.recent.append(s)
            end = self.stream.next_end - WF.HOP
            self.run = self.run + 1 if s >= self.threshold else 0
            if self.run >= self.consec and end >= self.quiet_until:
                self.run = 0
                self.quiet_until = end + self.refractory
                fired = True
        return fired
