"""The trained finger-counting CNN in plain numpy (no PyTorch), plus the image preparation.

BOARD: this is what runs on the UNO Q (see PORTING.md). It loads
models/finger_cnn.json, written by train.py, which also checks that this
gives the same answers as the PyTorch model. Same layers as model.py:
conv(5x5) ReLU pool -> conv(3x3) ReLU pool -> conv(3x3) ReLU pool -> linear -> softmax.
"""

import json

import cv2
import numpy as np

import config


def preprocess(crop_bgr, size=config.IMG_SIZE):
    """A box crop (OpenCV BGR, any size) -> network input (3, size, size), RGB scaled to -1..1."""
    img = cv2.resize(crop_bgr, (size, size), interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return ((img - 0.5) / 0.5).transpose(2, 0, 1)


def conv2d(x, w, b):
    """Same-size convolution. x: (C, H, W), w: (O, C, k, k) -> (O, H, W)."""
    k = w.shape[2]
    p = k // 2
    xp = np.pad(x, ((0, 0), (p, p), (p, p)))
    patches = np.lib.stride_tricks.sliding_window_view(xp, (k, k), axis=(1, 2))     # (C, H, W, k, k)
    c, h, wd = patches.shape[:3]
    cols = patches.transpose(1, 2, 0, 3, 4).reshape(h * wd, c * k * k)
    return (cols @ w.reshape(w.shape[0], -1).T + b).T.reshape(w.shape[0], h, wd)


def maxpool2(x):
    c, h, w = x.shape
    return x[:, :h // 2 * 2, :w // 2 * 2].reshape(c, h // 2, 2, w // 2, 2).max(axis=(2, 4))


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


class FingerNet:
    def __init__(self, model):
        w = {k: np.asarray(v, dtype=np.float32) for k, v in model["weights"].items()}
        self.convs = [(w[f"conv{i}.weight"], w[f"conv{i}.bias"]) for i in (1, 2, 3)]
        self.fc_w, self.fc_b = w["fc.weight"], w["fc.bias"]
        self.classes = model["classes"]
        self.info = {k: v for k, v in model.items() if k != "weights"}

    @classmethod
    def load(cls, path=config.MODEL_JSON):
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))

    def scores(self, x):
        """x: (3, 64, 64) network input -> 6 scores (before softmax)."""
        for weight, bias in self.convs:
            x = maxpool2(np.maximum(conv2d(x, weight, bias), 0.0))
        return self.fc_w @ x.ravel() + self.fc_b

    def predict(self, crop_bgr):
        """A box crop -> (finger count, probabilities of 0..5)."""
        probs = softmax(self.scores(preprocess(crop_bgr)))
        return self.classes[int(np.argmax(probs))], probs


class Stabilizer:
    """A count locks in when it's the same, and confident, for STABLE_S seconds."""

    def __init__(self):
        self.candidate, self.since, self.locked = None, 0.0, None

    def update(self, count, conf, now):
        if count is None or conf < config.CONFIDENCE_MIN:
            count = "?" if count is not None else None
        if count != self.candidate:
            self.candidate, self.since = count, now
        if self.candidate not in ("?",) and now - self.since >= config.STABLE_S:
            self.locked = self.candidate
        return self.locked
