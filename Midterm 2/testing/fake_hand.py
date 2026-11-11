"""Fake camera frames with a drawn right hand, for testing without the real camera.

NOT for training the real model: the "hand" is a skin-coloured palm with
0-5 finger bars (0 = a fist), on a white sheet of paper on a darker table, seen from
above at a slight angle. It's only good enough to check that the box finder,
the photo saving, the training and the live test all work end to end.

FakeCamera().read() works like cv2.VideoCapture.read(). Set .count to
None (empty box), 0-5 or "pinky"; with .auto = True it changes count every few seconds.
"""

import math
import time

import cv2
import numpy as np

W, H = 640, 480
# Fingers seen from above, right hand palm down: thumb on the left.
# (angle from straight up in degrees, length as a fraction of palm height)
FINGERS = {"thumb": (-60, 0.55), "index": (-15, 0.85), "middle": (0, 0.95), "ring": (14, 0.85), "pinky": (28, 0.65)}
UP = {0: [], 1: ["index"], 2: ["index", "middle"], 3: ["index", "middle", "ring"],
      4: ["index", "middle", "ring", "pinky"], 5: ["thumb", "index", "middle", "ring", "pinky"],
      "pinky": ["pinky"]}


def draw_hand(img, count, rng, box):
    """Draw a right hand with `count` fingers up inside box (x0, y0, x1, y1)."""
    x0, y0, x1, y1 = box
    size = min(x1 - x0, y1 - y0)
    palm_h = size * rng.uniform(0.28, 0.36)
    palm_w = palm_h * rng.uniform(0.8, 0.95)
    cx = rng.uniform(x0 + 0.38 * size, x1 - 0.38 * size)
    cy = rng.uniform(y0 + 0.5 * size, y1 - 0.3 * size)
    rot = rng.uniform(-20, 20)
    skin = tuple(int(v) for v in rng.uniform([90, 120, 170], [150, 175, 225]))   # BGR
    edge = tuple(int(v * 0.8) for v in skin)
    if count == 0:
        palm_h *= 0.85
    # the arm comes in from the bottom of the box
    arm_end = (cx + palm_h * 1.6 * math.sin(math.radians(rot)), cy + palm_h * 1.6 * math.cos(math.radians(rot)))
    cv2.line(img, (int(cx), int(cy)), (int(arm_end[0]), int(y1 + 40)), skin, int(palm_w * 0.8))
    cv2.ellipse(img, (int(cx), int(cy)), (int(palm_w / 2), int(palm_h / 2)), rot, 0, 360, skin, -1)
    cv2.ellipse(img, (int(cx), int(cy)), (int(palm_w / 2), int(palm_h / 2)), rot, 0, 360, edge, 2)
    thick = max(4, int(palm_w * 0.2))
    for name in UP[count]:
        ang, length = FINGERS[name]
        a = math.radians(ang + rot + rng.uniform(-5, 5))
        base_off = (ang / 60) * palm_w * 0.45
        bx = cx + base_off * math.cos(math.radians(rot)) + 0.35 * palm_h * math.sin(a)
        by = cy - 0.35 * palm_h * math.cos(a) + base_off * math.sin(math.radians(rot))
        L = length * palm_h * rng.uniform(0.9, 1.1)
        tip = (bx + L * math.sin(a), by - L * math.cos(a))
        cv2.line(img, (int(bx), int(by)), (int(tip[0]), int(tip[1])), skin, thick)
        cv2.circle(img, (int(tip[0]), int(tip[1])), thick // 2, skin, -1)
    if count == 0:                         # knuckles of a fist
        for k in range(4):
            kx = cx + (k - 1.5) * palm_w * 0.22
            cv2.circle(img, (int(kx), int(cy - palm_h * 0.42)), max(3, thick // 2), edge, -1)


class FakeCamera:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        j = lambda: self.rng.uniform(-15, 15)       # noqa: E731  (fixed slight perspective)
        self.paper = np.array([[150 + j(), 70 + j()], [490 + j(), 70 + j()], [500 + j(), 420 + j()],
                               [140 + j(), 420 + j()]], np.float32)
        self.count = None
        self.auto = True
        self.t0 = time.monotonic()

    def isOpened(self):
        return True

    def release(self):
        pass

    def set(self, *a):
        return True

    def frame(self, count, rng=None):
        rng = rng or self.rng
        S = 400
        sheet = np.full((S, S, 3), (235, 238, 240), np.uint8)
        if count is not None:                                                  # the paper itself is the box
            draw_hand(sheet, count, rng, (20, 20, S - 21, S - 21))
        src = np.array([[0, 0], [S - 1, 0], [S - 1, S - 1], [0, S - 1]], np.float32)
        m = cv2.getPerspectiveTransform(src, self.paper)
        img = np.full((H, W, 3), (90, 100, 110), np.uint8)                   # table
        warped = cv2.warpPerspective(sheet, m, (W, H))
        mask = cv2.warpPerspective(np.full((S, S), 255, np.uint8), m, (W, H)) > 0
        img[mask] = warped[mask]
        light = rng.uniform(0.85, 1.1)
        img = np.clip(img * light + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
        return img

    def read(self):
        if self.auto:
            k = int((time.monotonic() - self.t0) // 3) % 7
            self.count = None if k == 6 else k
        time.sleep(1 / 30)
        return True, self.frame(self.count)
