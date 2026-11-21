"""Stop-motion movie: how the finger-count CNN works (Midterm 2).

    ..\\.venv\\Scripts\\python.exe movie\\make_movie.py              # the whole movie -> movie/finger_safe_cnn.mp4
    ..\\.venv\\Scripts\\python.exe movie\\make_movie.py --stills 70 150  # single frames (PNG) at those seconds

Everything shown is real: the photos come from data/, and the filters, feature
maps, scores and probabilities come from the trained network
(models/finger_cnn.json, run with finger_net.py). The confusion matrix is from
a leave-one-person-out run of train.py (2026-11-11, written to a scratch folder).

The voice-over is movie/Recording 1-3.m4a. The end of recordings 1 and 2 was a
bad take of what the next recording starts with, so it is cut off (CUTS).
Scene start times and cues come from a word-timed transcript of the recordings.
Frames are 12 per second, and things move in steps, like stop motion.
"""

import argparse
import math
import random
import subprocess
import sys
import zlib
from functools import lru_cache
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from matplotlib import colormaps
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
import finger_net  # noqa: E402
import paper_box  # noqa: E402

W, H, FPS = 1280, 720, 12
OUT = HERE / "finger_safe_cnn.mp4"
VOICE = HERE / "voiceover.m4a"

# ------------------------------------------------------------------ the voice-over
# (file, keep from, keep to) in seconds; None = to the end.
CUTS = [("Recording 1.m4a", 0.0, 52.4),      # 52.7 on: a bad take of "I could connect every pixel..."
        ("Recording 2.m4a", 0.3, 65.0),      # 65.7 on: a bad take of "Then comes max pooling..."
        ("Recording 3.m4a", 0.0, None)]
REC3_LEN = 171.52
TAIL = 3.0                                   # seconds of end card after the last word


def R1(t):
    return t


def R2(t):                                   # a time in recording 2 -> a time in the movie
    return 52.4 + (t - 0.3)


def R3(t):
    return 52.4 + (65.0 - 0.3) + t


END = R3(REC3_LEN) + TAIL

# Leave-one-person-out confusion matrix (rows: true 0..5, pinky; columns: predicted), train.py 2026-11-11.
CONFUSION = np.array([
    [250, 30, 1, 0, 17, 13, 9],
    [111, 98, 43, 0, 12, 9, 47],
    [38, 38, 159, 32, 15, 12, 26],
    [10, 6, 14, 89, 119, 61, 21],
    [16, 11, 2, 55, 110, 106, 20],
    [43, 3, 1, 15, 22, 236, 0],
    [19, 14, 10, 1, 12, 130, 54]])

# ------------------------------------------------------------------ look
KRAFT = (201, 168, 120)
INK = (44, 34, 28)
PAPER = (250, 247, 238)
RED = (204, 58, 46)
GREEN = (52, 140, 74)
BLUE = (52, 104, 186)
YELLOW = (244, 202, 70)
ORANGE = (232, 128, 44)
TEAL = (0, 122, 128)
GREY = (120, 112, 104)
DARK = {(232, 128, 44): (166, 76, 10), (244, 202, 70): (130, 92, 0), (52, 104, 186): (34, 74, 156)}
FONTS = Path(r"C:\Windows\Fonts")


@lru_cache(None)
def font(size, kind="hand"):
    name = {"hand": "segoeprb.ttf", "body": "segoeuib.ttf", "mono": "consolab.ttf"}[kind]
    return ImageFont.truetype(str(FONTS / name), size)


def make_background():
    rng = np.random.default_rng(7)
    noise = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 1.2) * 5
    fibres = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), sigmaX=14, sigmaY=1.2) * 14
    yy, xx = np.mgrid[0:H, 0:W]
    vignette = 1 - 0.22 * (((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
    img = (np.array(KRAFT, np.float32) + (noise + fibres)[..., None]) * vignette[..., None]
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


BG = make_background()


class Frame:
    def __init__(self, t, n):
        self.t, self.n = t, n
        self.img = BG.copy()
        self.d = ImageDraw.Draw(self.img)
        self.rng = random.Random(n // 2)     # the hand-placed "boil" changes 6 times a second

    def jit(self, amt):
        return self.rng.uniform(-amt, amt)


def put(f, im, cx, cy, angle=0.0, shadow=True, boil=True):
    """Lay a paper cutout (RGBA) on the table, centred at (cx, cy)."""
    im = im.convert("RGBA")
    if boil:
        angle += f.jit(0.6)
        cx += f.jit(1.3)
        cy += f.jit(1.3)
    if angle:
        im = im.rotate(angle, resample=Image.BICUBIC, expand=True)
    x, y = int(round(cx - im.width / 2)), int(round(cy - im.height / 2))
    if shadow:
        mask = im.split()[3].filter(ImageFilter.GaussianBlur(4)).point(lambda v: int(v * 0.42))
        f.img.paste((24, 16, 10), (x + 5, y + 7, x + 5 + im.width, y + 7 + im.height), mask)
    f.img.paste(im, (x, y), im)


def seed(text):
    return zlib.crc32(text.encode())


@lru_cache(None)
def label(text, size=34, kind="hand", fg=INK, bg=PAPER, pad=14):
    """Text on a scissor-cut scrap of paper."""
    fnt = font(size, kind)
    lines = text.split("\n")
    boxes = [fnt.getbbox(s) for s in lines]
    lh = int(size * 1.25)
    w = max(b[2] - b[0] for b in boxes) + 2 * pad
    h = lh * len(lines) + int(pad * 1.2)
    im = Image.new("RGBA", (w + 10, h + 10), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    rng = random.Random(seed(text))
    j = lambda: rng.uniform(-3.5, 3.5)  # noqa: E731
    pts = [(5 + j(), 5 + j()), (w / 2 + 5, 5 + j() * 0.6), (w + 5 + j(), 5 + j()), (w + 5 + j(), h + 5 + j()),
           (w / 2 + 5, h + 5 + j() * 0.6), (5 + j(), h + 5 + j())]
    d.polygon(pts, fill=bg)
    for i, s in enumerate(lines):
        d.text((5 + w / 2, 5 + pad * 0.6 + lh * i + lh / 2), s, font=fnt, fill=fg, anchor="mm")
    return im


def ink(f, xy, text, size=30, color=INK, kind="hand", anchor="mm"):
    """Marker writing straight on the table."""
    x, y = xy[0] + f.jit(1), xy[1] + f.jit(1)
    color = DARK.get(color, color)
    lh = int(size * 1.25)
    lines = text.split("\n")
    for i, s in enumerate(lines):
        f.d.text((x, y + (i - (len(lines) - 1) / 2) * lh), s, font=font(size, kind), fill=color, anchor=anchor)


def heading(f, text):
    im = label(text, 30, bg=YELLOW)
    put(f, im, 28 + im.width / 2, 40, angle=-1.5)


def arrow(f, a, b, color=INK, width=5, head=16):
    (x0, y0), (x1, y1) = a, b
    f.d.line((x0, y0, x1, y1), fill=color, width=width)
    ang = math.atan2(y1 - y0, x1 - x0)
    p1 = (x1 - head * math.cos(ang - 0.45), y1 - head * math.sin(ang - 0.45))
    p2 = (x1 - head * math.cos(ang + 0.45), y1 - head * math.sin(ang + 0.45))
    f.d.polygon([(x1, y1), p1, p2], fill=color)


def check(f, x, y, s=30, color=GREEN):
    f.d.line((x - s, y, x - s / 3, y + s * 0.7, x + s, y - s * 0.8), fill=color, width=max(5, int(s / 4)), joint="curve")


def ring(f, cx, cy, r, color=RED, width=6):
    f.d.ellipse((cx - r + f.jit(2), cy - r * 0.8 + f.jit(2), cx + r + f.jit(2), cy + r * 0.8 + f.jit(2)),
                outline=color, width=width)


def card(rgb, size, border=7, nearest=False):
    im = Image.fromarray(np.ascontiguousarray(rgb)).resize((size, size), Image.NEAREST if nearest else Image.LANCZOS)
    out = Image.new("RGBA", (size + 2 * border, size + 2 * border), PAPER + (255,))
    out.paste(im, (border, border))
    return out


_cache = {}


def cached(key, make):
    if key not in _cache:
        _cache[key] = make()
    return _cache[key]


def prog(t, a, b, steps=None):
    """0..1 between times a and b, moving in stop-motion steps (default 6 a second)."""
    p = min(1.0, max(0.0, (t - a) / (b - a)))
    steps = steps or max(1, int((b - a) * 6))
    return math.floor(p * steps + 1e-9) / steps


def lerp(a, b, p):
    return a + (b - a) * p


def heat(a, size, cmap="inferno", lo=None, hi=None):
    lo = float(a.min()) if lo is None else lo
    hi = float(a.max()) if hi is None else hi
    v = np.clip((a - lo) / (hi - lo + 1e-9), 0, 1)
    rgb = (colormaps[cmap](v)[..., :3] * 255).astype(np.uint8)
    return rgb


def signed_rgb(a, m=None):
    """Blue below zero, paper-white at zero, orange above."""
    m = m or float(np.percentile(np.abs(a), 99.5)) + 1e-9
    v = np.clip(a / m, -1, 1)[..., None]
    white = np.array(PAPER, np.float32)
    out = np.where(v < 0, white + (-v) * (np.array(BLUE, np.float32) - white),
                   white + v * (np.array(ORANGE, np.float32) - white))
    return out.astype(np.uint8)


# ------------------------------------------------------------------ props
@lru_cache(None)
def prop_camera():
    im = Image.new("RGBA", (200, 120), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rectangle((140, 6, 176, 24), fill=(52, 52, 58), outline=INK, width=3)
    d.rounded_rectangle((10, 20, 190, 104), 18, fill=(56, 56, 62), outline=INK, width=4)
    d.ellipse((66, 28, 134, 96), fill=(28, 28, 32), outline=(205, 205, 215), width=5)
    d.ellipse((86, 48, 114, 76), fill=(70, 104, 160))
    d.ellipse((92, 52, 102, 62), fill=(235, 235, 245))
    d.text((40, 62), "USB", font=font(18, "body"), fill=(200, 200, 205), anchor="mm")
    return im


@lru_cache(None)
def prop_lock(open_steps=0, steps=4):
    """A yellow LEGO brick with a dial: 0 = locked, `steps` = fully open."""
    im = Image.new("RGBA", (230, 190), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    for k in range(4):
        x = 30 + k * 46
        d.rectangle((x, 30, x + 32, 50), fill=(236, 186, 50), outline=INK, width=3)
        d.ellipse((x, 22, x + 32, 38), fill=(250, 214, 90), outline=INK, width=3)
    d.rounded_rectangle((14, 46, 216, 180), 10, fill=YELLOW, outline=INK, width=4)
    cx, cy, r = 115, 113, 46
    d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(160, 160, 166), outline=INK, width=4)
    ang = math.radians(-90 * open_steps / steps)                 # the bolt turns a quarter turn
    ex, ey = cx + 64 * math.cos(ang), cy + 64 * math.sin(ang)
    d.line((cx, cy, ex, ey), fill=RED, width=16)
    d.ellipse((cx - 12, cy - 12, cx + 12, cy + 12), fill=INK)
    return im


@lru_cache(None)
def prop_board(led=False, pressed=False):
    im = Image.new("RGBA", (320, 210), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((8, 8, 312, 202), 16, fill=TEAL, outline=INK, width=4)
    for k in range(14):
        d.rectangle((30 + k * 19, 16, 42 + k * 19, 28), fill=INK)
        d.rectangle((30 + k * 19, 182, 42 + k * 19, 194), fill=INK)
    d.rectangle((60, 60, 150, 140), fill=(30, 30, 34), outline=(90, 90, 96), width=2)
    d.rectangle((170, 70, 220, 120), fill=(30, 30, 34))
    d.text((112, 165), "UNO Q", font=font(26, "body"), fill=PAPER, anchor="mm")
    lx, ly = 268, 64
    if led:
        d.ellipse((lx - 28, ly - 28, lx + 28, ly + 28), fill=(255, 236, 140))
    d.ellipse((lx - 15, ly - 15, lx + 15, ly + 15), fill=(255, 210, 40) if led else (110, 90, 40), outline=INK, width=3)
    bx, by = 268, 140
    d.ellipse((bx - 24, by - 24, bx + 24, by + 24), fill=(60, 60, 64), outline=INK, width=3)
    d.ellipse((bx - 16, by - (10 if pressed else 16), bx + 16, by + (10 if pressed else 16)), fill=RED)
    return im


@lru_cache(None)
def prop_laptop():
    im = Image.new("RGBA", (330, 240), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((40, 10, 290, 180), 10, fill=(60, 60, 66), outline=INK, width=4)
    d.rectangle((54, 24, 276, 166), fill=(28, 34, 44))
    rng = random.Random(3)
    for k in range(8):
        w = rng.randint(60, 190)
        d.rectangle((66, 34 + k * 16, 66 + w, 42 + k * 16), fill=[(120, 200, 140), (140, 170, 230), (230, 200, 120)][k % 3])
    d.polygon([(20, 186), (310, 186), (326, 226), (4, 226)], fill=(150, 150, 156), outline=INK)
    return im


# ------------------------------------------------------------------ data: real photos and the real network
def photo(rel):
    return cv2.imread(str(ROOT / "data" / rel))


HERO_BGR = photo("hudson/3/20261111-132853_0000.png")
EMPTY_BGR = photo("hudson/empty/20261111-132940_0020.png")
ANSWER_FILES = {0: "hudson/0/20261111-132806_0004.png", 1: "hudson/1/20261111-132822_0016.png",
                2: "hudson/2/20261111-132837_0016.png", 3: "hudson/3/20261111-132853_0000.png",
                4: "hudson/4/20261111-132908_0000.png", 5: "hudson/5/20261111-132924_0008.png",
                "pinky": "hudson/pinky/20261111-132352_0004.png"}


def rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


HERO96 = rgb(HERO_BGR)
EMPTY96 = rgb(EMPTY_BGR)
ANSWERS = {k: rgb(photo(v)) for k, v in ANSWER_FILES.items()}
NAMES = ["0", "1", "2", "3", "4", "5", "pinky"]

NET = finger_net.FingerNet.load()
X = finger_net.preprocess(HERO_BGR)                         # (3, 64, 64), -1..1
IN64 = rgb(cv2.resize(HERO_BGR, (64, 64), interpolation=cv2.INTER_AREA))
(W1, B1), (W2, B2), (W3, B3) = NET.convs
Z1 = finger_net.conv2d(X, W1, B1)
R1M = np.maximum(Z1, 0)
P1 = finger_net.maxpool2(R1M)
Z2 = finger_net.conv2d(P1, W2, B2)
R2M = np.maximum(Z2, 0)
P2 = finger_net.maxpool2(R2M)
Z3 = finger_net.conv2d(P2, W3, B3)
R3M = np.maximum(Z3, 0)
P3 = finger_net.maxpool2(R3M)
FLAT = P3.ravel()
SCORES = NET.fc_w @ FLAT + NET.fc_b
PROBS = finger_net.softmax(SCORES)
assert NET.classes[int(np.argmax(PROBS))] == 3, "the hero photo should read as 3"

_diff = cv2.absdiff(cv2.GaussianBlur(HERO_BGR, (5, 5), 0), cv2.GaussianBlur(EMPTY_BGR, (5, 5), 0)).max(axis=2)
CHANGED96 = _diff > config.HAND_PIXEL_DIFF
HAND_FRAC = paper_box.hand_fraction(HERO_BGR, EMPTY_BGR)
MASK64 = cv2.resize(CHANGED96.astype(np.uint8), (64, 64), interpolation=cv2.INTER_NEAREST).astype(np.float32)


def _corr(a, b):
    a, b = a.ravel() - a.mean(), b.ravel() - b.mean()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


_edges = cv2.morphologyEx(MASK64, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
F_EDGE = int(np.argmax([_corr(R1M[k], _edges) for k in range(16)]))
_skin = [_corr(R1M[k], MASK64) if k != F_EDGE else -9 for k in range(16)]
F_SKIN = int(np.argmax(_skin))
F = F_EDGE                                                   # the filter scene 6 slides around

ys, xs = np.nonzero(MASK64)
HAND_CENTRE = (float(xs.mean()), float(ys.mean()))
TIP = (float(xs[np.argmax(ys)]), float(ys.max()))             # lowest hand pixel: a fingertip


def filter_rgb(k, w=W1):
    f = w[k][:3].transpose(1, 2, 0)
    m = np.abs(f).max() + 1e-9
    return ((0.5 + f / (2 * m)) * 255).astype(np.uint8)


# ================================================================== scenes
def s01_title(f):
    t = f.t
    for a, b in [((300, 260), (640, 470)), ((640, 470), (1010, 470))]:
        f.d.line((*a, *b), fill=INK, width=4)
    put(f, card(HERO96, 210), 300, 470, angle=-3)
    put(f, prop_camera(), 300, 300)
    for k in range(5):                                       # light from the camera
        f.d.line((300, 330, 200 + k * 50, 365), fill=(255, 240, 190), width=2)
    put(f, prop_board(), 650, 500, angle=2)
    open_step = int(prog(t, 6.0, 6.7, 4) * 4)
    put(f, prop_lock(open_step), 1020, 490, angle=-2)
    if t >= 6.7:
        put(f, label("OPEN", 30, fg=PAPER, bg=GREEN), 1020, 620, angle=4)
    x = 175
    for word, at in [("How", 0.7), ("my", 1.4), ("finger-count", 1.6), ("safe", 2.2), ("sees", 2.9)]:
        im = label(word, 58, bg=PAPER)
        if t >= at:
            drop = prog(t, at, at + 0.5, 3)
            put(f, im, x + im.width / 2, lerp(-60, 95, drop), angle=(seed(word) % 7) - 3)
        x += im.width + 8
    if t >= 9.0:
        put(f, label("a convolutional neural network", 38, bg=YELLOW), 640, 190, angle=-1)


def _camera_frame(quad):
    """A fake 640x480 camera view: dark desk, the white paper (the photo) warped into `quad`."""
    rng = np.random.default_rng(1)
    desk = np.full((480, 640, 3), (78, 58, 44), np.float32)
    desk += cv2.GaussianBlur(rng.normal(0, 1, (480, 640)).astype(np.float32), (0, 0), sigmaX=20, sigmaY=2)[..., None] * 18
    desk = np.clip(desk, 0, 255).astype(np.uint8)
    src = np.float32([[0, 0], [95, 0], [95, 95], [0, 95]])
    q = np.float32(quad)
    c = q.mean(axis=0)
    paper_q = c + (q - c) * 1.07                              # the paper reaches a little past the crop
    cv2.fillConvexPoly(desk, paper_q.astype(np.int32), (236, 236, 240))
    M = cv2.getPerspectiveTransform(src, q)
    warped = cv2.warpPerspective(HERO96, M, (640, 480), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full((96, 96), 255, np.uint8), M, (640, 480)) > 128
    desk[mask] = warped[mask]
    return desk


QUAD = [(205, 100), (470, 78), (500, 390), (180, 410)]
SQUARE = [(170, 75), (470, 75), (470, 375), (170, 375)]


def s02_picture(f):
    t = f.t
    heading(f, "the picture")
    sc = 0.95
    ox, oy = 640 - 320 * sc, 390 - 240 * sc
    if t < R1(18.7):
        p = prog(t, R1(17.6), R1(18.5), 4)
        quad = [(lerp(a[0], b[0], p), lerp(a[1], b[1], p)) for a, b in zip(QUAD, SQUARE)]
        frame = cached(("cam", round(p, 3)), lambda: _camera_frame(quad))
        im = Image.fromarray(frame).resize((int(640 * sc), int(480 * sc)), Image.LANCZOS)
        put(f, card(np.asarray(im), im.width, nearest=True), 640, 390)
        ink(f, (640, 655), "the camera's view", 28)
        n = int(prog(t, R1(15.9), R1(17.2), 4) * 4) if t >= R1(15.9) else 0
        pts = [(ox + x * sc, oy + y * sc) for x, y in quad]
        if n == 4:
            f.d.line(pts + [pts[0]], fill=(60, 220, 90), width=4)
        for x, y in pts[:n]:
            f.d.ellipse((x - 10, y - 10, x + 10, y + 10), fill=(60, 220, 90), outline=INK, width=2)
        if t >= R1(17.6):
            ink(f, (640, 92), "straighten", 34)
    elif t < R1(22.4) or t < R1(23.1):
        pix = t >= R1(19.3)
        img = IN64 if pix else HERO96
        put(f, card(img, 400, nearest=pix), 640, 380, angle=-1)
        ink(f, (640, 640), "64 × 64 pixels" if pix else "shrink...", 38)
        if t >= R1(22.4):
            put(f, card(_tint(IN64, 0), 230, nearest=True), 230, 380, angle=-4)
            ink(f, (230, 540), "red", 34, RED)
    if t >= R1(23.1):
        for i, (at, name, col, x) in enumerate([(22.4, "red", RED, 230), (23.1, "green", GREEN, 640),
                                                 (23.9, "blue", BLUE, 1050)]):
            if t >= R1(at):
                put(f, card(_tint(IN64, i), 300, nearest=True), x, 360, angle=(-4, 2, 5)[i])
                ink(f, (x, 545), name, 36, col)
        if t >= R1(25.3):
            put(f, label("3 × 64 × 64 = 12,288 numbers", 40, bg=YELLOW), 640, 640, angle=-1)


def _tint(img, ch):
    out = np.zeros_like(img)
    out[..., ch] = img[..., ch]
    return out


def s03_anyone(f):
    t = f.t
    heading(f, "is anyone there?")
    if t < R1(32.5):
        put(f, label("a quick check...\nno neural network at all", 44), 640, 360, angle=-2)
        return
    if t >= R1(33.0):
        put(f, card(HERO96, 240, nearest=True), 190, 330, angle=-2)
        ink(f, (190, 485), "now", 30)
    if t >= R1(33.9):
        ink(f, (350, 330), "−", 70)
        put(f, card(EMPTY96, 240, nearest=True), 510, 330, angle=2)
        ink(f, (510, 485), "empty paper\n(saved earlier)", 26)
    if t >= R1(35.4):
        ink(f, (670, 330), "=", 70)
        diff = HERO96.copy() // 3 + 150
        diff[CHANGED96] = RED
        put(f, card(diff, 240, nearest=True), 830, 330, angle=-1)
        ink(f, (830, 485), "what changed", 30, RED)
        # the meter, 0..100%
        x0, y0, y1 = 1110, 160, 520
        f.d.rectangle((x0 - 30, y0, x0 + 30, y1), fill=PAPER, outline=INK, width=4)
        fill = prog(t, R1(35.6), R1(37.8), 6) * HAND_FRAC
        if fill > 0.02:
            f.d.rectangle((x0 - 26, y1 - (y1 - y0) * fill, x0 + 26, y1 - 4), fill=RED)
        y5 = y1 - (y1 - y0) * config.HAND_MIN_FRACTION
        f.d.line((x0 - 46, y5, x0 + 46, y5), fill=INK, width=4)
        ink(f, (x0 + 80, y5), "5%", 28)
        ink(f, (x0, y0 - 30), f"{fill:.0%}", 32, RED)
    if t >= R1(38.6):
        ink(f, (420, 600), "under 5% changed → nobody there: skip the network", 30)
    if t >= R1(40.3):
        put(f, label(f"{HAND_FRAC:.0%}: a hand! → ask the network", 34, fg=PAPER, bg=GREEN), 640, 665, angle=1)


def s04_answers(f):
    t = f.t
    heading(f, "seven answers")
    if t >= R1(44.8):
        ink(f, (640, 150), "the network picks one of 7 answers", 42)
    times = [46.2, 47.3, 47.5, 47.7, 47.9, 48.1, 50.1]
    for i, (name, at) in enumerate(zip(NAMES, times)):
        if t >= R1(at):
            x = 105 + i * 178
            put(f, card(ANSWERS[name if name == "pinky" else int(name)], 150), x, 370, angle=(-3, 2)[i % 2])
            ink(f, (x, 490), {"0": "0 = fist", "pinky": "pinky"}.get(name, name), 34, RED if name == "pinky" else INK)
    if t >= R1(51.0):
        put(f, label("locks the\nsafe out!", 28, fg=PAPER, bg=RED), 1173, 580, angle=4)


def _strip(img64, rows=(28, 36)):
    g = cv2.cvtColor(img64, cv2.COLOR_RGB2GRAY)[rows[0]:rows[1]].ravel()
    bar = np.repeat(g[None, :], 40, axis=0)
    return np.repeat(bar[..., None], 3, axis=2)


SHIFT = 8


def _shifted(img, px):
    M = np.float32([[1, 0, px], [0, 1, 0]])
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE)


def s05_why(f):
    t = f.t
    heading(f, "why convolution?")
    left, right = 320, 960
    put(f, card(HERO96, 220), left, 230, angle=-2)
    strip_a = Image.fromarray(_strip(IN64)).resize((520, 40), Image.NEAREST)
    put(f, strip_a, left, 400, shadow=False)
    ink(f, (left, 440), "its numbers, in a row", 24)
    if R2(0.7) <= t < R2(7.5):                               # every pixel wired straight to the answers
        rng = random.Random(5)
        for k in range(70):
            a = (left - 260 + rng.random() * 520, 420)
            b = (left - 240 + (k % 7) * 80, 600)
            f.d.line((*a, *b), fill=(90, 70, 60), width=1)
        for k in range(7):
            x = left - 240 + k * 80
            f.d.ellipse((x - 16, 584, x + 16, 616), fill=PAPER, outline=INK, width=3)
            f.d.text((x, 600), NAMES[k][0] if k < 6 else "p", font=font(18, "body"), fill=INK, anchor="mm")
    if t >= R2(3.6):
        sh96 = _shifted(HERO96, SHIFT * 1.5)
        put(f, card(sh96, 220), right, 230, angle=2)
        ink(f, (right, 365), "moved a few pixels →", 24)
        strip_b = Image.fromarray(_strip(_shifted(IN64, SHIFT))).resize((520, 40), Image.NEAREST)
        put(f, strip_b, right, 400, shadow=False)
    if R2(6.2) <= t < R2(7.5):
        ink(f, (640, 400), "≠", 90, RED)
        put(f, label("same hand, totally different numbers", 34, fg=PAPER, bg=RED), 640, 520)
    if t >= R2(8.6):
        for cx, dx in [(left, 0), (right, SHIFT * 1.5)]:
            tx = cx - 110 + (TIP[0] * 1.5 + dx) * 220 / 96
            ty = 230 - 110 + TIP[1] * 1.5 * 220 / 96
            f.d.ellipse((tx - 34, ty - 34, tx + 34, ty + 34), outline=INK, width=7)
            f.d.line((tx + 24, ty + 24, tx + 60, ty + 60), fill=INK, width=12)
        ink(f, (640, 560), "a convolution looks for small patterns...", 36)
    if t >= R2(10.4):
        ink(f, (640, 625), "...wherever they are", 36, GREEN)


# --- scene 6: one filter
IN_SIZE, IN_X, IN_Y = 384, 60, 170                           # the big input picture (6 px per pixel)
FM_X = 836
POS = [(i, j) for i in range(0, 64, 4) for j in range(0, 64, 4)]
XPAD = np.pad(IN64, ((2, 2), (2, 2), (0, 0)), constant_values=128)


def _revealed_map(k):
    shown = np.zeros((64, 64), bool)
    for i, j in POS[:k]:
        shown[i:i + 4, j:j + 4] = True
    img = signed_rgb(Z1[F]).copy()
    img[~shown] = PAPER
    return img


def s06_filter(f):
    t = f.t
    heading(f, "one filter")
    put(f, card(IN64, IN_SIZE, nearest=True), IN_X + IN_SIZE / 2, IN_Y + IN_SIZE / 2, boil=False)
    ink(f, (IN_X + IN_SIZE / 2, IN_Y + IN_SIZE + 40), "the picture", 28)
    fx, fy = 640, 250
    if t >= R2(13.0):
        if t >= R2(17.5):                                    # three colour layers behind it
            for k, col in [(2, BLUE), (1, GREEN)]:
                f.d.rectangle((fx - 75 + k * 10, fy - 75 - k * 10, fx + 75 + k * 10, fy + 75 - k * 10),
                              fill=col, outline=INK, width=3)
        put(f, card(filter_rgb(F), 150, nearest=True), fx, fy, boil=False)
        ink(f, (fx, fy - 112), "a filter", 30)
    if t >= R2(15.9):
        ink(f, (fx, fy + 102), "5 × 5", 30)
    if t >= R2(17.5):
        ink(f, (fx, fy + 138), "× 3 colours = 75 weights" if t >= R2(19.0) else "× 3 colours", 26)
    k = 0
    if t >= R2(21.2):
        p = prog(t, R2(21.2), R2(39.0), 220)
        k = max(1, int(len(POS) * p ** 1.6))
        i, j = POS[min(k, len(POS)) - 1]
        s = IN_SIZE / 64
        x0, y0 = IN_X + (j - 2) * s, IN_Y + (i - 2) * s
        f.d.rectangle((x0, y0, x0 + 5 * s, y0 + 5 * s), outline=(255, 230, 0), width=4)
        f.d.rectangle((x0 - 3, y0 - 3, x0 + 5 * s + 3, y0 + 5 * s + 3), outline=INK, width=2)
        # close-up: the pixels under the window, times the weights, added up
        if t >= R2(24.5):
            put(f, card(XPAD[i:i + 5, j:j + 5], 100, nearest=True), 575, 500, boil=False)
            ink(f, (640, 500), "×", 40)
            put(f, card(filter_rgb(F), 100, nearest=True), 705, 500, boil=False)
            ink(f, (575, 570), "pixels", 22)
            ink(f, (705, 570), "weights", 22)
            ink(f, (640, 615), f"add up = {Z1[F, i, j]:+.1f}", 32, ORANGE if Z1[F, i, j] > 0 else BLUE)
        # the output spot on the feature map
        fs = IN_SIZE / 64
        f.d.rectangle((FM_X + j * fs - 2, IN_Y + i * fs - 2, FM_X + (j + 4) * fs + 2, IN_Y + (i + 4) * fs + 2),
                      outline=INK, width=2)
    fm = _revealed_map(k)
    put(f, card(fm, IN_SIZE, nearest=True), FM_X + IN_SIZE / 2, IN_Y + IN_SIZE / 2, boil=False)
    if t >= R2(29.8):
        ink(f, (640, 680), "big number = \"this looks like my pattern\"", 30, ORANGE)
    if t >= R2(33.7):
        ink(f, (FM_X + IN_SIZE / 2, 125), "skin-meets-paper edges light up", 26, ORANGE)
    if t >= R2(38.3):
        put(f, label("feature map", 34, bg=YELLOW), FM_X + IN_SIZE / 2, IN_Y + IN_SIZE + 40, angle=2)


def s07_sixteen(f):
    t = f.t
    heading(f, "sixteen filters")
    n_f = int(prog(t, R2(41.8), R2(43.6), 16) * 16)
    for k in range(n_f):
        r, c = divmod(k, 4)
        put(f, card(filter_rgb(k), 58, border=4, nearest=True), 90 + c * 74, 190 + r * 74)
    if t >= R2(41.8):
        ink(f, (200, 130), "16 filters", 32)
    if t >= R2(44.4):
        arrow(f, (370, 300), (520, 300))
    n_m = int(prog(t, R2(44.4), R2(45.8), 16) * 16)
    pos = {}
    for k in range(n_m):
        r, c = divmod(k, 4)
        x, y = 640 + c * 140, 160 + r * 138
        pos[k] = (x, y)
        put(f, card(heat(R1M[k], 64), 118, border=5, nearest=True), x, y, angle=(seed(str(k)) % 9) - 4)
    if t >= R2(44.4):
        ink(f, (850, 690), "16 feature maps (this hand)", 28)
    if t >= R2(46.3):
        put(f, label("I never told them\nwhat to look for.\nThey learned it\nin training.", 30), 230, 560, angle=-2)
    if t >= R2(53.8) and F_EDGE in pos:
        x, y = pos[F_EDGE]
        ring(f, x, y, 82, RED)
        put(f, label("edges", 28, fg=PAPER, bg=RED), x, y + 72)
    if t >= R2(55.6) and F_SKIN in pos:
        x, y = pos[F_SKIN]
        ring(f, x, y, 82, GREEN)
        put(f, label("skin", 28, fg=PAPER, bg=GREEN), x, y + 72)


def s08_relu(f):
    t = f.t
    heading(f, "ReLU")
    rows = int(prog(t, R2(59.7), R2(61.0), 8) * 64)
    a = Z1[F].copy()
    a[:rows] = np.maximum(a[:rows], 0)
    put(f, card(signed_rgb(a, float(np.percentile(np.abs(Z1[F]), 99.5))), 400, nearest=True), 330, 380, boil=False)
    if 0 < rows < 64:
        y = 380 - 200 + rows * 400 / 64
        f.d.line((110, y, 550, y), fill=INK, width=5)
    ink(f, (330, 620), "blue = negative,  orange = positive", 26)
    # the ReLU graph
    gx, gy = 900, 330
    f.d.rectangle((gx - 180, gy - 150, gx + 180, gy + 150), fill=PAPER, outline=INK, width=3)
    f.d.line((gx - 160, gy + 60, gx + 160, gy + 60), fill=GREY, width=3)
    f.d.line((gx, gy - 130, gx, gy + 130), fill=GREY, width=3)
    f.d.line((gx - 150, gy + 60, gx, gy + 60), fill=RED, width=7)
    f.d.line((gx, gy + 60, gx + 140, gy - 100), fill=RED, width=7)
    ink(f, (gx, gy - 190), "ReLU", 44)
    if t >= R2(59.7):
        ink(f, (gx, gy + 200), "negative → 0", 40, BLUE)
    if t >= R2(61.6):
        ink(f, (gx, gy + 260), "only places where the pattern was found stay", 26)


# --- scene 9: max pooling
def _pool_block():
    a = R1M[F]
    best, at = -1, (0, 0)
    for i in range(0, 61, 2):
        for j in range(0, 61, 2):
            b = a[i:i + 4, j:j + 4]
            score = b.max() * (b > 0.05 * a.max()).mean()
            if score > best:
                best, at = score, (i, j)
    i, j = at
    return np.round(a[i:i + 4, j:j + 4] / a.max() * 9, 0).astype(int)   # shown as whole numbers 0..9


BLOCK = _pool_block()
QCOL = [RED, BLUE, GREEN, ORANGE]


def s09_pool(f):
    t = f.t
    heading(f, "max pooling")
    gx, gy, c = 110, 170, 72
    n_q = int(prog(t, R3(2.0), R3(5.0), 4) * 4) if t >= R3(2.0) else 0
    n_max = int(prog(t, R3(5.4), R3(7.2), 4) * 4) if t >= R3(5.4) else 0
    for i in range(4):
        for j in range(4):
            x, y = gx + j * c, gy + i * c
            f.d.rectangle((x, y, x + c, y + c), fill=PAPER, outline=GREY, width=2)
            f.d.text((x + c / 2, y + c / 2), str(BLOCK[i, j]), font=font(34, "body"), fill=INK, anchor="mm")
    for q in range(n_q):
        qi, qj = divmod(q, 2)
        x, y = gx + qj * 2 * c, gy + qi * 2 * c
        f.d.rectangle((x + 3, y + 3, x + 2 * c - 3, y + 2 * c - 3), outline=QCOL[q], width=6)
    ox, oy = 520, gy + c
    if t >= R3(5.4):
        arrow(f, (gx + 4 * c + 20, gy + 2 * c), (ox - 20, gy + 2 * c))
        ink(f, ((gx + 4 * c + ox) / 2, gy + 2 * c - 40), "keep the\nbiggest", 26)
    for q in range(4):
        qi, qj = divmod(q, 2)
        x, y = ox + qj * c, oy + qi * c
        f.d.rectangle((x, y, x + c, y + c), fill=PAPER, outline=GREY, width=2)
        if q < n_max:
            sub = BLOCK[qi * 2:qi * 2 + 2, qj * 2:qj * 2 + 2]
            mi, mj = np.unravel_index(np.argmax(sub), sub.shape)
            cx, cy = gx + (qj * 2 + mj) * c + c / 2, gy + (qi * 2 + mi) * c + c / 2
            f.d.ellipse((cx - 28, cy - 28, cx + 28, cy + 28), outline=QCOL[q], width=5)
            f.d.text((x + c / 2, y + c / 2), str(sub.max()), font=font(34, "body"), fill=QCOL[q], anchor="mm")
    if t >= R3(7.5):
        ink(f, (330, 490), "4 × 4  →  2 × 2:  a quarter of the numbers", 30)
        put(f, card(heat(R1M[F], 64), 230, nearest=True), 900, 280, angle=-2)
        ink(f, (900, 420), "64 × 64", 28)
        arrow(f, (1030, 280), (1090, 280))
        put(f, card(heat(P1[F], 32), 115, nearest=True), 1160, 280, angle=3)
        ink(f, (1160, 360), "32 × 32", 28)
    if t >= R3(11.3):
        ink(f, (1000, 520), "strongest signals stay,\nexact position doesn't", 26)
    if t >= R3(15.6):                                        # a "finger" moving one pixel: same answer
        spot = (int((t - R3(15.6)) * 2) % 4) if t >= R3(15.6) else 0
        bx, by, s = 300, 590, 46
        for q in range(4):
            qi, qj = divmod(q, 2)
            v = 9 if q == spot else 1
            f.d.rectangle((bx + qj * s, by + qi * s - s, bx + qj * s + s, by + qi * s), fill=PAPER, outline=GREY, width=2)
            f.d.text((bx + qj * s + s / 2, by + qi * s - s / 2), str(v), font=font(26, "body"),
                     fill=RED if v == 9 else INK, anchor="mm")
        arrow(f, (bx + 2 * s + 15, by), (bx + 2 * s + 70, by))
        f.d.rectangle((bx + 2 * s + 80, by - s / 2, bx + 3 * s + 80, by + s / 2), fill=PAPER, outline=GREY, width=2)
        f.d.text((bx + 2.5 * s + 80, by), "9", font=font(26, "body"), fill=RED, anchor="mm")
        ink(f, (bx + 3 * s + 110, by), "moved by one pixel: same answer", 28, GREEN, anchor="lm")


def _deck(f, maps, x, y, size, n=6):
    order = np.argsort([-m.mean() for m in maps])[:n][::-1]
    for d, k in enumerate(order):
        off = (n - 1 - d) * 7
        put(f, card(heat(maps[k], maps[k].shape[0]), size, border=4, nearest=True), x + off, y - off,
            angle=(seed(f"{x}{k}") % 7) - 3)


def s10_blocks(f):
    t = f.t
    heading(f, "three blocks")
    if t < R3(43.3):
        if t >= R3(21.8):
            n = 3 if t >= R3(24.7) else 1
            for b in range(n):
                x = 640 if n == 1 else (400, 700, 1000)[b]
                parts = ["convolution", "ReLU", "pool"]
                shown = 1 + (t >= R3(23.2)) + (t >= R3(23.6))
                put(f, label("\n".join(parts[:shown]), 26, bg=YELLOW), x, 150, angle=(b - 1) * 2)
        if t >= R3(24.7):
            put(f, card(IN64, 180, nearest=True), 140, 420, angle=-2)
            ink(f, (140, 530), "picture", 26)
        for (at, maps, x, size, what, shape) in [(27.0, P1, 400, 150, "edges", "16 × 32 × 32"),
                                                 (30.1, P2, 700, 115, "finger shapes", "32 × 16 × 16"),
                                                 (34.2, P3, 1000, 84, "whole-hand\nlayouts", "64 × 8 × 8")]:
            if t >= R3(at):
                _deck(f, maps, x, 420, size)
                ink(f, (x, 545), what, 28, RED)
                ink(f, (x, 285), shape, 22)
        for at, txt, x in [(39.5, "64", 140), (40.6, "32", 400), (41.3, "16", 700), (42.1, "8", 1000)]:
            if t >= R3(at):
                put(f, label(txt + " wide", 34, bg=PAPER), x, 640)
        return
    # how much of the picture one number "sees"
    s = 420
    cx, cy = 450, 380
    put(f, card(IN64, s, nearest=True), cx, cy, boil=False)
    hx, hy = HAND_CENTRE
    for at, px, col, txt in [(43.5, 5, YELLOW, "layer 1: 5 pixels"), (44.4, 10, ORANGE, "layer 2: 10 pixels"),
                             (45.2, 24, RED, "layer 3: about 24 pixels")]:
        if t >= R3(at):
            k = s / 64
            x0 = cx - s / 2 + (hx - px / 2) * k
            y0 = cy - s / 2 + (hy - px / 2) * k
            f.d.rectangle((x0, y0, x0 + px * k, y0 + px * k), outline=col, width=6)
            ink(f, (960, 250 + [5, 10, 24].index(px) * 70), txt, 32, col)
    if t >= R3(48.0):
        put(f, label("more than a third of the box", 34, bg=YELLOW), 960, 520, angle=-2)


def s11_flatten(f):
    t = f.t
    heading(f, "flatten + one linear layer")
    rows_gone = int(prog(t, R3(56.0), R3(57.6), 8) * 8)
    if t < R3(58.0):
        for k in range(64):
            r, c = divmod(k, 8)
            if r < rows_gone:
                continue
            x, y = 470 + c * 48, 230 + r * 48
            f.img.paste(Image.fromarray(heat(P3[k], 8, lo=0, hi=float(P3.max()))).resize((42, 42), Image.NEAREST),
                        (int(x), int(y)))
        if t >= R3(50.0):
            ink(f, (640, 640), "64 maps × 8 × 8" + ("  =  4,096 numbers" if t >= R3(53.4) else ""), 34)
    n = int(4096 * rows_gone / 8) if t < R3(58.0) else 4096
    if n:
        strip = heat(FLAT[None, :], 1, lo=0, hi=float(FLAT.max()))
        strip = Image.fromarray(strip).resize((1200, 26), Image.BOX)
        strip = strip.crop((0, 0, int(1200 * n / 4096), 26))
        f.img.paste(strip, (40, 150))
        f.d.rectangle((38, 148, 1242, 178), outline=INK, width=2)
        ink(f, (640, 120), "one long line of 4,096 numbers", 28)
    if t >= R3(57.9):
        n_cls = int(prog(t, R3(57.9), R3(61.5), 7) * 7)
        for i in range(n_cls):
            contrib = NET.fc_w[i] * FLAT
            idx = np.argsort(-np.abs(contrib))[:40]
            cx = 130 + i * 170
            for q in idx:
                col = ORANGE if contrib[q] > 0 else BLUE
                f.d.line((40 + q / 4096 * 1200, 180, cx, 505), fill=col, width=1)
        for i in range(7):
            cx = 130 + i * 170
            if t >= R3(61.2):
                put(f, card(ANSWERS[NAMES[i] if i == 6 else i], 90, border=5), cx, 560, angle=(-2, 2)[i % 2])
                ink(f, (cx, 630), NAMES[i], 26)
            if t >= R3(62.7):
                ink(f, (cx, 672), f"score {SCORES[i]:+.0f}", 24, ORANGE if SCORES[i] > 0 else BLUE)
    if t >= R3(64.1):
        put(f, label("a weighted vote of all 4,096 features", 28, bg=YELLOW), 640, 330, angle=-1)


def s12_softmax(f):
    t = f.t
    heading(f, "softmax")
    p = prog(t, R3(70.0), R3(71.6), 4)
    k = 220 / max(abs(SCORES).max(), 1e-9)
    for i in range(7):
        x = 190 + i * 150
        base = lerp(380, 600, p)
        top = lerp(380 - SCORES[i] * k, 600 - PROBS[i] * 380, p)
        col = ORANGE if (SCORES[i] > 0 if p < 1 else i == 3) else (BLUE if p < 1 else GREY)
        f.d.rectangle((x - 45, min(base, top), x + 45, max(base, top)), fill=col, outline=INK, width=3)
        f.d.line((x - 60, base, x + 60, base), fill=INK, width=3)
        ink(f, (x, 650), NAMES[i], 30)
        if p == 1 and t >= R3(72.0):
            ink(f, (x, top - 30), f"{PROBS[i]:.0%}" if PROBS[i] > 0.005 else "0%", 26)
        elif p == 0:
            ink(f, (x, (380 - SCORES[i] * k) + (-26 if SCORES[i] > 0 else 26)), f"{SCORES[i]:+.0f}", 24)
    ink(f, (640, 95), "7 scores" if p < 1 else "7 probabilities, adding up to 100%", 40)
    if t >= R3(73.4):
        ring(f, 190 + 3 * 150, 420, 110, RED)
        put(f, label(f"3 fingers: {math.floor(PROBS[3] * 10000) / 100:.2f}% sure", 32, fg=PAPER, bg=RED), 1000, 260, angle=3)


# --- scene 13: training
PILE = [(c, ANSWERS[c]) for c in [0, 1, 2, 3, 4, 5, "pinky"]] * 2


def s13_training(f):
    t = f.t
    heading(f, "training")
    n_pile = int(prog(t, R3(79.4), R3(81.4), 14) * 14) if t >= R3(79.4) else 0
    rng = random.Random(11)
    for k in range(n_pile):
        c, im = PILE[k]
        put(f, card(im, 92, border=5), 150 + rng.uniform(-70, 70), 330 + rng.uniform(-130, 160),
            angle=rng.uniform(-20, 20))
    if t >= R3(82.9):
        put(f, label("~2,000 photos,\neach labelled", 26), 150, 640, angle=-2)
    put(f, label("CNN\n53,031 weights", 34, bg=YELLOW), 560, 300, angle=-1, boil=True)
    if t < R3(85.2):
        return
    # learning cycles, faster and faster
    starts, d, s = [], 2.6, R3(85.2)
    while s < R3(101.3):
        starts.append(s)
        s += d
        d = max(0.34, d * 0.78)
    k = max(i for i, st in enumerate(starts) if st <= t)
    lt = t - starts[k]
    losses = [2.1 * math.exp(-i / 3.2) + 0.08 + 0.05 * math.sin(i * 2.3) for i in range(len(starts))]
    truth = PILE[(k * 3) % 7][0]
    guess = truth if k >= 4 else [4, 2, 5, 0][k]
    dur = (starts[k + 1] if k + 1 < len(starts) else R3(101.3)) - starts[k]
    step = lt / dur
    if step < 0.35:
        put(f, card(ANSWERS[truth], 92, border=5), lerp(250, 390, min(1, step / 0.3)), 300)
    else:
        put(f, label(f"guess: {guess}\nanswer: {truth}", 30, fg=PAPER, bg=GREEN if guess == truth else RED),
            930, 230)
        mx, my = 760, 370
        f.d.rectangle((mx, my, mx + 340, my + 40), fill=PAPER, outline=INK, width=3)
        f.d.rectangle((mx + 3, my + 3, mx + 3 + 334 * min(1, losses[k] / 2.2), my + 37), fill=RED)
        ink(f, (mx + 170, my + 70), "surprise (cross-entropy loss)", 24)
    if t >= R3(91.3) and step >= 0.6:
        for a in range(6):
            ax, ay = 470 + a * 36, 410
            up = (a + k) % 2 == 0
            arrow(f, (ax, ay + (12 if up else -12)), (ax, ay + (-12 if up else 12)), GREEN, 4, 10)
    if t >= R3(91.3):
        ink(f, (560, 470), "Adam nudges every weight a tiny bit", 24, GREEN)
    # the loss so far
    gx, gy, gw, gh = 760, 520, 440, 150
    f.d.line((gx, gy, gx, gy + gh, gx + gw, gy + gh), fill=INK, width=3)
    ptsl = [(gx + gw * i / (len(starts) - 1), gy + gh - gh * losses[i] / 2.3) for i in range(k + 1)]
    if len(ptsl) > 1:
        f.d.line(ptsl, fill=RED, width=4)
    ink(f, (gx + gw / 2, gy + gh + 25), "surprise over time", 22)
    if t >= R3(99.5):
        put(f, label("...thousands of times", 30, bg=YELLOW), 560, 600, angle=2)


def _augment(img, rot=0, shift=(0, 0), zoom=1.0, light=1.0, blur=False):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rot, zoom)
    M[:, 2] += shift
    out = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    out = np.clip(out.astype(np.float32) * light, 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(out, (5, 5), 0) if blur else out


def s14_memorise(f):
    t = f.t
    heading(f, "no memorising")
    steps = [(105.8, "turned", dict(rot=22)), (106.3, "shifted", dict(shift=(14, -8))),
             (106.9, "zoomed", dict(zoom=1.2)), (107.4, "re-lit", dict(light=0.65))]
    word, kw = "original", {}
    for at, w_, k in steps:
        if t >= R3(at):
            word, kw = w_, k
    if t >= R3(108.2):
        r = random.Random(f.n // 3)
        kw = dict(rot=r.uniform(-25, 25), shift=(r.uniform(-12, 12), r.uniform(-12, 12)),
                  zoom=r.uniform(0.85, 1.15), light=r.uniform(0.75, 1.25), blur=r.random() < 0.2)
        word = "a new version every time"
    put(f, card(_augment(HERO96, **kw), 300), 330, 340, angle=-2)
    ink(f, (330, 540), word, 34)
    if t >= R3(109.1):
        ink(f, (330, 610), "never exactly the same picture twice", 26)
    if t >= R3(112.9):
        r = random.Random(f.n // 4)
        off = set(r.sample(range(64), 19))                  # 30% switched off
        for k in range(64):
            rr, c = divmod(k, 8)
            x, y = 780 + c * 52, 170 + rr * 52
            if k in off:
                f.d.ellipse((x - 18, y - 18, x + 18, y + 18), fill=(150, 140, 130), outline=INK, width=2)
                f.d.line((x - 10, y - 10, x + 10, y + 10), fill=INK, width=3)
                f.d.line((x - 10, y + 10, x + 10, y - 10), fill=INK, width=3)
            else:
                f.d.ellipse((x - 18, y - 18, x + 18, y + 18), fill=YELLOW, outline=INK, width=2)
        ink(f, (962, 120), "dropout: 30% of features off", 30)
    if t >= R3(118.0):
        ink(f, (962, 600), "no single feature does all the work", 26)


PEOPLE = [("person 1", "1,640 photos", 0), ("person 2", "240 photos", 1), ("person 3", "280 photos", 2)]


def s15_fair(f):
    t = f.t
    heading(f, "a fair test")
    fold = -1
    for i, at in enumerate([122.6, 124.3, 126.1]):
        if t >= R3(at):
            fold = i
    if t >= R3(129.8):
        fold = -1
    for i, (name, n, _) in enumerate(PEOPLE):
        x = 140 + i * 240
        test = i == fold
        y = 560 if test else 300
        for d in range(4):
            c = [0, 2, 3, 5][(d + i) % 4]
            im = cached(("pp", i, c), lambda: _augment(ANSWERS[c], rot=(i - 1) * 25, light=(0.85, 1.0, 1.15)[i]))
            put(f, card(im, 120, border=5), x + d * 6, y - d * 6, angle=(seed(f"{i}{d}") % 11) - 5)
        ink(f, (x, y + 95), f"{name}\n{n}", 22)
    if fold >= 0:
        ink(f, (380, 140), "train on the other people ↑", 28, GREEN)
        put(f, label("never seen: test", 26, fg=PAPER, bg=RED), 140 + fold * 240, 440)
    if t >= R3(129.0):
        n_rows = int(prog(t, R3(129.0), R3(132.0), 7) * 7)
        gx, gy, c = 865, 170, 52
        ink(f, (gx + 3.5 * c, gy - 60), "guess →", 24)
        ink(f, (gx - 50, gy - 20), "true ↓", 22)
        for j in range(7):
            ink(f, (gx + j * c + c / 2, gy - 22), NAMES[j][0] if j < 6 else "p", 22)
        for i in range(n_rows):
            ink(f, (gx - 18, gy + i * c + c / 2), NAMES[i][0] if i < 6 else "p", 22)
            row = CONFUSION[i] / CONFUSION[i].sum()
            for j in range(7):
                base = np.array(GREEN if i == j else RED, np.float32)
                col = tuple(int(v) for v in np.array(PAPER) + row[j] * 1.6 * (base - np.array(PAPER)))
                col = tuple(max(0, min(255, v)) for v in col)
                f.d.rectangle((gx + j * c, gy + i * c, gx + j * c + c, gy + i * c + c), fill=col, outline=INK, width=1)
                f.d.text((gx + j * c + c / 2, gy + i * c + c / 2), str(CONFUSION[i, j]), font=font(16, "body"),
                         fill=INK, anchor="mm")
        if t >= R3(132.7):
            ring(f, gx + 3.5 * c + c / 2, gy + 3.5 * c + c / 2, 70, RED)
            put(f, label("3 and 4 get mixed up", 28, fg=PAPER, bg=RED), gx + 3.5 * c, gy + 7 * c + 50)


def s16_board(f):
    t = f.t
    heading(f, "on the board")
    put(f, prop_laptop(), 250, 360)
    ink(f, (250, 500), "laptop: PyTorch training", 26)
    put(f, prop_board(), 1010, 380, angle=2)
    if R3(136.1) <= t < R3(140.3):
        p = prog(t, R3(136.1), R3(140.0), 18)
        rng = random.Random(4)
        for k in range(14):
            q = (p * 1.6 - k * 0.05)
            if 0 < q < 1:
                x = lerp(330, 900, q)
                y = 300 - math.sin(q * math.pi) * 170 + rng.uniform(-20, 20)
                f.d.rectangle((x - 9, y - 9, x + 9, y + 9), fill=[ORANGE, BLUE, YELLOW][k % 3], outline=INK)
        ink(f, (620, 110), "53,031 weights", 34)
    if t >= R3(140.3):
        put(f, label("PyTorch", 38), 1010, 170, angle=-3)
    if t >= R3(141.1):
        f.d.line((930, 140, 1090, 205), fill=RED, width=9)
    if t >= R3(141.5):
        f.d.line((930, 205, 1090, 140), fill=RED, width=9)
    if t >= R3(144.5):
        ink(f, (1010, 560), "plain numpy", 46, GREEN)
    for at, txt, x in [(147.1, "same convolutions", 260), (148.5, "same pooling", 640), (149.6, "same one linear layer", 1010)]:
        if t >= R3(at):
            put(f, label(txt, 28, bg=YELLOW), x, 650, angle=(seed(txt) % 5) - 2)


def s17_safe(f):
    t = f.t
    if t >= R3(165.0):
        return _end_card(f)
    heading(f, "opening the safe")
    pressed = R3(160.3) <= t < R3(160.9)
    led = t >= R3(160.3)
    open_step = int(prog(t, R3(163.5), R3(164.2), 4) * 4) if t >= R3(163.5) else 0
    if open_step:
        led = (f.n // 3) % 2 == 0                            # the LED flashes when it opens
    put(f, prop_board(led, pressed), 190, 560, angle=-2)
    put(f, prop_lock(open_step), 1120, 560, angle=2)
    if open_step == 4:
        put(f, label("OPEN!", 44, fg=PAPER, bg=GREEN), 1120, 420, angle=-4)
    if t < R3(160.3):                                        # one digit locking in
        demo = 4
        _, probs = NET.predict(cv2.cvtColor(ANSWERS[demo], cv2.COLOR_RGB2BGR))
        conf = float(probs[demo])
        put(f, card(ANSWERS[demo], 240), 420, 290, angle=-2)
        bx, by, bw = 620, 230, 420
        fill = prog(t, R3(154.0), R3(156.0), 6) * conf
        f.d.rectangle((bx, by, bx + bw, by + 44), fill=PAPER, outline=INK, width=3)
        f.d.rectangle((bx + 3, by + 3, bx + 3 + (bw - 6) * fill, by + 41), fill=GREEN if fill >= 0.8 else ORANGE)
        x80 = bx + bw * 0.8
        f.d.line((x80, by - 14, x80, by + 58), fill=RED, width=4)
        ink(f, (x80, by - 34), "80%", 26, RED)
        ink(f, (bx + bw / 2, by + 90), f"network: \"{demo}\", {fill:.0%} sure", 28)
        if t >= R3(158.7):
            clock = prog(t, R3(158.7), R3(159.6), 4)
            cx, cy = 700, 400
            f.d.ellipse((cx - 40, cy - 40, cx + 40, cy + 40), fill=PAPER, outline=INK, width=4)
            if clock > 0:
                f.d.pieslice((cx - 36, cy - 36, cx + 36, cy + 36), -90, -90 + 360 * clock, fill=ORANGE)
            ink(f, (cx + 110, cy), "½ second", 30)
            if clock >= 1:
                check(f, 900, 400, 34)
        return
    for i, (digit, at) in enumerate([(1, 161.5), (4, 161.9), (2, 162.3)]):
        if t >= R3(at):
            x = 470 + i * 200
            put(f, card(ANSWERS[digit], 150), x, 300, angle=(-3, 2, -1)[i])
            ink(f, (x, 410), str(digit), 40)
            if t >= R3(at) + 0.25:
                check(f, x + 62, 222, 24)
    if t >= R3(161.2):
        ink(f, (670, 480), "(an example code)", 22, GREY)


def _end_card(f):
    t = f.t
    for at, txt, y, col in [(166.2, "Filters find the patterns.", 230, YELLOW),
                            (167.5, "Pooling shrinks them.", 340, PAPER),
                            (168.5, "One linear layer makes the call.", 450, YELLOW)]:
        if t >= R3(at):
            put(f, label(txt, 50, bg=col), 640, y, angle=(seed(txt) % 5) - 2)
    if t >= R3(170.6):
        ink(f, (640, 620), "ME193 · Midterm 2 · the finger-count safe", 26)


SCENES = [(0.0, s01_title), (R1(12.35), s02_picture), (R1(28.2), s03_anyone), (R1(41.8), s04_answers),
          (R1(52.2), s05_why), (R2(12.55), s06_filter), (R2(40.4), s07_sixteen), (R2(56.75), s08_relu),
          (R3(-0.3), s09_pool), (R3(20.2), s10_blocks), (R3(49.8), s11_flatten), (R3(67.3), s12_softmax),
          (R3(77.3), s13_training), (R3(102.0), s14_memorise), (R3(120.6), s15_fair), (R3(135.8), s16_board),
          (R3(151.2), s17_safe)]


def render(t):
    f = Frame(t, int(round(t * FPS)))
    fn = [fn for start, fn in SCENES if start <= t + 1e-9][-1]
    fn(f)
    return f.img


# ================================================================== audio + video
def build_voice():
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    args, parts = [ff, "-y", "-v", "error"], []
    for i, (name, a, b) in enumerate(CUTS):
        args += ["-i", str(HERE / name)]
        trim = f"atrim=start={a}" + (f":end={b}" if b is not None else "")
        fade = f",afade=t=out:st={b - a - 0.08}:d=0.08" if b is not None else ""
        parts.append(f"[{i}:a]{trim},asetpts=PTS-STARTPTS,aformat=sample_rates=48000:channel_layouts=mono{fade}[a{i}]")
    graph = ";".join(parts) + ";" + "".join(f"[a{i}]" for i in range(len(CUTS))) + \
        f"concat=n={len(CUTS)}:v=0:a=1,apad=pad_dur={TAIL}[out]"
    args += ["-filter_complex", graph, "-map", "[out]", "-c:a", "aac", "-b:a", "192k", str(VOICE)]
    subprocess.run(args, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stills", nargs="+", type=float, metavar="SECONDS", help="save single frames instead")
    ap.add_argument("--stills-dir", default=str(HERE / "stills"))
    args = ap.parse_args()
    print(f"hero: 3 at {PROBS[3]:.4f}; hand fraction {HAND_FRAC:.2f}; edge filter {F_EDGE}, skin filter {F_SKIN}; "
          f"movie {END:.1f} s")
    if args.stills:
        for s in args.stills:
            p = Path(args.stills_dir) / f"t{s:06.1f}.png"
            p.parent.mkdir(exist_ok=True)
            render(s).save(p)
            print("saved", p)
        return
    build_voice()
    n_frames = int(END * FPS)
    w = imageio_ffmpeg.write_frames(str(OUT), (W, H), fps=FPS, codec="libx264", quality=8, pix_fmt_out="yuv420p",
                                    macro_block_size=16, audio_path=str(VOICE), audio_codec="aac",
                                    output_params=["-shortest"])
    w.send(None)
    for n in range(n_frames):
        w.send(np.ascontiguousarray(np.asarray(render(n / FPS))))
        if n % 240 == 0:
            print(f"{n / FPS:6.1f} / {END:.1f} s", flush=True)
    w.close()
    print("saved", OUT)


if __name__ == "__main__":
    main()
