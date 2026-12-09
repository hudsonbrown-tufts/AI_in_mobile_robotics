"""Movie 1: a 1-minute stop-action movie of how Smart Glasses works (captions, no voice-over).

Everything is drawn as paper cut-outs: each piece has a white paper edge and a drop shadow,
the picture changes "on twos" (6 poses a second, each held for 2 frames at 12 fps) and every
piece shifts a tiny bit between poses, like pieces moved by hand under a camera.
The sounds are the app's real tones (nod beep 1320/1760 Hz, listening tone 660/990 Hz).

    .venv/Scripts/python Final/videos/make_system_movie.py            # -> Final/videos/system_movie.mp4
    .venv/Scripts/python Final/videos/make_system_movie.py --still 26  # one frame at t=26 s -> still.png
"""

import argparse
import math
import os
import random
import subprocess
import sys
import wave
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import imageio_ffmpeg

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 1280, 720
FPS = 12            # frames per second
HOLD = 2            # each pose is held this many frames ("on twos")
POSE_S = HOLD / FPS
DURATION = 60.0
SS = 2              # drawings are made at 2x then shrunk (smooth edges)

FONTS = "C:/Windows/Fonts/"
HAND, BOLD, SEMI, REG, MONO, SYM, BLACK = ("segoeprb.ttf", "segoeuib.ttf", "seguisb.ttf",
                                           "segoeui.ttf", "consolab.ttf", "seguisym.ttf", "seguibl.ttf")

INK = (34, 34, 40)
PAPER = (252, 250, 244)
RED = (210, 45, 45)
BLUE = (40, 110, 200)
GREEN = (40, 150, 90)
PURPLE = (120, 70, 180)
ORANGE = (230, 130, 30)
LED_ON = (120, 205, 255)


@lru_cache(None)
def font(name, size):
    return ImageFont.truetype(FONTS + name, size)


# ---------------------------------------------------------------- drawing helpers
class Pen:
    """ImageDraw with every coordinate multiplied by k (draw at 2x for smooth edges)."""

    def __init__(self, img, k):
        self.d, self.k = ImageDraw.Draw(img), k

    def _p(self, xy):
        flat = []
        for v in xy:
            flat.extend(v if isinstance(v, (tuple, list)) else [v])
        return [v * self.k for v in flat]

    def rrect(self, box, r, fill=None, outline=None, width=0):
        self.d.rounded_rectangle(self._p(box), r * self.k, fill=fill, outline=outline, width=round(width * self.k))

    def rect(self, box, fill=None, outline=None, width=0):
        self.d.rectangle(self._p(box), fill=fill, outline=outline, width=round(width * self.k))

    def ellipse(self, box, fill=None, outline=None, width=0):
        self.d.ellipse(self._p(box), fill=fill, outline=outline, width=round(width * self.k))

    def line(self, pts, fill, width, joint="curve"):
        self.d.line(self._p(pts), fill=fill, width=round(width * self.k), joint=joint)

    def poly(self, pts, fill=None, outline=None, width=0):
        self.d.polygon(self._p(pts), fill=fill, outline=outline, width=round(width * self.k))

    def text(self, xy, s, fname, size, fill, anchor="mm"):
        self.d.text(tuple(self._p(xy)), s, font=font(fname, round(size * self.k)), fill=fill, anchor=anchor)


class Spr:
    """A paper cut-out: the drawing, a white paper edge around it and a soft shadow."""

    def __init__(self, img, border=5):
        pad = border + 14
        big = Image.new("RGBA", (img.width + 2 * pad, img.height + 2 * pad), (0, 0, 0, 0))
        big.alpha_composite(img, (pad, pad))
        a = big.getchannel("A")
        edge = a.filter(ImageFilter.MaxFilter(2 * border + 1)) if border else a
        paper = Image.new("RGBA", big.size, PAPER + (255,))
        paper.putalpha(edge)
        shadow = Image.new("RGBA", big.size, (60, 45, 30, 255))
        shadow.putalpha(edge.point(lambda v: int(v * 0.42)).filter(ImageFilter.GaussianBlur(4)))
        out = Image.new("RGBA", big.size, (0, 0, 0, 0))
        out.alpha_composite(shadow, (5, 6))
        out.alpha_composite(paper)
        out.alpha_composite(big)
        self.img, self.pad, self.w, self.h = out, pad, img.width, img.height


def drawing(w, h, fn, border=5):
    img = Image.new("RGBA", (w * SS, h * SS), (0, 0, 0, 0))
    fn(Pen(img, SS))
    return Spr(img.resize((w, h), Image.LANCZOS), border)


def wrap(text, fname, size, maxw):
    f = font(fname, size)
    lines = []
    for para in text.split("\n"):
        line = ""
        for word in para.split(" "):
            test = (line + " " + word).strip()
            if f.getlength(test) <= maxw or not line:
                line = test
            else:
                lines.append(line)
                line = word
        lines.append(line)
    return "\n".join(lines)


def text_size(text, fname, size, spacing=6):
    d = ImageDraw.Draw(Image.new("L", (1, 1)))
    l, t, r, b = d.multiline_textbbox((0, 0), text, font=font(fname, size), spacing=spacing)
    return r - l, b - t, l, t


@lru_cache(None)
def card(text, size=26, fname=BOLD, fg=INK, bg=(255, 255, 255), pad=14, maxw=None, radius=10,
         band=None, border=5, align="center"):
    """A text card. band = a colour stripe on top (process boxes)."""
    if maxw:
        text = wrap(text, fname, size, maxw)
    tw, th, l, t = text_size(text, fname, size)
    bh = 12 if band else 0
    w, h = tw + 2 * pad, th + 2 * pad + bh
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((0, 0, w - 1, h - 1), radius, fill=bg, outline=(0, 0, 0, 40))
    if band:
        d.rounded_rectangle((0, 0, w - 1, bh + radius), radius, fill=band)
        d.rectangle((0, bh, w - 1, bh + radius), fill=bg)
    d.multiline_text((pad - l, pad + bh - t), text, font=font(fname, size), fill=fg, spacing=6, align=align)
    return Spr(img, border)


@lru_cache(None)
def bubble(text, size=26, maxw=360, tail="left", fg=INK, bg=(255, 255, 255)):
    text = wrap(text, SEMI, size, maxw)
    tw, th, l, t = text_size(text, SEMI, size)
    pad, tl = 18, 26
    w, h = tw + 2 * pad, th + 2 * pad
    img = Image.new("RGBA", (w + 2 * tl, h + tl), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((tl, 0, tl + w, h), 22, fill=bg, outline=(60, 60, 60), width=3)
    if tail == "left":
        pts = [(tl + 24, h - 4), (2, h + tl - 2), (tl + 60, h - 4)]
    elif tail == "right":
        pts = [(tl + w - 24, h - 4), (w + 2 * tl - 2, h + tl - 2), (tl + w - 60, h - 4)]
    else:
        pts = [(tl + w // 2 - 20, h - 4), (tl + w // 2, h + tl - 2), (tl + w // 2 + 20, h - 4)]
    d.polygon(pts, fill=bg, outline=(60, 60, 60), width=3)
    d.line([pts[0], pts[2]], fill=bg, width=5)
    d.multiline_text((tl + pad - l, pad - t), text, font=font(SEMI, size), fill=fg, spacing=6)
    return Spr(img, 4)


# ---------------------------------------------------------------- the cut-out pieces
@lru_cache(None)
def glasses(scale=1.0):
    """Chemistry (safety) goggles: one wide clear lens, a soft frame, vents and an elastic strap."""
    def fn(p):
        frame = (118, 128, 138)
        lens = (214, 234, 246)
        strap = (52, 56, 64)
        p.rect((0, 72, 460, 104), fill=strap)
        p.rrect((26, 24, 434, 156), 62, fill=frame)
        p.rrect((40, 38, 420, 142), 50, fill=lens)
        p.poly([(196, 158), (264, 158), (246, 116), (214, 116)], fill=(0, 0, 0, 0))   # nose notch
        p.line([(196, 158), (214, 116), (246, 116), (264, 158)], frame, 10)
        for x in (92, 140, 320, 368):                                                    # vents
            p.ellipse((x - 9, 20, x + 9, 36), fill=(90, 98, 108))
        for x0 in (90, 290):
            p.line([(x0, 66), (x0 + 40, 112)], (255, 255, 255), 8)
    s = drawing(460, 170, fn)
    if scale != 1.0:
        s.img = s.img.resize((round(s.img.width * scale), round(s.img.height * scale)), Image.LANCZOS)
        s.pad, s.w, s.h = round(s.pad * scale), round(s.w * scale), round(s.h * scale)
    return s


@lru_cache(None)
def tape(w=86, h=30):
    """A strip of masking tape with torn ends."""
    def fn(p):
        pts = [(0, 3), (w, 0), (w - 4, h / 3), (w, 2 * h / 3), (w - 3, h), (2, h), (5, 2 * h / 3), (0, h / 3)]
        p.poly(pts, fill=(236, 226, 190, 235))
    return drawing(w, h, fn, border=0)


@lru_cache(None)
def webcam():
    def fn(p):
        p.rrect((0, 0, 120, 64), 14, fill=(32, 32, 38))
        p.ellipse((38, 10, 82, 54), fill=(80, 80, 92))
        p.ellipse((46, 18, 74, 46), fill=(20, 24, 70))
        p.ellipse((52, 23, 60, 31), fill=(230, 240, 255))
        for i in range(3):
            p.ellipse((96, 18 + 11 * i, 103, 25 + 11 * i), fill=(120, 120, 130))
    return drawing(120, 64, fn)


@lru_cache(None)
def imu_chip():
    def fn(p):
        p.rrect((0, 0, 74, 58), 6, fill=(30, 95, 175))
        p.rect((24, 16, 50, 42), fill=(20, 20, 24))
        for i in range(6):
            p.ellipse((6 + 11 * i, 48, 12 + 11 * i, 54), fill=(230, 190, 80))
    return drawing(74, 58, fn)


MATRIX_X, MATRIX_Y, CELL = 170, 58, 11    # LED matrix position inside the board drawing


@lru_cache(None)
def board():
    def fn(p):
        p.rrect((0, 0, 340, 220), 14, fill=(0, 118, 134))
        for x, y in ((14, 14), (326, 14), (14, 206), (326, 206)):
            p.ellipse((x - 7, y - 7, x + 7, y + 7), fill=(230, 230, 220))
        p.rect((40, 6, 300, 22), fill=(25, 25, 28))
        p.rect((40, 198, 300, 214), fill=(25, 25, 28))
        for i in range(20):
            p.ellipse((46 + 13 * i, 11, 52 + 13 * i, 17), fill=(225, 185, 70))
            p.ellipse((46 + 13 * i, 203, 52 + 13 * i, 209), fill=(225, 185, 70))
        p.rrect((-6, 90, 22, 130), 6, fill=(190, 190, 196))
        p.rect((34, 46, 134, 126), fill=(45, 45, 52))
        p.text((84, 76), "Qualcomm", BOLD, 13, (220, 220, 225))
        p.text((84, 96), "Linux: AI", BOLD, 13, (220, 220, 225))
        p.rect((44, 140, 104, 184), fill=(45, 45, 52))
        p.text((74, 162), "STM32", BOLD, 11, (220, 220, 225))
        mw, mh = 13 * CELL + 10, 8 * CELL + 10
        p.rrect((MATRIX_X - 5, MATRIX_Y - 5, MATRIX_X - 5 + mw, MATRIX_Y - 5 + mh), 4, fill=(18, 30, 36))
        for r in range(8):
            for c in range(13):
                x, y = MATRIX_X + c * CELL + CELL / 2, MATRIX_Y + r * CELL + CELL / 2
                p.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(40, 62, 74))
        p.text((MATRIX_X + mw / 2 - 5, 172), "Arduino UNO Q", BOLD, 15, (235, 245, 245))
    return drawing(340, 220, fn)


PATTERNS = {
    "Hi": [".............",
           ".#..#..#.....",
           ".#..#........",
           ".####..#.....",
           ".#..#..#.....",
           ".#..#..#.....",
           ".#..#..#.....",
           "............."],
    "?": ["....####.....",
          "...#....#....",
          "........#....",
          ".......#.....",
          "......#......",
          "......#......",
          ".............",
          "......#......"],
    "smile": ["....#####....",
              "...#.....#...",
              "..#.#...#.#..",
              "..#.......#..",
              "..#.#...#.#..",
              "..#..###..#..",
              "...#.....#...",
              "....#####...."],
}


def put_board(canvas, cx, cy, key, pattern=None, p=1.0):
    xy = put(canvas, board(), cx, cy, key, rot=False, p=p)
    if xy and pattern and p >= 1.0:
        ox, oy = xy
        d = ImageDraw.Draw(canvas)
        for r, row in enumerate(PATTERNS[pattern]):
            for c, ch in enumerate(row):
                if ch == "#":
                    x, y = ox + MATRIX_X + c * CELL + CELL / 2, oy + MATRIX_Y + r * CELL + CELL / 2
                    d.ellipse((x - 6, y - 6, x + 6, y + 6), fill=(70, 150, 220))
                    d.ellipse((x - 4, y - 4, x + 4, y + 4), fill=LED_ON)


@lru_cache(None)
def phone():
    def fn(p):
        p.rrect((0, 0, 130, 250), 22, fill=(22, 22, 26))
        p.rrect((8, 16, 122, 234), 12, fill=(17, 20, 24))
        p.text((65, 34), "Smart Glasses", BOLD, 12, (235, 235, 240))
        for i, h in enumerate((56, 40, 70)):
            y = 52 + sum((56, 40, 70)[:i]) + 8 * i
            p.rrect((16, y, 114, y + h), 8, fill=(34, 40, 48))
        p.rrect((50, 6, 80, 10), 2, fill=(60, 60, 66))
    return drawing(130, 250, fn)


@lru_cache(None)
def phone_small():
    s = phone()
    out = Spr.__new__(Spr)
    k = 0.72
    out.img = s.img.resize((round(s.img.width * k), round(s.img.height * k)), Image.LANCZOS)
    out.pad, out.w, out.h = round(s.pad * k), round(s.w * k), round(s.h * k)
    return out


@lru_cache(None)
def laptop():
    def fn(p):
        p.rrect((20, 0, 220, 130), 10, fill=(70, 74, 82))
        p.rect((32, 12, 208, 118), fill=(18, 22, 26))
        p.text((40, 30), "mqtt> _", MONO, 16, (90, 230, 120), anchor="lm")
        p.poly([(0, 136), (240, 136), (226, 156), (14, 156)], fill=(150, 154, 162))
        p.rect((0, 130, 240, 138), fill=(120, 124, 132))
    return drawing(240, 156, fn)


@lru_cache(None)
def cloud():
    def fn(p):
        c = (222, 236, 252)
        for box in ((20, 50, 120, 140), (70, 14, 190, 120), (150, 34, 250, 134), (40, 70, 240, 150)):
            p.ellipse(box, fill=c)
        p.text((135, 92), "test.mosquitto.org", BOLD, 17, INK)
        p.text((135, 118), "MQTT broker", REG, 15, (70, 70, 80))
    return drawing(270, 160, fn)


@lru_cache(None)
def polaroid():
    def fn(p):
        p.rect((0, 0, 210, 240), fill=(255, 255, 255))
        p.rect((14, 14, 196, 192), fill=(160, 148, 132))
        p.rect((14, 120, 196, 192), fill=(140, 128, 112))
        p.line([(110, 90), (130, 50), (160, 34), (196, 30)], (40, 40, 44), 4)
        p.ellipse((62, 82, 148, 186), fill=(222, 222, 228), outline=(60, 60, 66), width=3)
        p.line([(105, 84), (105, 128)], (60, 60, 66), 3)
        p.line([(64, 126), (146, 126)], (60, 60, 66), 2)
        p.rrect((100, 96, 110, 116), 4, fill=(50, 50, 56))
        p.text((105, 216), "click!", HAND, 18, (80, 80, 90))
    return drawing(210, 240, fn)


@lru_cache(None)
def stamp():
    def fn(p):
        p.rrect((0, 0, 330, 104), 12, outline=RED, width=8)
        p.text((165, 52), "REFUSED", BLACK, 54, RED)
    return drawing(330, 104, fn, border=0)


# The head in profile, drawn around its neck so it can nod about that point.
HEAD_UNITS = 3.3
HEAD_PIVOT = (50, 88)


@lru_cache(None)
def head():
    k = HEAD_UNITS
    side = 640
    c = side / 2

    def U(pts):
        return [((x - HEAD_PIVOT[0]) * k + c, (y - HEAD_PIVOT[1]) * k + c) for x, y in pts]

    def fn(p):
        skin, hair = (241, 203, 168), (92, 62, 40)
        face = [(30, 104), (32, 82), (22, 64), (20, 42), (27, 22), (44, 9), (63, 8), (76, 15), (83, 28),
                (84, 40), (83, 45), (91, 55), (84, 58), (86, 63), (83, 66), (85, 70), (81, 75), (80, 81),
                (71, 84), (64, 86), (63, 104)]
        p.poly(U(face), fill=skin)
        p.poly(U([(21, 46), (22, 24), (36, 9), (56, 4), (74, 9), (84, 24), (76, 21), (60, 17), (44, 22),
                  (36, 36), (33, 54), (26, 64)]), fill=hair)
        p.ellipse(sum(U([(41, 43), (50, 59)]), ()), fill=(224, 180, 145))
        p.ellipse(sum(U([(76, 42), (79, 45)]), ()), fill=(40, 40, 40))
        tp = (236, 226, 190)
        p.line(U([(21, 47), (73, 42)]), (52, 56, 64), 5.5 * k)                      # goggle strap
        p.poly(U([(66, 31), (89, 29), (94, 53), (66, 56)]), fill=(118, 128, 138))   # goggle, side view
        p.poly(U([(70, 34), (87, 33), (90.5, 50), (70, 52)]), fill=(214, 234, 246))
        p.ellipse(sum(U([(77, 41), (80, 44)]), ()), fill=(40, 40, 40))              # eye behind the lens
        p.line(U([(80, 35), (84, 46)]), (255, 255, 255), 1.2 * k)
        p.rrect(sum(U([(68, 22), (85, 30)]), ()), 8, fill=(32, 32, 38))             # webcam on top
        p.ellipse(sum(U([(81, 23), (85, 29)]), ()), fill=(20, 24, 70))
        p.poly(U([(72, 20), (77, 19.5), (78, 33), (73, 33.5)]), fill=tp)             # tape over the webcam
        p.rect(sum(U([(50, 41), (57, 47)]), ()), fill=(30, 95, 175))                # IMU on the strap
        p.poly(U([(49, 42.5), (58, 41.5), (58.5, 45), (49.5, 46)]), fill=tp)        # tape over the IMU
    img = Image.new("RGBA", (side * SS, side * SS), (0, 0, 0, 0))
    fn(Pen(img, SS))
    return Spr(img.resize((side, side), Image.LANCZOS), 5)


def head_point(cx, cy, ux, uy, ang=0.0):
    """Where a point (in head units) of a head pasted at (cx, cy) ends up on screen."""
    x, y = (ux - HEAD_PIVOT[0]) * HEAD_UNITS, (uy - HEAD_PIVOT[1]) * HEAD_UNITS
    a = math.radians(ang)
    return cx + x * math.cos(a) + y * math.sin(a), cy - x * math.sin(a) + y * math.cos(a)


# ---------------------------------------------------------------- placing pieces
STATE = {"pose": 0, "ticks": set()}


def rng_for(key):
    return random.Random(f"{STATE['pose']}|{key}")


def put(canvas, spr, cx, cy, key, ang=0.0, rot=True, jit=1.3, p=1.0):
    """Paste a cut-out centred at (cx, cy), with hand-placed wobble. p < 1 = still dropping in.
    Returns the top-left of the drawing itself (for drawing on top of it)."""
    if p <= 0:
        return None
    r = rng_for(key)
    dx, dy = r.uniform(-jit, jit), r.uniform(-jit, jit)
    if p < 1:
        dy -= (1 - ease_back(p)) * 140
        ang += (1 - p) * 9
    im = spr.img
    a = ang + (r.uniform(-0.45, 0.45) if rot else 0.0)
    if abs(a) > 0.05:
        im = im.rotate(a, resample=Image.BICUBIC, expand=True)
    x, y = cx - im.width / 2 + dx, cy - im.height / 2 + dy
    comp(canvas, im, x, y)
    return x + (im.width - spr.img.width) / 2 + spr.pad, y + (im.height - spr.img.height) / 2 + spr.pad


def comp(canvas, im, x, y):
    x, y = int(round(x)), int(round(y))
    l, t = max(0, -x), max(0, -y)
    r, b = min(im.width, canvas.width - x), min(im.height, canvas.height - y)
    if r <= l or b <= t:
        return
    if (l, t, r, b) != (0, 0, im.width, im.height):
        im = im.crop((l, t, r, b))
    canvas.alpha_composite(im, (x + l, y + t))


def ease_back(p):
    c1, c3 = 1.70158, 2.70158
    return 1 + c3 * (p - 1) ** 3 + c1 * (p - 1) ** 2


def ap(t, t0, d=0.5):
    """0 -> 1 as a piece is placed (from t0 over d seconds); remembers t0 for the paper 'tick' sound."""
    if t >= t0:
        STATE["ticks"].add(round(t0, 2))
    return max(0.0, min(1.0, (t - t0) / d)) if d > 0 else float(t >= t0)


def arrow(canvas, a, b, prog=1.0, color=INK, width=6, dashed=False):
    if prog <= 0:
        return
    d = ImageDraw.Draw(canvas)
    (x0, y0), (x1, y1) = a, b
    xe, ye = x0 + (x1 - x0) * prog, y0 + (y1 - y0) * prog
    if dashed:
        n = max(1, int(math.hypot(xe - x0, ye - y0) / 22))
        for i in range(n):
            f0, f1 = i / n, (i + 0.55) / n
            d.line([(x0 + (xe - x0) * f0, y0 + (ye - y0) * f0), (x0 + (xe - x0) * f1, y0 + (ye - y0) * f1)],
                   fill=color, width=width)
    else:
        d.line([(x0, y0), (xe, ye)], fill=color, width=width)
    if prog >= 1 and not dashed:
        ang = math.atan2(y1 - y0, x1 - x0)
        s = width * 3
        pts = [(x1, y1), (x1 - s * math.cos(ang - 0.45), y1 - s * math.sin(ang - 0.45)),
               (x1 - s * math.cos(ang + 0.45), y1 - s * math.sin(ang + 0.45))]
        d.polygon(pts, fill=color)


def lerp(a, b, f):
    f = max(0.0, min(1.0, f))
    return a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f


# ---------------------------------------------------------------- background and captions
def make_background():
    rs = np.random.default_rng(7)
    base = np.array([228, 215, 192], float)
    noise = rs.normal(0, 1, (H // 2, W // 2))
    noise = np.array(Image.fromarray(((noise * 40) + 128).clip(0, 255).astype(np.uint8)).resize((W, H), Image.BICUBIC)
                     .filter(ImageFilter.GaussianBlur(1.2)), float) - 128
    fine = rs.normal(0, 6, (H, W))
    img = base[None, None, :] + (noise[..., None] * 0.18) + fine[..., None]
    yy, xx = np.mgrid[0:H, 0:W]
    v = ((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2
    img *= (1 - 0.16 * v)[..., None]
    out = Image.fromarray(img.clip(0, 255).astype(np.uint8)).convert("RGBA")
    d = ImageDraw.Draw(out)
    r = random.Random(3)
    for _ in range(260):                      # paper fibres
        x, y = r.uniform(0, W), r.uniform(0, H)
        a, L = r.uniform(0, math.pi), r.uniform(6, 22)
        d.line([(x, y), (x + L * math.cos(a), y + L * math.sin(a))], fill=(200, 185, 160, 90), width=1)
    return out


CAPTIONS = [
    (0.6, 5.0, "Smart Glasses: help for a blind user, running entirely on an Arduino UNO Q."),
    (5.0, 9.4, "Chemistry goggles with a webcam (it has a microphone) and a motion sensor (IMU) taped on."),
    (9.4, 13.0, "Everything plugs into the UNO Q. Your phone is the speaker, through the board's own website."),
    (13.0, 17.4, "To ask without a word, nod. The IMU sends 50 readings a second to the board."),
    (17.4, 22.0, "A simple rule spots the quick dip of a nod, and the phone beeps so you know it heard you."),
    (22.0, 27.0, "The camera takes a photo. MobileCLIP compares it with 1,291 object names in about 0.6 s."),
    (27.0, 32.0, "Under 55% sure, it says \u201cmaybe\u2026\u201d or \u201cI can't identify it\u201d instead of guessing."),
    (32.0, 36.6, "Or say \u201chey glasses\u201d. A small network trained on 803 synthetic voices hears the wake word."),
    (36.6, 41.0, "Speech-to-text writes down your question, and the on-board LLM turns it into a plan of skills."),
    (41.0, 45.6, "Commands also arrive over MQTT. The LLM writes the plan, and a grammar keeps it valid."),
    (45.6, 51.0, "The glasses run each step, then report back. MQTT always goes first, ahead of voice or a nod."),
    (51.0, 55.6, "Anything outside its skills (safety calls, faces, medicine) is refused, never guessed."),
    (55.6, 60.0, "Four AI models, one 4 GB board, no cloud AI."),
]


@lru_cache(None)
def caption_img(text):
    size = 30
    text = wrap(text, SEMI, size, 1120)
    tw, th, l, t = text_size(text, SEMI, size)
    w, h = tw + 44, th + 26
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((0, 0, w - 1, h - 1), 12, fill=(20, 20, 24, 225))
    d.multiline_text((22 - l, 13 - t), text, font=font(SEMI, size), fill=(255, 255, 255), spacing=6, align="center")
    return img


def draw_caption(canvas, t):
    for t0, t1, text in CAPTIONS:
        if t0 <= t < t1:
            im = caption_img(text)
            comp(canvas, im, (W - im.width) / 2, H - 22 - im.height)


# ---------------------------------------------------------------- the scenes
NODS = (14.2, 18.4)          # nod times in scene 3


def nod_angle(t, nods=NODS):
    a = 0.0
    for c in nods:
        x = t - c
        a += -16 * math.exp(-((x - 0.15) / 0.22) ** 2) + 5 * math.exp(-((x - 0.55) / 0.2) ** 2)
    return a


def nod_signal(x, nods=NODS):
    """A pretend 'pitch speed' trace: small wobble, a sharp dip and bounce at each nod."""
    s = 0.07 * math.sin(7.3 * x) + 0.05 * math.sin(13.1 * x + 1) + 0.04 * math.sin(3.1 * x)
    for c in nods:
        u = x - c
        s += -1.0 * math.exp(-((u - 0.12) / 0.11) ** 2) + 0.6 * math.exp(-((u - 0.42) / 0.13) ** 2)
    return s


def scene_title(c, t):
    put(c, card("Smart Glasses", 96, HAND, fg=INK, pad=26), 640, 270, "title", p=ap(t, 0.2))
    put(c, card("they tell you what is in front of you", 32, SEMI, fg=(70, 70, 80)), 640, 400, "sub", p=ap(t, 1.2))
    put(c, glasses(0.55), 640, 120, "g", ang=4 * math.sin(t * 3), p=ap(t, 2.0))


def scene_hardware(c, t):
    gx, gy = 300, 260
    put(c, glasses(), gx, gy, "glasses", p=ap(t, 5.2))
    put(c, webcam(), gx, gy - 78, "cam", p=ap(t, 6.0))
    put(c, tape(), gx - 52, gy - 70, "tape1", ang=62, p=ap(t, 6.3, 0.3))
    put(c, tape(), gx + 52, gy - 70, "tape2", ang=-58, p=ap(t, 6.5, 0.3))
    put(c, card("webcam + mic", 22), gx + 150, gy - 150, "camlbl", p=ap(t, 6.4, 0.3))
    put(c, imu_chip(), gx - 205, gy - 5, "imu", p=ap(t, 6.8))
    put(c, tape(96, 30), gx - 205, gy - 2, "tape3", ang=8, p=ap(t, 7.1, 0.3))
    put(c, card("IMU (MPU-6050)", 22), gx - 170, gy + 82, "imulbl", p=ap(t, 7.2, 0.3))
    put(c, card("all taped on!", 20, HAND, bg=(255, 248, 210)), gx + 20, gy + 110, "tapelbl", p=ap(t, 7.6, 0.3))
    if t >= 8.2:
        arrow(c, (gx + 232, gy - 10), (655, 320), ap(t, 8.2, 0.6), color=(40, 40, 46), width=7, dashed=True)
    put_board(c, 830, 330, "board", "smile" if t >= 9.0 else None, p=ap(t, 7.6))
    put(c, phone(), 1175, 300, "phone", p=ap(t, 9.4))
    put(c, card("phone = speaker", 22), 1175, 470, "phlbl", p=ap(t, 9.6, 0.3))
    if t >= 10.2:
        d = ImageDraw.Draw(c)
        k = int((t - 10.2) / POSE_S) % 4
        for i in range(k + 1):
            r = 18 + 16 * i
            d.arc((1040 - r, 230 - r, 1040 + r, 230 + r), 200, 340, fill=BLUE, width=5)
        put(c, card("WiFi website", 18, SEMI), 1040, 160, "wifi")


def scene_nod(c, t):
    hx, hy = 250, 430
    ang = nod_angle(t)
    put(c, head(), hx, hy, "head", ang=ang, p=ap(t, 13.1))
    ox, oy = put(c, panel_nod(), 830, 300, "panel", rot=False, p=ap(t, 13.4)) or (None, None)
    if ox is not None and t >= 13.9:
        d = ImageDraw.Draw(c)
        x0, y0, pw, ph = ox + 30, oy + 60, 600, 210
        mid = y0 + ph * 0.45
        thr = mid + 0.55 * 95
        for i in range(0, pw, 18):
            d.line([(x0 + i, thr), (x0 + i + 9, thr)], fill=RED, width=3)
        d.text((x0 + pw - 4, thr + 6), "nod line", font=font(BOLD, 17), fill=RED, anchor="ra")
        span = 7.0
        now = min(t, 20.9) - 13.9
        pts = []
        for i in range(int(now / span * pw)):
            x = 13.9 + i / pw * span
            pts.append((x0 + i, mid - nod_signal(x) * 95))
        if len(pts) > 1:
            d.line(pts, fill=BLUE, width=4, joint="curve")
    for i, c0 in enumerate(NODS):
        if c0 + 0.25 <= t < c0 + 2.6:
            put(c, card("NOD!", 40, BLACK, fg=(255, 255, 255), bg=GREEN), 830, 105, f"nod{i}", p=ap(t, c0 + 0.25, 0.3))
            put(c, card("\u266a beep!", 30, SYM, fg=INK, bg=(255, 240, 150)), hx + 60, hy - 330, f"beep{i}",
                p=ap(t, c0 + 0.3, 0.3))


@lru_cache(None)
def panel_nod():
    def fn(p):
        p.rrect((0, 0, 660, 300), 14, fill=(255, 255, 255))
        p.text((30, 30), "IMU: how fast the head tips forward (50 readings/s)", BOLD, 20, INK, anchor="lm")
        p.line([(30, 60), (30, 280)], (170, 170, 175), 2)
        p.line([(30, 154), (640, 154)], (200, 200, 205), 2)
    return drawing(660, 300, fn)


def scene_identify(c, t):
    hx, hy = 150, 470
    ang = nod_angle(t, (21.6,))
    put(c, head(), hx, hy, "head", ang=ang)
    if 22.3 <= t < 22.5:                                     # camera flash
        flash = Image.new("RGBA", (W, H), (255, 255, 255, 120))
        c.alpha_composite(flash)
    if t >= 22.4:
        pos = lerp((240, 330), (400, 250), (t - 22.4) / 0.8)
        put(c, polaroid(), *pos, "photo", ang=-5)
    put(c, card("MobileCLIP-S0\non the board", 26, BOLD, band=GREEN), 680, 250, "clip", p=ap(t, 23.4))
    arrow(c, (515, 250), (575, 250), ap(t, 23.6, 0.3))
    arrow(c, (790, 250), (850, 250), ap(t, 24.2, 0.3))
    ox, oy = put(c, panel_bars(), 1050, 225, "bars", rot=False, p=ap(t, 24.2)) or (None, None)
    if ox is not None and t >= 24.6:
        d = ImageDraw.Draw(c)
        grow = min(1.0, (t - 24.6) / 1.0)
        rows = [("computer mouse", 0.87), ("remote control", 0.06), ("cell phone", 0.03)]
        for i, (name, v) in enumerate(rows):
            y = oy + 62 + 62 * i
            d.text((ox + 20, y), name, font=font(SEMI, 20), fill=INK, anchor="lm")
            bw = 300 * v * grow
            d.rectangle((ox + 20, y + 14, ox + 20 + bw, y + 32), fill=GREEN if i == 0 else (150, 160, 170))
            d.text((ox + 28 + bw, y + 23), f"{round(v * 100 * grow)}%", font=font(BOLD, 17), fill=INK, anchor="lm")
        xs = ox + 20 + 300 * 0.55
        for yy in range(int(oy + 50), int(oy + 250), 14):
            d.line([(xs, yy), (xs, yy + 7)], fill=RED, width=3)
        d.text((xs, oy + 254), "55% = sure", font=font(BOLD, 16), fill=RED, anchor="mt")
    put(c, phone_small(), 1200, 470, "phone", p=ap(t, 25.4))
    put(c, bubble("It looks like a computer mouse.", 28, 360, tail="right"), 930, 440, "say1", p=ap(t, 26.0, 0.4))
    if t >= 28.0:
        put(c, card("Not sure?   \u201cmaybe a thermos bottle, but I'm not sure\u201d\n"
                    "Junk photo?   \u201csomething I can't identify\u201d", 21, SEMI, fg=(60, 60, 70),
                    bg=(255, 248, 210), align="left"), 600, 540, "notsure", p=ap(t, 28.0))


@lru_cache(None)
def panel_bars():
    def fn(p):
        p.rrect((0, 0, 400, 270), 14, fill=(255, 255, 255))
        p.text((20, 28), "best matches (of 1,291 names)", BOLD, 19, INK, anchor="lm")
    return drawing(400, 270, fn)


def scene_voice(c, t):
    hx, hy = 150, 470
    put(c, head(), hx, hy, "head")
    if 32.3 <= t < 34.3:
        put(c, bubble("Hey glasses\u2026", 30, 300), 330, 160, "hey", p=ap(t, 32.3, 0.3))
    elif t >= 34.4:
        put(c, bubble("\u2026what am I holding?", 30, 300), 330, 160, "q", p=ap(t, 34.4, 0.3))
    put(c, card("wake-word\nnetwork", 26, BOLD, band=BLUE), 540, 330, "wake", p=ap(t, 32.6))
    ox, oy = put(c, panel_score(), 540, 455, "score", rot=False, p=ap(t, 32.8)) or (None, None)
    if ox is not None:
        d = ImageDraw.Draw(c)
        f = min(1.0, max(0.0, (t - 33.0) / 0.9)) * 0.96
        if t > 35.5:
            f = max(0.08, 0.96 - (t - 35.5) * 0.6)
        d.rectangle((ox + 16, oy + 44, ox + 16 + 228 * f, oy + 70), fill=GREEN if f > 0.9 else BLUE)
        xs = ox + 16 + 228 * 0.9
        d.line([(xs, oy + 38), (xs, oy + 76)], fill=RED, width=4)
    if 34.0 <= t < 36.0:
        put(c, card("\u266a listening\u2026", 26, SYM, bg=(255, 240, 150)), 540, 200, "tone", p=ap(t, 34.0, 0.3))
    arrow(c, (645, 330), (720, 330), ap(t, 35.0, 0.3))
    put(c, card("speech-to-text\n(Vosk)", 26, BOLD, band=ORANGE), 830, 330, "vosk", p=ap(t, 35.0))
    put(c, card("\u201cwhat am I holding\u201d", 24, MONO, bg=(255, 248, 210)), 830, 455, "txt", p=ap(t, 35.8))
    arrow(c, (940, 330), (995, 330), ap(t, 36.6, 0.3))
    put(c, card("LLM\nQwen2.5-1.5B", 26, BOLD, band=PURPLE), 1100, 330, "llm", p=ap(t, 36.6))
    put(c, card("1. identify", 22, MONO, bg=(236, 226, 250)), 1100, 440, "s1", p=ap(t, 37.6))
    put(c, card("2. say \u201c{object}\u201d", 22, MONO, bg=(236, 226, 250)), 1100, 500, "s2", p=ap(t, 38.2))


@lru_cache(None)
def panel_score():
    def fn(p):
        p.rrect((0, 0, 260, 90), 12, fill=(255, 255, 255))
        p.text((130, 22), "how sure: \u201chey glasses\u201d?", BOLD, 16, INK)
        p.rect((16, 44, 244, 70), fill=(225, 228, 232))
    return drawing(260, 90, fn)


JSON_LINES = ['{"plan": [',
              '  {"skill": "matrix_text", "text": "Hi"},',
              '  {"skill": "reply", "text": "I am done"}',
              ']}']


def scene_mqtt(c, t):
    lap, cl, bd = (160, 400), (440, 170), (930, 400)
    put(c, laptop(), *lap, "laptop", p=ap(t, 41.1))
    put(c, cloud(), *cl, "cloud", p=ap(t, 41.3))
    put_board(c, *bd, "board", "Hi" if t >= 46.2 else None, p=ap(t, 41.5))
    arrow(c, (lap[0] + 60, lap[1] - 80), (cl[0] - 90, cl[1] + 50), 1.0 if t >= 41.6 else 0, color=(90, 90, 100),
          width=4, dashed=True)
    arrow(c, (cl[0] + 110, cl[1] + 50), (bd[0] - 150, bd[1] - 90), 1.0 if t >= 41.6 else 0, color=(90, 90, 100),
          width=4, dashed=True)
    if t >= 41.6:
        put(c, card("ME193/q/hudson/cmd", 20, MONO, bg=(230, 240, 255)), 600, 330, "topic")
    # the command travels laptop -> broker -> board
    msg = card("write Hi on the matrix and\ntell me when it's done", 20, SEMI, bg=(255, 236, 140), pad=10)
    if 41.8 <= t < 44.0:
        f = (t - 41.8) / 2.0
        pos = lerp(lap, cl, f * 2) if f < 0.5 else lerp(cl, bd, (f - 0.5) * 2)
        put(c, msg, pos[0], pos[1] - 40, "msg", ang=-4)
    # the plan, typed out by the LLM
    xy = put(c, panel_json(), 930, 150, "json", rot=False, p=ap(t, 44.0, 0.3))
    if xy:
        ox, oy = xy
        d = ImageDraw.Draw(c)
        n = int((t - 44.2) * 60)
        y = oy + 46
        for line in JSON_LINES:
            if n <= 0:
                break
            d.text((ox + 18, y), line[:n], font=font(MONO, 19), fill=INK)
            n -= len(line)
            y += 28
    if t >= 46.2:
        put(c, card("\u2714 1. matrix shows Hi", 20, SYM, bg=(220, 245, 225)), 930, 560, "done1", p=ap(t, 46.2, 0.3))
    reply = card("I am done", 22, SEMI, bg=(200, 240, 210), pad=10)
    if 47.0 <= t < 49.2:
        f = (t - 47.0) / 2.0
        pos = lerp(bd, cl, f * 2) if f < 0.5 else lerp(cl, lap, (f - 0.5) * 2)
        put(c, reply, pos[0], pos[1] + 30, "reply", ang=3)
    if t >= 49.2:
        put(c, reply, lap[0], lap[1] - 130, "reply2", p=ap(t, 49.2, 0.3))
        put(c, card("\u2714 2. reply sent", 20, SYM, bg=(220, 245, 225)), 1150, 560, "done2")


@lru_cache(None)
def panel_json():
    def fn(p):
        p.rrect((0, 0, 560, 170), 12, fill=(250, 248, 255))
        p.rrect((0, 0, 560, 34), 12, fill=PURPLE)
        p.rect((0, 20, 560, 34), fill=PURPLE)
        p.text((16, 17), "LLM plan (the grammar only allows real skills)", BOLD, 16, (255, 255, 255), anchor="lm")
    return drawing(560, 170, fn)


def scene_safety(c, t):
    put(c, card("\u201cis it safe to cross the street?\u201d", 34, SEMI, bg=(255, 236, 140)), 640, 150, "ask",
        p=ap(t, 51.2))
    if t >= 52.2:
        p = ap(t, 52.2, 0.17)
        sc_ang = -12
        put(c, stamp(), 760, 265 + (1 - p) * -60, "stamp", ang=sc_ang, jit=0.6 if p >= 1 else 4)
    put(c, bubble("Sorry, I can't judge whether something is safe. Please ask someone near you.", 28, 560,
                  tail="down"), 640, 440, "sorry", p=ap(t, 53.0, 0.4))


def scene_end(c, t):
    put_board(c, 640, 250, "board", "smile", p=ap(t, 55.7))
    tags = [("runs on the board, offline", 300, 110), ("4 AI models", 980, 110),
            ("4 GB of RAM", 300, 380), ("priority: MQTT \u2192 voice \u2192 nod", 980, 380)]
    for i, (s, x, y) in enumerate(tags):
        put(c, card(s, 24, BOLD, bg=(255, 248, 210)), x, y, f"tag{i}", p=ap(t, 56.1 + 0.3 * i, 0.3))
    put(c, card("Smart Glasses \u00b7 ME193 Final Project", 40, HAND), 640, 505, "end", p=ap(t, 57.4))


SCENES = [(0, 5, scene_title), (5, 13, scene_hardware), (13, 22, scene_nod), (22, 32, scene_identify),
          (32, 41, scene_voice), (41, 51, scene_mqtt), (51, 55.6, scene_safety), (55.6, 60.01, scene_end)]


def render(t, bg):
    c = bg.copy()
    for t0, t1, fn in SCENES:
        if t0 <= t < t1:
            fn(c, t)
    draw_caption(c, t)
    f = 1.0 + rng_for("flicker").uniform(-0.025, 0.025)          # light flicker between shots
    arr = np.asarray(c.convert("RGB"), np.float32) * f
    return arr.clip(0, 255).astype(np.uint8)


# ---------------------------------------------------------------- sound
SR = 44100


def tone(freqs, dur, vol=0.25):
    out = []
    for f in freqs:
        n = int(SR * dur)
        x = np.arange(n) / SR
        env = np.minimum(1, np.minimum(x / 0.005, (dur - x) / 0.02))
        out.append(np.sin(2 * np.pi * f * x) * env * vol)
    return np.concatenate(out)


def make_audio(path, ticks):
    a = np.zeros(int(SR * DURATION) + SR)
    rs = np.random.default_rng(1)

    def add(t, s):
        i = int(t * SR)
        a[i:i + len(s)] += s[:len(a) - i]

    for t in sorted(ticks):                          # a soft paper tap whenever a piece is placed
        n = int(0.035 * SR)
        add(t + 0.05, rs.normal(0, 1, n) * np.exp(-np.arange(n) / (0.006 * SR)) * 0.08)
    for c in NODS:                                   # the app's nod beep
        add(c + 0.25, tone((1320, 1760), 0.09))
    add(21.6 + 0.25, tone((1320, 1760), 0.09))
    add(22.3, rs.normal(0, 1, int(0.06 * SR)) * np.exp(-np.arange(int(0.06 * SR)) / (0.01 * SR)) * 0.35)  # click
    add(34.0, tone((660, 990), 0.12))                # the app's listening tone
    n = int(0.25 * SR)                               # the stamp's thump
    x = np.arange(n) / SR
    add(52.4, (np.sin(2 * np.pi * 70 * x) * 0.6 + rs.normal(0, 0.25, n)) * np.exp(-x / 0.05) * 0.5)
    a = (a.clip(-1, 1) * 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(a.tobytes())


# ---------------------------------------------------------------- main
def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--still", type=float, nargs="*", help="only save frames at these times")
    ap_.add_argument("--out", default=os.path.join(HERE, "system_movie.mp4"))
    args = ap_.parse_args()
    bg = make_background()
    if args.still:
        for t in args.still:
            STATE["pose"] = int(t / POSE_S)
            Image.fromarray(render(t, bg)).save(os.path.join(HERE, f"still_{t:05.1f}.png"))
        return
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    tmp_video = args.out + ".video.mp4"
    tmp_audio = args.out + ".wav"
    proc = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", f"{W}x{H}", "-framerate", str(FPS), "-i", "-",
                             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-r", "24", tmp_video],
                            stdin=subprocess.PIPE)
    poses = int(DURATION / POSE_S)
    for i in range(poses):
        STATE["pose"] = i
        frame = render(i * POSE_S, bg).tobytes()
        for _ in range(HOLD):
            proc.stdin.write(frame)
        if i % 30 == 0:
            print(f"  {i * POSE_S:5.1f} s", flush=True)
    proc.stdin.close()
    proc.wait()
    make_audio(tmp_audio, STATE["ticks"])
    subprocess.run([ff, "-y", "-loglevel", "error", "-i", tmp_video, "-i", tmp_audio, "-c:v", "copy",
                    "-c:a", "aac", "-b:a", "128k", "-shortest", args.out], check=True)
    os.remove(tmp_video)
    os.remove(tmp_audio)
    print("wrote", args.out)


if __name__ == "__main__":
    sys.exit(main())
