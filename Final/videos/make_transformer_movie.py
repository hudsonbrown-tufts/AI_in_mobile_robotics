"""Movie 2: how a transformer works (stop-action, Hudson's voice-over).

Same paper cut-out engine as Movie 1 (make_system_movie.py). The pictures are timed to the
voice-over: each part of the recording was transcribed with Vosk (word times in
data/voice_words.json, made by transcribe_voice.py), and pieces drop in when Hudson says the
matching word.

The recording has retakes; SECTIONS lists the LAST take of each of the 11 script parts
(times in the original "Voice Recording.m4a").

Real data used: the token split and token IDs come from Qwen2.5's own tokenizer
(data/qwen2.5_tokenizer.json). The next-token percentages in parts 8-9 are an ILLUSTRATION
(marked on screen): the board was off. Put real numbers in NEXT_TOKEN and re-run.

    .venv/Scripts/python Final/videos/make_transformer_movie.py              # -> transformer_movie.mp4
    .venv/Scripts/python Final/videos/make_transformer_movie.py --still 3 7  # frames of parts 3 and 7
"""

import argparse
import json
import math
import os
import random
import subprocess
import sys
import wave
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw

import imageio_ffmpeg

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_system_movie as M                                          # noqa: E402
from make_system_movie import (BLUE, BOLD, GREEN, HAND, INK, MONO, ORANGE, PURPLE, RED, SEMI,  # noqa: E402
                               SYM, W, H, FPS, HOLD, POSE_S, ap, arrow, bubble, card, drawing, font, lerp, put)

VOICE = os.path.join(HERE, "Voice Recording.m4a")
WORDS = os.path.join(HERE, "data", "voice_words.json")

# The last take of each part, as (start, end) chunks in the original recording (seconds).
SECTIONS = {
    1: [(0.8, 12.3)],
    2: [(14.3, 22.8), (25.0, 29.4)],
    3: [(32.0, 38.1), (39.1, 53.6)],
    4: [(56.4, 69.3)],
    5: [(112.5, 116.8), (117.8, 128.6), (129.5, 134.2)],     # 4th take
    6: [(148.5, 161.3)],                                     # 2nd take
    7: [(179.1, 198.3)],                                     # 2nd take
    8: [(225.4, 241.3)],                                     # 2nd take
    9: [(243.7, 256.9), (257.8, 260.2)],
    10: [(263.9, 280.7)],
    11: [(283.8, 295.5), (296.5, 299.2)],
}
TITLES = {2: "Tokens", 3: "Embeddings", 4: "Attention", 5: "Attention: looking back", 6: "Many heads",
          7: "Layers", 8: "The next token", 9: "My safety trick: a grammar", 10: "Size and memory", 11: "Recap"}
LEAD, GAP_SECTION, GAP_CHUNK, PRE, POST, TAIL = 1.6, 0.9, 0.35, 0.2, 0.3, 3.5

# Real, from Qwen2.5's tokenizer
TOKENS = ["what", "is", "in", "front", "of", "me", "?"]
IDS = [12555, 374, 304, 4065, 315, 752, 30]
PLAN_TOKENS = ['{"', 'plan', '":', ' [{"', 'skill', '":', ' "', 'identify', '"},', ' {"', 'skill', '":', ' "', 'say',
               '",', ' "', 'text', '":', ' "{', 'object', '}', '"}', ']}']
PICK_AT = 7                                     # PLAN_TOKENS[7] = "identify" is the token chosen in parts 8-9
# ILLUSTRATION (not measured): the next-token choices after '{"plan": [{"skill": "'
NEXT_TOKEN = [("identify", 0.78, "ok"), ("look", 0.08, "not a skill"), ("say", 0.05, "ok"),
              ("describe", 0.04, "not a skill"), ("Sure", 0.03, "breaks the JSON")]
NEXT_TOKEN_IS_REAL = False


# ---------------------------------------------------------------- timeline (audio <-> picture)
def build_timeline():
    chunks, bounds, t = [], {}, LEAD
    for k in sorted(SECTIONS):
        start = t
        for j, (s, e) in enumerate(SECTIONS[k]):
            if j:
                t += GAP_CHUNK
            chunks.append((k, t, s - PRE, e + POST))
            t += (e + POST) - (s - PRE)
        bounds[k] = (start, t)
        t += GAP_SECTION
    total = t - GAP_SECTION + TAIL
    return chunks, bounds, total


CHUNKS, BOUNDS, TOTAL = build_timeline()
_WORDS = json.load(open(WORDS))
_missing = set()


@lru_cache(None)
def A(sec, word, nth=0):
    """When (in the movie) Hudson says `word` (the nth time) in part `sec`."""
    found = []
    for k, fs, s0, s1 in CHUNKS:
        if k != sec:
            continue
        for w in _WORDS:
            if s0 <= w["start"] <= s1 and w["word"] == word:
                found.append(fs + w["start"] - s0)
    if len(found) > nth:
        return found[nth]
    if (sec, word) not in _missing:
        _missing.add((sec, word))
        print(f"  warning: '{word}' not found in part {sec}; using the middle of the part")
    a, b = BOUNDS[sec]
    return (a + b) / 2


# ---------------------------------------------------------------- pieces
@lru_cache(None)
def tile(text, bg=(255, 255, 255), size=30, w=None):
    f = font(MONO, size)
    tw = f.getlength(text)
    w = w or int(max(tw + 34, 64))
    h = size + 30

    def fn(p):
        p.rrect((0, 0, w, h), 10, fill=bg, outline=(90, 90, 100), width=2)
        p.text((w / 2, h / 2 + 1), text, MONO, size, INK)
    return drawing(w, h, fn)


@lru_cache(None)
def small(text, bg, fg=(255, 255, 255), size=20):
    return card(text, size, BOLD, fg=fg, bg=bg, pad=8, border=3)


def chapter(c, k):
    if k in TITLES:
        s = card(f"{k}. {TITLES[k]}", 22, BOLD, bg=(255, 248, 210), pad=10, border=3)
        put(c, s, 24 + s.img.width / 2, 40, f"chap{k}", jit=0.6)


def token_x(i, n=7, gap=150, cx=640):
    return cx + (i - (n - 1) / 2) * gap


def strip_colors(i, n=10):
    r = random.Random(i * 7 + 3)
    out = []
    for _ in range(n):
        v = r.uniform(-1, 1)                         # orange = positive, blue = negative
        out.append((255, int(255 - 110 * v), int(255 - 190 * v)) if v >= 0 else
                   (int(255 + 190 * v), int(255 + 110 * v), 255))
    return out


def draw_strip(c, x, y, i, prog, cell=30):
    d = ImageDraw.Draw(c)
    cols = strip_colors(i)
    n = int(len(cols) * prog)
    for j in range(n):
        yy = y + j * (cell + 3)
        d.rectangle((x - cell / 2 + 1, yy + 2, x + cell / 2 + 3, yy + cell + 3), fill=(120, 100, 80))
        d.rectangle((x - cell / 2, yy, x + cell / 2, yy + cell), fill=cols[j], outline=(80, 80, 90))
    if prog >= 1:
        d.text((x, y + len(cols) * (cell + 3) + 4), "⋮", font=font(SYM, 26), fill=INK, anchor="mt")


@lru_cache(None)
def dial(angle):
    def fn(p):
        p.ellipse((4, 4, 76, 76), fill=(255, 255, 255), outline=(80, 80, 90), width=3)
        a = math.radians(angle)
        p.line([(40, 40), (40 + 30 * math.cos(a), 40 - 30 * math.sin(a))], RED, 5)
        p.ellipse((35, 35, 45, 45), fill=INK)
    return drawing(80, 80, fn)


def yarn(c, x0, x1, y, width, color=(190, 50, 90), prog=1.0, dashed=False):
    if prog <= 0:
        return
    h = 40 + 0.33 * abs(x1 - x0)
    pts = []
    n = 40
    for j in range(int(n * min(prog, 1)) + 1):
        u = j / n
        x = (1 - u) ** 2 * x0 + 2 * (1 - u) * u * (x0 + x1) / 2 + u ** 2 * x1
        yy = (1 - u) ** 2 * y + 2 * (1 - u) * u * (y - 2 * h) + u ** 2 * y
        pts.append((x, yy))
    d = ImageDraw.Draw(c)
    if dashed:
        for j in range(0, len(pts) - 1, 2):
            d.line(pts[j:j + 2], fill=color, width=width)
    elif len(pts) > 1:
        d.line(pts, fill=color, width=width, joint="curve")


@lru_cache(None)
def flag(colors, unknown_last=True):
    def fn(p):
        w = 300 / len(colors)
        for i, col in enumerate(colors):
            p.rect((i * w, 0, (i + 1) * w, 200), fill=col)
        if unknown_last:
            p.rect((2 * w, 0, 3 * w, 200), fill=(235, 235, 235))
            p.text((2.5 * w, 100), "?", HAND, 70, (120, 120, 130))
        p.rect((0, 0, 300, 200), outline=(70, 70, 80), width=3)
    return drawing(300, 200, fn)


HEAD_COLORS = [(190, 50, 90), (40, 110, 200), (40, 150, 90), (230, 130, 30), (120, 70, 180), (20, 150, 160)]


@lru_cache(None)
def mini_head(i):
    r = random.Random(100 + i)
    col = HEAD_COLORS[i % len(HEAD_COLORS)]

    def fn(p):
        p.rrect((0, 0, 100, 84), 10, fill=(255, 255, 255), outline=(90, 90, 100), width=2)
        xs = [14 + 18 * j for j in range(5)]
        for _ in range(3):
            a, b = sorted(r.sample(range(5), 2))
            x0, x1 = xs[a], xs[b]
            h = 10 + 9 * (b - a)
            pts = []
            for j in range(21):
                u = j / 20
                pts.append(((1 - u) * x0 + u * x1, 66 - 4 * u * (1 - u) * h))
            p.line(pts, col, r.choice([2, 3, 5]))
        for x in xs:
            p.rrect((x - 6, 64, x + 6, 76), 3, fill=(225, 225, 230), outline=(90, 90, 100), width=1)
    return drawing(100, 84, fn)


@lru_cache(None)
def sheet():
    def fn(p):
        p.rrect((0, 0, 320, 16), 3, fill=(255, 255, 255), outline=(120, 120, 130), width=2)
    return drawing(320, 16, fn, border=0)


@lru_cache(None)
def number_card(i):
    r = random.Random(i)
    v = r.gauss(0, 0.6)
    return card(f"{v:+.4f}", 16, MONO, bg=(255, 255, 255), pad=6, border=2)


@lru_cache(None)
def cabinet(open_frac=0.0):
    def fn(p):
        p.rect((40, 0, 240, 260), fill=(150, 156, 166))
        for j in range(3):
            y = 14 + j * 82
            dx = 70 * open_frac if j == 1 else 0
            p.rect((52 - dx, y, 228 - dx, y + 70), fill=(185, 190, 200), outline=(90, 90, 100), width=2)
            p.rrect((115 - dx, y + 28, 165 - dx, y + 40), 4, fill=(80, 80, 90))
        if open_frac > 0:
            for j in range(5):
                p.rect((60 - 70 * open_frac + j * 10, 82 + 10, 66 - 70 * open_frac + j * 10, 82 + 50),
                       fill=(255, 248, 210), outline=(150, 140, 110), width=1)
    return drawing(280, 260, fn)


@lru_cache(None)
def panel(w, h, title=None, sub=None):
    def fn(p):
        p.rrect((0, 0, w, h), 14, fill=(255, 255, 255))
        if title:
            p.text((20, 26), title, BOLD, 19, INK, anchor="lm")
        if sub:
            p.text((w - 16, h - 16), sub, SEMI, 15, (150, 60, 60), anchor="rm")
    return drawing(w, h, fn)


def draw_bars(c, ox, oy, grow, crossed=(), pick=False):
    d = ImageDraw.Draw(c)
    for i, (name, v, ok) in enumerate(NEXT_TOKEN):
        y = oy + 66 + 44 * i
        win = pick and i == 0
        d.text((ox + 24, y), name, font=font(MONO, 22), fill=INK, anchor="lm")
        bw = 360 * v * grow
        d.rectangle((ox + 170, y - 12, ox + 170 + bw, y + 12),
                    fill=GREEN if win else (PURPLE if i == 0 else (150, 160, 170)))
        d.text((ox + 178 + bw, y), f"{round(v * 100 * grow)}%", font=font(BOLD, 18), fill=INK, anchor="lm")
        if name in crossed:
            d.line([(ox + 14, y + 3), (ox + 480, y - 3)], fill=RED, width=7)
            d.text((ox + 490, y), ok, font=font(BOLD, 18), fill=RED, anchor="lm")


# ---------------------------------------------------------------- scenes (t = movie time)
def s1(c, t):
    put(c, card("How a transformer works", 72, HAND, pad=22), 640, 120, "title", p=ap(t, 0.2))
    put(c, card("inside the LLM of my Smart Glasses", 30, SEMI, fg=(70, 70, 80)), 640, 225, "sub", p=ap(t, 0.9))
    put(c, M.glasses(0.72), 290, 430, "gog", p=ap(t, A(1, "glasses")))
    M.put_board(c, 990, 430, "board", "smile", p=ap(t, A(1, "arduino") - 0.3))
    put(c, card("4 GB", 24, BOLD, bg=(255, 248, 210)), 1130, 560, "4gb", p=ap(t, A(1, "gigabyte") - 0.2, 0.3))
    put(c, bubble("what is in front of me?", 32, 400, tail="down"), 640, 420, "q", p=ap(t, A(1, "what"), 0.4))


def s2(c, t):
    chapter(c, 2)
    t_tok = A(2, "tokens")
    if t < t_tok:
        put(c, bubble("what is in front of me?", 34, 500, tail="down"), 640, 300, "q", p=ap(t, BOUNDS[2][0]))
        put(c, card("✂", 60, SYM, bg=(255, 255, 255)), 940, 330, "sc", ang=-20 + 10 * math.sin(t * 9),
            p=ap(t, A(2, "chopped") - 0.2, 0.3))
    for i, s in enumerate(TOKENS):
        put(c, tile(s), token_x(i), 290, f"t{i}", p=ap(t, t_tok + 0.12 * i, 0.4))
    t7 = A(2, "seven")
    if t < t7:
        put(c, card("a whole word:", 20, SEMI, bg=(255, 248, 210)), 330, 430, "wl", p=ap(t, A(2, "whole") - 0.1, 0.3))
        put(c, tile("front", size=24), 330, 490, "wt", p=ap(t, A(2, "whole"), 0.3))
        put(c, card("pieces of a word (“Jumbos”):", 20, SEMI, bg=(255, 248, 210)), 900, 430, "pl",
            p=ap(t, A(2, "pieces") - 0.1, 0.3))
        for j, s in enumerate(["J", "umb", "os"]):
            put(c, tile(s, size=24), 820 + 80 * j, 490, f"p{j}", p=ap(t, A(2, "pieces") + 0.15 * j, 0.3))
        put(c, card("its vocabulary: about 150,000 tokens", 28, BOLD, bg=(230, 240, 255)), 640, 610, "voc",
            p=ap(t, A(2, "hundred")))
    else:
        put(c, card("7 tokens", 30, BOLD, fg=(255, 255, 255), bg=PURPLE), 640, 175, "seven", p=ap(t, t7, 0.3))
        for i, n in enumerate(IDS):
            put(c, card(str(n), 24, MONO, bg=(255, 236, 140), pad=8), token_x(i), 385, f"id{i}",
                p=ap(t, A(2, "number") - 0.6 + 0.1 * i, 0.3))
        if t >= A(2, "number") + 0.4:
            put(c, card("the model only ever sees these numbers (the real IDs in Qwen 2.5)", 22, SEMI,
                        bg=(255, 255, 255)), 640, 480, "ids", p=ap(t, A(2, "number") + 0.4))


MAP_PTS = {"cup": (0.25, 0.36), "mug": (0.31, 0.44), "glass": (0.20, 0.52), "bottle": (0.36, 0.60),
           "yaw": (0.78, 0.30), "pitch": (0.86, 0.42), "roll": (0.74, 0.47)}


def s3(c, t):
    chapter(c, 3)
    t_think, t_model = A(3, "think"), A(3, "model") + 0.8
    if t < t_think:
        for i, s in enumerate(TOKENS):
            put(c, tile(s, size=24), token_x(i), 110, f"t{i}")
            if t >= A(3, "list"):
                draw_strip(c, token_x(i), 150, i, min(1, (t - A(3, "list") - 0.08 * i) / 1.0))
        if t >= A(3, "thousand"):
            txt = "1,536 numbers per token" + (" = an EMBEDDING" if t >= A(3, "embedded") - 0.3 else "")
            put(c, card(txt, 30, BOLD, bg=(230, 240, 255)), 640, 610, "emb" + str(len(txt)), p=ap(t, A(3, "thousand"), 0.3))
    elif t < t_model:
        ox, oy = put(c, panel(820, 400, "a map of meanings (1,536 directions squashed down to 2)"), 640, 330, "map",
                     rot=False, p=ap(t, t_think)) or (None, None)
        if ox is not None:
            d = ImageDraw.Draw(c)
            for gx in range(0, 820, 41):
                d.line([(ox + gx, oy + 50), (ox + gx, oy + 390)], fill=(232, 236, 242), width=1)
            for gy in range(50, 400, 41):
                d.line([(ox + 10, oy + gy), (ox + 810, oy + gy)], fill=(232, 236, 242), width=1)
            show = []
            if t >= A(3, "mug") - 0.2:
                show += ["cup", "mug", "glass", "bottle"]
            if t >= A(3, "mug", 1) - 0.2:
                show += ["yaw", "pitch", "roll"]
            P = {k: (ox + 820 * x, oy + 50 + 340 * y) for k, (x, y) in MAP_PTS.items()}
            if t >= A(3, "together") - 0.3:
                (x0, y0), (x1, y1) = P["cup"], P["mug"]
                d.ellipse((x0 - 40, y0 - 40, x1 + 40, y1 + 40), outline=GREEN, width=4)
                d.text((x0 - 20, y0 - 78), "close", font=font(BOLD, 22), fill=GREEN)
            if t >= A(3, "apart") - 0.2:
                (x0, y0), (x1, y1) = P["mug"], P["yaw"]
                arrow(c, (x0 + 14, y0 - 6), (x1 - 14, y1 + 6), 1, color=RED, width=4, dashed=True)
                d.text(((x0 + x1) / 2, (y0 + y1) / 2 + 12), "far", font=font(BOLD, 22), fill=RED)
            for k in show:
                x, y = P[k]
                d.ellipse((x - 9, y - 9, x + 9, y + 9), fill=BLUE if k in ("yaw", "pitch", "roll") else ORANGE)
                d.text((x + 14, y), k, font=font(SEMI, 22), fill=INK, anchor="lm")
    else:
        t_rot = A(3, "rotating")
        for i, s in enumerate(TOKENS):
            put(c, tile(s, size=26), token_x(i), 210, f"t{i}", p=ap(t, t_model + 0.08 * i, 0.3))
            put(c, card(f"place {i + 1}", 18, SEMI, pad=6, border=2), token_x(i), 280, f"pos{i}",
                p=ap(t, A(3, "sits") + 0.08 * i, 0.3))
            if t >= t_rot - 0.3:
                turn = min(1.0, (t - t_rot + 0.3) / 1.2)
                put(c, dial(round(90 - 28 * i * turn)), token_x(i), 380, f"d{i}")
        put(c, card("each list is turned a little more for each place in the sentence\n"
                    "so the model knows the word order", 24, SEMI, bg=(255, 248, 210)), 640, 540, "rope",
            p=ap(t, A(3, "position") - 0.4))


def s4(c, t):
    chapter(c, 4)
    put(c, card("ATTENTION", 70, HAND, pad=18), 640, 120, "att", p=ap(t, A(4, "attention") - 0.2))
    for i, s in enumerate(TOKENS):
        put(c, tile(s, size=26), token_x(i), 260, f"t{i}", p=ap(t, A(4, "neighbors") - 0.6 + 0.08 * i, 0.3))
    tq, tk, tv = A(4, "query"), A(4, "key", 1), A(4, "value")
    for i in range(7):
        put(c, small("Q", BLUE), token_x(i) - 38, 345, f"q{i}", p=ap(t, tq + 0.06 * i, 0.3))
        put(c, small("K", ORANGE), token_x(i), 345, f"k{i}", p=ap(t, tk + 0.06 * i, 0.3))
        put(c, small("V", GREEN), token_x(i) + 38, 345, f"v{i}", p=ap(t, tv + 0.06 * i, 0.3))
    put(c, card("Q  query:\n“what am I looking for?”", 24, SEMI, bg=(225, 236, 252)), 240, 520, "eq",
        p=ap(t, tq))
    put(c, card("K  key:\n“what do I have?”", 24, SEMI, bg=(253, 236, 215)), 640, 520, "ek", p=ap(t, tk))
    put(c, card("V  value:\n“what will I share?”", 24, SEMI, bg=(222, 244, 230)), 1040, 520, "ev",
        p=ap(t, tv))


WEIGHTS = [0.04, 0.06, 0.32, 0.45, 0.13]   # "of" looking back at what/is/in/front/of (an illustration)


def s5(c, t):
    chapter(c, 5)
    Y = 400
    tc, tw, tm, tp, tb = A(5, "compares"), A(5, "weights"), A(5, "mixes"), A(5, "place"), A(5, "backwards")
    ofx = token_x(4)
    for i, s in enumerate(TOKENS):
        bg = (255, 240, 150) if i == 4 else (255, 255, 255)
        if i == 4 and t >= tm + 0.9:
            bg = (220, 245, 225)
        put(c, tile(s, bg=bg, size=28), token_x(i), Y, f"t{i}")
    put(c, small("Q", BLUE), ofx, Y + 62, "qof")
    for i in range(4):
        put(c, small("K", ORANGE), token_x(i), Y + 62, f"k{i}", p=ap(t, tc + 0.3, 0.3))
    if t >= tc:
        for i in range(5):
            w = 3 if t < tw else max(2, int(WEIGHTS[i] * 40))
            if i == 4:
                continue
            yarn(c, ofx, token_x(i), Y - 34, w, prog=(t - tc) / 0.8)
        if t >= tw:
            d = ImageDraw.Draw(c)
            for i in range(4):
                x = (ofx + token_x(i)) / 2
                h = 40 + 0.33 * abs(ofx - token_x(i))
                y = Y - 34 - h - 26 if i < 4 else Y - 70
                d.text((x, y), f"{round(WEIGHTS[i] * 100)}%", font=font(BOLD, 22), fill=(190, 50, 90), anchor="mm")
            put(c, card("example weights", 16, SEMI, fg=(150, 60, 60), pad=6, border=2), 1110, 120, "exw")
    if tm <= t < tm + 1.0:
        f = (t - tm) / 1.0
        for i in (2, 3):
            put(c, small("V", GREEN), *lerp((token_x(i) + 38, Y + 62), (ofx, Y), f), f"mv{i}")
    if t >= tp - 0.3:
        d = ImageDraw.Draw(c)
        x0, x1 = token_x(2) - 60, ofx + 60
        d.line([(x0, Y + 100), (x0, Y + 112), (x1, Y + 112), (x1, Y + 100)], fill=INK, width=4)
        put(c, card("“in front of” together = a place", 24, BOLD, bg=(222, 244, 230)), (x0 + x1) / 2, Y + 160,
            "place", p=ap(t, tp - 0.3, 0.3))
    if t >= tb - 0.3:
        wx = (ofx + token_x(5)) / 2
        put(c, wall(), wx, Y - 20, "wall", p=ap(t, tb - 0.3, 0.3))
        yarn(c, ofx, token_x(5), Y - 34, 3, color=(170, 170, 175), dashed=True)
        d = ImageDraw.Draw(c)
        d.text((wx + 4, Y - 150), "✘", font=font(SYM, 50), fill=RED, anchor="mm")
        put(c, card("no peeking at words that aren't written yet", 22, SEMI, bg=(255, 230, 225)), 1000, 620,
            "nopeek", p=ap(t, tb, 0.3))


@lru_cache(None)
def wall():
    def fn(p):
        p.rect((0, 0, 26, 200), fill=(170, 120, 100))
        for j in range(0, 200, 25):
            p.line([(0, j), (26, j)], (130, 90, 70), 2)
    return drawing(26, 200, fn)


def s6(c, t):
    chapter(c, 6)
    tf, t12 = A(6, "flag"), A(6, "twelve")
    put(c, card("Class 8: ONE attention head", 30, HAND), 300, 120, "c8", p=ap(t, BOUNDS[6][0]))
    known = t >= tf
    put(c, flag(((0, 140, 70), (255, 255, 255), (206, 43, 55)), not known), 300, 300, "flag" + str(known),
        p=ap(t, BOUNDS[6][0] + 0.5))
    put(c, card("green, white, → next stripe?" if not known else "green, white → red  (Italy)", 22, SEMI,
                bg=(255, 248, 210)), 300, 450, "fl" + str(known), p=ap(t, BOUNDS[6][0] + 0.9, 0.3))
    put(c, card("Qwen: 12 heads in every layer", 30, HAND), 950, 120, "q12", p=ap(t, t12 - 0.3))
    for i in range(12):
        r, col = divmod(i, 4)
        x, y = 770 + 120 * col, 230 + 105 * r
        put(c, mini_head(i), x, y, f"h{i}", p=ap(t, t12 + 0.07 * i, 0.3))
    put(c, card("grammar", 20, BOLD, bg=(255, 240, 150), pad=8), 770, 290, "lg", p=ap(t, A(6, "grammar"), 0.3))
    put(c, card("which skill?", 20, BOLD, bg=(255, 240, 150), pad=8), 1130, 500, "ls", p=ap(t, A(6, "skill") - 0.3, 0.3))


def s7(c, t):
    chapter(c, 7)
    tl, t28 = A(7, "layer"), A(7, "twenty")
    put(c, card("feed-forward\nnetwork", 28, BOLD, band=ORANGE), 420, 300, "ff", p=ap(t, BOUNDS[7][0]))
    if t < t28:
        f = (t - A(7, "passes")) / 1.6
        if f > 0:
            x = 140 + 480 * min(f, 1)
            if not (0.42 < f < 0.6):
                draw_strip(c, x, 160, 3, 1.0, cell=20)
        put(c, card("stores much of what\nthe model learned", 22, SEMI, bg=(255, 248, 210)), 420, 440, "store",
            p=ap(t, A(7, "learn") - 0.4))
    put(c, card("attention + feed-forward = 1 layer", 26, BOLD, bg=(230, 240, 255)), 330, 615, "one",
        p=ap(t, tl - 0.5))
    if t >= t28 - 0.2:
        n = min(28, int((t - t28 + 0.2) / 0.05) + 1)
        for j in range(n):
            put(c, sheet(), 940 + (j % 2) * 3, 590 - 16 * j, f"sh{j}", jit=0.8)
        put(c, card("× 28 layers", 30, BOLD, fg=(255, 255, 255), bg=PURPLE), 1180, 600, "x28",
            p=ap(t, t28 + 0.6, 0.3))
    for word, y, txt in (("spelling", 540, "spelling"), ("grammar", 420, "grammar"), ("meaning", 300, "meaning"),
                         ("identify", 170, "“wants the identify skill!”")):
        ta = A(7, word) - 0.2
        if t >= ta:
            lab = card(txt, 22, BOLD, bg=(255, 248, 210))
            half = lab.img.width / 2 - lab.pad
            put(c, lab, 740 - half, y, "lab" + word, p=ap(t, ta, 0.3))
            arrow(c, (748, y), (778, y), 1, width=4)


def plan_row(c, t, n, y0=120, pick_slot=True):
    """The plan written so far, as token tiles (wrapping); returns the slot position after the last tile."""
    x, y = 70, y0
    pos = None
    for j in range(n + 1):
        if j < n:
            s = tile(PLAN_TOKENS[j].replace(" ", "·"), size=20)
        elif pick_slot:
            s = tile("?", bg=(255, 240, 150), size=20)
        else:
            break
        w = s.img.width - 2 * s.pad
        if x + w > 1220:
            x, y = 70, y + 62
        put(c, s, x + w / 2, y, f"pt{j}", jit=0.8)
        pos = (x + w / 2, y)
        x += w + 8
    return pos


def s8(c, t):
    chapter(c, 8)
    tc, tp, tpick, tev, t3 = A(8, "compared"), A(8, "probabilities"), A(8, "picks"), A(8, "everything"), A(8, "three")
    tpick = max(tpick, tp + 1.2)
    if t < tev:
        slot = plan_row(c, t, PICK_AT, pick_slot=t < tpick + 0.8)
        put(c, card("score every one of the ~150,000 tokens:\nwhich one comes next?", 24, SEMI,
                    bg=(230, 240, 255)), 640, 250, "cmp", p=ap(t, tc - 0.3))
        sub = None if NEXT_TOKEN_IS_REAL else "illustration"
        xy = put(c, panel(620, 300, "the top choices", sub), 640, 480, "bars", rot=False, p=ap(t, tp - 0.4))
        if xy:
            draw_bars(c, *xy, min(1, max(0, (t - tp) / 1.0)), pick=t >= tpick)
        if tpick <= t < tpick + 0.8:
            put(c, tile("identify", bg=(220, 245, 225), size=20), *lerp((640, 420), slot, (t - tpick) / 0.8), "fly")
        elif t >= tpick + 0.8:
            plan_row(c, t, PICK_AT + 1, pick_slot=False)
    else:
        n = min(len(PLAN_TOKENS), PICK_AT + 1 + int((t - tev) / 0.33))      # ~3 tokens a second, like the board
        plan_row(c, t, n, pick_slot=n < len(PLAN_TOKENS))
        put(c, card("add it, run everything again, one token at a time", 26, BOLD, bg=(230, 240, 255)), 640, 380,
            "loop", p=ap(t, tev))
        put(c, card("≈ 3 tokens a second on the UNO Q", 30, BOLD, fg=(255, 255, 255), bg=PURPLE), 640, 520,
            "3tps", p=ap(t, t3 - 0.3))


def s9(c, t):
    chapter(c, 9)
    tg, tx, ti, te = A(9, "grammar"), A(9, "crosses"), A(9, "identify"), A(9, "exist")
    put(c, card("a GRAMMAR only allows tokens that keep a valid plan", 28, BOLD, band=RED), 640, 130, "gr",
        p=ap(t, tg - 0.3))
    crossed = [name for k, (name, v, ok) in enumerate([x for x in NEXT_TOKEN if x[2] != "ok"])
               if t >= tx + 0.5 * k]
    sub = None if NEXT_TOKEN_IS_REAL else "illustration"
    xy = put(c, panel(760, 300, "the top choices", sub), 640, 360, "bars", rot=False, p=ap(t, BOUNDS[9][0]))
    if xy:
        draw_bars(c, *xy, 1.0, crossed=tuple(crossed), pick=t >= ti)
    put(c, card("1. identify", 24, MONO, bg=(236, 226, 250)), 470, 590, "p1", p=ap(t, ti - 0.2, 0.3))
    if t >= ti + 0.4:
        arrow(c, (570, 590), (640, 590), 1, width=5)
    put(c, card("2. say “{object}”", 24, MONO, bg=(236, 226, 250)), 800, 590, "p2", p=ap(t, ti + 0.6, 0.3))
    if t >= te - 0.8:
        put(c, card("no made-up skills", 30, M.BLACK, fg=RED, bg=(255, 255, 255)), 1080, 520, "nomade", ang=-10,
            p=ap(t, te - 0.8, 0.2))


def s10(c, t):
    chapter(c, 10)
    tb, ts, t4, tg, tr, t2 = (A(10, "billion"), A(10, "squeeze"), A(10, "four"), A(10, "gigabyte"),
                              A(10, "boardroom"), A(10, "twice"))
    put(c, card("1.5 billion learned numbers", 28, BOLD, bg=(255, 248, 210)), 340, 110, "bn", p=ap(t, tb - 0.5))
    r = random.Random(5)
    spots = [(r.uniform(140, 540), r.uniform(180, 450), r.uniform(-15, 15)) for _ in range(36)]
    if t < ts + 0.9:
        n = min(36, max(0, int((t - tb + 0.5) / 0.06)))
        for j in range(n):
            x, y, a = spots[j]
            put(c, number_card(j), x, y, f"n{j}", ang=a)
    if ts <= t < ts + 1.2:
        f = min(1, (t - ts) / 0.9)
        put(c, press(), 340, 120 + 230 * f, "press")
    if t >= ts + 0.9:
        put(c, card("4-bit\nnumbers", 26, BOLD, fg=(255, 255, 255), bg=(70, 74, 82)), 340, 360, "box",
            p=ap(t, ts + 0.9, 0.3))
        put(c, card("each squeezed down to 4 bits", 24, SEMI), 340, 470, "4b", p=ap(t, max(t4, ts + 1.0), 0.3))
        put(c, card("≈ 1 GB", 40, BOLD, fg=(255, 255, 255), bg=PURPLE), 340, 570, "1gb", p=ap(t, tg - 0.3, 0.3))
    if t >= tr - 0.6:
        opening = min(1.0, (t - tr + 0.6) / 0.6) if t < t2 - 0.6 else max(0.0, 1 - (t - t2 + 0.6) / 0.5)
        put(c, cabinet(round(opening, 1)), 960, 300, "cab" + str(round(opening, 1)))
        put(c, card("remembered: the keys and values\nof my 688-token instruction prompt", 22, SEMI,
                    bg=(255, 248, 210)), 960, 500, "kv", p=ap(t, tr - 0.3, 0.3))
    if t >= t2 - 0.4:
        put(c, card("✔ read only once", 28, SYM, bg=(220, 245, 225)), 960, 600, "once", p=ap(t, t2 - 0.4, 0.3))


@lru_cache(None)
def press():
    def fn(p):
        p.rect((180, 0, 220, 120), fill=(110, 110, 118))
        p.rrect((0, 110, 400, 150), 6, fill=(140, 144, 152), outline=(80, 80, 90), width=3)
    return drawing(400, 150, fn)


def s11(c, t):
    end = BOUNDS[11][1] + 0.6
    if t >= end:
        put(c, card("How a transformer works", 60, HAND, pad=20), 640, 250, "e1", p=ap(t, end))
        put(c, card("Smart Glasses · ME193 Final Project", 34, BOLD), 640, 370, "e2", p=ap(t, end + 0.3))
        put(c, card("Qwen2.5-1.5B-Instruct (4-bit), running on an Arduino UNO Q", 24, SEMI, fg=(70, 70, 80)),
            640, 460, "e3", p=ap(t, end + 0.6))
        return
    chapter(c, 11)
    steps = [("shop", "1  chop into tokens"), ("numbers", "2  turn into numbers"),
             ("attention", "3  pay attention"), ("predict", "4  predict the next token")]
    cards = [card(txt, 24, BOLD, bg=(255, 255, 255)) for _, txt in steps]
    widths = [s.img.width - 2 * s.pad for s in cards]
    x, edges = (1280 - sum(widths) - 3 * 56) / 2, []
    for wd in widths:
        edges.append((x, x + wd))
        x += wd + 56
    for j, (word, _) in enumerate(steps):
        put(c, cards[j], sum(edges[j]) / 2, 150, f"st{j}", p=ap(t, A(11, word) - 0.2, 0.3))
        if j and t >= A(11, word) - 0.2:
            arrow(c, (edges[j - 1][1] + 6, 150), (edges[j][0] - 6, 150), 1, width=4)
    if t >= A(11, "again") - 0.2:
        d = ImageDraw.Draw(c)
        d.arc((170, 120, 1109, 300), 0, 180, fill=PURPLE, width=5)
        d.polygon([(170, 210), (160, 230), (184, 228)], fill=PURPLE)
        d.text((640, 316), "again and again", font=font(HAND, 26), fill=PURPLE, anchor="mm")
    hx = 220
    put(c, M.head(), hx, 700, "head", p=ap(t, A(11, "glasses") - 0.3))
    tc = A(11, "computer") - 1.2
    put(c, M.polaroid(), 520, 520, "photo", ang=-4, p=ap(t, tc - 0.3))
    put(c, M.phone_small(), 1180, 520, "phone", p=ap(t, tc))
    put(c, bubble("It looks like a computer mouse.", 30, 360, tail="right"), 900, 500, "say", p=ap(t, tc + 0.3, 0.4))


SCENES = {1: s1, 2: s2, 3: s3, 4: s4, 5: s5, 6: s6, 7: s7, 8: s8, 9: s9, 10: s10, 11: s11}


def scene_at(t):
    for k in sorted(SECTIONS, reverse=True):
        if k == 1 or t >= BOUNDS[k][0] - GAP_SECTION / 2:
            return k
    return 1


def render(t, bg):
    c = bg.copy()
    SCENES[scene_at(t)](c, t)
    f = 1.0 + M.rng_for("flicker").uniform(-0.025, 0.025)
    arr = np.asarray(c.convert("RGB"), np.float32) * f
    return arr.clip(0, 255).astype(np.uint8)


# ---------------------------------------------------------------- audio
SR = 48000


def load_voice():
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    raw = subprocess.run([ff, "-loglevel", "error", "-i", VOICE, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32)


def make_audio(path, ticks):
    src = load_voice()
    out = np.zeros(int(SR * TOTAL) + SR, np.float32)
    fade = int(0.03 * SR)
    ramp = np.linspace(0, 1, fade, dtype=np.float32)
    for k, fs, s0, s1 in CHUNKS:
        seg = src[int(s0 * SR):int(s1 * SR)].copy()
        seg[:fade] *= ramp
        seg[-fade:] *= ramp[::-1]
        i = int(fs * SR)
        out[i:i + len(seg)] += seg
    peak = np.abs(out).max() or 1.0
    out *= 0.9 / peak
    rs = np.random.default_rng(1)
    for t in sorted(ticks):                                  # soft paper taps when pieces land
        n = int(0.03 * SR)
        i = int((t + 0.05) * SR)
        out[i:i + n] += (rs.normal(0, 1, n) * np.exp(-np.arange(n) / (0.005 * SR)) * 0.025)[:len(out) - i]
    a = (np.clip(out, -1, 1) * 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(a.tobytes())


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--still", type=int, nargs="*", help="save frames from these parts (1-11)")
    ap_.add_argument("--at", type=float, nargs="*", help="save frames at these movie times (s)")
    ap_.add_argument("--out", default=os.path.join(HERE, "transformer_movie.mp4"))
    args = ap_.parse_args()
    print(f"movie length {TOTAL:.1f} s; parts start at " +
          ", ".join(f"{k}:{BOUNDS[k][0]:.1f}" for k in sorted(BOUNDS)))
    bg = M.make_background()
    if args.at:
        for t in args.at:
            M.STATE["pose"] = int(t / POSE_S)
            Image.fromarray(render(t, bg)).save(os.path.join(HERE, f"still_t{t:06.1f}.png"))
        return
    if args.still:
        for k in args.still:
            a, b = BOUNDS[k]
            for f in (0.35, 0.95):
                t = a + (b - a) * f
                M.STATE["pose"] = int(t / POSE_S)
                Image.fromarray(render(t, bg)).save(os.path.join(HERE, f"still_p{k:02d}_{int(f * 100)}.png"))
        return
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    tmp_video, tmp_audio = args.out + ".video.mp4", args.out + ".wav"
    proc = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", f"{W}x{H}", "-framerate", str(FPS), "-i", "-",
                             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-r", "24", tmp_video],
                            stdin=subprocess.PIPE)
    poses = int(TOTAL / POSE_S)
    for i in range(poses):
        M.STATE["pose"] = i
        frame = render(i * POSE_S, bg).tobytes()
        for _ in range(HOLD):
            proc.stdin.write(frame)
        if i % 120 == 0:
            print(f"  {i * POSE_S:6.1f} s", flush=True)
    proc.stdin.close()
    proc.wait()
    make_audio(tmp_audio, M.STATE["ticks"])
    subprocess.run([ff, "-y", "-loglevel", "error", "-i", tmp_video, "-i", tmp_audio, "-c:v", "copy",
                    "-af", "highpass=f=70,loudnorm=I=-16:TP=-1.5:LRA=11", "-ar", "48000",
                    "-c:a", "aac", "-b:a", "160k", "-shortest", args.out], check=True)
    os.remove(tmp_video)
    os.remove(tmp_audio)
    print("wrote", args.out)


if __name__ == "__main__":
    sys.exit(main())
