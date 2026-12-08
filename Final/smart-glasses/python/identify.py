"""The identify skill's model (Stage 4): what object is in front of the glasses, said honestly.

Model: MobileCLIP-S0 (chosen in Stage 4 from 4 candidates on Hudson's 171 test photos:
top-1 87% / top-3 93% vs CLIP ViT-B/32 63% / 80%; SmolVLM-256M took ~65 s per photo on the
board (2 threads), far too slow for a nod). It picks the closest of 1291 everyday object names
(LVIS + extra_vocab.txt) and gives a probability.

How sure it must be (from results/vision_clip_mobileclip_s0.json, threshold sweep):
  >= SURE   (0.55) -> "a computer mouse"              (98 right, 6 wrong of 150 object photos at this level)
  >= MAYBE  (0.30) -> "maybe a computer mouse, but I'm not sure"   (about half right in this band)
  below           -> "something I can't identify"      (20 of 21 junk photos land here or in "maybe")
Dangerous things get " - be careful" added (PLAN section 8).
"""

import time
from pathlib import Path

import cv2

from clip_model import ClipNamer

APP = Path(__file__).resolve().parent.parent
MODEL = APP / "models" / "mobileclip_s0" / "vision_model.onnx"     # downloaded by Final/vision/setup_identify.py
VOCAB = APP / "vision_data" / "vocab.json"
EMBEDS = APP / "vision_data" / "text_embeds_mobileclip_s0.npy"
SURE, MAYBE = 0.55, 0.30
CAREFUL = {"knife", "kitchen knife", "scissors", "razor", "saw", "iron", "stove", "oven", "frying pan", "cooking pot",
           "electric kettle", "kettle", "candle", "lighter", "hammer", "drill", "glass", "broken glass", "screwdriver",
           "needle", "fire extinguisher", "toaster", "toaster oven", "box cutter"}


def with_article(name):
    if name.endswith("s") and not name.endswith("ss"):        # scissors, glasses, keys, headphones
        return name
    return ("an " if name[0] in "aeiou" else "a ") + name


class Identifier:
    def __init__(self, log=print):
        self.log = log
        self.model = None
        self.last = None

    def ready(self):
        return MODEL.exists()

    def load(self):
        if self.model is None:
            if not MODEL.exists():
                raise FileNotFoundError(f"the object model isn't on the board yet ({MODEL.name}): "
                                        "run python Final/vision/setup_identify.py")
            t0 = time.time()
            self.model = ClipNamer("mobileclip_s0", MODEL, VOCAB, EMBEDS, threads=2)   # 2: leave cores for the LLM
            self.log(f"identify: MobileCLIP-S0 loaded in {time.time() - t0:.1f} s")
        return self.model

    def name_it(self, frame_bgr):
        """BGR frame -> (phrase for {object}, details)."""
        m = self.load()
        t0 = time.time()
        top = m.top(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), 3)
        ms = round(1000 * (time.time() - t0))
        key, spoken, p = top[0]
        if p >= SURE:
            phrase = with_article(spoken)
            if spoken in CAREFUL:
                phrase += " - be careful"
        elif p >= MAYBE:
            phrase = f"maybe {with_article(spoken)}, but I'm not sure"
        else:
            phrase = "something I can't identify"
        self.last = {"phrase": phrase, "top3": [[s, round(q, 3)] for _, s, q in top], "ms": ms,
                     "t": time.strftime("%H:%M:%S")}
        return phrase, self.last
