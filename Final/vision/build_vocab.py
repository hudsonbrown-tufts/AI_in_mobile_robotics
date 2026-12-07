"""Build the object vocabulary and its text embeddings for the CLIP-style models (run on the laptop, once).

Vocabulary = the 1203 LVIS categories (lvis_categories.json, from detectron2's list) + extra_vocab.txt
(everyday things LVIS lacks; see that file's note). For each entry:
  spoken  the name the glasses say ("laptop", "computer mouse"): the shortest synonym without "(...)"
  names   up to 3 synonyms used for the text prompts
Each entry's text embedding = the mean of TEMPLATES x names, through the model's text encoder,
normalized. The board only needs vocab.json + text_embeds_<model>.npy (small) and the vision encoder.

    .venv/Scripts/python Final/vision/build_vocab.py
"""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
MODELS = {"mobileclip_s0": HERE / "models" / "mobileclip_s0", "clip_b32": HERE / "models" / "clip_b32"}
TEMPLATES = ["a photo of a {}.", "a close-up photo of a {}.", "a blurry photo of a {}."]


def clean(s):
    return s.replace("_", " ").strip()


def build_vocab():
    lvis = json.loads((HERE / "lvis_categories.json").read_text(encoding="utf-8"))
    vocab, seen = [], set()
    for c in lvis:
        syn = [clean(s) for s in c["synonyms"]]
        plain = [s for s in syn if "(" not in s] or [clean(c["name"]).split(" (")[0]]
        spoken = sorted(plain, key=lambda s: (len(s.split()), len(s)))[0]
        names = list(dict.fromkeys(plain[:3] + ([spoken] if spoken not in plain[:3] else [])))[:3]
        vocab.append({"key": c["name"], "spoken": spoken, "names": names, "source": "lvis"})
        seen.update(s.lower() for s in syn + [clean(c["name"])])
    added = skipped = 0
    for line in (HERE / "extra_vocab.txt").read_text(encoding="utf-8").splitlines():
        w = line.strip()
        if not w or w.startswith("#"):
            continue
        if w.lower() in seen:
            skipped += 1
            continue
        vocab.append({"key": w.replace(" ", "_"), "spoken": w, "names": [w], "source": "extra"})
        seen.add(w.lower())
        added += 1
    print(f"vocabulary: {len(lvis)} LVIS + {added} extra = {len(vocab)} (skipped {skipped} extra words LVIS already has)")
    return vocab


def embed(model_dir, vocab):
    tk = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    sess = ort.InferenceSession(str(model_dir / "onnx" / "text_model.onnx"), providers=["CPUExecutionProvider"])
    out = np.zeros((len(vocab), 512), dtype=np.float32)
    for i, v in enumerate(vocab):
        vecs = []
        for name in v["names"]:
            for t in TEMPLATES:
                # padded to 77 tokens (MobileCLIP's text encoder needs exactly 77). The padding comes after the
                # end-of-text token, where CLIP reads the text, and attention only looks backward, so it changes nothing.
                tok = tk.encode(t.format(name)).ids[:77]
                ids = np.array([tok + [0] * (77 - len(tok))], dtype=np.int64)
                e = sess.run(None, {"input_ids": ids})[0][0]
                vecs.append(e / np.linalg.norm(e))
        m = np.mean(vecs, axis=0)
        out[i] = m / np.linalg.norm(m)
    return out


if __name__ == "__main__":
    vocab = build_vocab()
    (HERE / "vocab.json").write_text(json.dumps(vocab, indent=0), encoding="utf-8")
    for name, d in MODELS.items():
        E = embed(d, vocab)
        np.save(HERE / f"text_embeds_{name}.npy", E.astype(np.float16))
        print(f"{name}: text embeddings {E.shape} saved")
