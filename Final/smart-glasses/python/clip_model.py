"""A CLIP-style "what is this object" model: image -> the closest names in the vocabulary, with a confidence.

The SAME code runs on the laptop (evaluation) and on the board (the identify skill): only numpy,
onnxruntime and Pillow. The board needs vision_model.onnx + vocab.json + text_embeds_<model>.npy.

    m = ClipNamer("mobileclip_s0", model_dir, vocab_path, embeds_path)
    m.top(image_rgb_uint8, k=3) -> [(key, spoken, probability), ...]
Probability = softmax over all vocabulary names of 100 x cosine similarity (CLIP's usual scale).
"""
import json

import numpy as np
import onnxruntime as ort
from PIL import Image

CONFIG = {
    # input size, resample, normalize (mean, std) -- from each model's preprocessor_config.json
    "mobileclip_s0": (256, Image.BILINEAR, None),
    "clip_b32": (224, Image.BICUBIC, ([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711])),
}
SCALE = 100.0


class ClipNamer:
    def __init__(self, name, vision_onnx, vocab_path, embeds_path, threads=4):
        self.name = name
        self.size, self.resample, self.norm = CONFIG[name]
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(vision_onnx), opts, providers=["CPUExecutionProvider"])
        self.vocab = json.loads(open(vocab_path, encoding="utf-8").read())
        self.T = np.load(embeds_path).astype(np.float32)          # (N, 512), normalized

    def preprocess(self, rgb):
        img = Image.fromarray(rgb)
        w, h = img.size
        s = self.size / min(w, h)
        img = img.resize((max(self.size, round(w * s)), max(self.size, round(h * s))), self.resample)
        w, h = img.size
        left, top = (w - self.size) // 2, (h - self.size) // 2
        img = img.crop((left, top, left + self.size, top + self.size))
        x = np.asarray(img, dtype=np.float32) / 255.0
        if self.norm:
            mean, std = self.norm
            x = (x - np.array(mean, dtype=np.float32)) / np.array(std, dtype=np.float32)
        return x.transpose(2, 0, 1)[None]

    def probs(self, rgb):
        e = self.sess.run(None, {"pixel_values": self.preprocess(rgb)})[0][0]
        e = e / np.linalg.norm(e)
        z = SCALE * (self.T @ e)
        z = np.exp(z - z.max())
        return z / z.sum()

    def top(self, rgb, k=3):
        p = self.probs(rgb)
        idx = np.argsort(-p)[:k]
        return [(self.vocab[i]["key"], self.vocab[i]["spoken"], float(p[i])) for i in idx]
