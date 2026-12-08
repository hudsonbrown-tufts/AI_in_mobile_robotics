"""Speech features for the "hey glasses" wake-word detector (Stage 5.1 v2), shared by training (laptop)
and the live detector (board), so both compute EXACTLY the same numbers.

Uses openWakeWord's two pretrained ONNX models (Apache-2.0, in wake_data/): melspectrogram.onnx
(32 mel bands every 10 ms over 40 ms of audio) and embedding_model.onnx (Google's speech embedding:
76 mel frames = 0.79 s -> 96 numbers). They were trained on many real speakers, which is why a small
classifier on top can work for voices it never heard.

  stream:  every HOP (80 ms) of new audio -> one new 96-number embedding (of the last 0.79 s);
           the detector looks at the last WINDOW (16) embeddings = about 1.3 s of speech.
  batch:   clip_embeddings(audio) gives the same embeddings for a whole clip at once (training).
"""

from collections import deque
from pathlib import Path

import numpy as np
import onnxruntime as ort

RATE = 16000
HOP = 1280                  # 80 ms
MEL_HOP = 160               # 10 ms per mel frame
MEL_WIN = 640               # samples per mel frame
EMB_FRAMES = 76             # mel frames per embedding
NEED = (EMB_FRAMES - 1) * MEL_HOP + MEL_WIN      # 12640 samples (0.79 s) for one embedding
WINDOW = 16                 # embeddings the classifier looks at
DATA = Path(__file__).resolve().parent.parent / "wake_data"


class Featurizer:
    def __init__(self, data_dir=DATA, threads=1):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.mel = ort.InferenceSession(str(Path(data_dir) / "melspectrogram.onnx"), opts, providers=["CPUExecutionProvider"])
        self.emb = ort.InferenceSession(str(Path(data_dir) / "embedding_model.onnx"), opts, providers=["CPUExecutionProvider"])

    def melspec(self, audio):
        """int16 samples -> (frames, 32) mel features (openWakeWord's transform x/10 + 2)."""
        x = np.asarray(audio, dtype=np.float32)[None]
        return np.squeeze(self.mel.run(None, {"input": x})[0]) / 10 + 2

    def embed(self, mel_windows):
        """(n, 76, 32) -> (n, 96)."""
        x = np.asarray(mel_windows, dtype=np.float32)[..., None]
        return self.emb.run(None, {"input_1": x})[0].reshape(len(x), 96)

    def clip_embeddings(self, audio):
        """All embeddings of a clip, exactly as the stream would make them if it started at sample 0."""
        audio = np.asarray(audio)
        if len(audio) < NEED:
            return np.zeros((0, 96), np.float32)
        mel = self.melspec(audio)
        n = (len(audio) - NEED) // HOP + 1
        starts = [k * HOP // MEL_HOP for k in range(n)]                  # 8 mel frames per hop
        return self.embed(np.stack([mel[s:s + EMB_FRAMES] for s in starts]))


class Stream:
    """Live: feed int16 audio of any length; returns the new embeddings (one per 80 ms)."""

    def __init__(self, featurizer):
        self.f = featurizer
        self.buf = np.zeros(0, np.int16)
        self.buf_start = 0                 # absolute sample number of buf[0]
        self.total = 0                     # samples fed so far
        self.next_end = NEED               # embeddings end at samples NEED + k*HOP, as in clip_embeddings
        self.embs = deque(maxlen=WINDOW)

    def feed(self, audio):
        audio = np.asarray(audio, dtype=np.int16)
        self.buf = np.concatenate([self.buf, audio])
        self.total += len(audio)
        out = []
        while self.total >= self.next_end:
            a = self.next_end - NEED - self.buf_start
            e = self.f.embed(self.f.melspec(self.buf[a:a + NEED])[None])[0]
            self.embs.append(e)
            out.append(e)
            self.next_end += HOP
        keep_from = self.next_end - NEED                   # drop audio no future embedding needs
        if keep_from > self.buf_start:
            self.buf = self.buf[keep_from - self.buf_start:]
            self.buf_start = keep_from
        return out

    def window(self):
        return np.stack(self.embs) if len(self.embs) == WINDOW else None
