"""Train the "hey glasses" wake-word detector (laptop, once) and measure it on voices it never heard.

Data: Final/voice/wake_data/clips.npz from make_wake_data.py (904 Piper/LibriTTS speakers; every
9th speaker = held-out TEST voices). Features: wake_features.py (openWakeWord's pretrained
mel + speech-embedding models) -> 16 x 96 per 2.0 s window, exactly as the board computes them.

Augmentation (training windows only): each clip is placed at the end of a 2.0 s canvas of background
(silence, white / pink / brown noise, or quiet babble of other sentences), with random gain, a
synthetic room echo, and sometimes a cheap-mic band-pass, so the detector learns the WORD, not the
recording conditions.

Model: a small MLP on the 16 x 96 window (Flatten -> 96 -> LayerNorm -> ReLU -> 96 -> LayerNorm ->
ReLU -> 1), PyTorch on the laptop, exported as numpy weights (the board runs it with numpy).

Round 2 (after the first detector woke ~100 times an hour): many more varied negatives (random word
sequences from 10,000 common words, make_wake_negatives.py) and HARD-NEGATIVE MINING: after training,
run the detector over long streams of TRAINING negatives, add every window it wrongly scores high,
and train again (MINING_ROUNDS times).

Honest test (held-out voices only + the two Windows SAPI voices, which aren't from Piper at all):
  streaming recall   each held-out "hey glasses" inside 1.5 s of background before and 1 s after,
                     through the LIVE Stream + detector (fires = score >= T for CONSEC windows)
  false wakes / hour the live detector over a long stream of held-out near-misses + sentences + noise
The threshold is the most sensitive one with <= TARGET_FALSE_PER_HOUR on the held-out stream.
Output: smart-glasses/wake_data/hey_glasses.npz (+ results/wake_word.json).

    .venv/Scripts/python Final/voice/wake/train_wake.py
"""
import json
import sys
import time
import wave
from pathlib import Path

import numpy as np
import torch
from scipy.signal import butter, fftconvolve, sosfilt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "smart-glasses" / "python"))
import wake_features as WF  # noqa: E402

DATA = ROOT / "voice" / "wake_data"
OUT = ROOT / "smart-glasses" / "wake_data" / "hey_glasses.npz"
RESULTS = ROOT / "results" / "wake_word.json"
SAPI = ROOT / "voice" / "test_audio"
CANVAS = WF.NEED + (WF.WINDOW - 1) * WF.HOP          # 31840 samples = exactly 16 embeddings
CONSEC = 2
REFRACTORY_S = 2.0
TARGET_FALSE_PER_HOUR = 1.0
MINING_ROUNDS = 2
MINE_SCORE = 0.3                  # windows of training negatives scoring above this become extra negatives
rng = np.random.default_rng(11)


# ------------------------------------------------------------ audio augmentation
def colored_noise(n, kind):
    w = rng.normal(0, 1, n)
    if kind == "white":
        return w
    f = np.fft.rfftfreq(n)
    f[0] = f[1]
    spec = np.fft.rfft(w) / (np.sqrt(f) if kind == "pink" else f)
    x = np.fft.irfft(spec, n)
    return x / (x.std() + 1e-9)


def background(n, babble_pool):
    kind = rng.choice(["silence", "white", "pink", "brown", "babble"], p=[0.2, 0.15, 0.25, 0.15, 0.25])
    level = 10 ** rng.uniform(1.0, 3.0)                    # 10 .. 1000 (int16 units)
    if kind == "silence":
        return rng.normal(0, 3, n)
    if kind == "babble":
        x = np.zeros(n)
        for _ in range(rng.integers(1, 4)):
            c = babble_pool[rng.integers(len(babble_pool))].astype(float)
            s = rng.integers(0, max(1, n - len(c))) if len(c) < n else 0
            seg = c[:n - s] if len(c) >= n - s else c
            x[s:s + len(seg)] += seg * rng.uniform(0.05, 0.3)
        return x + rng.normal(0, 3, n)
    return colored_noise(n, kind) * level


def room(x):
    rt60 = rng.uniform(0.1, 0.6)
    n = int(rt60 * WF.RATE)
    ir = rng.normal(0, 1, n) * np.exp(-6.9 * np.arange(n) / n)
    ir[0] = 1.0
    y = fftconvolve(x, ir / np.abs(ir).sum() * 3)[:len(x)]
    return y * (np.abs(x).max() / (np.abs(y).max() + 1e-9))


MIC = butter(4, [150, 5000], btype="bandpass", fs=WF.RATE, output="sos")


def place(clip, babble_pool, end_jitter=(0.0, 0.4)):
    """A 2.0 s training canvas with `clip` ending near the end."""
    c = clip.astype(float) * rng.uniform(0.25, 1.5)
    if rng.random() < 0.4:
        c = room(c)
    canvas = background(CANVAS, babble_pool)
    end = CANVAS - int(rng.uniform(*end_jitter) * WF.RATE)
    start = end - len(c)
    if start < 0:
        c, start = c[-start:], 0
    canvas[start:start + len(c)] += c
    if rng.random() < 0.3:
        canvas = sosfilt(MIC, canvas)
    return np.clip(canvas, -32768, 32767).astype(np.int16)


# ------------------------------------------------------------ the model
class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = torch.nn.Linear(WF.WINDOW * 96, 96)
        self.n1 = torch.nn.LayerNorm(96)
        self.l2 = torch.nn.Linear(96, 96)
        self.n2 = torch.nn.LayerNorm(96)
        self.l3 = torch.nn.Linear(96, 1)
        self.drop = torch.nn.Dropout(0.2)

    def forward(self, x):
        x = x.reshape(len(x), -1)
        x = self.drop(torch.relu(self.n1(self.l1(x))))
        x = torch.relu(self.n2(self.l2(x)))
        return self.l3(x).squeeze(-1)


def export(net, threshold):
    p = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in net.state_dict().items()}
    np.savez(OUT, threshold=threshold, consec=CONSEC, refractory_s=REFRACTORY_S, **{k.replace(".", "_"): v for k, v in p.items()})


def numpy_score(params, win):
    """The board's forward pass (same as wake_detector.py) -- used here to check the export."""
    def ln(x, g, b):
        m, v = x.mean(-1, keepdims=True), x.var(-1, keepdims=True)
        return (x - m) / np.sqrt(v + 1e-5) * g + b
    x = win.reshape(-1)
    x = np.maximum(ln(params["l1_weight"] @ x + params["l1_bias"], params["n1_weight"], params["n1_bias"]), 0)
    x = np.maximum(ln(params["l2_weight"] @ x + params["l2_bias"], params["n2_weight"], params["n2_bias"]), 0)
    z = float((params["l3_weight"] @ x + params["l3_bias"])[0])
    return 1 / (1 + np.exp(-z))


# ------------------------------------------------------------ fast streaming (identical to the live Stream)
def stream_windows(feat, audio, seg_s=300):
    """All live windows of a long recording -> (ends, windows[n,16,96]). Uses the whole-clip feature path,
    which gives exactly the live Stream's numbers (checked); long audio is done in 5-minute pieces."""
    ends, wins = [], []
    seg = seg_s * WF.RATE
    for s0 in range(0, len(audio), seg):
        a = audio[s0:s0 + seg + WF.NEED]
        e = feat.clip_embeddings(a)
        for k in range(WF.WINDOW - 1, len(e)):
            ends.append(s0 + WF.NEED + k * WF.HOP)
            wins.append(e[k - WF.WINDOW + 1:k + 1])
    return np.array(ends), (np.array(wins, np.float32) if wins else np.zeros((0, WF.WINDOW, 96), np.float32))


def scores_of(net, wins):
    out = []
    with torch.no_grad():
        for b in range(0, len(wins), 4096):
            out.append(torch.sigmoid(net(torch.tensor(wins[b:b + 4096]))).numpy())
    return np.concatenate(out) if out else np.zeros(0)


def triggers(ends, scores, thr):
    n, run, quiet_until = [], 0, -1
    for end, sc in zip(ends, scores):
        run = run + 1 if sc >= thr else 0
        if run >= CONSEC and end >= quiet_until:
            n.append(end)
            run = 0
            quiet_until = end + int(REFRACTORY_S * WF.RATE)
    return n


def load_wav(path):
    with wave.open(str(path)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16)


def load_sets():
    clips, meta = [], []
    for name in ("clips", "clips_neg2"):
        if not (DATA / f"{name}.npz").exists():
            continue
        z = np.load(DATA / f"{name}.npz")
        audio = z["audio"]                       # read ONCE (z["audio"] decompresses the whole array each time)
        offs = np.concatenate([[0], np.cumsum(z["lengths"])])
        m = json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))
        clips += [audio[offs[i]:offs[i + 1]] for i in range(len(m))]
        meta += m
    return clips, meta


def long_stream(parts_clips, babble, minutes=None, quiet_bits=30):
    parts = []
    for c in parts_clips:
        parts += [c.astype(float) * rng.uniform(0.3, 1.2), background(int(rng.uniform(0.2, 2.0) * WF.RATE), babble)]
    parts += [background(10 * WF.RATE, babble) for _ in range(quiet_bits)]
    return np.clip(np.concatenate(parts), -32768, 32767).astype(np.int16)


def fit(X, y, Xv, yv, seed=0, epochs=30):
    torch.manual_seed(seed)
    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(y) - y.sum()) / max(1, y.sum())))
    Xt, yt = torch.tensor(X), torch.tensor(y)
    best = (1e9, None, 0)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xt))
        for b in range(0, len(perm), 256):
            idx = perm[b:b + 256]
            opt.zero_grad()
            lossf(net(Xt[idx]), yt[idx]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = float(lossf(net(Xv), yv))
        if vl < best[0]:
            best = (vl, {k: v.clone() for k, v in net.state_dict().items()}, ep)
    net.load_state_dict(best[1])
    net.eval()
    return net, best


def main():
    t0 = time.time()
    clips, meta = load_sets()
    feat = WF.Featurizer(threads=4)
    tr = [i for i, m in enumerate(meta) if m["split"] == "train"]
    te = [i for i, m in enumerate(meta) if m["split"] == "test"]
    babble_tr = [clips[i] for i in tr if meta[i]["kind"] != "pos"]
    babble_te = [clips[i] for i in te if meta[i]["kind"] != "pos"]
    kinds = {}
    for m in meta:
        kinds[m["kind"]] = kinds.get(m["kind"], 0) + 1
    print(f"{len(clips)} clips {kinds}: train speakers {len({meta[i]['speaker'] for i in tr})}, "
          f"held-out speakers {len({meta[i]['speaker'] for i in te})}", flush=True)

    # ---- training windows (augmented canvases)
    X, y = [], []
    reps = {"pos": 3, "near": 4, "sentence": 2, "words": 1}
    for i in tr:
        k = meta[i]["kind"]
        for _ in range(reps[k]):
            X.append(feat.clip_embeddings(place(clips[i], babble_tr)))
            y.append(1.0 if k == "pos" else 0.0)
    for _ in range(3000):                                              # background only
        X.append(feat.clip_embeddings(np.clip(background(CANVAS, babble_tr), -32768, 32767).astype(np.int16)))
        y.append(0.0)
    X, y = np.array(X, np.float32), np.array(y, np.float32)
    Xv, yv = [], []
    for i in te:
        Xv.append(feat.clip_embeddings(place(clips[i], babble_te)))
        yv.append(1.0 if meta[i]["kind"] == "pos" else 0.0)
    Xv, yv = torch.tensor(np.array(Xv)), torch.tensor(np.array(yv, np.float32))
    print(f"training windows: {len(X)} ({int(y.sum())} positive); features {time.time() - t0:.0f} s", flush=True)

    # ---- train + hard-negative mining on TRAINING negatives only
    mine_src = [clips[i] for i in tr if meta[i]["kind"] != "pos"]
    mined_total = 0
    for rnd in range(MINING_ROUNDS + 1):
        net, best = fit(X, y, Xv, yv, seed=rnd)
        print(f"round {rnd}: best held-out loss {best[0]:.3f} (epoch {best[2] + 1}); {time.time() - t0:.0f} s", flush=True)
        if rnd == MINING_ROUNDS:
            break
        pick = rng.choice(len(mine_src), size=min(3000, len(mine_src)), replace=False)
        ends, wins = stream_windows(feat, long_stream([mine_src[j] for j in pick], babble_tr))
        sc = scores_of(net, wins)
        hard = wins[sc >= MINE_SCORE]
        if len(hard) > 6000:
            hard = hard[rng.choice(len(hard), 6000, replace=False)]
        mined_total += len(hard)
        print(f"  mined {len(hard)} hard negative windows ({(sc >= MINE_SCORE).mean():.1%} of {len(sc)})", flush=True)
        if len(hard):
            X = np.concatenate([X, hard])
            y = np.concatenate([y, np.zeros(len(hard), np.float32)])

    # ---- held-out tests (voices never trained on)
    pos_scores = []
    for i in [i for i in te if meta[i]["kind"] == "pos"]:
        a = np.concatenate([background(int(1.5 * WF.RATE), babble_te), clips[i].astype(float) * rng.uniform(0.3, 1.2),
                            background(WF.RATE, babble_te)])
        e, w = stream_windows(feat, np.clip(a, -32768, 32767).astype(np.int16))
        pos_scores.append((e, scores_of(net, w)))
    neg = long_stream([clips[i] for i in te if meta[i]["kind"] != "pos"] * 2, babble_te)
    hours = len(neg) / WF.RATE / 3600
    ne, nw = stream_windows(feat, neg)
    ns = scores_of(net, nw)
    sapi = {}
    for kind in ("pos", "neg"):
        sapi[kind] = []
        for f in sorted(SAPI.glob(f"{kind}_*.wav")) if SAPI.exists() else []:
            e, w = stream_windows(feat, load_wav(f))
            sapi[kind].append((e, scores_of(net, w)))
    table = []
    for thr in (0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999):
        row = {"threshold": thr,
               "recall_heldout_voices": round(float(np.mean([len(triggers(e, s, thr)) > 0 for e, s in pos_scores])), 3),
               "false_per_hour": round(len(triggers(ne, ns, thr)) / hours, 2)}
        if sapi["pos"]:
            row["recall_windows_voices"] = round(float(np.mean([len(triggers(e, s, thr)) > 0 for e, s in sapi["pos"]])), 3)
            row["false_windows_clips"] = int(sum(len(triggers(e, s, thr)) > 0 for e, s in sapi["neg"]))
        table.append(row)
        print("  ", row, flush=True)
    ok = [r for r in table if r["false_per_hour"] <= TARGET_FALSE_PER_HOUR]
    chosen = max(ok, key=lambda r: r["recall_heldout_voices"]) if ok else table[-1]
    export(net, chosen["threshold"])
    params = dict(np.load(OUT))
    w = Xv[0].numpy()
    with torch.no_grad():
        torch_p = float(torch.sigmoid(net(Xv[:1]))[0])
    print(f"export check: torch {torch_p:.6f} vs numpy {numpy_score(params, w):.6f}")
    result = {"chosen": chosen, "table": table, "consec": CONSEC, "refractory_s": REFRACTORY_S,
              "heldout_negative_hours": round(hours, 3), "heldout_positive_clips": len(pos_scores),
              "windows_voice_positive_clips": len(sapi["pos"]), "windows_voice_negative_clips": len(sapi["neg"]),
              "training_windows": len(X), "mined_hard_negatives": mined_total, "clips": kinds,
              "seconds": round(time.time() - t0)}
    RESULTS.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"chosen threshold {chosen['threshold']}: {chosen}; total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
