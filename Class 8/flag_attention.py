"""A single-head attention layer that predicts the next color stripe of a flag.

Data: the ME193 striped-flags list (71 flags, 7 LEGO colors), from
    https://chrisbuerginrogers.github.io/ME193-Robotics/Public%20stuff/flags/flags.csv
(a copy is kept next to this file as flags.csv, so it also runs offline).
Each flag is a sentence of tokens:
    EUROPE blue white red END          (France)
The model reads the sentence left to right and, at every position, predicts the
next token: the first stripe from the region, the second stripe from the region
and the first stripe, ..., and finally END.

Model (numpy only; every gradient is written out by hand in backward()):
    x_t    = E[token_t] + P[t]                  token embedding + position embedding  (d numbers)
    q, k, v = x Wq, x Wk, x Wv                  one attention head
    A      = softmax(q k^T / sqrt(d) + causal mask)   position t may only look at 0..t
    h      = A v                                what the head gathered from earlier tokens
    z      = x + h                              residual: keep the token itself too
    logits = z Wout + bout                      a score for every token in the vocabulary
    loss   = cross-entropy against the real next token (padding ignored)
Trained with Adam. A finite-difference check confirms the hand-written gradients.

Outputs flag_attention_model.json: the vocabulary, settings, all trained weights,
the training curve, the held-out test (5-fold cross-validation) against simple
counting baselines, and example predictions with the attention weights.

Usage:
    python flag_attention.py                          # train on all flags, write the JSON
    python flag_gui.py                                # the GUI: build a flag, see the guess, retrain
    python flag_attention.py --predict EUROPE red white   # use the saved JSON
"""

import argparse
import csv
import io
import json
import time
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
URL = "https://chrisbuerginrogers.github.io/ME193-Robotics/Public%20stuff/flags/flags.csv"
CSV_COPY = HERE / "flags.csv"
OUT = HERE / "flag_attention_model.json"

REGIONS = ["EUROPE", "AFRICA", "ASIA", "AMERICAS"]
COLORS = ["red", "orange", "yellow", "green", "blue", "white", "black"]
VOCAB = ["PAD"] + REGIONS + COLORS + ["END"]
TOK = {t: i for i, t in enumerate(VOCAB)}
PAD = TOK["PAD"]

D_MODEL = 16
EPOCHS = 1500
LR = 0.01
WEIGHT_DECAY = 1e-3        # a little L2 on the weights: 71 flags is a small dataset
SEED = 0
FOLDS = 5


# ------------------------------------------------------------------ data -----

def load_flags(prefer_local=False):
    """Rows of the flags CSV: download it (and refresh the local copy), or use the copy offline.
    prefer_local=True (the GUI) uses the local copy when there is one, without going online."""
    try:
        if prefer_local and CSV_COPY.exists():
            raise FileExistsError("using the local copy")
        with urllib.request.urlopen(URL, timeout=15) as r:
            text = r.read().decode("utf-8")
        CSV_COPY.write_text(text, encoding="utf-8", newline="")
        source = URL
    except Exception as exc:
        if not CSV_COPY.exists():
            raise SystemExit(f"Couldn't download {URL} ({exc}) and there is no local flags.csv")
        text = CSV_COPY.read_text(encoding="utf-8")
        source = f"{CSV_COPY.name} (local copy)" if prefer_local else f"{CSV_COPY.name} (local copy; download failed: {exc})"
    rows = list(csv.DictReader(io.StringIO(text)))
    flags = []
    for row in rows:
        stripes = [c.strip().lower() for c in row["real_stripes"].split(";") if c.strip()]
        bad = [c for c in stripes if c not in COLORS]
        if row["region"] not in REGIONS or bad or not stripes:
            raise ValueError(f"unexpected row for {row['country']}: {row}")
        flags.append({"country": row["country"], "region": row["region"],
                      "orientation": row["orientation"], "stripes": stripes})
    return flags, source


def encode(flags):
    """Token ids, padded: inputs X (n, L) and targets Y (n, L) = X shifted left; PAD targets are ignored."""
    seqs = [[TOK[f["region"]]] + [TOK[c] for c in f["stripes"]] + [TOK["END"]] for f in flags]
    L = max(len(s) for s in seqs) - 1
    X = np.full((len(seqs), L), PAD)
    Y = np.full((len(seqs), L), PAD)
    for i, s in enumerate(seqs):
        X[i, :len(s) - 1] = s[:-1]
        Y[i, :len(s) - 1] = s[1:]
    return X, Y


# ------------------------------------------------------------------ model ----

def init_params(V, L, d, rng):
    s = 1.0 / np.sqrt(d)
    return {
        "E": rng.normal(0, 0.5, (V, d)),        # token embedding
        "P": rng.normal(0, 0.5, (L, d)),        # position embedding
        "Wq": rng.normal(0, s, (d, d)),
        "Wk": rng.normal(0, s, (d, d)),
        "Wv": rng.normal(0, s, (d, d)),
        "Wout": rng.normal(0, s, (d, V)),
        "bout": np.zeros(V),
    }


def forward(p, X):
    """X (n, L) token ids -> logits (n, L, V) and everything backward() needs."""
    n, L = X.shape
    d = p["E"].shape[1]
    x = p["E"][X] + p["P"][:L]                              # (n, L, d)
    q, k, v = x @ p["Wq"], x @ p["Wk"], x @ p["Wv"]
    S = q @ k.transpose(0, 2, 1) / np.sqrt(d)               # (n, L, L) attention scores
    future = np.triu(np.ones((L, L), dtype=bool), 1)
    S = np.where(future, -1e9, S)                           # causal: no peeking at later stripes
    S = S - S.max(axis=-1, keepdims=True)
    A = np.exp(S)
    A /= A.sum(axis=-1, keepdims=True)                      # (n, L, L) attention weights
    h = A @ v
    z = x + h
    logits = z @ p["Wout"] + p["bout"]
    return logits, {"X": X, "x": x, "q": q, "k": k, "v": v, "A": A, "z": z}


def softmax(logits):
    e = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def loss_and_grads(p, X, Y, weight_decay=0.0):
    """Mean cross-entropy over the real (non-PAD) targets, and its gradient for every parameter."""
    logits, c = forward(p, X)
    probs = softmax(logits)
    mask = (Y != PAD).astype(float)
    N = mask.sum()
    n, L, V = probs.shape
    p_true = probs[np.arange(n)[:, None], np.arange(L)[None, :], Y]
    loss = -np.sum(np.log(p_true + 1e-12) * mask) / N
    loss += 0.5 * weight_decay * sum(np.sum(p[k] ** 2) for k in ("Wq", "Wk", "Wv", "Wout"))

    d = p["E"].shape[1]
    g = {}
    dlogits = probs.copy()
    dlogits[np.arange(n)[:, None], np.arange(L)[None, :], Y] -= 1.0     # softmax + cross-entropy
    dlogits *= mask[..., None] / N
    z, x, A, q, k, v = c["z"], c["x"], c["A"], c["q"], c["k"], c["v"]
    g["Wout"] = np.einsum("nld,nlv->dv", z, dlogits)
    g["bout"] = dlogits.sum(axis=(0, 1))
    dz = dlogits @ p["Wout"].T
    dx = dz.copy()                                          # residual path
    dh = dz
    dA = dh @ v.transpose(0, 2, 1)                          # h = A v
    dv = A.transpose(0, 2, 1) @ dh
    dS = A * (dA - np.sum(dA * A, axis=-1, keepdims=True))  # softmax (masked entries have A = 0)
    dS /= np.sqrt(d)
    dq = dS @ k                                             # S = q k^T / sqrt(d)
    dk = dS.transpose(0, 2, 1) @ q
    for name, dy in (("Wq", dq), ("Wk", dk), ("Wv", dv)):
        g[name] = np.einsum("nld,nle->de", x, dy)
        dx += dy @ p[name].T
    g["E"] = np.zeros_like(p["E"])
    np.add.at(g["E"], c["X"], dx)                           # each token's embedding row
    g["P"] = np.zeros_like(p["P"])
    g["P"][:L] = dx.sum(axis=0)
    for name in ("Wq", "Wk", "Wv", "Wout"):
        g[name] += weight_decay * p[name]
    return loss, g


def gradient_check(X, Y, rng):
    """Hand-written gradients vs. finite differences on a tiny model (float64)."""
    p = init_params(len(VOCAB), X.shape[1], 6, rng)
    p["bout"] = rng.normal(0, 0.1, len(VOCAB))
    _, g = loss_and_grads(p, X, Y, WEIGHT_DECAY)
    worst = 0.0
    eps = 1e-6
    for name in p:
        flat = p[name].reshape(-1)
        for i in rng.choice(flat.size, size=min(12, flat.size), replace=False):
            old = flat[i]
            flat[i] = old + eps
            lp, _ = loss_and_grads(p, X, Y, WEIGHT_DECAY)
            flat[i] = old - eps
            lm, _ = loss_and_grads(p, X, Y, WEIGHT_DECAY)
            flat[i] = old
            num = (lp - lm) / (2 * eps)
            ana = g[name].reshape(-1)[i]
            worst = max(worst, abs(num - ana) / max(1e-8, abs(num) + abs(ana)))
    return worst


def default_settings():
    return {"d_model": D_MODEL, "epochs": EPOCHS, "lr": LR, "weight_decay": WEIGHT_DECAY, "seed": SEED}


def train(X, Y, settings=None, seed=None, curve_every=10, progress=None):
    """Train with Adam on all of X, Y. progress(epoch, loss) is called every curve_every epochs (for the GUI)."""
    st = default_settings() | (settings or {})
    epochs, lr, wd = int(st["epochs"]), float(st["lr"]), float(st["weight_decay"])
    rng = np.random.default_rng(st["seed"] if seed is None else seed)
    p = init_params(len(VOCAB), X.shape[1], int(st["d_model"]), rng)
    m = {k: np.zeros_like(v) for k, v in p.items()}
    s = {k: np.zeros_like(v) for k, v in p.items()}
    b1, b2 = 0.9, 0.999
    curve = []
    for t in range(1, epochs + 1):                          # full batch: all training flags each step
        loss, g = loss_and_grads(p, X, Y, wd)
        for k in p:                                         # Adam
            m[k] = b1 * m[k] + (1 - b1) * g[k]
            s[k] = b2 * s[k] + (1 - b2) * g[k] ** 2
            p[k] -= lr * (m[k] / (1 - b1 ** t)) / (np.sqrt(s[k] / (1 - b2 ** t)) + 1e-8)
        if t == 1 or t % curve_every == 0:
            curve.append([t, round(float(loss), 5)])
            if progress is not None:
                progress(t, float(loss))
    return p, curve


def accuracy(p, X, Y):
    """Fraction of next tokens (stripes and END) the model gets right (top-1), and top-2."""
    probs = softmax(forward(p, X)[0])
    mask = Y != PAD
    order = np.argsort(-probs, axis=-1)
    top1 = order[..., 0] == Y
    top2 = top1 | (order[..., 1] == Y)
    return float(top1[mask].mean()), float(top2[mask].mean())


# ------------------------------------------------------------- baselines -----

def baseline_accuracy(train_X, train_Y, test_X, test_Y):
    """Counting baselines on the same split: most common next token overall / after the previous token."""
    m_tr, m_te = train_Y != PAD, test_Y != PAD
    overall = np.bincount(train_Y[m_tr], minlength=len(VOCAB)).argmax()
    uni = float(np.mean(test_Y[m_te] == overall))
    counts = np.zeros((len(VOCAB), len(VOCAB)))
    np.add.at(counts, (train_X[m_tr], train_Y[m_tr]), 1)
    big = counts.argmax(axis=1)
    big = np.where(counts.sum(axis=1) > 0, big, overall)
    bi = float(np.mean(big[test_X[m_te]] == test_Y[m_te]))
    return uni, bi


# ----------------------------------------------------------- model file ------

def to_json_params(p):
    return {k: np.round(v, 6).tolist() for k, v in p.items()}


def from_json_params(d):
    return {k: np.asarray(v, dtype=float) for k, v in d.items()}


def next_token_probs(p, tokens):
    """Probabilities of the next token after a partial flag sentence, plus the last position's attention."""
    X = np.array([[TOK[t] for t in tokens]])
    logits, c = forward(p, X)
    return softmax(logits[0, -1]), c["A"][0, -1]


def generate(p, region, max_stripes=8):
    """Greedy: the most likely flag for a region."""
    toks = [region]
    while len(toks) <= max_stripes and len(toks) < p["P"].shape[0] + 1:
        probs, _ = next_token_probs(p, toks)
        probs[[TOK["PAD"]] + [TOK[r] for r in REGIONS]] = 0.0
        nxt = VOCAB[int(probs.argmax())]
        if nxt == "END":
            break
        toks.append(nxt)
    return toks[1:]


def top_k(probs, k=3):
    order = np.argsort(-probs)[:k]
    return [[VOCAB[i], round(float(probs[i]), 3)] for i in order]


def cross_validate(flags, X, Y, settings=None, log=print, folds=FOLDS):
    """Each flag predicted by a model that never saw it: k-fold, plus the counting baselines on the same split."""
    st = default_settings() | (settings or {})
    order = np.random.default_rng(SEED).permutation(len(flags))
    cv = []
    for i, test_idx in enumerate(np.array_split(order, folds)):
        train_idx = np.setdiff1d(order, test_idx)
        p_i, _ = train(X[train_idx], Y[train_idx], st, seed=int(st["seed"]) + 1 + i)
        top1, top2 = accuracy(p_i, X[test_idx], Y[test_idx])
        uni, bi = baseline_accuracy(X[train_idx], Y[train_idx], X[test_idx], Y[test_idx])
        cv.append({"fold": i + 1, "test_flags": [flags[j]["country"] for j in test_idx],
                   "attention_top1": round(top1, 3), "attention_top2": round(top2, 3),
                   "baseline_most_common": round(uni, 3), "baseline_previous_stripe": round(bi, 3)})
        log(f"  fold {i + 1}: attention {top1:.0%} (top-2 {top2:.0%}), baselines: most common {uni:.0%}, "
            f"after previous stripe {bi:.0%}")
    mean = {k: round(float(np.mean([f[k] for f in cv])), 3)
            for k in ("attention_top1", "attention_top2", "baseline_most_common", "baseline_previous_stripe")}
    log(f"  mean on unseen flags: attention {mean['attention_top1']:.0%} (top-2 {mean['attention_top2']:.0%}), "
        f"most common {mean['baseline_most_common']:.0%}, after previous stripe {mean['baseline_previous_stripe']:.0%}")
    return cv, mean


def make_model(p, curve, flags, source, X, Y, settings, cv=None, mean=None, worst=None, seconds=None):
    """Everything saved in the JSON file."""
    st = default_settings() | (settings or {})
    top1, top2 = accuracy(p, X, Y)
    examples = []
    for f in flags:
        toks = [f["region"]] + f["stripes"]
        preds = []
        for t in range(1, len(toks) + 1):
            probs, att = next_token_probs(p, toks[:t])
            truth = toks[t] if t < len(toks) else "END"
            preds.append({"after": toks[:t], "true_next": truth, "top3": top_k(probs),
                          "attention": [round(float(a), 3) for a in att]})
        examples.append({"country": f["country"], "region": f["region"], "stripes": f["stripes"],
                         "all_right": all(pr["top3"][0][0] == pr["true_next"] for pr in preds),
                         "predictions": preds})
    return {
        "description": "Single-head causal self-attention layer that predicts the next color stripe of a "
                       "flag (ME193 Class 8). Forward pass: x = E[tokens] + P[positions]; q,k,v = x Wq, x Wk, "
                       "x Wv; A = softmax(q k^T / sqrt(d_model) + causal mask); z = x + A v; "
                       "logits = z Wout + bout. Weights are row-vector convention (x @ W).",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "data": {"source": source, "flags": len(flags), "next_token_targets": int((Y != PAD).sum()),
                 "sentence": "<REGION> stripe stripe ... END"},
        "vocab": VOCAB,
        "config": {"d_model": int(st["d_model"]), "heads": 1, "max_positions": int(X.shape[1]),
                   "epochs": int(st["epochs"]), "optimizer": "Adam, full batch", "learning_rate": float(st["lr"]),
                   "weight_decay": float(st["weight_decay"]), "seed": int(st["seed"]), "residual": True,
                   "causal_mask": True},
        "weights": to_json_params(p),
        "training": {"loss_curve": curve, "final_loss": curve[-1][1],
                     "train_accuracy_top1": round(top1, 3), "train_accuracy_top2": round(top2, 3),
                     "flags_all_right": sum(e["all_right"] for e in examples),
                     "gradient_check_worst_relative_diff": None if worst is None else float(f"{worst:.2e}"),
                     "seconds": None if seconds is None else round(seconds, 1)},
        "cross_validation": None if cv is None else {
            "folds": len(cv), "mean": mean, "per_fold": cv,
            "note": "accuracy on next tokens (stripes and END) of flags the model never saw"},
        "most_likely_flag_per_region": {r: generate(p, r) for r in REGIONS},
        "examples": examples,
    }


# ------------------------------------------------------------------- main ----

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predict", nargs="+", metavar="TOKEN",
                    help="use the saved model: e.g. --predict EUROPE red white")
    args = ap.parse_args()

    if args.predict:
        model = json.loads(OUT.read_text(encoding="utf-8"))
        p = from_json_params(model["weights"])
        toks = [args.predict[0].upper()] + [t.lower() for t in args.predict[1:]]
        probs, att = next_token_probs(p, toks)
        print("After", " ".join(toks), "the next stripe is probably:")
        for tok, pr in top_k(probs, 4):
            print(f"  {tok:8s} {pr:.0%}")
        print("Attention (what the last position looked at):",
              ", ".join(f"{t} {a:.2f}" for t, a in zip(toks, att)))
        return

    t0 = time.time()
    flags, source = load_flags()
    X, Y = encode(flags)
    n_targets = int((Y != PAD).sum())
    print(f"{len(flags)} flags from {source}")
    print(f"vocabulary {len(VOCAB)} tokens, longest sentence {X.shape[1] + 1} tokens, {n_targets} next-token targets")

    rng = np.random.default_rng(123)
    worst = gradient_check(X[:6], Y[:6], rng)
    print(f"gradient check: worst relative difference {worst:.1e}" + ("  (OK)" if worst < 1e-4 else "  (BAD)"))
    if worst >= 1e-4:
        raise SystemExit("the hand-written gradients don't match the finite differences")

    settings = default_settings()
    cv, mean = cross_validate(flags, X, Y, settings, log=print)

    # 2. the final model: all flags
    p, curve = train(X, Y, settings)
    model = make_model(p, curve, flags, source, X, Y, settings, cv, mean, worst, time.time() - t0)
    tr = model["training"]
    print(f"final model on all {len(flags)} flags: loss {tr['final_loss']:.3f}, training accuracy "
          f"{tr['train_accuracy_top1']:.0%} (top-2 {tr['train_accuracy_top2']:.0%})")
    print(f"flags where every next stripe and the END are top-1 right: {tr['flags_all_right']}/{len(flags)}")
    for r, g in model["most_likely_flag_per_region"].items():
        print(f"  most likely {r.lower()} flag: {' '.join(g)}")
    OUT.write_text(json.dumps(model, indent=1), encoding="utf-8")
    print(f"saved {OUT.name} ({OUT.stat().st_size / 1e3:.0f} kB) in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
