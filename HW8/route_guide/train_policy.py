"""Behavior cloning for the route guide: train the policy on every recorded walk (DAgger aggregation).

Data: every walk of the route (data/<route>/walks/walk_NN.jsonl), replayed
through features.FeatureTracker. Each feature row's label is the route step
Hudson said he was on (his taps on /train). Walks guided by the model
(DAgger mode) are included the same way. Their rows where the model showed the
wrong step are exactly the states only the learner reaches, which plain
behavior cloning on demonstrations never sees.

Steps:
  1. Leave-one-walk-out (2+ walks): train without each walk, guide through it
     with the RouteFollower, and measure, on a walk it never saw:
       - accuracy of the raw network and of the follower (share of ticks on the right step);
       - how late or early it announces each new step (seconds and steps);
       - whether it gets to "arrived".
  2. Final policy on all walks, plus the per-step statistics the follower uses
     (typical steps and ticks per route step).
  3. Check that policy.py (the guide's numpy forward pass) gives the same answers
     as the training code, then export to data/<route>/model.json (the old one
     kept in data/<route>/model_history/).

Training = backpropagation: weighted cross-entropy loss (the expert's step as
the target), gradients by the chain rule, Adam. The network is small
(9 -> 64 -> 64 -> K) and the data is a few thousand rows.

Two backends, same network, loss, optimizer and augmentation:
  torch  on the laptop (PyTorch autograd)
  numpy  on the UNO Q, where there's no PyTorch: the backward pass is written
         out by hand in NumpyMLP (checked against PyTorch: testing/check_numpy_grad.py)
The UNO Q's server uses numpy automatically; force one with --backend.

    .venv/Scripts/python HW8/route_guide/train_policy.py                 # route1, install
    .venv/Scripts/python HW8/route_guide/train_policy.py --route route1 --no-install --backend numpy
"""

import argparse
import json
import os
import shutil
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""      # tiny network: CPU only (see the tracker's CUDA "busy" note)

import numpy as np  # noqa: E402

import settings  # noqa: E402
import route as R  # noqa: E402
import features as Fe  # noqa: E402
import policy as P  # noqa: E402

try:
    import torch  # noqa: E402
    from torch import nn  # noqa: E402
except ImportError:      # the UNO Q
    torch = None

HIDDEN = 64
EPOCHS = 250
BATCH = 256
LR, WEIGHT_DECAY = 3e-3, 1e-4
BETAS, ADAM_EPS = (0.9, 0.999), 1e-8
SEED = 0
# Per-walk augmentation: the next walk of the same route is never exactly the same.
AUG_STEPS = (0.92, 1.08)      # a few more / fewer steps for the same distance
AUG_TURN = (0.85, 1.15)       # turns a bit sharper / wider, heading estimate a bit off
AUG_HEIGHT = (0.9, 1.1)
AUG_HEADING_DRIFT_DEG = 10.0  # the gyro heading drifts a little over a walk


def default_backend():
    return "torch" if torch is not None else "numpy"


# ---------------------------------------------------------------- networks ---

if torch is not None:
    class PolicyNet(nn.Module):
        """Must match policy.Policy (same layer order)."""

        def __init__(self, k):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(Fe.N_FEATURES, HIDDEN), nn.ReLU(),
                                     nn.Linear(HIDDEN, HIDDEN), nn.ReLU(),
                                     nn.Linear(HIDDEN, k))

        def forward(self, x):
            return self.net(x)


class NumpyMLP:
    """The same MLP with its backward pass written out (for the UNO Q, which has no PyTorch).

    forward:  h1 = relu(W1 x + b1), h2 = relu(W2 h1 + b2), z = W3 h2 + b3
    loss:     weighted cross-entropy, sum_i w_yi * -log softmax(z_i)[y_i] / sum_i w_yi
              (what torch.nn.CrossEntropyLoss(weight=w) computes)
    backward: dz = w_y (softmax(z) - onehot(y)) / sum w_y
              dW3 = dz^T h2, db3 = sum dz, dh2 = dz W3
              through ReLU: dh2 *= (h2 > 0); same again for layer 2 and layer 1
    Adam with L2 weight decay added to the gradient (torch.optim.Adam(weight_decay=...)).
    """

    def __init__(self, k, rng):
        sizes = [Fe.N_FEATURES, HIDDEN, HIDDEN, k]
        self.params = []
        for n_in, n_out in zip(sizes[:-1], sizes[1:]):
            bound = 1.0 / np.sqrt(n_in)                    # PyTorch's default nn.Linear init
            self.params.append([rng.uniform(-bound, bound, (n_out, n_in)).astype(np.float32),
                                rng.uniform(-bound, bound, n_out).astype(np.float32)])
        self.m = [[np.zeros_like(p) for p in layer] for layer in self.params]
        self.v = [[np.zeros_like(p) for p in layer] for layer in self.params]
        self.t = 0

    def forward(self, x):
        acts = [x]
        h = x
        for i, (w, b) in enumerate(self.params):
            h = h @ w.T + b
            if i < len(self.params) - 1:
                h = np.maximum(h, 0.0)
            acts.append(h)
        return h, acts

    def loss_and_grads(self, x, y, class_w):
        z, acts = self.forward(x)
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        p = e / e.sum(axis=1, keepdims=True)
        wy = class_w[y]
        loss = float(np.sum(wy * -np.log(p[np.arange(len(y)), y] + 1e-12)) / wy.sum())
        dz = p
        dz[np.arange(len(y)), y] -= 1.0
        dz *= (wy / wy.sum())[:, None]
        grads = [None] * len(self.params)
        d = dz
        for i in range(len(self.params) - 1, -1, -1):
            w, _ = self.params[i]
            grads[i] = [d.T @ acts[i], d.sum(axis=0)]
            if i > 0:
                d = (d @ w) * (acts[i] > 0)
        return loss, grads

    def adam_step(self, grads):
        self.t += 1
        b1, b2 = BETAS
        for layer, g_layer, m_layer, v_layer in zip(self.params, grads, self.m, self.v):
            for j in range(2):
                g = g_layer[j] + WEIGHT_DECAY * layer[j]
                m_layer[j] = b1 * m_layer[j] + (1 - b1) * g
                v_layer[j] = b2 * v_layer[j] + (1 - b2) * g * g
                m_hat = m_layer[j] / (1 - b1 ** self.t)
                v_hat = v_layer[j] / (1 - b2 ** self.t)
                layer[j] -= (LR * m_hat / (np.sqrt(v_hat) + ADAM_EPS)).astype(np.float32)

    def probs(self, x):
        z, _ = self.forward(x)
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------- data -------

def walk_paths(route_name):
    return sorted((R.route_dir(route_name) / "walks").glob("walk_*.jsonl"))


def load_walks(route_name, log=print):
    walks = []
    for path in walk_paths(route_name):
        d = Fe.replay(Fe.read_log(path))
        d["name"] = path.stem
        if len(d["X"]) < 10:
            log(f"  skipping {path.name}: only {len(d['X'])} rows")
            continue
        walks.append(d)
    return walks


def augment(X, rng):
    """One random version of a whole walk's feature rows (same factors for the whole walk)."""
    X = X.copy()
    s = rng.uniform(*AUG_STEPS)
    turn = rng.uniform(*AUG_TURN)
    h = rng.uniform(*AUG_HEIGHT)
    X[:, 0] *= s
    X[:, 1] *= h
    X[:, 2] *= h
    drift = rng.uniform(-AUG_HEADING_DRIFT_DEG, AUG_HEADING_DRIFT_DEG) * np.linspace(0, 1, len(X))
    X[:, 3] = X[:, 3] * turn + drift
    X[:, 4] *= turn
    X[:, 7] *= turn
    X[:, 8] *= turn
    X[:, 5] *= rng.uniform(0.95, 1.05)
    return X


def seg_stats(walks, K):
    """Typical size of every route step over the walks: steps, ticks, metres up/down, heading change."""
    per = [[] for _ in range(K)]
    for w in walks:
        X, y = w["X"], w["label"]
        for k in range(K):
            idx = np.where(y == k)[0]
            if len(idx) < 1:
                continue
            a, b = idx[0], idx[-1]
            start = X[a - 1] if a > 0 else np.zeros(Fe.N_FEATURES)
            per[k].append({"steps": X[b, 0] - start[0], "ticks": len(idx), "up_m": X[b, 1] - start[1],
                           "down_m": X[b, 2] - start[2], "heading": X[b, 3] - start[3]})
    out = []
    for k in range(K):
        if per[k]:
            out.append({key: round(float(np.median([p[key] for p in per[k]])), 2) for key in per[k][0]}
                       | {"walks": len(per[k])})
        else:
            out.append({"steps": None, "ticks": 8.0, "up_m": 0.0, "down_m": 0.0, "heading": 0.0, "walks": 0})
    return out


# ---------------------------------------------------------------- training ---

class Trained:
    """A trained policy: its layers as numpy arrays, plus the training code's own forward pass (for the check)."""

    def __init__(self, layers, mean, std, prior, curve, ref_probs):
        self.layers, self.mean, self.std, self.prior, self.curve = layers, mean, std, prior, curve
        self.ref_probs = ref_probs        # standardized x (n, F) -> probabilities, by the training framework


def train_net(walks, K, seed=SEED, epochs=EPOCHS, backend=None):
    backend = backend or default_backend()
    rng = np.random.default_rng(seed)
    X_all = np.concatenate([w["X"] for w in walks])
    y_all = np.concatenate([w["label"] for w in walks])
    mean = X_all.mean(axis=0)
    std = np.maximum(X_all.std(axis=0), 1e-3)
    counts = np.bincount(y_all, minlength=K).astype(float)
    prior = (counts + 1) / (counts.sum() + K)
    # short route steps (turns: a few ticks) would be drowned out by long walks: weight by 1/sqrt(frequency)
    class_w = (1.0 / np.sqrt(prior)) / np.mean(1.0 / np.sqrt(prior))
    curve = []

    if backend == "torch":
        torch.manual_seed(seed)
        model = PolicyNet(K)
        opt = torch.optim.Adam(model.parameters(), lr=LR, betas=BETAS, eps=ADAM_EPS, weight_decay=WEIGHT_DECAY)
        loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(class_w, dtype=torch.float32))
        yt = torch.tensor(y_all, dtype=torch.long)
        for _ in range(epochs):
            X = np.concatenate([augment(w["X"], rng) for w in walks])
            Xt = torch.tensor((X - mean) / std, dtype=torch.float32)
            perm = torch.randperm(len(yt))
            total = 0.0
            model.train()
            for i in range(0, len(yt), BATCH):
                idx = perm[i:i + BATCH]
                loss = loss_fn(model(Xt[idx]), yt[idx])      # forward + cross-entropy against the expert
                opt.zero_grad()
                loss.backward()                              # backpropagation
                opt.step()                                   # Adam
                total += loss.item() * len(idx)
            curve.append(total / len(yt))
        model.eval()
        lin = [m for m in model.net if isinstance(m, nn.Linear)]
        layers = [(L.weight.detach().numpy().astype(float), L.bias.detach().numpy().astype(float)) for L in lin]

        def ref(xs):
            with torch.no_grad():
                return torch.softmax(model(torch.tensor(xs, dtype=torch.float32)), 1).numpy()
        return Trained(layers, mean, std, prior, curve, ref)

    net = NumpyMLP(K, rng)
    cw = class_w.astype(np.float32)
    for _ in range(epochs):
        X = np.concatenate([augment(w["X"], rng) for w in walks])
        Xs = ((X - mean) / std).astype(np.float32)
        perm = rng.permutation(len(y_all))
        total = 0.0
        for i in range(0, len(perm), BATCH):
            idx = perm[i:i + BATCH]
            loss, grads = net.loss_and_grads(Xs[idx], y_all[idx], cw)   # forward + backward by hand
            net.adam_step(grads)                                        # Adam
            total += loss * len(idx)
        curve.append(total / len(y_all))
    layers = [(w.astype(float), b.astype(float)) for w, b in net.params]
    return Trained(layers, mean, std, prior, curve, lambda xs: net.probs(np.asarray(xs, dtype=np.float32)))


def export(tr, stats, route_data, extra):
    return {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "route": route_data,
        "features": Fe.FEATURES,
        "mean": np.round(tr.mean, 6).tolist(), "std": np.round(tr.std, 6).tolist(),
        "layers": [{"w": np.round(w, 7).tolist(), "b": np.round(b, 7).tolist()} for w, b in tr.layers],
        "prior": np.round(tr.prior, 6).tolist(),
        "seg_stats": stats,
        **extra,
    }


def follow(policy, walk):
    """Run the RouteFollower through a walk -> shown step per row, raw argmax per row."""
    f = P.RouteFollower(policy)
    shown, raw = [], []
    for x in walk["X"]:
        f.step(x)
        shown.append(f.shown)
        raw.append(int(np.argmax(f.last_probs)))
    return np.array(shown), np.array(raw)


def timing(walk, shown):
    """For each new route step the expert entered: how late the follower showed it (s and steps; - = early)."""
    out = []
    t, steps = walk["t"], walk["X"][:, 0]
    for row, k in Fe.boundaries(walk["label"]):
        later = np.where(shown >= k)[0]
        if len(later) == 0:
            out.append({"k": k, "late_s": None, "late_steps": None})
            continue
        r = int(later[0])
        out.append({"k": k, "late_s": round(float(t[r] - t[row]), 2), "late_steps": round(float(steps[r] - steps[row]), 1)})
    return out


def evaluate(model_json, walk, K):
    pol = P.Policy(model_json)
    shown, raw = follow(pol, walk)
    y = walk["label"]
    tim = timing(walk, shown)
    late = [abs(x["late_s"]) for x in tim if x["late_s"] is not None]
    return {"walk": walk["name"], "mode": walk["mode"], "rows": int(len(y)),
            "raw_acc": round(float(np.mean(raw == y)), 3),
            "follow_acc": round(float(np.mean(shown == y)), 3),
            "arrived": bool(shown[-1] == K - 1) if len(shown) else False,
            "missed_steps": sum(x["late_s"] is None for x in tim),
            "mean_abs_late_s": round(float(np.mean(late)), 2) if late else None,
            "timing": tim}


def check_guide_matches(tr, model_json, X, log):
    """policy.py (what the guide runs) vs the training framework's own forward pass."""
    pol = P.Policy(model_json)
    ref = tr.ref_probs((X - pol.mean) / pol.std)
    ours = np.array([pol.probs(x) for x in X])
    worst = float(np.abs(ref - ours).max())
    log(f"guide (policy.py) vs training code: max probability difference {worst:.1e}")
    if worst > 1e-4:
        raise RuntimeError("the guide's forward pass doesn't match the trained network; not saving")


def train_all(route_name=settings.DEFAULT_ROUTE, log=print, backend=None, epochs=EPOCHS, folds_max=None):
    backend = backend or default_backend()
    if backend == "torch":
        if torch is None:
            raise RuntimeError("PyTorch isn't installed here: use --backend numpy")
        torch.set_num_threads(4)
    t_start = time.time()
    route_data = R.load(route_name)
    if route_data is None:
        raise ValueError(f"No route saved for {route_name}: type it in on the /train page first.")
    segs = route_data["segments"]
    K = len(segs)
    walks = load_walks(route_name, log)
    if not walks:
        raise ValueError("No walks recorded yet.")
    log(f"Route {route_name}: " + ", ".join(R.short(s) for s in segs))
    log(f"{len(walks)} walks (training with {backend}, {epochs} epochs):")
    for w in walks:
        wrong = int(np.sum((w["shown"] >= 0) & (w["shown"] != w["label"])))
        reached = int(w["label"].max()) if len(w["label"]) else 0
        log(f"  {w['name']}: {w['mode']:<6} {len(w['X']):4d} ticks, {w['t'][-1]:5.0f} s, {w['X'][-1, 0]:5.0f} steps, "
            f"reached step {reached + 1}/{K}" + (f", {wrong} ticks where the model was wrong (DAgger corrections)"
                                                if w["mode"] == "dagger" else ""))
        if reached < K - 1:
            log("    (this walk never got to 'arrived': tap Next at every step, including the last one)")

    folds = []
    held_list = walks if folds_max is None else walks[-folds_max:]
    if len(walks) >= 2:
        log(f"\n1. Leave-one-walk-out ({len(held_list)} folds): guide through each walk with a policy that never saw it")
        for i, held in enumerate(held_list):
            rest = [w for w in walks if w is not held]
            tr = train_net(rest, K, seed=SEED + i, epochs=epochs, backend=backend)
            mj = export(tr, seg_stats(rest, K), route_data, {})
            ev = evaluate(mj, held, K)
            folds.append(ev)
            log(f"  {held['name']}: raw network {ev['raw_acc']:.0%} of ticks right, follower {ev['follow_acc']:.0%}; "
                f"announces each step {ev['mean_abs_late_s'] if ev['mean_abs_late_s'] is not None else '-'} s "
                f"off on average; {'arrived' if ev['arrived'] else 'did NOT arrive'}"
                + (f"; missed {ev['missed_steps']} steps" if ev["missed_steps"] else "")
                + f"  ({time.time() - t_start:.0f} s)")
        log(f"  mean: raw {np.mean([f['raw_acc'] for f in folds]):.0%}, follower "
            f"{np.mean([f['follow_acc'] for f in folds]):.0%}, arrived {sum(f['arrived'] for f in folds)}/{len(folds)}")
        per_k = {}
        for f in folds:
            for x in f["timing"]:
                if x["late_s"] is not None:
                    per_k.setdefault(x["k"], []).append(x["late_s"])
        log("  how late each instruction comes, averaged over held-out walks (s; negative = early):")
        for k in sorted(per_k):
            log(f"    step {k + 1:2d} {R.short(segs[k]):<16} {np.mean(per_k[k]):+5.1f} s")
    else:
        log("\n(Only one walk: no held-out check yet. Record another walk, guided by this model, to start DAgger.)")

    log(f"\n2. Final policy on all {len(walks)} walks")
    tr = train_net(walks, K, epochs=epochs, backend=backend)
    stats = seg_stats(walks, K)
    for k, (s, st) in enumerate(zip(segs, stats)):
        if st["walks"]:
            log(f"  step {k + 1:2d} {R.short(s):<16} typically {st['steps'] if st['steps'] is not None else 0:5.1f} "
                f"steps, {st['ticks'] / 4:4.1f} s, heading {st['heading']:+5.0f} deg, up {st['up_m']:.1f} m, "
                f"down {st['down_m']:.1f} m")
    X_all = np.concatenate([w["X"] for w in walks])
    y_all = np.concatenate([w["label"] for w in walks])
    pred = tr.ref_probs((X_all - tr.mean) / tr.std).argmax(axis=1)
    train_acc = float(np.mean(pred == y_all))
    log(f"  training accuracy {train_acc:.0%} (final loss {tr.curve[-1]:.3f}); trust the held-out numbers above more")
    model_json = export(tr, stats, route_data, {
        "walks": [w["name"] for w in walks], "train_acc": round(train_acc, 3), "backend": backend,
        "validation": [{k: v for k, v in f.items() if k != "timing"} for f in folds],
    })
    check_guide_matches(tr, model_json, X_all[:200], log)
    report = {"created": model_json["created"], "backend": backend, "folds": folds,
              "loss_curve": [round(v, 4) for v in tr.curve], "seg_stats": stats,
              "seconds": round(time.time() - t_start, 1)}
    log(f"\nDone in {report['seconds']:.0f} s.")
    return model_json, report


def install(route_name, model_json, report):
    folder = R.route_dir(route_name)
    hist = folder / "model_history" / time.strftime("%Y-%m-%d_%H%M%S")
    hist.mkdir(parents=True, exist_ok=True)
    current = folder / "model.json"
    if current.exists():
        shutil.copy2(current, hist / "replaced_model.json")
    text = json.dumps(model_json, separators=(",", ":"))
    (hist / "model.json").write_text(text, encoding="utf-8")
    current.write_text(text, encoding="utf-8")
    (folder / "training_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return current


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--route", default=settings.DEFAULT_ROUTE)
    ap.add_argument("--no-install", action="store_true", help="train and report only")
    ap.add_argument("--backend", choices=["torch", "numpy"], default=None)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    args = ap.parse_args()
    try:
        model_json, report = train_all(args.route, backend=args.backend, epochs=args.epochs)
    except (ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc))
    if not args.no_install:
        path = install(args.route, model_json, report)
        print(f"Installed {Path(path)}")


if __name__ == "__main__":
    main()
