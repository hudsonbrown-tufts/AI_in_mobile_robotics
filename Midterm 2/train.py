"""Train the finger-counting CNN on everyone's photos (laptop, PyTorch).

1. Load data/<person>/<0..5>/*.png (the "empty" photos are not used: an empty
   box is caught before the network, by paper_box.has_hand).
2. Check it on photos it didn't learn from:
     2+ people: leave-one-person-out (train without person P, test on P), i.e. "does it work on a new hand?"
     1 person:  the newest burst of each finger count is held out (photos in one burst are
                near-copies, so a random split would test on copies of training photos)
3. Train the final network on ALL photos for the best number of epochs from step 2.
4. Save models/finger_cnn.pt (PyTorch) and models/finger_cnn.json (for finger_net.py / the
   board), after checking that numpy and PyTorch give the same answers.

Augmentation: every epoch each photo is randomly rotated, shifted, scaled,
re-lit and sometimes blurred, VERSIONS_PER_EPOCH times with different random
amounts (80 epochs x 2 = 160 different versions of each photo in a full run).
It runs on the GPU, a whole batch at once. No left-right flips: the safe is
for the right hand only.

    python train.py
    python train.py --people hudson          # just one person (also: --people hudson lucy)
    python train.py --epochs 30 --data testing/data_fake
"""

import argparse
import json
import math
import time

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.transforms.v2 import functional as TF

import config
import dataset
from finger_net import FingerNet, preprocess
from model import FingerCNN

ROTATE_DEG = 25
SHIFT = 0.12           # fraction of the box
SCALE = (0.85, 1.15)
LIGHT = 0.25           # brightness, contrast and colour saturation each x 0.75..1.25
BLUR_P = 0.2           # share of photos that get a slight blur
VERSIONS_PER_EPOCH = 2  # edited versions of each photo per epoch
EPOCHS, BATCH, LR, WEIGHT_DECAY = 80, 64, 1e-3, 1e-4
SEED = 0

# The answers the network is trained for: config.CLASSES (0-5 and "pinky"), minus
# "pinky" if there are no pinky photos yet (then the safe works without the lockout).
CLASSES = list(config.CLASSES)


def load_images(photos):
    """-> uint8 tensor (n, 3, SAVE_SIZE, SAVE_SIZE) RGB, labels (n,)."""
    imgs = []
    for p in photos:
        img = cv2.imread(str(p.path))
        img = cv2.resize(img, (config.SAVE_SIZE, config.SAVE_SIZE), interpolation=cv2.INTER_AREA)
        imgs.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB).transpose(2, 0, 1))
    return torch.from_numpy(np.stack(imgs)), torch.tensor([CLASSES.index(p.count) for p in photos])


_BLUR_KERNEL = torch.tensor([[1., 2., 1.], [2., 4., 2.], [1., 2., 1.]]) / 16


def augment(imgs, gen):
    """A random edited version of every photo, all at once on the GPU.

    imgs: (n, 3, S, S) uint8 RGB on the device -> (n, 3, IMG_SIZE, IMG_SIZE) network input (-1..1).
    Each photo gets its own random rotation, shift, zoom, brightness, contrast,
    saturation and (sometimes) blur.
    """
    n, dev = len(imgs), imgs.device
    x = imgs.float() / 255.0

    def u(lo, hi):
        return lo + (hi - lo) * torch.rand(n, device=dev, generator=gen)

    # rotate / zoom / shift: affine_grid wants the map from output back to input pixels
    ang = u(-ROTATE_DEG, ROTATE_DEG) * math.pi / 180
    s = u(*SCALE)
    tx, ty = 2 * u(-SHIFT, SHIFT), 2 * u(-SHIFT, SHIFT)          # image coordinates run -1..1
    c, sn = torch.cos(ang) / s, torch.sin(ang) / s
    theta = torch.stack([torch.stack([c, sn, -(c * tx + sn * ty)], 1),
                         torch.stack([-sn, c, -(-sn * tx + c * ty)], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)  # edges: repeat the paper

    # lighting
    x = x * u(1 - LIGHT, 1 + LIGHT)[:, None, None, None]                                       # brightness
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - mean) * u(1 - LIGHT, 1 + LIGHT)[:, None, None, None] + mean                       # contrast
    gray = (0.299 * x[:, :1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:])
    x = gray + (x - gray) * u(1 - LIGHT, 1 + LIGHT)[:, None, None, None]                       # colour
    x = x.clamp(0, 1)

    # slight blur on some photos
    k = _BLUR_KERNEL.to(dev).expand(3, 1, 3, 3)
    blurred = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), k, groups=3)
    pick = (torch.rand(n, device=dev, generator=gen) < BLUR_P)[:, None, None, None]
    x = torch.where(pick, blurred, x)

    x = F.interpolate(x, size=(config.IMG_SIZE, config.IMG_SIZE), mode="bilinear", antialias=True,
                      align_corners=False)
    return (x - 0.5) / 0.5


def to_input(imgs_uint8):
    """(n, 3, S, S) uint8 RGB -> (n, 3, IMG_SIZE, IMG_SIZE) float in -1..1 (same as finger_net.preprocess)."""
    x = TF.resize(imgs_uint8, [config.IMG_SIZE, config.IMG_SIZE], antialias=True).float() / 255.0
    return (x - 0.5) / 0.5


def class_weights(labels):
    counts = torch.bincount(labels, minlength=len(CLASSES)).float().clamp(min=1)
    return counts.sum() / (len(counts) * counts)


def train(train_photos, val_photos=None, epochs=EPOCHS, log=print, device=None, seed=SEED,
          versions=VERSIONS_PER_EPOCH):
    """-> (model, best epoch, history)."""
    torch.manual_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    gen = torch.Generator(device=device).manual_seed(seed)
    xtr, ytr = load_images(train_photos)
    xtr, ytr = xtr.to(device), ytr.to(device)
    xva, yva = load_images(val_photos) if val_photos else (None, None)
    model = FingerCNN(len(CLASSES)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(ytr.cpu()).to(device))
    best = (-1.0, 0, None)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        x = torch.cat([augment(xtr, gen) for _ in range(versions)])        # fresh random versions
        y = ytr.repeat(versions)
        perm = torch.randperm(len(y), device=device, generator=gen)
        x, y = x[perm], y[perm]
        total, correct = 0.0, 0
        for i in range(0, len(y), BATCH):
            out = model(x[i:i + BATCH])                                    # forward pass
            loss = loss_fn(out, y[i:i + BATCH])                            # cross-entropy
            opt.zero_grad()
            loss.backward()                                                # backpropagation
            opt.step()                                                     # Adam updates the weights
            total += loss.item() * len(out)
            correct += (out.argmax(1) == y[i:i + BATCH]).sum().item()
        row = {"epoch": epoch, "train_loss": total / len(y), "train_acc": correct / len(y)}
        if xva is not None:
            acc, _ = accuracy(model, xva, yva, device)
            row["val_acc"] = acc
            if acc > best[0]:
                best = (acc, epoch, {k: v.detach().clone() for k, v in model.state_dict().items()})
        history.append(row)
        if log and (epoch % 5 == 0 or epoch == 1 or epoch == epochs):
            log(f"  epoch {epoch:3d}  loss {row['train_loss']:.3f}  train acc {row['train_acc']:.0%}"
                + (f"  held-out acc {row['val_acc']:.0%}" if "val_acc" in row else ""))
    if best[2] is not None:
        model.load_state_dict(best[2])
    model.eval()
    return model, (best[1] or epochs), history


@torch.no_grad()
def accuracy(model, x_uint8, y, device):
    model.eval()
    preds = []
    for i in range(0, len(y), 256):
        preds.append(model(to_input(x_uint8[i:i + 256]).to(device)).argmax(1).cpu())
    pred = torch.cat(preds)
    model.train()
    return float((pred == y).float().mean()), pred


def confusion(true, pred, log=print):
    """true / pred: class positions (0..len(CLASSES)-1)."""
    n = len(CLASSES)
    m = np.zeros((n, n), int)
    for t, p in zip(true, pred):
        m[t, p] += 1
    log("true \\ predicted " + "".join(f"{c:>6}" for c in CLASSES) + "   correct")
    for i, c in enumerate(CLASSES):
        if m[i].sum():
            log(f"{c:>16} " + "".join(f"{v:>6}" for v in m[i]) + f"   {m[i, i] / m[i].sum():>6.0%}")
    return m


def folds(photos):
    """-> (description, [(name, train, held_out)])"""
    people = sorted({p.person for p in photos})
    if len(people) >= 2:
        return "leave-one-person-out", [(f"without {who}", [p for p in photos if p.person != who],
                                         [p for p in photos if p.person == who]) for who in people]
    held = set()
    for lab in {p.label for p in photos}:
        sessions = sorted({p.session for p in photos if p.label == lab})
        if len(sessions) >= 2:
            held.add((lab, sessions[-1]))
    if len(held) == len({p.label for p in photos}):
        return "newest burst of each count held out", [("held-out bursts",
                                                        [p for p in photos if (p.label, p.session) not in held],
                                                        [p for p in photos if (p.label, p.session) in held])]
    # only one burst for some count: hold out the last 25% of every burst (with a 2-photo gap)
    tr, va = [], []
    for key in sorted({(p.label, p.session) for p in photos}):
        burst = [p for p in photos if (p.label, p.session) == key]
        cut = int(len(burst) * 0.75)
        tr += burst[:max(0, cut - 2)]
        va += burst[cut:]
    return "last 25% of every burst held out", [("held-out ends of bursts", tr, va)]


def export(model, info):
    weights = {k: v.detach().cpu().numpy().astype(float).round(7).tolist() for k, v in model.state_dict().items()}
    return {"classes": CLASSES, "img_size": config.IMG_SIZE, **info, "weights": weights}


def check_numpy_matches(model, model_json, photos, log=print):
    net = FingerNet(model_json)
    worst = 0.0
    model = model.cpu().eval()
    for p in photos[:30]:
        crop = cv2.imread(str(p.path))
        x = preprocess(crop)
        with torch.no_grad():
            ref = torch.softmax(model(torch.from_numpy(x[None])), 1).numpy()[0]
        _, ours = net.predict(crop)
        worst = max(worst, float(np.abs(ref - ours).max()))
    log(f"numpy (board) vs PyTorch: largest probability difference {worst:.1e}")
    if worst > 1e-4:
        raise RuntimeError("numpy forward pass doesn't match PyTorch; not saving")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(config.DATA_DIR))
    ap.add_argument("--epochs", type=int, default=EPOCHS, help=f"most epochs to train (default {EPOCHS})")
    ap.add_argument("--versions", type=int, default=VERSIONS_PER_EPOCH,
                    help=f"edited versions of each photo per epoch (default {VERSIONS_PER_EPOCH})")
    ap.add_argument("--out-pt", default=str(config.MODEL_PT))
    ap.add_argument("--out-json", default=str(config.MODEL_JSON))
    ap.add_argument("--people", nargs="+", metavar="NAME",
                    help="train only on these people's photos (default: everyone in data/)")
    args = ap.parse_args()
    t0 = time.time()
    everyone = sorted({p.person for p in dataset.load_photos(args.data)})
    people = [n.strip().lower().replace(" ", "_") for n in args.people] if args.people else None
    unknown = [n for n in people or [] if n not in everyone]
    if unknown:
        raise SystemExit(f"No photos for {unknown}. People in {args.data}: {', '.join(everyone) or 'none'}")
    photos = [p for p in dataset.load_photos(args.data, people) if p.label != "empty"]
    if not photos:
        raise SystemExit(f"No photos in {args.data}. Take some with collect.py first.")
    print(f"Training on: {', '.join(people or everyone)}" + ("" if people else " (everyone)"))
    dataset.summary(dataset.load_photos(args.data, people))
    if not any(p.count == config.PINKY for p in photos):
        CLASSES.remove(config.PINKY)
        print("No pinky photos yet: training 0-5 only (the safe works, without the pinky lockout). "
              "Take some with collect.py ('pinky' button) and train again to add it.")
    missing = [c for c in CLASSES if not any(p.count == c for p in photos)]
    if missing:
        raise SystemExit(f"No photos of {missing} yet. Take some with collect.py first.")
    print(f"The network's answers: {CLASSES}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training on {device}")

    how, fs = folds(photos)
    print(f"\n1. Checking on photos it didn't learn from ({how})")
    all_true, all_pred, best_epochs = [], [], []
    for name, tr, va in fs:
        print(f"-- {name}: {len(tr)} training photos, {len(va)} held out")
        model, best_epoch, _ = train(tr, va, args.epochs, device=device, versions=args.versions)
        xva, yva = load_images(va)
        acc, pred = accuracy(model, xva, yva, device)
        print(f"   best at epoch {best_epoch}: {acc:.1%} correct")
        all_true += yva.tolist()
        all_pred += pred.tolist()
        best_epochs.append(best_epoch)
    held_acc = float(np.mean(np.array(all_true) == np.array(all_pred)))
    print(f"\nHeld-out photos, all folds together: {held_acc:.1%} correct")
    confusion(all_true, all_pred)

    final_epochs = max(5, int(np.median(best_epochs)))
    print(f"\n2. Final network: all {len(photos)} photos, {final_epochs} epochs")
    model, _, history = train(photos, None, final_epochs, device=device, versions=args.versions)
    info = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "validation": how,
            "held_out_accuracy": round(held_acc, 4), "epochs": final_epochs, "versions_per_epoch": args.versions,
            "people": sorted({p.person for p in photos}), "photos": len(photos), "classes": CLASSES,
            "parameters": int(sum(p.numel() for p in model.parameters()))}
    model_json = export(model, info)
    check_numpy_matches(model, model_json, photos)
    config.MODEL_PT.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), **info}, args.out_pt)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(model_json, f, separators=(",", ":"))
    print(f"\nSaved {args.out_pt} and {args.out_json} ({info['parameters']:,} weights) "
          f"in {math.ceil(time.time() - t0)} s. Try it: python test_live.py")


if __name__ == "__main__":
    main()
