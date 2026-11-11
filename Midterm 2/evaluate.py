"""Check the trained network on saved photos, without retraining (laptop).

    python evaluate.py                       # every photo in data/
    python evaluate.py --people anna         # e.g. someone who wasn't in the training set
    python evaluate.py --data testing/data_fake

Prints the accuracy and a confusion matrix (true count vs. predicted), checks
the "is there a hand?" test on the hand photos and the "empty" photos, and
saves figures/mistakes.png: every photo the network got wrong, labelled
"true -> predicted". Note that photos the network was trained on will score
better than new ones: the fair test is a person (or a session) it never saw.
"""

import argparse

import cv2
import numpy as np

import config
import dataset
import paper_box as P
from finger_net import FingerNet
import train
from train import confusion


def mistakes_grid(items, path, cols=10, size=96):
    rows = max(1, (len(items) + cols - 1) // cols)
    grid = np.full((rows * (size + 18), cols * size, 3), 255, np.uint8)
    for i, (img, text) in enumerate(items):
        r, c = divmod(i, cols)
        y, x = r * (size + 18), c * size
        grid[y:y + size, x:x + size] = cv2.resize(img, (size, size))
        cv2.putText(grid, text, (x + 3, y + size + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 200), 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), grid)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(config.DATA_DIR))
    ap.add_argument("--people", nargs="*")
    ap.add_argument("--model", default=str(config.MODEL_JSON))
    ap.add_argument("--max-mistakes", type=int, default=60)
    args = ap.parse_args()
    net = FingerNet.load(args.model)
    print(f"Model made {net.info.get('created')} on {net.info.get('people')}, "
          f"held-out accuracy then {net.info.get('held_out_accuracy', 0):.1%}")
    photos = dataset.load_photos(args.data, args.people)
    if not photos:
        raise SystemExit("No photos found.")
    dataset.summary(photos)

    train.CLASSES[:] = net.classes             # score with the model's own answers (with or without "pinky")
    print(f"The network's answers: {net.classes}")
    true, pred, wrong = [], [], []
    skipped = 0
    hand_ok = {"hand": [0, 0], "empty": [0, 0]}
    for p in photos:
        img = cv2.imread(str(p.path))
        seen = P.has_hand(img)                   # no empty-box photo here: uses the "not plain paper" test
        key = "empty" if p.label == "empty" else "hand"
        hand_ok[key][0] += int(seen == (key == "hand"))
        hand_ok[key][1] += 1
        if p.label == "empty":
            continue
        if p.count not in net.classes:           # pinky photos, but a model trained before there were any
            skipped += 1
            continue
        count, probs = net.predict(img)
        true.append(net.classes.index(p.count))
        pred.append(net.classes.index(count))
        if count != p.count and len(wrong) < args.max_mistakes:
            wrong.append((img, f"{p.count} -> {count} {probs.max():.0%}"))
    if skipped:
        print(f"(skipped {skipped} pinky photos: this model was trained without pinky; train again to add it)")
    acc = float(np.mean(np.array(true) == np.array(pred)))
    print(f"\nNetwork: {acc:.1%} of {len(true)} hand photos counted right")
    confusion(true, pred)
    for key, (ok, n) in hand_ok.items():
        if n:
            print(f"Hand check on {key} photos: {ok / n:.0%} right ({n} photos)")
    if wrong:
        out = config.FIGURES_DIR / "mistakes.png"
        mistakes_grid(wrong, out)
        print(f"{len(wrong)} mistakes shown in {out}")


if __name__ == "__main__":
    main()
