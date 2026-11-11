"""Live test: show your hand under the camera and see how many fingers the network counts.

    python test_live.py
    python test_live.py --camera fake            # synthetic hands, no camera needed
    python test_live.py --frames 300 --no-window # run without a window, print a summary (for testing)

Window: the camera (green = the box), the cropped box, the 6 probabilities as
bars, and the count. An empty box shows "nothing" (the network isn't even
asked). A count LOCKS IN when it stays the same for STABLE_S at CONFIDENCE_MIN
or more: that's the rule the safe will use for each digit of the code.
Keys: C = calibrate the box (hand out first), Q = quit.

Uses the numpy network (finger_net.py) by default: exactly what will run on
the board. --torch uses the PyTorch model instead. In phase 2 this becomes the
board's main.py (see PORTING.md).
"""

import argparse
import time
from collections import Counter

import cv2
import numpy as np

import config
import paper_box as P
from camera import open_camera
from finger_net import FingerNet, Stabilizer, preprocess


def torch_predictor():
    import torch
    from model import FingerCNN
    ck = torch.load(config.MODEL_PT, map_location="cpu")
    classes = ck.get("classes", [0, 1, 2, 3, 4, 5])        # models from before "pinky" have 6 answers
    m = FingerCNN(len(classes))
    m.load_state_dict(ck["state_dict"])
    m.eval()

    def predict(crop):
        with torch.no_grad():
            p = torch.softmax(m(torch.from_numpy(preprocess(crop)[None])), 1).numpy()[0]
        return classes[int(p.argmax())], p
    return predict, classes


def describe(count):
    if count is None:
        return "nothing"
    if count == config.PINKY:
        return "pinky (lockout)"
    return f"{count} finger{'s' if count != 1 else ''}" + (" (fist)" if count == 0 else "")


def draw(frame, crop, corners, count, probs, locked, fps, fixed, classes):
    show = cv2.resize(frame, (640, 480))
    P.draw_box(show, corners, (60, 200, 60) if fixed else (0, 160, 255))
    right = np.full((480, 380, 3), 30, np.uint8)
    if crop is not None:
        right[10:202, 94:286] = cv2.resize(crop, (192, 192), interpolation=cv2.INTER_NEAREST)
    cv2.putText(right, describe(count), (12, 245), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    lock = "-" if locked is None else str(locked)
    cv2.putText(right, f"locked in: {lock}", (12, 280), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
    for i, c in enumerate(classes):
        y = 296 + i * 25
        p = 0.0 if probs is None else float(probs[i])
        cv2.rectangle(right, (40, y), (40 + int(300 * p), y + 18), (60, 200, 60) if p >= config.CONFIDENCE_MIN
                      else (150, 150, 150), -1)
        cv2.putText(right, "P" if c == config.PINKY else f"{c}", (14, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1)
        cv2.putText(right, f"{p:.0%}", (300, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(show, f"{fps:.0f} fps", (10, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return np.hstack([show, right])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", default=None, help="camera index or 'fake' (default: CAMERA_INDEX in config.py)")
    ap.add_argument("--torch", action="store_true", help="use the PyTorch model instead of the numpy one")
    ap.add_argument("--model", default=str(config.MODEL_JSON))
    ap.add_argument("--frames", type=int, default=0, help="stop after this many frames (0 = until Q)")
    ap.add_argument("--no-window", action="store_true")
    args = ap.parse_args()

    if args.torch:
        predict, classes = torch_predictor()
    else:
        net = FingerNet.load(args.model)
        predict, classes = net.predict, net.classes
    print(f"The network's answers: {classes}")
    cam = open_camera(args.camera)
    box = P.BoxCropper()
    stab = Stabilizer()
    locks, times, n = [], [], 0
    fps, t_last = 0.0, time.monotonic()
    while True:
        ok, frame = cam.read()
        if not ok:
            break
        crop, corners = box.crop(frame)
        count, probs = None, None
        if crop is not None and P.has_hand(crop, box.empty):
            t0 = time.perf_counter()
            count, probs = predict(crop)
            times.append(time.perf_counter() - t0)
        now = time.monotonic()
        conf = 0.0 if probs is None else float(probs.max())
        before = stab.locked
        locked = stab.update(count, conf, now)
        if locked != before:
            locks.append(locked)
            truth = f" (fake camera shows {cam.count})" if hasattr(cam, "count") else ""
            print(f"locked in: {'nothing' if locked is None else locked}{truth}")
        fps = 0.9 * fps + 0.1 / max(1e-6, now - t_last)
        t_last = now
        n += 1
        if not args.no_window:
            cv2.imshow("finger count (C = calibrate, Q = quit)", draw(frame, crop, corners, count, probs,
                                                                     locked, fps, box.fixed, classes))
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord("c"):
                print("calibrated" if box.calibrate(frame) else "no white paper found")
        if args.frames and n >= args.frames:
            break
    cam.release()
    cv2.destroyAllWindows()
    if times:
        print(f"{n} frames, network {1000 * np.mean(times):.1f} ms per frame, locked in: {Counter(locks)}")


if __name__ == "__main__":
    main()
