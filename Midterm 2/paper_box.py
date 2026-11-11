"""Find the white sheet of paper, crop to it, and tell whether a hand is in it.

The box is the paper itself: its outer edges are the edges of the box. The
paper has to lie on something darker than it (a desk, a table, a dark cloth).

1. Keep the pixels that look like paper: bright and nearly colourless
   (brightness above an automatic Otsu threshold, low saturation).
2. Take the biggest such region and its convex hull (so an arm reaching in
   over the edge doesn't cut a notch in it), and fit 4 corners to it.
3. Pull the corners in by EDGE_INSET so the paper's edge and the table don't
   end up in the photo, then perspective-warp to a SAVE_SIZE square, so the
   image is straight and the same size even if the camera is a little tilted.

The camera and paper don't move, so calibrating (C in the preview / collect /
test windows, with the box EMPTY) saves the 4 corners plus a photo of the empty
box. After that the crop doesn't depend on finding the paper every frame (a
hand over the edge doesn't matter), and the empty-box photo is what
"is there a hand?" compares against.

BOARD: moves to the UNO Q (everything except preview()).

    python paper_box.py              # live preview: check the box is found; C = calibrate (box empty)
    python paper_box.py --camera fake
"""

import argparse
import json
import time

import cv2
import numpy as np

import config

PAPER_MAX_SATURATION = 70      # 0-255: white paper is nearly colourless
PAPER_MIN_BRIGHTNESS = 100      # 0-255: never call anything darker than this paper
EDGE_INSET = 0.03               # pull the corners in by 3% of the box size
MIN_BOX_FRACTION = 0.05         # the paper must cover at least this much of the frame


def paper_mask(frame):
    hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)
    v = hsv[..., 2]
    otsu, _ = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)      # splits paper from table
    mask = ((v > max(otsu, PAPER_MIN_BRIGHTNESS)) & (hsv[..., 1] < PAPER_MAX_SATURATION)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))     # drop specks
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))    # fill small holes


def order_corners(pts):
    """4 points -> top-left, top-right, bottom-right, bottom-left (as seen by the camera)."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s, d = pts.sum(axis=1), np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], np.float32)


def quad(contour):
    peri = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, 0.03 * peri, True)
    if len(approx) == 4:
        return order_corners(approx)
    return order_corners(cv2.boxPoints(cv2.minAreaRect(contour)))


def find_box(frame):
    """The white paper's corners, pulled in by EDGE_INSET, or None."""
    contours, _ = cv2.findContours(paper_mask(frame), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    best = max(contours, key=cv2.contourArea)
    if cv2.contourArea(best) < MIN_BOX_FRACTION * frame.shape[0] * frame.shape[1]:
        return None
    c = quad(cv2.convexHull(best))          # the hull bridges an arm crossing the paper's edge
    centre = c.mean(axis=0)
    return (centre + (1 - 2 * EDGE_INSET) * (c - centre)).astype(np.float32)


def warp(frame, corners, size=config.SAVE_SIZE):
    dst = np.array([[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]], np.float32)
    m = cv2.getPerspectiveTransform(np.asarray(corners, np.float32), dst)
    return cv2.warpPerspective(frame, m, (size, size))


# ---------------------------------------------------------------- calibration
def save_calibration(corners, empty_crop, manual=False):
    """manual: the corners were picked by hand (then recalibrating keeps them, see BoxCropper.calibrate)."""
    config.CALIBRATION_FILE.write_text(json.dumps({"corners": np.round(corners, 1).tolist(),
                                                   "frame": [config.FRAME_W, config.FRAME_H],
                                                   "manual": bool(manual), "saved": time.time()}), encoding="utf-8")
    cv2.imwrite(str(config.EMPTY_BOX_FILE), empty_crop)


def calibration_info(path=None):
    """The saved calibration's JSON (corners, manual, saved time), or None."""
    path = path or config.CALIBRATION_FILE
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return None


def load_calibration():
    """-> (corners or None, empty-box crop or None, picked by hand?)."""
    corners = empty = None
    info = calibration_info()
    if info:
        corners = np.array(info["corners"], np.float32)
    if config.EMPTY_BOX_FILE.exists():
        empty = cv2.imread(str(config.EMPTY_BOX_FILE))
    return corners, empty, bool(info and info.get("manual"))


class BoxCropper:
    """Crops every frame to the box: the calibrated corners if saved, else detected each frame."""

    def __init__(self, use_calibration=True):
        self.corners, self.empty, self.manual = load_calibration() if use_calibration else (None, None, False)
        self.fixed = self.corners is not None
        self.last = self.corners

    def crop(self, frame):
        """-> (SAVE_SIZE crop or None, corners or None)."""
        corners = self.corners if self.fixed else find_box(frame)
        if corners is None:
            corners = self.last                      # keep the last good box for a moment
        if corners is None:
            return None, None
        self.last = corners
        return warp(frame, corners), corners

    def calibrate(self, frame):
        """Call with the box EMPTY. Saves the corners and the empty-box photo. -> True if the box was found.

        If the box was picked by hand, its corners are kept and only the
        empty-box photo is taken again (the camera is fixed, so the box doesn't move).
        """
        if self.manual and self.corners is not None:
            self.empty = warp(frame, self.corners)
            save_calibration(self.corners, self.empty, manual=True)
            return True
        corners = find_box(frame)
        if corners is None:
            return False
        self._set(frame, corners, manual=False)
        return True

    def set_manual(self, frame, points):
        """The 4 corners clicked by hand (any order), with the box EMPTY in frame. Saves them."""
        self._set(frame, order_corners(points), manual=True)

    def forget_manual(self):
        """Go back to finding the paper automatically (the next calibrate() finds it again)."""
        self.manual = False

    def _set(self, frame, corners, manual):
        empty = warp(frame, corners)
        save_calibration(corners, empty, manual)
        self.corners, self.empty, self.fixed, self.last, self.manual = corners, empty, True, corners, manual


# ---------------------------------------------------------------- is there a hand?
def hand_fraction(crop, empty=None):
    """Share of the box that looks like a hand (0..1).

    With the empty-box photo: pixels that changed from it. Without one: pixels
    that aren't plain paper (coloured, or much darker than the paper).
    """
    if empty is not None:
        diff = cv2.absdiff(cv2.GaussianBlur(crop, (5, 5), 0), cv2.GaussianBlur(empty, (5, 5), 0)).max(axis=2)
        changed = diff > config.HAND_PIXEL_DIFF
    else:
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        paper_v = np.percentile(hsv[..., 2], 90)
        changed = (hsv[..., 1] > 60) | (hsv[..., 2] < 0.6 * paper_v)
    m = 0.08                                          # ignore the outer 8% (the paper's edge)
    n = crop.shape[0]
    a, b = int(m * n), int((1 - m) * n)
    return float(changed[a:b, a:b].mean())


def has_hand(crop, empty=None):
    return hand_fraction(crop, empty) > config.HAND_MIN_FRACTION


def draw_box(frame, corners, color=(0, 255, 0)):
    if corners is not None:
        cv2.polylines(frame, [np.int32(corners)], True, color, 2)


# ---------------------------------------------------------------- preview ----
def preview(source):
    from camera import open_camera
    cam = open_camera(source)
    box = BoxCropper()
    clicks = None                       # a list while picking the box by hand
    print("Preview: M = pick the box by hand (click its 4 corners), C = calibrate (box must be EMPTY), "
          "R = forget calibration, Q = quit")

    def on_mouse(event, x, y, flags, param):
        if clicks is not None and event == cv2.EVENT_LBUTTONDOWN:
            clicks.append((x, y))
    cv2.namedWindow("camera")
    cv2.setMouseCallback("camera", on_mouse)
    while True:
        ok, frame = cam.read()
        if not ok:
            break
        if clicks is not None and len(clicks) == 4:
            box.set_manual(frame, clicks)
            clicks = None
            print("box picked by hand and saved (the box should be empty: that photo is the empty-box reference)")
        crop, corners = box.crop(frame)
        show = frame.copy()
        draw_box(show, corners, (0, 255, 0) if box.fixed else (0, 200, 255))
        mode = ("picked by hand" if box.manual else "calibrated") if box.fixed else \
            "detecting each frame (press C with the box empty, or M to pick it)"
        if clicks is not None:
            mode = f"click corner {len(clicks) + 1} of 4 (Esc = cancel)"
            for p in clicks:
                cv2.circle(show, p, 6, (0, 0, 255), -1)
        cv2.putText(show, mode, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        if crop is not None:
            frac = hand_fraction(crop, box.empty)
            big = cv2.resize(crop, (288, 288), interpolation=cv2.INTER_NEAREST)
            label = f"hand: {frac:.0%} of box" + ("  -> HAND" if frac > config.HAND_MIN_FRACTION else "  -> nothing")
            cv2.putText(big, label, (5, 280), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            cv2.imshow("box", big)
        cv2.imshow("camera", show)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("c"):
            print("calibrated" if box.calibrate(frame) else "no white paper found: check it is in view, on a darker surface")
        if k == ord("r"):
            box = BoxCropper(use_calibration=False)
        if k == ord("m"):
            clicks = []
        if k == 27:
            clicks = None
    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", default=None, help="camera index or 'fake' (default: CAMERA_INDEX in config.py)")
    args = ap.parse_args()
    preview(args.camera)
