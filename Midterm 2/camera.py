"""Opening the camera (real USB camera, or a fake one for testing).

BOARD: moves to the UNO Q. There the USB camera isn't necessarily
/dev/video0 (the board's own video decoder can take the first /dev/video
numbers), so the board uses "auto": try every /dev/video* until one gives a
colour picture (see PORTING.md).

    python camera.py --list        # which camera index is which (shows each one for 2 s)
"""

import argparse
import glob
import sys
import time

import cv2

import config


def device_name(path):
    """The driver's name for /dev/videoN (e.g. 'qcom-venus-decoder', or the camera's name), or ''."""
    try:
        with open(f"/sys/class/video4linux/{path.rsplit('/', 1)[-1]}/name") as f:
            return f.read().strip().lower()
    except OSError:
        return ""


def open_auto():
    """Linux: the first /dev/video* that opens and returns a colour frame. -> (capture, path)."""
    tried = []
    for path in sorted(glob.glob("/dev/video*"), key=lambda p: int(p[len("/dev/video"):] or 0)):
        name = device_name(path)
        if "venus" in name:                 # the UNO Q's own video encoder/decoder (video0/1), not a camera
            continue
        cap = cv2.VideoCapture(path, cv2.CAP_V4L2)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_W)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_H)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)            # always the newest frame, not a queued old one
            for _ in range(5):                              # the first frames can be empty while it starts
                ok, frame = cap.read()
                if ok and frame is not None and frame.ndim == 3:
                    return cap, path
                time.sleep(0.1)
        tried.append(path)
        cap.release()
    raise RuntimeError("No camera gave a picture. Tried: " + (", ".join(tried) or "no camera /dev/video* (only the board's own video encoder/decoder)") +
                       ". Is the USB camera plugged in (through the hub)? If there's no /dev/video* inside the "
                       "app, see PORTING.md 'camera inside the app'.")


def open_camera(source=None):
    """source: a camera index, "auto" (Linux), or "fake" for synthetic frames. -> object with read() and release()."""
    source = config.CAMERA_INDEX if source is None else source
    if str(source) == "fake":
        sys.path.insert(0, str(config.DIR / "testing"))
        from fake_hand import FakeCamera
        return FakeCamera()
    if str(source) == "auto":
        cap, path = open_auto()
        print(f"camera: {path}")
        return cap
    index = int(source)
    # DirectShow opens USB cameras on Windows much faster than the default backend
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_H)
    if not cap.isOpened():
        raise RuntimeError(f"Couldn't open camera {index}. Is the USB camera plugged in? "
                           "Try python camera.py --list, then set CAMERA_INDEX in config.py.")
    return cap


def list_cameras(max_index=5):
    for i in range(max_index + 1):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(i)
        ok, frame = cap.read() if cap.isOpened() else (False, None)
        if not ok:
            print(f"camera {i}: nothing")
            cap.release()
            continue
        print(f"camera {i}: {frame.shape[1]} x {frame.shape[0]}  (showing it for 2 s)")
        t0 = time.time()
        while time.time() - t0 < 2:
            ok, frame = cap.read()
            if ok:
                cv2.putText(frame, f"camera {i}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
                cv2.imshow("cameras", frame)
            cv2.waitKey(30)
        cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    list_cameras()
