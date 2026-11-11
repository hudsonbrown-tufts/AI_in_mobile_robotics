"""Where the photos live, shared by collect.py, train.py and evaluate.py (laptop only).

    data/<person>/<label>/<session>_<n>.png

label is the finger count "0".."5" (0 = a fist), "pinky" (only the little
finger out: the lockout signal), or "empty" (an empty box: used to check the
hand detector, never shown to the network). session is the
time the burst started, so photos from one burst can be kept together when
splitting into training and test sets.
"""

import time
from dataclasses import dataclass
from pathlib import Path

import cv2

import config

LABELS = [str(c) for c in config.CLASSES] + ["empty"]


def new_session():
    return time.strftime("%Y%m%d-%H%M%S")


def photo_path(person, label, session, n, data_dir=config.DATA_DIR):
    folder = Path(data_dir) / person.strip().lower().replace(" ", "_") / str(label)
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{session}_{n:04d}.png"


def save_photo(crop, person, label, session, n, data_dir=config.DATA_DIR):
    path = photo_path(person, label, session, n, data_dir)
    cv2.imwrite(str(path), crop)
    return path


@dataclass
class Photo:
    path: Path
    person: str
    label: str           # "0".."5", "pinky" or "empty"
    session: str

    @property
    def count(self):
        """What the network should answer: 0-5, "pinky", or None for an empty box."""
        if self.label == "empty":
            return None
        return self.label if self.label == config.PINKY else int(self.label)


def load_photos(data_dir=config.DATA_DIR, people=None):
    out = []
    for path in sorted(Path(data_dir).glob("*/*/*.png")):
        person, label = path.parent.parent.name, path.parent.name
        if label not in LABELS or (people and person not in people):
            continue
        out.append(Photo(path, person, label, path.stem.rsplit("_", 1)[0]))
    return out


def counts(photos):
    """{person: {label: n}}"""
    table = {}
    for p in photos:
        table.setdefault(p.person, {lab: 0 for lab in LABELS})[p.label] += 1
    return table


def summary(photos, log=print):
    table = counts(photos)
    log(f"{'person':<14}" + "".join(f"{lab:>7}" for lab in LABELS))
    for person, row in sorted(table.items()):
        log(f"{person:<14}" + "".join(f"{row[lab]:>7}" for lab in LABELS))
