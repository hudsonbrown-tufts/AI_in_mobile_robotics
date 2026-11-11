"""Make a fake photo set (drawn hands) through the real box-finding and saving code, for testing.

    python testing/make_fake_data.py          # -> testing/data_fake/<person>/<label>/...

Two fake "people" (different paper angle, skin tones and hand sizes), two
bursts of each finger count each, plus empty-box photos.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
import dataset  # noqa: E402
import paper_box as P  # noqa: E402
from fake_hand import FakeCamera  # noqa: E402

OUT = config.DIR / "testing" / "data_fake"


def main(per_burst=40):
    for person_i, person in enumerate(["fake_ana", "fake_ben"]):
        cam = FakeCamera(seed=person_i)
        rng = np.random.default_rng(100 + person_i)
        corners = P.find_box(cam.frame(None, rng))
        for b in range(2):
            for label in dataset.LABELS:
                session = f"2026010{b + 1}-00000{person_i}"
                for n in range(per_burst // (2 if label == "empty" else 1)):
                    count = None if label == "empty" else (label if label == config.PINKY else int(label))
                    crop = P.warp(cam.frame(count, rng), corners)
                    dataset.save_photo(crop, person, label, session, n, OUT)
    photos = dataset.load_photos(OUT)
    dataset.summary(photos)
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
