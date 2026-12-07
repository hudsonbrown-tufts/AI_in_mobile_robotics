"""Copy the test photos from the board to the laptop (Final/vision/photos/<label>/...).

    python Final/vision/pull_photos.py
The photo page (http://<board>:7000/photos.html) saves them on the board in
~/ArduinoApps/smart-glasses/data/photos. They show Hudson's rooms, so they are
kept out of git (Final/.gitignore) unless he decides otherwise.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "tools"))
import deploy as D  # noqa: E402

REMOTE = "/home/arduino/ArduinoApps/smart-glasses/data/photos"
board = D.find_board()
(HERE / "photos").mkdir(exist_ok=True)
if board[0] == "adb":
    D.run(["adb", "pull", REMOTE + "/.", str(HERE / "photos")])
else:
    D.run(["scp", *D.SSH_OPTS, "-r", "-q", f"{board[1]}:{REMOTE}/.", str(HERE / "photos")])
labels = [d for d in (HERE / "photos").iterdir() if d.is_dir()]
print(f"{len(labels)} labels, {sum(len(list(d.glob('*.jpg'))) for d in labels)} photos in {HERE / 'photos'}")
