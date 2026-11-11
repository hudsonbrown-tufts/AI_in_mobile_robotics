"""Settings for the Midterm 2 finger-count safe. Change things here, not in the other files.

BOARD: this file moves to the UNO Q unchanged (see PORTING.md).
"""

from pathlib import Path

# ---------------------------------------------------------------- the safe ---
# The 3-number code, each 0-5 fingers (0 = a fist). The same digit can't appear twice in a
# row (the safe needs a change between digits to know a new one started),
# but it can repeat later, e.g. (2, 5, 2).
SECRET_CODE = (2, 5, 3)
ENTRY_TIMEOUT_S = 30        # after the button press, the 3 digits must be shown within this time
# Showing a pinky while entering the code locks the normal code out: the LED
# flashes and only this code (same rules) unlocks it again, back to the normal code.
SPECIAL_CODE = (5, 0, 2)

# ---------------------------------------------------------------- the lock (LEGO Single Motor) --
# Driven by the laptop (safe_laptop.py) over Bluetooth; the board tells it
# "open" / "closed" over MQTT. Opening turns OPEN_DEGREES in OPEN_DIRECTION;
# closing turns back the same amount the other way.
OPEN_DIRECTION = "counterclockwise"     # or "counterclockwise": which way opens the safe
OPEN_DEGREES = 20
MOTOR_SPEED = 30                 # p ercent
MOTOR_CARD_COLOR = "purple"      # the Connection Card the motor is paired with
MOTOR_CARD_SERIAL = "5164"

# ---------------------------------------------------------------- MQTT -------
# The Mosquitto broker that runs in Docker on the UNO Q (set up in HW6, see
# HW6/README.md section 7). The board's app reaches it at 172.17.0.1, the
# laptop at the board's address (HOSTS in tools/board_secrets.py).
MQTT_PORT = 1883
TOPIC_STATE = "ME193/hudson/safe/state"     # board -> laptop: what the safe is doing (JSON, ~4/s)
TOPIC_DOOR = "ME193/hudson/safe/door"       # board -> laptop: "open" / "closed" (retained: where the lock should be)
TOPIC_MOTOR = "ME193/hudson/safe/motor"     # laptop -> board: where the lock is (JSON, retained)
TOPIC_CMD = "ME193/hudson/safe/cmd"         # laptop -> board: "button", "calibrate", "door:open", "door:closed"
TOPIC_CROP = "ME193/hudson/safe/crop"       # board -> laptop: the paper as a small JPEG (base64), ~2/s

# ---------------------------------------------------------------- camera -----
CAMERA_INDEX = 1            # external USB camera (0 is usually the laptop's built-in one); python camera.py --list
BOARD_CAMERA = "auto"       # on the UNO Q: "auto" tries each /dev/video* until one gives a picture
FRAME_W, FRAME_H = 640, 480

# ---------------------------------------------------------------- images -----
SAVE_SIZE = 96              # photos are saved as 96 x 96 crops of the white paper (the box)
IMG_SIZE = 64               # the network sees 64 x 64 colour images
# What the network can answer: 0-5 fingers up (0 = a fist), and "pinky" (only
# the little finger out: the special lockout signal, see safe.py). An empty box
# is "nothing" (not a class). A model trained before there were pinky photos
# only knows 0-5; that still works, just without the lockout.
PINKY = "pinky"
CLASSES = [0, 1, 2, 3, 4, 5, PINKY]

# ---------------------------------------------------------------- collecting -
CAPTURE_INTERVAL_S = 0.25   # one photo every this many seconds during a burst
COUNTDOWN_S = 3             # seconds before a burst starts

# ---------------------------------------------------------------- "is there a hand?" --
# Compared with a photo of the empty box (taken when calibrating): a pixel has
# "changed" if it differs by more than HAND_PIXEL_DIFF (0-255) in any colour;
# a hand is there if more than HAND_MIN_FRACTION of the box changed.
HAND_PIXEL_DIFF = 45
HAND_MIN_FRACTION = 0.05

# ---------------------------------------------------------------- live test --
CONFIDENCE_MIN = 0.80       # a count only locks in at this confidence or more...
STABLE_S = 0.5              # ...held this long

# ---------------------------------------------------------------- files ------
DIR = Path(__file__).resolve().parent
DATA_DIR = DIR / "data"                     # data/<person>/<count or "empty">/<session>_<n>.png
CALIBRATION_FILE = DIR / "calibration.json"
EMPTY_BOX_FILE = DIR / "calibration_empty.png"
MODEL_PT = DIR / "models" / "finger_cnn.pt"         # PyTorch (laptop)
MODEL_JSON = DIR / "models" / "finger_cnn.json"     # plain weights (board: finger_net.py)
FIGURES_DIR = DIR / "figures"


def check_code(code=SECRET_CODE, name="SECRET_CODE"):
    if len(code) != 3 or any(d not in (0, 1, 2, 3, 4, 5) for d in code):
        raise ValueError(f"{name} must be 3 numbers from 0 (a fist) to 5, got {code}")
    if any(a == b for a, b in zip(code, code[1:])):
        raise ValueError(f"{name} can't have the same number twice in a row, got {code}")


check_code()
check_code(SPECIAL_CODE, "SPECIAL_CODE")
