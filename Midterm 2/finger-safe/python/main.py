# Linux side of the Midterm 2 finger-count safe (runs on the UNO Q in App Lab).
#
#   camera (USB, looking down at the white paper)
#     -> paper_box: crop to the paper, "is there a hand?"
#     -> finger_net: the trained CNN counts the fingers (numpy, no PyTorch)
#     -> Stabilizer: a count locks in when it's steady and confident
#     -> safe.Safe: button -> 3 digits -> open / stays closed; button when open -> close;
#        a pinky while entering locks the normal code out until SPECIAL_CODE is shown
#   sketch (Bridge): the button, the LED, the scrolling text on the LED matrix
#   MQTT (the broker on this board, set up in HW6):
#     publishes  ME193/hudson/safe/door   "open"/"closed" (retained) -> safe_laptop.py turns the LEGO motor
#                ME193/hudson/safe/state  what's happening (JSON, ~4/s)
#                ME193/hudson/safe/crop   the paper as a small JPEG, ~2/s (for safe_laptop.py watch)
#     listens to ME193/hudson/safe/motor  where the lock is (from safe_laptop.py)
#                ME193/hudson/safe/cmd    "button", "calibrate", "door:open", "door:closed"
#
# Holding the button for 2.5 s (with nothing on the paper) recalibrates the
# paper (if the box was picked by hand in collect.py, its corners are kept and
# only the empty-paper photo is retaken). config.py, camera.py, paper_box.py, finger_net.py, safe.py and the
# model are copied in from "Midterm 2/" by deploy_safe.py.

import base64
import json
import queue
import shutil
import time
import uuid

import cv2
import paho.mqtt.client as mqtt
from arduino.app_utils import App, Bridge

import config
import paper_box as P
from camera import open_camera
from finger_net import FingerNet, Stabilizer
from safe import Safe

BROKER = "172.17.0.1"          # Docker's address for this board, from inside the app's container
STATE_FILE = config.DIR / "safe_state.json"
# The board keeps its own calibration, so a deploy (which copies the laptop's
# calibration.json) never overwrites a calibration made on the board.
BOARD_CAL = config.DIR / "board_calibration.json"
BOARD_EMPTY = config.DIR / "board_calibration_empty.png"
STATE_EVERY_S = 0.25
CROP_EVERY_S = 0.5
IDLE_FRAME_S = 0.5             # when nobody is entering a code, look at the camera only twice a second
CAMERA_RETRY_S = 5.0
MOTOR_LATE_S = 10.0            # warn if the lock hasn't followed the door for this long

def _saved_at(path):
    info = P.calibration_info(path)
    return (info or {}).get("saved", 0.0) if info else -1.0


# Use the laptop's calibration (deployed with the app) if the board has none
# yet, or if the laptop's is newer, e.g. a box just picked by hand in collect.py.
if config.CALIBRATION_FILE.exists() and _saved_at(config.CALIBRATION_FILE) > _saved_at(BOARD_CAL):
    shutil.copy(config.CALIBRATION_FILE, BOARD_CAL)
    if config.EMPTY_BOX_FILE.exists():
        shutil.copy(config.EMPTY_BOX_FILE, BOARD_EMPTY)
    print("Using the laptop's calibration (newer than the board's)")
config.CALIBRATION_FILE, config.EMPTY_BOX_FILE = BOARD_CAL, BOARD_EMPTY

safe = Safe(STATE_FILE)
net = FingerNet.load()
box = P.BoxCropper()
stab = Stabilizer()
inbox = queue.Queue()          # MQTT messages, handled in loop() (not on the MQTT thread)

cam = None
cam_error = "not opened yet"
cam_next_try = 0.0
last_frame_at = 0.0
last_state_pub = last_crop_pub = 0.0
last_display = (None, None, 0.0)
door_sent = None
door_changed_at = time.monotonic()
motor = None                   # last report from safe_laptop.py
reading = {"count": None, "conf": 0.0, "hand": False, "locked": None, "net_ms": 0.0}
fps = 0.0
print(f"Code length {len(safe.code)}, door {safe.door}, locked out {safe.lockout}, model made "
      f"{net.info.get('created')} (answers {net.classes}), calibrated {box.fixed}"
      + (" (box picked by hand)" if box.manual else ""))
if config.PINKY not in net.classes:
    print("This model has no 'pinky' answer: the pinky lockout can't happen until you train with pinky photos.")


# ---------------------------------------------------------------- MQTT -------
def on_connect(client, userdata, flags, reason_code, properties):
    global door_sent
    print(f"MQTT connected to {BROKER} ({reason_code})")
    client.subscribe([(config.TOPIC_CMD, 0), (config.TOPIC_MOTOR, 0)])
    door_sent = None           # send the door state again after every (re)connect


def on_message(client, userdata, msg):
    inbox.put((msg.topic, msg.payload.decode(errors="replace").strip()))


def handle_messages():
    global motor
    while True:
        try:
            topic, text = inbox.get_nowait()
        except queue.Empty:
            return
        if topic == config.TOPIC_MOTOR:
            try:
                motor = json.loads(text)
            except ValueError:
                pass
        elif text == "button":
            safe.press()
            stab.__init__()
        elif text == "calibrate":
            calibrate()
        elif text in ("door:open", "door:closed"):
            safe.set_door(text.split(":")[1])
        else:
            print(f"Ignoring command {text!r}")


def publish_door():
    global door_sent, door_changed_at
    if safe.door != door_sent:
        client.publish(config.TOPIC_DOOR, safe.door, retain=True)
        if door_sent is not None:
            door_changed_at = time.monotonic()
        door_sent = safe.door


def motor_problem():
    """Text for the matrix if the lock isn't where the door should be, else None."""
    if time.monotonic() - door_changed_at < MOTOR_LATE_S:
        return None
    if motor is None or not motor.get("connected"):
        return "NO MOTOR"
    if motor.get("door") != safe.door and not motor.get("moving"):
        return "MOTOR"
    return None


# ---------------------------------------------------------------- camera -----
def calibrate():
    frame = None
    if cam is not None:
        ok, frame = cam.read()
        frame = frame if ok else None
    ok = frame is not None and box.calibrate(frame)
    safe.message = ("CAL OK" if ok else "CAL NO", 1 if ok else 3, time.monotonic() + 2.0)
    print(("empty-paper photo retaken (the box picked by hand is kept)" if box.manual else
           "calibrated (box corners + empty paper saved)") if ok else "calibration failed: no white paper found")


def read_camera(now):
    """Grab a frame, crop it, and (while a code is being entered) count the fingers."""
    global cam, cam_error, cam_next_try, last_frame_at, fps
    if cam is None:
        if now < cam_next_try:
            return None
        try:
            cam = open_camera(config.BOARD_CAMERA)
            cam_error = None
        except RuntimeError as exc:
            cam_error = str(exc)
            cam_next_try = now + CAMERA_RETRY_S
            print(cam_error)
            return None
    if not safe.entering and now - last_frame_at < IDLE_FRAME_S:
        return None
    ok, frame = cam.read()
    if not ok:
        cam.release()
        cam, cam_error = None, "camera stopped giving pictures"
        return None
    fps = 0.9 * fps + 0.1 / max(1e-3, now - last_frame_at)
    last_frame_at = now
    crop, _ = box.crop(frame)
    count, conf, hand = None, 0.0, False
    if crop is not None:
        hand = P.has_hand(crop, box.empty)
        if hand and safe.entering:
            t0 = time.perf_counter()
            count, probs = net.predict(crop)
            conf = float(probs.max())
            reading["net_ms"] = 1000 * (time.perf_counter() - t0)
    if safe.entering:
        before = stab.locked
        locked = stab.update(count, conf, now)
        if locked != before:
            safe.locked_count(locked)
        reading["locked"] = locked
    reading.update(count=count, conf=round(conf, 3), hand=hand)
    return crop


# ---------------------------------------------------------------- outputs ----
def update_outputs(now):
    global last_display
    text, led = safe.display()
    if cam is None:
        text = "NO CAM"
    elif not safe.entering and not (safe.message and now < safe.message[2]):
        text = motor_problem() or text
    old_text, old_led, sent_at = last_display
    if (text, led) != (old_text, old_led) or now - sent_at > 2.0:
        try:
            Bridge.call("set_display", text)
            Bridge.call("set_led", led)
            last_display = (text, led, now)
        except Exception as exc:
            print(f"Bridge call failed: {exc}")


def publish_state(now, crop):
    global last_state_pub, last_crop_pub
    if now - last_state_pub >= STATE_EVERY_S:
        last_state_pub = now
        msg = {"t": round(time.time(), 2), "mode": safe.mode, "door": safe.door,
               "lockout": safe.lockout, "pinky_known": config.PINKY in net.classes,
               "digits_entered": len(safe.digits) if safe.entering else 0, "code_length": safe.code_length(),
               "time_left": None if safe.time_left() is None else round(safe.time_left(), 1),
               "display": safe.display()[0], **reading, "fps": round(fps, 1),
               "camera_ok": cam is not None, "camera_error": cam_error, "calibrated": box.fixed,
               "motor": motor, "motor_problem": motor_problem(),
               "events": [e[1] for e in safe.events[-5:]]}
        client.publish(config.TOPIC_STATE, json.dumps(msg, separators=(",", ":")))
    if crop is not None and now - last_crop_pub >= CROP_EVERY_S:
        last_crop_pub = now
        ok, jpg = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            client.publish(config.TOPIC_CROP, base64.b64encode(jpg.tobytes()).decode("ascii"))


def loop():
    now = time.monotonic()
    try:
        presses, longs = (int(v) for v in str(Bridge.call("get_button")).split(","))
    except Exception as exc:
        print(f"Bridge call get_button failed: {exc}")
        presses, longs = 0, 0
        time.sleep(0.2)
    handle_messages()
    for _ in range(longs):
        if not safe.entering:
            calibrate()
    for _ in range(presses):
        safe.press()
        stab.__init__()            # a hand already on the paper must be held steady again
    safe.tick()
    crop = read_camera(now)
    publish_door()
    update_outputs(now)
    publish_state(now, crop)
    time.sleep(0.01)


client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"finger-safe-{uuid.uuid4().hex[:6]}")
client.on_connect = on_connect
client.on_message = on_message
client.connect_async(BROKER, config.MQTT_PORT)
client.loop_start()             # network traffic + reconnects on a background thread

# App.run() exits via SystemExit on stop, so cleanup must be in a finally
# wrapped around it (code after App.run() never runs).
try:
    App.run(user_loop=loop)
finally:
    if cam is not None:
        cam.release()
    client.loop_stop()
    client.disconnect()
