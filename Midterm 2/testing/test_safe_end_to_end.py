"""End-to-end test of the safe without any hardware.

Runs the real board app (finger-safe/python/main.py) and the laptop's lock
controller (safe_laptop.LockController) in one process. They talk through an
in-memory stand-in for MQTT; the button and LED/matrix are a fake sketch, the
camera is testing/fake_hand.py, and the LEGO motor is safe_laptop.FakeLock.

    python testing/test_safe_end_to_end.py --model <model trained on testing/data_fake>.json

It needs a model trained on the fake hands (the real model won't read the
drawn ones): python train.py --data testing/data_fake --out-pt f.pt --out-json f.json
Everything runs in a temporary folder, so the real calibration, safe_state.json
and lock_state.json are not touched.
"""

import argparse
import runpy
import shutil
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


class Bus:
    """A tiny in-memory MQTT: topics, subscribers, retained messages."""

    def __init__(self):
        self.subs, self.retained, self.lock = [], {}, threading.Lock()

    def subscribe(self, topic, deliver):
        with self.lock:
            self.subs.append((topic, deliver))
            old = self.retained.get(topic)
        if old is not None:
            deliver(topic, old)

    def publish(self, topic, payload, retain=False):
        if isinstance(payload, bytes):
            payload = payload.decode()
        with self.lock:
            if retain:
                self.retained[topic] = payload
            targets = [d for t, d in self.subs if t == topic]
        for d in targets:
            d(topic, payload)


BUS = Bus()


class FakePahoClient:
    """Enough of paho.mqtt.client.Client for the board's main.py."""

    def __init__(self, *a, **k):
        self.on_connect = self.on_message = None

    def connect_async(self, *a):
        pass

    def loop_start(self):
        if self.on_connect:
            self.on_connect(self, None, None, 0, None)

    def loop_stop(self):
        pass

    def disconnect(self):
        pass

    def subscribe(self, topics):
        for topic, _ in (topics if isinstance(topics, list) else [(topics, 0)]):
            BUS.subscribe(topic, lambda t, p: self.on_message(self, None, types.SimpleNamespace(
                topic=t, payload=p.encode())))

    def publish(self, topic, payload, retain=False, **k):
        BUS.publish(topic, payload, retain)


class FakeMQTTClient:
    """Enough of mqttlib.MQTTClient for safe_laptop.py."""

    connected = True

    def __init__(self, *a, **k):
        pass

    def subscribe(self, topic, cb):
        BUS.subscribe(topic, cb)

    def connect(self, *a):
        pass

    def publish(self, topic, message, retain=False, **k):
        BUS.publish(topic, message, retain)

    def disconnect(self):
        pass


class FakeSketch:
    def __init__(self):
        self.presses, self.longs = 0, 0
        self.text, self.led = None, None
        self.lock = threading.Lock()

    def get_button(self):
        with self.lock:
            out, self.presses, self.longs = f"{self.presses},{self.longs}", 0, 0
        return out

    def set_display(self, text):
        if text != self.text:
            print(f"    [matrix] {text}")
        self.text = text

    def set_led(self, mode):
        self.led = mode


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="a model trained on testing/data_fake")
    args = ap.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="safe_test_"))
    for name in ("config.py", "camera.py", "paper_box.py", "finger_net.py", "safe.py", "mqttlib.py",
                 "safe_laptop.py"):
        shutil.copy(ROOT / name, tmp / name)
    shutil.copy(ROOT / "finger-safe" / "python" / "main.py", tmp / "main.py")
    (tmp / "models").mkdir()
    shutil.copy(args.model, tmp / "models" / "finger_cnn.json")
    (tmp / "testing").mkdir()
    shutil.copy(HERE / "fake_hand.py", tmp / "testing" / "fake_hand.py")
    cfg = (tmp / "config.py").read_text(encoding="utf-8").replace('BOARD_CAMERA = "auto"', 'BOARD_CAMERA = "fake"')
    (tmp / "config.py").write_text(cfg, encoding="utf-8")
    sys.path.insert(0, str(tmp))
    sys.path.insert(0, str(tmp / "testing"))

    # fake hardware and network
    import fake_hand
    cams = []
    orig_init = fake_hand.FakeCamera.__init__

    def init(self, *a, **k):
        orig_init(self, *a, **k)
        self.auto, self.count = False, None
        cams.append(self)
    fake_hand.FakeCamera.__init__ = init
    sketch = FakeSketch()
    stop = threading.Event()

    class Bridge:
        @staticmethod
        def call(name, *a):
            return getattr(sketch, name)(*a)

    class App:
        @staticmethod
        def run(user_loop):
            while not stop.is_set():
                user_loop()

    utils = types.ModuleType("arduino.app_utils")
    utils.App, utils.Bridge = App, Bridge
    sys.modules["arduino"] = types.ModuleType("arduino")
    sys.modules["arduino.app_utils"] = utils
    paho = types.ModuleType("paho.mqtt.client")
    paho.Client = FakePahoClient
    paho.CallbackAPIVersion = types.SimpleNamespace(VERSION2=2)
    sys.modules.update({"paho": types.ModuleType("paho"), "paho.mqtt": types.ModuleType("paho.mqtt"),
                        "paho.mqtt.client": paho})

    import config
    import safe_laptop
    safe_laptop.MQTTClient = FakeMQTTClient
    safe_laptop.LOCK_FILE = tmp / "lock_state.json"
    ctl = safe_laptop.LockController(safe_laptop.FakeLock())
    ctl.client = safe_laptop.connect_mqtt("bus", [(config.TOPIC_DOOR, ctl.on_door)])
    threading.Thread(target=ctl.run, daemon=True).start()

    board = threading.Thread(target=lambda: runpy.run_path(str(tmp / "main.py"), run_name="__main__"), daemon=True)
    board.start()
    while not cams:
        time.sleep(0.05)
    cam = cams[0]

    def show(count, s):
        cam.count = count
        time.sleep(s)

    def press(long=False):
        with sketch.lock:
            if long:
                sketch.longs += 1
            else:
                sketch.presses += 1
        time.sleep(0.5)

    results = []

    def check(what, expect_door, expect_lock):
        state = __import__("json").loads(BUS.retained.get(config.TOPIC_MOTOR, "{}"))
        door = BUS.retained.get(config.TOPIC_DOOR)
        ok = door == expect_door and state.get("door") == expect_lock
        results.append(ok)
        print(f"  {'PASS' if ok else 'FAIL'}  {what}: board door={door}, lock={state.get('door')} "
              f"(expected {expect_door} / {expect_lock})")

    code = config.SECRET_CODE
    wrong = (code[0], code[1] % 5 + 1 if code[1] % 5 + 1 != code[0] else (code[1] + 1) % 5 + 1, code[2])
    print(f"code {code}, wrong attempt {wrong}")
    time.sleep(1.0)
    print("1. calibrate (long press, nothing on the paper)")
    show(None, 0.5)
    press(long=True)
    time.sleep(1.0)
    print(f"2. right code {code}: press, then show each digit for 1.5 s")
    press()
    for d in code:
        show(d, 1.5)
    show(None, 2.0)
    check("after the right code", "open", "open")
    print("3. press again: closes without a code")
    press()
    time.sleep(2.0)
    check("after pressing while open", "closed", "closed")
    print(f"4. wrong code {wrong}")
    press()
    for d in wrong:
        show(d, 1.5)
    show(None, 2.0)
    check("after the wrong code", "closed", "closed")
    print("5. right code again after a wrong one")
    press()
    for d in code:
        show(d, 1.5)
    show(None, 2.0)
    check("after the right code again", "open", "open")
    import json
    knows_pinky = config.PINKY in json.loads(Path(args.model).read_text(encoding="utf-8"))["classes"]
    if knows_pinky:
        special = config.SPECIAL_CODE
        print(f"6. pinky lockout: close, press, show a pinky, try the normal code, then the special code {special}")
        press()                                    # close
        time.sleep(1.5)
        press()
        show(code[0], 1.5)
        show(config.PINKY, 1.5)
        for d in code:
            show(d, 1.5)
        show(None, 1.0)
        check("normal code while locked out", "closed", "closed")
        for d in special:
            show(d, 1.5)
        show(None, 1.0)
        print("   (special code shown: back to the normal code)")
        for d in code:
            show(d, 1.5)
        show(None, 2.0)
        check("normal code after the special code", "open", "open")
    else:
        print("6. (pinky lockout not tested: this model has no 'pinky' answer)")
    stop.set()
    time.sleep(0.5)
    print(f"\n{sum(results)} of {len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
