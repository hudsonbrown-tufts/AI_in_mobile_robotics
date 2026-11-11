"""Laptop side of the safe: turns the LEGO Single Motor (the lock) when the board says so.

The UNO Q decides when the safe opens (button + finger code) and publishes
where the lock should be on MQTT (ME193/hudson/safe/door, "open" or "closed",
retained). This script connects to the motor over Bluetooth (the purple
Connection Card in config.py) and to the broker on the board, and turns the
motor OPEN_DEGREES in OPEN_DIRECTION to open, and back the same amount to close.

It remembers where the lock is in lock_state.json (the first time: closed),
so restarting it never turns the lock twice. If you move the lock by hand,
tell it with --set.

    python safe_laptop.py                  # run the lock (leave this running)
    python safe_laptop.py --set closed     # the lock is closed right now (no motion), then run
    python safe_laptop.py --test           # open, wait 2 s, close: check direction and angle
    python safe_laptop.py watch            # window: the board's camera crop + what the safe is doing
    python safe_laptop.py press            # the same as pressing the button on the board
    python safe_laptop.py calibrate        # recalibrate the paper on the board (nothing on it!)
    python safe_laptop.py --fake-motor     # no LEGO motor: just print what it would do (testing)
"""

import argparse
import base64
import importlib.util
import json
import socket
import threading
import time

import config
from mqttlib import MQTTClient

LOCK_FILE = config.DIR / "lock_state.json"
TOOLS_DIR = config.DIR.parent / "tools"


# ---------------------------------------------------------------- broker ------
def board_hosts():
    """The board's addresses from tools/board_secrets.py (or the example file)."""
    for name in ("board_secrets.py", "board_secrets.example.py"):
        path = TOOLS_DIR / name
        if path.exists():
            spec = importlib.util.spec_from_file_location("_safe_board_secrets", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return list(module.HOSTS)
    return []


def find_broker(timeout=2.0):
    """The first board address whose MQTT port answers, or None."""
    for host in board_hosts():
        try:
            socket.create_connection((host, config.MQTT_PORT), timeout=timeout).close()
            return host
        except OSError:
            continue
    return None


def connect_mqtt(broker=None, subscriptions=()):
    while True:
        host = broker or find_broker()
        if host:
            client = MQTTClient(broker=host, port=config.MQTT_PORT, client_id="")
            for topic, cb in subscriptions:
                client.subscribe(topic, cb)
            try:
                client.connect()
                if client.connected:
                    print(f"MQTT: connected to the broker at {host}")
                    return client
            except OSError as exc:
                print(f"MQTT: couldn't connect to {host}: {exc}")
        print("MQTT: no broker found at the board's addresses (tools/board_secrets.py HOSTS); retrying in 5 s")
        time.sleep(5)


# ---------------------------------------------------------------- the motor ---
class LegoLock:
    def __init__(self):
        import legoeducation as le
        self.le = le
        self.motor = None

    def connect(self):
        le = self.le
        color = getattr(le, f"LEGO_COLOR_{config.MOTOR_CARD_COLOR.upper()}")
        while self.motor is None or not self.motor.connected:
            print(f"LEGO: connecting to the Single Motor ({config.MOTOR_CARD_COLOR} card {config.MOTOR_CARD_SERIAL})...")
            m = le.SingleMotor()
            m.connect(card_color=color, card_serial=config.MOTOR_CARD_SERIAL)
            if m.connected:
                self.motor = m
                self.motor.motor_set_end_state(le.MOTOR_END_STATE_HOLD)    # hold the lock where it stops
                print("LEGO: connected")
            else:
                print("LEGO: not found; is the motor on and paired with the card? Retrying in 3 s")
                time.sleep(3)

    @property
    def connected(self):
        return self.motor is not None and self.motor.connected

    def turn(self, opening):
        le = self.le
        cw = config.OPEN_DIRECTION.lower() == "clockwise"
        if not opening:
            cw = not cw
        direction = le.MOTOR_MOVE_DIRECTION_CLOCKWISE if cw else le.MOTOR_MOVE_DIRECTION_COUNTERCLOCKWISE
        self.motor.motor_run_for_degrees(config.OPEN_DEGREES, direction=direction, speed=config.MOTOR_SPEED,
                                         blocking=True)

    def disconnect(self):
        if self.motor is not None:
            self.motor.disconnect()


class FakeLock:
    connected = True

    def connect(self):
        print("FAKE motor: no LEGO, just printing")

    def turn(self, opening):
        print(f"FAKE motor: turning {config.OPEN_DEGREES} deg "
              f"{config.OPEN_DIRECTION if opening else 'back'} ({'open' if opening else 'close'})")
        time.sleep(1.0)

    def disconnect(self):
        pass


# ---------------------------------------------------------------- the lock ----
def load_lock():
    try:
        door = json.loads(LOCK_FILE.read_text(encoding="utf-8")).get("door")
        return door if door in ("open", "closed") else "closed"
    except (FileNotFoundError, ValueError):
        return "closed"                       # first time: assume the lock starts closed


def save_lock(door):
    LOCK_FILE.write_text(json.dumps({"door": door, "t": time.time()}), encoding="utf-8")


class LockController:
    """Follows the board's door state: turns the motor whenever the lock isn't where it should be."""

    def __init__(self, lock, client=None):
        self.lock, self.client = lock, client
        self.door = load_lock()               # where the lock is
        self.wanted = None                    # where the board wants it
        self.moving = False
        self.wake = threading.Event()
        self.ignore_until = 0.0               # after --set: let the board hear it before following the board again

    def on_door(self, topic, payload):
        if payload in ("open", "closed") and time.monotonic() >= self.ignore_until:
            self.wanted = payload
            self.wake.set()

    def report(self):
        if self.client is not None:
            self.client.publish(config.TOPIC_MOTOR, json.dumps(
                {"door": self.door, "moving": self.moving, "connected": self.lock.connected, "t": round(time.time(), 1)}),
                retain=True)

    def step(self):
        """Do one move if needed. -> True if it moved."""
        if self.wanted is None or self.wanted == self.door:
            return False
        opening = self.wanted == "open"
        print(f"lock: {self.door} -> {self.wanted}")
        self.moving = True
        self.report()
        try:
            self.lock.turn(opening)
            self.door = "open" if opening else "closed"
            save_lock(self.door)
        except Exception as exc:          # Bluetooth dropped, motor off...
            print(f"LEGO: the move failed ({exc}); reconnecting")
            self.lock.connect()
        self.moving = False
        self.report()
        return True

    def run(self):
        self.report()
        last_report = 0.0
        while True:
            self.wake.wait(timeout=2.0)
            self.wake.clear()
            if not self.lock.connected:
                self.lock.connect()
            self.step()
            if time.monotonic() - last_report > 5:
                last_report = time.monotonic()
                self.report()


# ---------------------------------------------------------------- commands ----
def watch(client_factory):
    import cv2
    import numpy as np
    latest = {"state": None, "crop": None}

    def on_state(topic, payload):
        latest["state"] = json.loads(payload)

    def on_crop(topic, payload):
        buf = np.frombuffer(base64.b64decode(payload), np.uint8)
        latest["crop"] = cv2.imdecode(buf, cv2.IMREAD_COLOR)

    client = client_factory([(config.TOPIC_STATE, on_state), (config.TOPIC_CROP, on_crop)])
    print("watch: B = press the button, C = calibrate (nothing on the paper), Q = quit")
    while True:
        img = np.full((420, 760, 3), 30, np.uint8)
        if latest["crop"] is not None:
            img[10:298, 10:298] = cv2.resize(latest["crop"], (288, 288), interpolation=cv2.INTER_NEAREST)
        s = latest["state"] or {}
        lines = [f"safe: {s.get('mode', '?')}   door: {s.get('door', '?')}   matrix: {s.get('display', '?')}"
                 + ("   LOCKED OUT" if s.get("lockout") else ""),
                 f"digits entered: {s.get('digits_entered', 0)} / {s.get('code_length', 3)}"
                 + (f"   time left {s['time_left']:.0f} s" if s.get("time_left") is not None else ""),
                 f"hand: {s.get('hand')}   count: {s.get('count')}   conf: {s.get('conf', 0):.0%}"
                 f"   locked: {s.get('locked')}",
                 f"camera: {'ok' if s.get('camera_ok') else s.get('camera_error')}   calibrated: {s.get('calibrated')}"
                 f"   {s.get('fps', 0):.0f} fps   net {s.get('net_ms', 0):.0f} ms",
                 f"lock: {(s.get('motor') or {}).get('door', 'no motor report')}"
                 + (f"   PROBLEM: {s['motor_problem']}" if s.get("motor_problem") else "")]
        lines += ["recent:"] + ["  " + e for e in s.get("events", [])]
        for i, text in enumerate(lines):
            cv2.putText(img, text[:70], (310 if i < 5 else 10, 30 + 28 * i if i < 5 else 320 + 18 * (i - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5 if i < 5 else 0.45, (255, 255, 255), 1)
        cv2.imshow("finger safe (B = button, C = calibrate, Q = quit)", img)
        k = cv2.waitKey(100) & 0xFF
        if k == ord("q"):
            break
        if k == ord("b"):
            client.publish(config.TOPIC_CMD, "button")
        if k == ord("c"):
            client.publish(config.TOPIC_CMD, "calibrate")
    client.disconnect()
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="?", default="run", choices=["run", "watch", "press", "calibrate"])
    ap.add_argument("--set", choices=["open", "closed"], help="where the lock is right now (no motion)")
    ap.add_argument("--test", action="store_true", help="open, wait 2 s, close (no MQTT)")
    ap.add_argument("--fake-motor", action="store_true", help="no LEGO motor: print instead")
    ap.add_argument("--broker", help="broker address (default: the board, from tools/board_secrets.py)")
    args = ap.parse_args()

    def client_factory(subs=()):
        return connect_mqtt(args.broker, subs)

    if args.command == "watch":
        return watch(client_factory)
    if args.command in ("press", "calibrate"):
        client = client_factory()
        client.publish(config.TOPIC_CMD, "button" if args.command == "press" else "calibrate")
        time.sleep(0.5)
        client.disconnect()
        print(f"sent {args.command}")
        return

    if args.set:
        save_lock(args.set)
        print(f"lock_state.json: the lock is {args.set}")
    lock = FakeLock() if args.fake_motor else LegoLock()
    lock.connect()
    try:
        if args.test:
            print(f"test: open ({config.OPEN_DEGREES} deg {config.OPEN_DIRECTION}), then close")
            lock.turn(True)
            time.sleep(2)
            lock.turn(False)
            return
        ctl = LockController(lock)
        print(f"The lock is {ctl.door} (lock_state.json). Waiting for the board...")
        if args.set:   # the board's old (retained) door message mustn't turn the lock: ignore it briefly
            ctl.ignore_until = time.monotonic() + 3.0
        ctl.client = client_factory([(config.TOPIC_DOOR, ctl.on_door)])
        if args.set:   # tell the board too, so it agrees with the lock instead of turning it
            ctl.client.publish(config.TOPIC_CMD, f"door:{args.set}")
        ctl.run()
    except KeyboardInterrupt:
        pass
    finally:
        lock.disconnect()


if __name__ == "__main__":
    main()
