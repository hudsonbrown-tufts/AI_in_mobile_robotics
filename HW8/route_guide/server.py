"""HW8 route guide server: the two phone pages, walk recording, DAgger, training, guiding.

Normally it runs ON THE UNO Q, in its own Docker container next to the stair
step tracker app (deploy_guide.py puts it there; it restarts by itself after a
reboot). The phone only needs the board's WiFi address:

  http://<board>:8080/train   type in the route, record walks (demonstration or DAgger), Train
  http://<board>:8080/guide   the guide: "Turn left", "Walk 5 more steps", ...

It can also run on the laptop (for testing), talking to the board's broker:

    .venv/Scripts/python HW8/route_guide/server.py [--route route2]

The stair step tracker app is unchanged. This server listens to its MQTT
messages (state ~4/s, raw IMU rows 5/s), the same as the tracker's GUI does.
For laptop training (laptop_train.py) it also serves the walks
(/api/export, /api/export/walk?name=...) and takes a trained model (POST /api/model).
"""

import argparse
import json
import mimetypes
import signal
import socket
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

import settings
import route as R
import features as Fe
import policy as P
from mqttlib import MQTTClient   # the stair step tracker's helper (a copy of it on the board)


class Hub:
    """Everything the web pages read and change. All access goes through self.lock."""

    def __init__(self, route_name):
        self.lock = threading.RLock()
        self.route_name = route_name
        self.dir = R.route_dir(route_name)
        (self.dir / "walks").mkdir(parents=True, exist_ok=True)
        self.tracker = Fe.FeatureTracker()
        self.preroll = deque()                 # recent events (for the start of a walk log)
        self.state_time = 0.0
        self.last_state = {}
        self.mqtt = None
        self.broker = None
        self.recording = None                  # dict while a training walk is being recorded
        self.guide = None                      # dict while the guide is running
        self.policy = None
        self.train_job = None
        self.load_policy()

    # ------------------------------------------------------------ model
    def load_policy(self):
        path = self.dir / "model.json"
        try:
            pol = P.Policy.load(path)
        except FileNotFoundError:
            pol = None
        except Exception as exc:              # e.g. trained for an older route
            print(f"Couldn't load {path}: {exc}")
            pol = None
        route_now = R.load(self.route_name)
        if pol is not None and route_now and R.structure(pol.segments) != R.structure(route_now["segments"]):
            print("The saved model was trained for a different route: ignoring it until you train again.")
            pol = None
        self.policy = pol

    # ------------------------------------------------------------ MQTT
    def connect_loop(self):
        while True:
            if self.mqtt is not None and self.mqtt.connected:
                time.sleep(2)
                continue
            host = settings.find_broker()
            if host:
                client = MQTTClient(broker=host, port=settings.PORT)
                client.subscribe(settings.TOPIC_STATE, lambda t, p: self.on_message("state", p))
                client.subscribe(settings.TOPIC_RAW, lambda t, p: self.on_message("raw", p))
                try:
                    client.connect()
                    if client.connected:
                        if self.mqtt is not None:
                            try:
                                self.mqtt.disconnect()
                            except Exception:
                                pass
                        self.mqtt, self.broker = client, host
                        print(f"MQTT: connected to the broker at {host}", flush=True)
                        continue
                    client.disconnect()
                except Exception as exc:
                    print(f"MQTT: couldn't connect to {host}: {exc}")
            time.sleep(5)

    def on_message(self, kind, payload):
        try:
            msg = json.loads(payload)
        except ValueError:
            return
        now = time.time()
        with self.lock:
            if kind == "raw":
                ev = {"e": "raw", "t": round(now, 3), "seq": msg["seq"], "rows": msg["rows"]}
                self.tracker.add_raw(msg["seq"], msg["rows"])
            else:
                if "steps" not in msg:            # board with no model: nothing to use
                    self.state_time = now
                    self.last_state = msg
                    return
                ev = {"e": "state", "t": round(now, 3), "msg": slim_state(msg)}
                self.tracker.add_state(msg)
                self.state_time = now
                self.last_state = msg
            self.preroll.append(ev)
            while self.preroll and now - self.preroll[0]["t"] > settings.PREROLL_S:
                self.preroll.popleft()
            rec = self.recording
            if rec is not None:
                rec["write"](ev)
                if kind == "state":
                    x = self.tracker.features(rec["origin"])
                    rec["x"] = x
                    rec["ticks"] += 1
                    if rec["follower"] is not None:
                        rec["instr"] = rec["follower"].step(x)
                        if rec["instr"]["k"] != rec["shown"]:
                            rec["shown"] = rec["instr"]["k"]
                            rec["write"]({"e": "shown", "t": round(now, 3), "k": rec["shown"]})
                        if rec["shown"] != rec["k"]:
                            rec["wrong_ticks"] += 1
            g = self.guide
            if g is not None and kind == "state" and g["follower"] is not None:
                g["instr"] = g["follower"].step(self.tracker.features(g["origin"]))

    @property
    def online(self):
        return time.time() - self.state_time < settings.STATE_TIMEOUT_S

    # ------------------------------------------------------------ route + walks
    def walks(self):
        out = []
        for path in sorted((self.dir / "walks").glob("walk_*.jsonl")):
            meta = {}
            side = path.with_suffix(".json")
            if side.exists():
                try:
                    meta = json.loads(side.read_text(encoding="utf-8"))
                except ValueError:
                    pass
            out.append({"name": path.stem, **meta})
        return out

    def save_route(self, segments):
        with self.lock:
            if self.recording is not None:
                raise ValueError("Stop the walk first.")
            new = R.clean(segments)
            old = R.load(self.route_name)
            if self.walks() and old and R.structure(old["segments"]) != R.structure(new):
                raise ValueError("Walks were recorded with the old steps. You can change counts, but to change "
                                 "the steps themselves, delete the walks first (or use a new route name).")
            data = R.save(self.route_name, new)
            if self.policy is not None and R.structure(self.policy.segments) != R.structure(new):
                self.policy = None
            elif self.policy is not None:
                self.policy.segments = data["segments"]     # new counts show at once
            return data

    def start_walk(self, mode):
        with self.lock:
            route_data = R.load(self.route_name)
            if route_data is None:
                raise ValueError("Type in and save the route first.")
            if self.recording is not None:
                raise ValueError("A walk is already being recorded.")
            if not self.online:
                raise ValueError("The board is offline (no tracker messages). Is the stair step tracker running?")
            walks = self.walks()
            if len(walks) >= settings.MAX_WALKS:
                raise ValueError(f"Already {settings.MAX_WALKS} walks: delete one to record another.")
            if mode == "dagger" and self.policy is None:
                raise ValueError("No trained model yet: record a demonstration walk and Train first.")
            used = {int(w["name"].split("_")[1]) for w in walks}
            n = next(i for i in range(1, 100) if i not in used)
            path = self.dir / "walks" / f"walk_{n:02d}.jsonl"
            f = open(path, "w", encoding="utf-8")

            def write(ev, f=f):
                f.write(json.dumps(ev, separators=(",", ":")) + "\n")

            for ev in self.preroll:
                write(ev)
            now = time.time()
            write({"e": "start", "t": round(now, 3), "mode": mode})
            write({"e": "label", "t": round(now, 3), "k": 0})
            follower = P.RouteFollower(self.policy) if mode == "dagger" else None
            self.recording = {"path": path, "file": f, "write": write, "mode": mode, "t0": now,
                              "origin": self.tracker.snapshot(), "k": 0, "follower": follower, "shown": -1,
                              "instr": None, "x": np.zeros(Fe.N_FEATURES), "ticks": 0, "wrong_ticks": 0,
                              "segments": route_data["segments"], "taps": 0}
            if follower is not None:
                write({"e": "shown", "t": round(now, 3), "k": 0})
                self.recording["shown"] = 0
            return path.stem

    def set_label(self, k):
        with self.lock:
            rec = self.recording
            if rec is None:
                raise ValueError("No walk is being recorded.")
            k = int(max(0, min(len(rec["segments"]) - 1, k)))
            if k != rec["k"]:
                rec["k"] = k
                rec["taps"] += 1
                rec["write"]({"e": "label", "t": round(time.time(), 3), "k": k})
            return k

    def stop_walk(self, save):
        with self.lock:
            rec, self.recording = self.recording, None
            if rec is None:
                return None
            rec["write"]({"e": "stop", "t": round(time.time(), 3)})
            rec["file"].close()
            path = rec["path"]
            if not save:
                path.unlink(missing_ok=True)
                return {"saved": False}
            K = len(rec["segments"])
            meta = {"mode": rec["mode"], "seconds": round(time.time() - rec["t0"], 1),
                    "steps": round(float(rec["x"][0]), 1), "ticks": rec["ticks"],
                    "reached": rec["k"] + 1, "K": K, "arrived": rec["k"] == K - 1,
                    "wrong_ticks": rec["wrong_ticks"], "recorded": time.strftime("%Y-%m-%d %H:%M:%S")}
            path.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
            return {"saved": True, "name": path.stem, **meta}

    def delete_walk(self, name):
        with self.lock:
            if self.recording is not None:
                raise ValueError("Stop the walk first.")
            if not name.startswith("walk_") or "/" in name or "\\" in name:
                raise ValueError("bad walk name")
            for p in (self.dir / "walks" / f"{name}.jsonl", self.dir / "walks" / f"{name}.json"):
                p.unlink(missing_ok=True)

    # ------------------------------------------------------------ training
    def start_training(self):
        with self.lock:
            if self.train_job and self.train_job["running"]:
                raise ValueError("Already training.")
            if self.recording is not None:
                raise ValueError("Stop the walk first.")
            job = {"running": True, "log": [], "error": None, "done_at": None}
            self.train_job = job

        def log(text=""):
            for line in str(text).splitlines() or [""]:
                job["log"].append(line)

        def run():
            try:
                import train_policy                       # imported here: torch takes a few seconds
                model_json, report = train_policy.train_all(self.route_name, log=log)
                train_policy.install(self.route_name, model_json, report)
                with self.lock:
                    self.load_policy()
                log("Installed: the next DAgger walk and the guide use this model.")
            except Exception as exc:
                job["error"] = str(exc)
                log(f"Training failed: {exc}")
            finally:
                job["running"] = False
                job["done_at"] = time.time()

        threading.Thread(target=run, daemon=True).start()

    def install_model(self, model_json, report):
        """A model trained elsewhere (laptop_train.py): check it fits this route, then install it."""
        with self.lock:
            route_now = R.load(self.route_name)
            if route_now is None:
                raise ValueError("No route on the board.")
            if R.structure(model_json["route"]["segments"]) != R.structure(route_now["segments"]):
                raise ValueError("That model was trained for different route steps.")
            P.Policy(model_json)                       # does it load? (shapes, feature count)
            if self.train_job and self.train_job["running"]:
                raise ValueError("The board is training right now.")
        import train_policy
        train_policy.install(self.route_name, model_json, report or {})
        with self.lock:
            self.load_policy()
            lines = [f"Installed a model trained on the laptop ({model_json.get('created')}, "
                     f"{len(model_json.get('walks', []))} walks, {model_json.get('backend', '?')})."]
            for v in model_json.get("validation", []):
                lines.append(f"  held-out {v['walk']}: follower {v['follow_acc']:.0%}"
                             + ("" if v["arrived"] else ", did NOT arrive"))
            self.train_job = {"running": False, "error": None, "done_at": time.time(), "log": lines}
        return self.policy.created if self.policy else None

    def export_list(self):
        with self.lock:
            return {"route_name": self.route_name, "route": R.load(self.route_name),
                    "walks": self.walks(), "recording": self.recording is not None}

    def walk_file(self, name):
        if not name.startswith("walk_") or any(c in name for c in "/\\") or ".." in name:
            raise ValueError("bad walk name")
        with self.lock:
            if self.recording is not None and self.recording["path"].stem == name:
                raise ValueError("that walk is still being recorded")
        path = self.dir / "walks" / f"{name}.jsonl"
        if not path.exists():
            raise ValueError("no such walk")
        return path

    # ------------------------------------------------------------ guide
    def start_guide(self):
        with self.lock:
            if self.policy is None:
                raise ValueError("No trained model for this route yet.")
            if self.recording is not None:
                raise ValueError("A training walk is being recorded.")
            f = P.RouteFollower(self.policy)
            self.guide = {"origin": self.tracker.snapshot(), "follower": f, "instr": f.instruction(0.0),
                          "t0": time.time()}

    def stop_guide(self):
        with self.lock:
            self.guide = None

    # ------------------------------------------------------------ status
    def board_status(self):
        return {"online": self.online, "mqtt": bool(self.mqtt and self.mqtt.connected), "broker": self.broker,
                "age_s": round(time.time() - self.state_time, 1) if self.state_time else None,
                "stairs_model": bool(self.last_state.get("stairs_model")),
                "imu_ok": self.last_state.get("imu_ok", True)}

    def status(self):
        with self.lock:
            route_data = R.load(self.route_name)
            rec = self.recording
            origin = rec["origin"] if rec else (self.guide["origin"] if self.guide else self.tracker.snapshot())
            out = {"route_name": self.route_name, "route": route_data, "board": self.board_status(),
                   "live": self.tracker.live(origin), "walks": self.walks(), "max_walks": settings.MAX_WALKS,
                   "model": None, "recording": None, "train": None}
            if self.policy is not None:
                m = self.policy.model
                out["model"] = {"created": m.get("created"), "walks": m.get("walks"), "train_acc": m.get("train_acc"),
                                "validation": m.get("validation")}
            if rec is not None:
                segs = rec["segments"]
                k = rec["k"]
                out["recording"] = {"mode": rec["mode"], "name": rec["path"].stem, "k": k, "K": len(segs),
                                    "seconds": round(time.time() - rec["t0"], 1), "ticks": rec["ticks"],
                                    "expert_text": R.text(segs[k]), "expert_icon": R.icon(segs[k]),
                                    "model": rec["instr"],
                                    "disagree": rec["instr"] is not None and rec["instr"]["k"] != k}
            if self.train_job is not None:
                j = self.train_job
                out["train"] = {"running": j["running"], "error": j["error"], "log": j["log"][-400:]}
            return out

    def guide_status(self):
        with self.lock:
            g = self.guide
            return {"board": self.board_status(), "ready": self.policy is not None,
                    "route_name": self.route_name,
                    "active": g is not None, "instr": g["instr"] if g else None,
                    "seconds": round(time.time() - g["t0"]) if g else None,
                    "steps": round(float(self.tracker.features(g["origin"])[0])) if g else None}


def slim_state(msg):
    """The tracker state fields the route guide uses (keeps the walk logs small)."""
    keys = ("steps", "steps_sd", "dist_m", "height_m", "up_m", "down_m", "climb", "climb_sd", "cadence_spm",
            "speed", "terrain", "stairs_model", "rows_total", "dropped")
    return {k: msg[k] for k in keys if k in msg}


# ---------------------------------------------------------------- HTTP -------

def make_handler(hub):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):       # quiet: the phones poll several times a second
            pass

        def send_json(self, obj, code=200):
            body = json.dumps(obj, default=_json_default).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def send_file(self, path):
            if not path.is_file():
                self.send_error(404)
                return
            body = path.read_bytes()
            self.send_response(200)
            ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            if ctype.startswith("text/") or ctype.endswith("javascript"):
                ctype += "; charset=utf-8"
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            p = self.path.split("?")[0]
            if p in ("/", "/index.html"):
                return self.send_file(settings.WEB_DIR / "index.html")
            if p in ("/train", "/guide"):
                return self.send_file(settings.WEB_DIR / f"{p[1:]}.html")
            if p.startswith("/static/"):
                name = p[len("/static/"):]
                if "/" in name or "\\" in name or name.startswith("."):
                    return self.send_error(404)
                return self.send_file(settings.WEB_DIR / name)
            if p == "/api/status":
                return self.send_json(hub.status())
            if p == "/api/guide":
                return self.send_json(hub.guide_status())
            if p == "/api/export":
                return self.send_json(hub.export_list())
            if p == "/api/export/walk":
                name = parse_qs(urlparse(self.path).query).get("name", [""])[0]
                try:
                    return self.send_file(hub.walk_file(name))
                except ValueError as exc:
                    return self.send_json({"error": str(exc)}, 400)
            self.send_error(404)

        def do_POST(self):
            p = self.path.split("?")[0]
            try:
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}") if n else {}
            except ValueError:
                return self.send_json({"error": "bad JSON"}, 400)
            try:
                if p == "/api/route":
                    return self.send_json({"route": hub.save_route(body.get("segments", []))})
                if p == "/api/walk/start":
                    return self.send_json({"name": hub.start_walk(body.get("mode", "demo"))})
                if p == "/api/walk/next":
                    with hub.lock:
                        k = hub.recording["k"] + 1 if hub.recording else 0
                    return self.send_json({"k": hub.set_label(k)})
                if p == "/api/walk/back":
                    with hub.lock:
                        k = hub.recording["k"] - 1 if hub.recording else 0
                    return self.send_json({"k": hub.set_label(k)})
                if p == "/api/walk/set":
                    return self.send_json({"k": hub.set_label(int(body["k"]))})
                if p == "/api/walk/stop":
                    return self.send_json(hub.stop_walk(bool(body.get("save", True))) or {})
                if p == "/api/walk/delete":
                    hub.delete_walk(str(body.get("name", "")))
                    return self.send_json({"ok": True})
                if p == "/api/train":
                    hub.start_training()
                    return self.send_json({"ok": True})
                if p == "/api/guide/start":
                    hub.start_guide()
                    return self.send_json(hub.guide_status())
                if p == "/api/guide/stop":
                    hub.stop_guide()
                    return self.send_json({"ok": True})
                if p == "/api/model":
                    return self.send_json({"created": hub.install_model(body["model"], body.get("report"))})
            except (ValueError, KeyError, TypeError) as exc:
                return self.send_json({"error": str(exc)}, 400)
            self.send_error(404)

    return Handler


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def own_address(toward):
    """This computer's address on the network that reaches `toward`; no packets are sent.

    Only used for the startup message, so it never fails. On the board's own WiFi
    (board_wifi.py hotspot) there is no default route, so 192.168.1.1 is
    "unreachable" and the hostname doesn't resolve; that used to crash the
    server at every boot. 10.42.0.2 (a phone on the hotspot) finds the board's
    hotspot address instead."""
    for target in (toward, "10.42.0.2", "192.168.1.1"):
        if not target:
            continue
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect((target, 1))
                return s.getsockname()[0]
        except OSError:
            pass
    try:
        return socket.gethostbyname(socket.gethostname())
    except OSError:
        return "<board>"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--route", default=settings.DEFAULT_ROUTE, help="route name (its own folder in data/)")
    ap.add_argument("--port", type=int, default=settings.HTTP_PORT)
    args = ap.parse_args()
    hub = Hub(args.route)
    threading.Thread(target=hub.connect_loop, daemon=True).start()
    server = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(hub))
    if settings.ON_BOARD:
        ip = own_address(None)
    else:
        hosts = settings.broker_candidates()
        ip = own_address(hosts[0] if hosts else None)
    print(f"Route guide for route '{args.route}' running {'on the UNO Q' if settings.ON_BOARD else 'on this laptop'}"
          + (f" (model {hub.policy.created})" if hub.policy else " (no model yet)"), flush=True)
    print(f"On the phone (same WiFi):  http://{ip}:{args.port}/train   and   http://{ip}:{args.port}/guide", flush=True)

    def on_term(signum, frame):              # docker stop: save a walk in progress, then exit
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, on_term)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        with hub.lock:
            if hub.recording is not None:
                hub.stop_walk(save=True)
        server.server_close()


if __name__ == "__main__":
    main()
