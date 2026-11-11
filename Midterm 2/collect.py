"""Take training photos fast, in a simple window (laptop only, see PORTING.md).

    python collect.py

1. Type the person's name (or pick one already in data/). Every person gets their own folder.
2. Pick the camera and press Open. You see the live feed with the box outlined in green.
3. With your hand OUT of the box, set the box: either Pick box and click its 4 corners on the
   camera picture (the camera is fixed, so this stays put), or Auto-find paper. Calibrate
   retakes the empty-box photo (and, if the box wasn't picked by hand, finds the paper again).
4. Pick a finger count (0 = a fist, right hand; "pinky" = only the little finger out, the
   lockout signal) and press Start burst: a short countdown,
   then one photo every "seconds between photos" until the burst size is reached.
   Move and turn your hand during a burst: variety teaches the network more than copies.
5. Pick the next count and repeat. Undo deletes the last burst.

A photo is only saved when the hand check agrees (a hand for 0-5, nothing for
"empty box"), so a burst that starts before your hand is in place doesn't save
junk. Keyboard (when not typing in a box): 0-5, P (pinky), E, Space = start/stop, U, C.
Photos are saved as data/<person>/<label>/<session>_<n>.png, SAVE_SIZE crops of the box.
"""

import os
import sys
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")     # no warnings for camera slots with nothing in them
import cv2  # noqa: E402
from PIL import Image, ImageTk  # noqa: E402

import config  # noqa: E402
import dataset  # noqa: E402
import paper_box as P  # noqa: E402
from camera import open_camera  # noqa: E402

FEED_W, FEED_H = 640, 480
CROP_SHOW = 240
if sys.platform == "win32":
    try:  # sharp text with Windows display scaling
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass


def find_cameras(max_index=5):
    """Camera indexes that give a picture (opening each one takes a moment)."""
    found = []
    for i in range(max_index + 1):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(i)
        if cap.isOpened() and cap.read()[0]:
            found.append(str(i))
        cap.release()
    return found


class CameraThread:
    """Reads frames on a background thread so the window never freezes; .latest is the newest frame."""

    def __init__(self, source):
        self.cam = open_camera(source)
        self.latest = None
        self.running = True
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while self.running:
            ok, frame = self.cam.read()
            if ok:
                self.latest = frame
            else:
                time.sleep(0.05)

    def set_fake_count(self, label):
        if hasattr(self.cam, "auto"):           # fake camera: draw what's being photographed
            self.cam.auto = False
            self.cam.count = None if label == "empty" else (label if label == config.PINKY else int(label))

    def stop(self):
        self.running = False
        time.sleep(0.1)
        self.cam.release()


class CollectApp(tk.Tk):
    def __init__(self, data_dir=config.DATA_DIR):
        super().__init__()
        self.title("Finger photos: collect")
        self.data_dir = data_dir
        self.camera = None
        self.box = P.BoxCropper()
        self.burst = None
        self.last_burst = []
        self.totals = {}
        self.totals_at = 0.0
        self.frame = self.crop = None
        self._found = None
        self._build()
        self.bind_all("<Key>", self.on_key)
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(100, self.scan_cameras)
        self.after(33, self.tick)

    # ------------------------------------------------------------ layout -----
    def _build(self):
        top = ttk.Frame(self, padding=8)
        top.pack(fill="x")
        ttk.Label(top, text="Person:", font=("Segoe UI", 11)).pack(side="left")
        people = sorted({p.person for p in dataset.load_photos(self.data_dir)})
        self.person = tk.StringVar(value=people[0] if people else "")
        ttk.Combobox(top, textvariable=self.person, values=people, width=16, font=("Segoe UI", 11)).pack(side="left", padx=4)
        ttk.Label(top, text="   Camera:", font=("Segoe UI", 11)).pack(side="left")
        self.cam_choice = tk.StringVar(value=str(config.CAMERA_INDEX))
        self.cam_box = ttk.Combobox(top, textvariable=self.cam_choice, values=["searching..."], width=10,
                                    state="readonly", font=("Segoe UI", 11))
        self.cam_box.pack(side="left", padx=4)
        ttk.Button(top, text="Open", command=self.open_selected).pack(side="left")
        ttk.Button(top, text="Find cameras", command=self.scan_cameras).pack(side="left", padx=4)
        ttk.Button(top, text="Pick box (click 4 corners)", command=self.start_picking).pack(side="left", padx=(16, 0))
        ttk.Button(top, text="Calibrate (hand out)", command=self.calibrate).pack(side="left", padx=4)
        ttk.Button(top, text="Auto-find paper", command=self.auto_find).pack(side="left")

        mid = ttk.Frame(self, padding=(8, 0))
        mid.pack(fill="both", expand=True)
        self.feed = tk.Label(mid, bg="#222222", width=FEED_W, height=FEED_H, cursor="crosshair")
        self.feed.pack(side="left")
        self.feed.bind("<Button-1>", self.on_feed_click)
        self.clicks = None                          # a list of (x, y) in camera pixels while picking the box
        side = ttk.Frame(mid, padding=(10, 0))
        side.pack(side="left", fill="y")
        self.crop_view = tk.Label(side, bg="#222222", width=CROP_SHOW, height=CROP_SHOW)
        self.crop_view.pack()
        self.hand_label = tk.Label(side, text="", font=("Segoe UI", 11, "bold"))
        self.hand_label.pack(pady=(4, 8))

        ttk.Label(side, text="Finger count to photograph (right hand):", font=("Segoe UI", 10)).pack(anchor="w")
        row = ttk.Frame(side)
        row.pack(anchor="w", pady=2)
        self.label = tk.StringVar(value="1")
        for lab in dataset.LABELS:
            text = "empty box" if lab == "empty" else (f"{lab} (fist)" if lab == "0" else lab)
            tk.Radiobutton(row, text=text, variable=self.label, value=lab, indicatoron=0,
                           width=8 if lab in ("0", "empty") else (6 if lab == config.PINKY else 3),
                           font=("Segoe UI", 12), selectcolor="#cfe3ff", command=self.on_label).pack(side="left", padx=1)

        opts = ttk.Frame(side)
        opts.pack(anchor="w", pady=6)
        ttk.Label(opts, text="photos per burst").grid(row=0, column=0, sticky="w")
        self.burst_n = tk.IntVar(value=40)
        ttk.Spinbox(opts, from_=5, to=500, textvariable=self.burst_n, width=6).grid(row=0, column=1, padx=4)
        ttk.Label(opts, text="seconds between photos").grid(row=1, column=0, sticky="w")
        self.interval = tk.DoubleVar(value=config.CAPTURE_INTERVAL_S)
        ttk.Spinbox(opts, from_=0.05, to=5, increment=0.05, textvariable=self.interval, width=6).grid(row=1, column=1, padx=4)

        btns = ttk.Frame(side)
        btns.pack(anchor="w", pady=4)
        self.start_btn = tk.Button(btns, text="Start burst", font=("Segoe UI", 12, "bold"), bg="#cfe3ff",
                                   width=12, command=self.toggle_burst)
        self.start_btn.pack(side="left")
        tk.Button(btns, text="Undo last burst", font=("Segoe UI", 11), command=self.undo).pack(side="left", padx=6)
        self.status = tk.Label(side, text="", font=("Segoe UI", 13, "bold"), anchor="w", justify="left", wraplength=420)
        self.status.pack(fill="x", pady=(6, 4))

        cols = ["person"] + dataset.LABELS
        self.table = ttk.Treeview(side, columns=cols, show="headings", height=6)
        for c in cols:
            self.table.heading(c, text=c)
            self.table.column(c, width=100 if c == "person" else 52, anchor="center")
        self.table.pack(fill="x")
        self.message = tk.Label(self, text="", font=("Segoe UI", 10), anchor="w", padx=8)
        self.message.pack(fill="x", pady=(4, 8))

    # ------------------------------------------------------------ camera -----
    def scan_cameras(self):
        self.cam_box.config(values=["searching..."])
        self.say("Looking for cameras...")
        self._found = None

        def work():                     # Tk can't be touched from this thread: tick() picks up the result
            self._found = find_cameras()
        threading.Thread(target=work, daemon=True).start()

    def _cameras_found(self, found):
        values = found + ["fake"]
        self.cam_box.config(values=values)
        if self.cam_choice.get() not in values:
            self.cam_choice.set(found[-1] if found else "fake")
        self.say(f"Cameras found: {', '.join(found) or 'none'} ('fake' = drawn hands, for testing). "
                 "Pick one and press Open.")
        if self.camera is None and self.cam_choice.get() in found:
            self.open_selected()

    def open_selected(self):
        source = self.cam_choice.get()
        if source in ("", "searching..."):
            return
        if self.camera is not None:
            self.camera.stop()
            self.camera = None
        try:
            self.camera = CameraThread(source)
            self.camera.set_fake_count(self.label.get())
            self.say(f"Camera {source} open." + ("" if self.box.fixed else " Take your hand out and press Calibrate."))
        except RuntimeError as exc:
            messagebox.showerror("Camera", str(exc), parent=self)

    def calibrate(self):
        """Hand out of the box: retake the empty-box photo (and find the paper again, unless the box was picked)."""
        if self.frame is None:
            self.say("No camera picture yet.")
            return
        if self.box.calibrate(self.frame):
            self.say("Empty-box photo retaken; the picked box is kept." if self.box.manual else
                     "Box calibrated. Keep the camera and paper still (calibrate again if they move).")
        else:
            self.say("No white paper found: check it is in view, on a darker surface (or use Pick box).")

    def auto_find(self):
        """Forget a picked box and find the paper automatically again."""
        self.box.forget_manual()
        self.calibrate()

    def start_picking(self):
        if self.frame is None:
            self.say("Open the camera first.")
            return
        self.clicks = []
        self.say("Take your hand out of the box, then click its 4 corners on the camera picture (any order). "
                 "Esc cancels.")

    def on_feed_click(self, event):
        if self.clicks is None or self.frame is None:
            return
        h, w = self.frame.shape[:2]
        self.clicks.append((event.x * w / FEED_W, event.y * h / FEED_H))     # feed pixels -> camera pixels
        if len(self.clicks) < 4:
            self.say(f"Corner {len(self.clicks)} of 4 picked. Click the next one (Esc cancels).")
            return
        self.box.set_manual(self.frame, self.clicks)
        self.clicks = None
        self.say("Box picked by hand and saved. It stays fixed: Calibrate now only retakes the empty-box photo "
                 "(the box must be empty when you do).")

    # ------------------------------------------------------------ bursts -----
    def person_name(self):
        return self.person.get().strip().lower().replace(" ", "_")

    def toggle_burst(self):
        if self.burst is not None:
            self.end_burst("Stopped")
            return
        if not self.person_name():
            messagebox.showinfo("Person", "Type whose hand this is first.", parent=self)
            return
        if self.crop is None:
            self.say("No white paper found: check it is in view, on a darker surface.")
            return
        now = time.monotonic()
        self.burst = {"session": dataset.new_session(), "start_at": now + config.COUNTDOWN_S,
                      "next_at": now + config.COUNTDOWN_S, "paths": [], "skipped": 0,
                      "label": self.label.get(), "person": self.person_name(), "n": int(self.burst_n.get())}
        self.start_btn.config(text="Stop burst", bg="#f4c7c3")

    def end_burst(self, how):
        b, self.burst = self.burst, None
        self.last_burst = b["paths"]
        self.start_btn.config(text="Start burst", bg="#cfe3ff")
        self.bell()
        self.say(f"{how}: saved {len(b['paths'])} photos of '{b['label']}' for {b['person']}. "
                 "Pick the next count and Start.")
        self.totals_at = 0.0

    def undo(self):
        if self.burst is not None or not self.last_burst:
            return
        for p in self.last_burst:
            p.unlink(missing_ok=True)
        self.say(f"Deleted the last burst ({len(self.last_burst)} photos).")
        self.last_burst = []
        self.totals_at = 0.0

    def step_burst(self, hand, now):
        b = self.burst
        if now < b["start_at"]:
            return f"Get ready...  {b['start_at'] - now:.0f}", "#c77800"
        want_hand = b["label"] != "empty"
        if self.crop is not None and now >= b["next_at"]:
            b["next_at"] = now + max(0.02, float(self.interval.get()))
            if hand == want_hand:
                b["paths"].append(dataset.save_photo(self.crop, b["person"], b["label"], b["session"],
                                                     len(b["paths"]), self.data_dir))
                b["skipped"] = 0
            else:
                b["skipped"] += 1
        if len(b["paths"]) >= b["n"]:
            self.end_burst("Done")
            return "Burst done", "#2e9d4f"
        warn = ""
        if b["skipped"] >= 3:
            warn = "\n(no hand seen: not saving)" if want_hand else "\n(box not empty: not saving)"
        return f"RECORDING  {len(b['paths'])} / {b['n']}{warn}", "#d63a2f" if not warn else "#c77800"

    # ------------------------------------------------------------ loop -------
    def tick(self):
        now = time.monotonic()
        if self._found is not None:
            found, self._found = self._found, None
            self._cameras_found(found)
        frame = None if self.camera is None else self.camera.latest
        hand = False
        if frame is not None:
            self.frame = frame
            self.crop, corners = self.box.crop(frame)
            hand = self.crop is not None and P.has_hand(self.crop, self.box.empty)
            show = cv2.resize(frame, (FEED_W, FEED_H))
            sx, sy = FEED_W / frame.shape[1], FEED_H / frame.shape[0]
            if self.clicks is not None:                 # picking: show the corners clicked so far
                pts = [(int(x * sx), int(y * sy)) for x, y in self.clicks]
                for i, p in enumerate(pts):
                    cv2.circle(show, p, 6, (0, 0, 255), -1)
                    if i:
                        cv2.line(show, pts[i - 1], p, (0, 0, 255), 2)
                cv2.putText(show, f"click corner {len(pts) + 1} of 4", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (0, 0, 255), 2)
            elif corners is not None:
                P.draw_box(show, corners * [sx, sy], (60, 200, 60) if self.box.fixed else (0, 160, 255))
                if self.box.manual:
                    cv2.putText(show, "box picked by hand", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 200, 60), 2)
            self._show(self.feed, show)
            if self.crop is not None:
                self._show(self.crop_view, cv2.resize(self.crop, (CROP_SHOW, CROP_SHOW), interpolation=cv2.INTER_NEAREST))
            self.hand_label.config(text="hand in the box" if hand else "box empty",
                                   fg="#2e9d4f" if hand else "#777777")
        if self.burst is not None:
            text, color = self.step_burst(hand, now)
        else:
            lab = self.label.get()
            text = f"Ready: '{'empty box' if lab == 'empty' else lab}'. Press Start burst (or Space)."
            color = "#555555"
        self.status.config(text=text, fg=color)
        if now - self.totals_at > 1.0:
            self.refresh_table()
            self.totals_at = now
        self.after(33, self.tick)

    def _show(self, widget, bgr):
        img = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        widget.config(image=img, width=bgr.shape[1], height=bgr.shape[0])
        widget.image = img                      # keep a reference, or Tk drops the picture

    def refresh_table(self):
        totals = dataset.counts(dataset.load_photos(self.data_dir))
        self.table.delete(*self.table.get_children())
        for person, row in sorted(totals.items()):
            self.table.insert("", "end", values=[person] + [row[lab] for lab in dataset.LABELS])
        if len(totals) > 1:
            self.table.insert("", "end", values=["everyone"] + [sum(r[lab] for r in totals.values())
                                                                 for lab in dataset.LABELS])

    def on_label(self):
        if self.camera is not None:
            self.camera.set_fake_count(self.label.get())

    def on_key(self, event):
        if event.widget.winfo_class() in ("Entry", "TEntry", "TCombobox", "TSpinbox", "Spinbox"):
            return                              # typing a name or a number
        k = event.keysym.lower()
        if self.burst is None and (k in [str(c) for c in config.CLASSES if c != config.PINKY] or k in ("e", "p")):
            self.label.set({"e": "empty", "p": config.PINKY}.get(k, k))
            self.on_label()
        elif k == "space":
            self.toggle_burst()
        elif k == "u":
            self.undo()
        elif k == "c":
            self.calibrate()
        elif k == "escape" and self.clicks is not None:
            self.clicks = None
            self.say("Picking cancelled; the box is unchanged.")

    def say(self, text):
        self.message.config(text=text)

    def on_close(self):
        if self.camera is not None:
            self.camera.stop()
        self.destroy()


if __name__ == "__main__":
    CollectApp().mainloop()
