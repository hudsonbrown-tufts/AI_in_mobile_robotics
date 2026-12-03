"""GUI for the flag attention model (flag_attention.py).

Left, "Ask the model": pick a region, click colors to build the start of a flag,
and the model answers with the next stripe: a bar for every color (and END),
which earlier tokens the attention head looked at, and the real flags that
start the same way. "Add top guess" and "Complete the flag" let the model
draw the rest.

Right, "Training": change the model size, epochs, learning rate, weight
decay and random seed, press Retrain, and watch the loss go down. Tick "Test
on unseen flags" for the honest score (5-fold cross-validation, against two
counting baselines). Save the new model to JSON, or load one.

    .venv/Scripts/python "Class 8/flag_gui.py"
"""

import json
import queue
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import flag_attention as FA

COLOR_HEX = {"red": "#C91A09", "orange": "#FE8A18", "yellow": "#F2CD37", "green": "#237841",
             "blue": "#0055BF", "white": "#FFFFFF", "black": "#1B2A34", "END": "#9AA0A6"}
TEXT_ON = {"yellow": "black", "white": "black", "orange": "black"}
SETTINGS = [  # key, label, kind, low, high, step
    ("d_model", "Model size (numbers per token)", int, 2, 64, 2),
    ("epochs", "Epochs (training steps)", int, 10, 10000, 100),
    ("lr", "Learning rate", float, 0.0001, 1.0, 0.001),
    ("weight_decay", "Weight decay (L2)", float, 0.0, 1.0, 0.001),
    ("seed", "Random seed", int, 0, 9999, 1),
]


class FlagGUI:
    def __init__(self, root):
        self.root = root
        root.title("Flag attention: predict the next stripe")
        root.minsize(1060, 640)
        self.flags, self.source = FA.load_flags(prefer_local=True)
        self.X, self.Y = FA.encode(self.flags)
        self.p = None
        self.model_info = ""
        self.unsaved = False
        self.stripes = []
        self.q = queue.Queue()
        self.training = False
        self.curve = []

        self.region = tk.StringVar(value="EUROPE")
        self.orientation = tk.StringVar(value="vertical")
        self.vars = {k: tk.StringVar() for k, *_ in SETTINGS}
        self.do_cv = tk.BooleanVar(value=False)

        left = ttk.Frame(root, padding=10)
        right = ttk.Frame(root, padding=10)
        left.grid(row=0, column=0, sticky="nsew")
        right.grid(row=0, column=1, sticky="nsew")
        root.columnconfigure(0, weight=3)
        root.columnconfigure(1, weight=2)
        root.rowconfigure(0, weight=1)
        self.build_ask(left)
        self.build_train(right)

        if FA.OUT.exists():
            self.load_model(FA.OUT)
        else:
            self.set_settings(FA.default_settings())
            self.status.set("No saved model yet: press Retrain.")
        self.refresh()
        self.root.after(100, self.poll)

    # ---------------------------------------------------------- ask panel ---
    def build_ask(self, f):
        ttk.Label(f, text="Ask the model", font=("Segoe UI", 14, "bold")).grid(row=0, column=0, sticky="w")

        row = ttk.Frame(f)
        row.grid(row=1, column=0, sticky="w", pady=(6, 0))
        ttk.Label(row, text="Region:").pack(side="left")
        for r in FA.REGIONS:
            ttk.Radiobutton(row, text=r.title(), value=r, variable=self.region,
                            command=self.refresh).pack(side="left", padx=4)
        ttk.Label(row, text="   Draw:").pack(side="left")
        for o in ("vertical", "horizontal"):
            ttk.Radiobutton(row, text=o, value=o, variable=self.orientation,
                            command=self.refresh).pack(side="left", padx=4)

        row = ttk.Frame(f)
        row.grid(row=2, column=0, sticky="w", pady=6)
        ttk.Label(row, text="Add a stripe:").pack(side="left")
        self.color_buttons = []
        for c in FA.COLORS:
            b = tk.Button(row, text=c, width=7, bg=COLOR_HEX[c], fg=TEXT_ON.get(c, "white"),
                          activebackground=COLOR_HEX[c], relief="raised",
                          command=lambda c=c: self.add_stripe(c))
            b.pack(side="left", padx=2)
            self.color_buttons.append(b)

        row = ttk.Frame(f)
        row.grid(row=3, column=0, sticky="w")
        ttk.Button(row, text="Undo", command=self.undo).pack(side="left", padx=2)
        ttk.Button(row, text="Clear", command=self.clear).pack(side="left", padx=2)
        ttk.Button(row, text="Add top guess", command=self.add_top).pack(side="left", padx=(14, 2))
        ttk.Button(row, text="Complete the flag", command=self.complete).pack(side="left", padx=2)
        ttk.Label(row, text="  Real flag:").pack(side="left")
        self.pick = ttk.Combobox(row, state="readonly", width=22,
                                 values=[f"{x['country']} ({x['region'].title()})" for x in self.flags])
        self.pick.pack(side="left")
        self.pick.bind("<<ComboboxSelected>>", self.load_real_flag)

        mid = ttk.Frame(f)
        mid.grid(row=4, column=0, sticky="nw", pady=8)
        f.columnconfigure(0, weight=1)
        self.flag_canvas = tk.Canvas(mid, width=300, height=200, bg="#EEF0F3", highlightthickness=0)
        self.flag_canvas.grid(row=0, column=0, sticky="n")
        self.sentence = ttk.Label(mid, text="", font=("Consolas", 11))
        self.sentence.grid(row=1, column=0, sticky="w", pady=4)
        self.answer = ttk.Label(mid, text="", font=("Segoe UI", 13, "bold"), wraplength=320)
        self.answer.grid(row=2, column=0, sticky="w")
        self.bars = tk.Canvas(mid, width=380, height=230, bg="white", highlightthickness=0)
        self.bars.grid(row=0, column=1, rowspan=3, sticky="n", padx=(14, 0))

        ttk.Label(f, text="Attention: what the last position looked at (weights add up to 1)",
                  font=("Segoe UI", 10, "bold")).grid(row=5, column=0, sticky="w")
        self.att = tk.Canvas(f, height=74, bg="white", highlightthickness=0)
        self.att.grid(row=6, column=0, sticky="ew")
        ttk.Label(f, text="Real flags that start like this, and what really comes next",
                  font=("Segoe UI", 10, "bold")).grid(row=7, column=0, sticky="w", pady=(8, 0))
        self.matches = tk.Text(f, height=6, font=("Consolas", 10), wrap="word", relief="flat", bg="#F7F8FA")
        self.matches.grid(row=8, column=0, sticky="nsew")
        f.rowconfigure(8, weight=1)                         # extra window height goes to this list

    def max_stripes(self):
        return (self.p["P"].shape[0] if self.p is not None else self.X.shape[1]) - 1

    def add_stripe(self, c):
        if len(self.stripes) < self.max_stripes():
            self.stripes.append(c)
            self.refresh()

    def undo(self):
        if self.stripes:
            self.stripes.pop()
            self.refresh()

    def clear(self):
        self.stripes = []
        self.refresh()

    def load_real_flag(self, _e=None):
        f = self.flags[self.pick.current()]
        self.region.set(f["region"])
        self.orientation.set(f["orientation"] if f["orientation"] in ("vertical", "horizontal") else "vertical")
        self.stripes = []          # start empty: step through it with Add top guess, or click its colors
        self.refresh()
        self.matches.insert("end", f"\n(Picked {f['country']}: {' '.join(f['stripes'])}. "
                                   "Click its colors one at a time to see each guess.)")

    def predict(self):
        if self.p is None:
            return None, None
        toks = [self.region.get()] + self.stripes
        probs, att = FA.next_token_probs(self.p, toks)
        probs = probs.copy()
        probs[[FA.TOK["PAD"]] + [FA.TOK[r] for r in FA.REGIONS]] = 0.0   # never the answer
        return probs / probs.sum(), att

    def add_top(self):
        probs, _ = self.predict()
        if probs is None:
            return
        best = FA.VOCAB[int(probs.argmax())]
        if best == "END":
            self.answer.config(text="The model says the flag is finished (END).")
            return
        self.add_stripe(best)

    def complete(self):
        while len(self.stripes) < self.max_stripes():
            probs, _ = self.predict()
            if probs is None:
                return
            best = FA.VOCAB[int(probs.argmax())]
            if best == "END":
                break
            self.stripes.append(best)
        self.refresh()

    def refresh(self):
        full = len(self.stripes) >= self.max_stripes()
        for b in self.color_buttons:
            b.config(state="disabled" if full else "normal")
        probs, att = self.predict()
        toks = [self.region.get()] + self.stripes
        self.sentence.config(text=" ".join(toks) + "  ?")
        self.draw_flag(probs)
        self.draw_bars(probs, full)
        self.draw_attention(toks, att)
        self.show_matches()

    def draw_flag(self, probs):
        c = self.flag_canvas
        c.delete("all")
        W, H = 300, 200
        n = len(self.stripes)
        guess = None
        if probs is not None and n < self.max_stripes():
            g = FA.VOCAB[int(probs.argmax())]
            guess = None if g == "END" else g
        slots = n + (1 if guess else 0)
        if slots == 0:
            c.create_text(W / 2, H / 2, text="Click a color to add the first stripe", fill="#667")
            return
        vertical = self.orientation.get() == "vertical"
        size = (W if vertical else H) / slots
        for i in range(slots):
            color = self.stripes[i] if i < n else guess
            box = (i * size, 0, (i + 1) * size, H) if vertical else (0, i * size, W, (i + 1) * size)
            if i < n:
                c.create_rectangle(*box, fill=COLOR_HEX[color], outline="#555")
            else:   # the model's guess for the next stripe: faded, dashed
                c.create_rectangle(*box, fill=COLOR_HEX[color], stipple="gray50", outline="#333", dash=(4, 3))
                cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                c.create_text(cx, cy, text="guess?", fill="black", font=("Segoe UI", 10, "bold"))

    def draw_bars(self, probs, full):
        c = self.bars
        c.delete("all")
        c.create_text(8, 12, anchor="w", text="Next stripe, according to the model", font=("Segoe UI", 10, "bold"))
        if probs is None:
            c.create_text(8, 40, anchor="w", text="No model: press Retrain.")
            self.answer.config(text="")
            return
        if full:
            c.create_text(8, 40, anchor="w", text=f"The model only knows flags up to {self.max_stripes()} stripes.")
            self.answer.config(text="")
            return
        options = FA.COLORS + ["END"]
        vals = sorted(((float(probs[FA.TOK[o]]), o) for o in options), reverse=True)
        for i, (pr, o) in enumerate(vals):
            y = 32 + i * 24
            c.create_text(8, y + 9, anchor="w", text=o if o != "END" else "END (finished)", font=("Segoe UI", 10))
            c.create_rectangle(110, y + 2, 110 + 220 * pr, y + 17, fill=COLOR_HEX[o], outline="#777")
            c.create_text(115 + 220 * pr, y + 9, anchor="w", text=f"{pr:.0%}", font=("Segoe UI", 10))
        best_p, best = vals[0]
        self.answer.config(text=(f"Answer: {best} ({best_p:.0%} sure)" if best != "END"
                                 else f"Answer: the flag is finished ({best_p:.0%} sure)"))

    def draw_attention(self, toks, att):
        c = self.att
        c.delete("all")
        if att is None:
            return
        w = 90
        for i, (t, a) in enumerate(zip(toks, att)):
            x = 8 + i * (w + 6)
            fill = COLOR_HEX.get(t, "#D6DCE6")
            c.create_rectangle(x, 6, x + w, 34, fill=fill, outline="#777")
            c.create_text(x + w / 2, 20, text=t, fill=TEXT_ON.get(t, "white") if t in COLOR_HEX else "black",
                          font=("Segoe UI", 9, "bold"))
            c.create_rectangle(x, 44, x + w * float(a), 58, fill="#7B61FF", outline="")
            c.create_rectangle(x, 44, x + w, 58, outline="#AAA")
            c.create_text(x + w / 2, 68, text=f"{float(a):.2f}", font=("Segoe UI", 9))

    def show_matches(self):
        self.matches.delete("1.0", "end")
        region, n = self.region.get(), len(self.stripes)
        lines = []
        for f in self.flags:
            if f["region"] == region and f["stripes"][:n] == self.stripes:
                nxt = f["stripes"][n] if n < len(f["stripes"]) else "END"
                lines.append(f"{f['country']:<22} {' '.join(f['stripes']):<34} next: {nxt}")
        if not lines:
            lines = [f"No {region.lower()} flag in the data starts like this: the model is guessing from "
                     "flags that are only partly alike."]
        self.matches.insert("end", "\n".join(lines))

    # -------------------------------------------------------- train panel ---
    def build_train(self, f):
        ttk.Label(f, text="Training", font=("Segoe UI", 14, "bold")).grid(row=0, column=0, columnspan=2, sticky="w")
        for i, (key, label, kind, lo, hi, step) in enumerate(SETTINGS):
            ttk.Label(f, text=label).grid(row=1 + i, column=0, sticky="w", pady=2)
            ttk.Spinbox(f, from_=lo, to=hi, increment=step, textvariable=self.vars[key], width=10).grid(
                row=1 + i, column=1, sticky="w", pady=2)
        r = 1 + len(SETTINGS)
        ttk.Checkbutton(f, text="Test on unseen flags too (5-fold; 6x slower)", variable=self.do_cv).grid(
            row=r, column=0, columnspan=2, sticky="w", pady=(4, 2))
        row = ttk.Frame(f)
        row.grid(row=r + 1, column=0, columnspan=2, sticky="w", pady=4)
        self.train_btn = ttk.Button(row, text="Retrain", command=self.retrain)
        self.train_btn.pack(side="left", padx=2)
        ttk.Button(row, text="Defaults", command=lambda: self.set_settings(FA.default_settings())).pack(side="left", padx=2)
        ttk.Button(row, text="Load JSON...", command=self.load_dialog).pack(side="left", padx=2)
        ttk.Button(row, text="Save JSON...", command=self.save_dialog).pack(side="left", padx=2)

        self.status = tk.StringVar()
        ttk.Label(f, textvariable=self.status, wraplength=380, foreground="#335").grid(
            row=r + 2, column=0, columnspan=2, sticky="w", pady=(4, 4))
        self.progress = ttk.Progressbar(f, length=380, mode="determinate")
        self.progress.grid(row=r + 3, column=0, columnspan=2, sticky="w")
        ttk.Label(f, text="Loss (cross-entropy) during training", font=("Segoe UI", 10, "bold")).grid(
            row=r + 4, column=0, columnspan=2, sticky="w", pady=(8, 0))
        self.loss_canvas = tk.Canvas(f, width=380, height=170, bg="white", highlightthickness=0)
        self.loss_canvas.grid(row=r + 5, column=0, columnspan=2, sticky="w")
        self.results = tk.Text(f, height=11, width=52, font=("Consolas", 9), relief="flat", bg="#F7F8FA", wrap="word")
        self.results.grid(row=r + 6, column=0, columnspan=2, sticky="nsew", pady=(8, 0))
        f.rowconfigure(r + 6, weight=1)

    def set_settings(self, st):
        for key, *_ in SETTINGS:
            self.vars[key].set(str(st[key]))

    def read_settings(self):
        st = {}
        for key, label, kind, lo, hi, _ in SETTINGS:
            try:
                v = kind(float(self.vars[key].get()))
            except ValueError:
                raise ValueError(f"{label}: not a number")
            if not lo <= v <= hi:
                raise ValueError(f"{label}: must be between {lo} and {hi}")
            st[key] = v
        return st

    def retrain(self):
        if self.training:
            return
        try:
            st = self.read_settings()
        except ValueError as e:
            messagebox.showerror("Settings", str(e))
            return
        self.training = True
        self.train_btn.config(state="disabled")
        self.curve = []
        self.progress.config(maximum=st["epochs"] * (6 if self.do_cv.get() else 1), value=0)
        self.results.delete("1.0", "end")
        self.status.set("Training ...")
        threading.Thread(target=self.train_worker, args=(st, self.do_cv.get()), daemon=True).start()

    def train_worker(self, st, do_cv):
        try:
            t0 = time.time()
            done = [0]

            def cv_log(msg):
                done[0] += st["epochs"]
                self.q.put(("progress", done[0], None))
                self.q.put(("log", msg))
            cv = mean = None
            if do_cv:
                self.q.put(("log", "Testing on unseen flags (each fold trains without a fifth of the flags):"))
                cv, mean = FA.cross_validate(self.flags, self.X, self.Y, st, log=cv_log)
            base = done[0]
            p, curve = FA.train(self.X, self.Y, st, progress=lambda t, loss: self.q.put(("progress", base + t, (t, loss))))
            model = FA.make_model(p, curve, self.flags, self.source, self.X, self.Y, st, cv, mean, None, time.time() - t0)
            self.q.put(("done", p, model))
        except Exception as e:      # shown in the window, not lost in a thread
            self.q.put(("error", repr(e)))

    def poll(self):
        try:
            while True:
                msg = self.q.get_nowait()
                if msg[0] == "progress":
                    self.progress.config(value=msg[1])
                    if msg[2] is not None:
                        self.curve.append(msg[2])
                        if len(self.curve) % 5 == 0:
                            self.draw_loss(self.curve)
                elif msg[0] == "log":
                    self.results.insert("end", msg[1].strip() + "\n")
                elif msg[0] == "done":
                    _, p, model = msg
                    self.training = False
                    self.train_btn.config(state="normal")
                    self.use_model(p, model, "retrained here (not saved yet)")
                    self.unsaved = True
                elif msg[0] == "error":
                    self.training = False
                    self.train_btn.config(state="normal")
                    self.status.set("Training failed: " + msg[1])
        except queue.Empty:
            pass
        self.root.after(100, self.poll)

    def draw_loss(self, curve):
        c = self.loss_canvas
        c.delete("all")
        if len(curve) < 2:
            return
        W, H, m = 380, 170, 34
        ts = [t for t, _ in curve]
        ls = [l for _, l in curve]
        top = max(ls)
        c.create_line(m, 8, m, H - 20, fill="#999")
        c.create_line(m, H - 20, W - 8, H - 20, fill="#999")
        c.create_text(m - 4, 10, anchor="e", text=f"{top:.1f}", font=("Segoe UI", 8))
        c.create_text(m - 4, H - 20, anchor="e", text="0", font=("Segoe UI", 8))
        c.create_text(W - 8, H - 8, anchor="e", text=f"epoch {ts[-1]}", font=("Segoe UI", 8))
        pts = []
        for t, l in curve:
            pts += [m + (W - 8 - m) * (t - ts[0]) / max(1, ts[-1] - ts[0]), (H - 20) - (H - 28) * l / top]
        c.create_line(*pts, fill="#7B61FF", width=2)
        c.create_text(W - 8, 12, anchor="e", text=f"loss now {ls[-1]:.3f}", font=("Segoe UI", 9, "bold"))

    def use_model(self, p, model, where):
        self.p = p
        if len(self.stripes) > self.max_stripes():
            self.stripes = self.stripes[:self.max_stripes()]
        tr, cfg = model["training"], model["config"]
        self.status.set(f"Model: {where}. Made {model['created']}, size {cfg['d_model']}, "
                        f"{cfg['epochs']} epochs, lr {cfg['learning_rate']}, weight decay {cfg['weight_decay']}, "
                        f"seed {cfg['seed']}.")
        self.model = model
        if model["training"]["loss_curve"]:
            self.draw_loss([tuple(x) for x in model["training"]["loss_curve"]])
        lines = [f"On the {model['data']['flags']} training flags: {tr['train_accuracy_top1']:.0%} of next "
                 f"stripes right (top-2 {tr['train_accuracy_top2']:.0%}); final loss {tr['final_loss']:.3f}.",
                 f"Flags with every stripe and the END right: {tr['flags_all_right']}/{model['data']['flags']}."]
        cv = model.get("cross_validation")
        if cv:
            mn = cv["mean"]
            lines += ["", "On flags it never saw (the honest score):",
                      f"  attention model     {mn['attention_top1']:.0%}  (top-2 {mn['attention_top2']:.0%})",
                      f"  most common stripe  {mn['baseline_most_common']:.0%}",
                      f"  after prev. stripe  {mn['baseline_previous_stripe']:.0%}"]
        else:
            lines += ["", "(Not tested on unseen flags: tick the box and Retrain for that score.)"]
        lines += ["", "Most likely flag per region:"]
        lines += [f"  {r.title():<9} {' '.join(g)}" for r, g in model["most_likely_flag_per_region"].items()]
        self.results.insert("end", ("\n" if self.results.get("1.0", "end").strip() else "") + "\n".join(lines))
        self.results.see("end")
        self.refresh()

    def load_model(self, path):
        try:
            model = json.loads(Path(path).read_text(encoding="utf-8"))
            p = FA.from_json_params(model["weights"])
        except Exception as e:
            messagebox.showerror("Load", f"Couldn't read {path}:\n{e}")
            return
        cfg = model["config"]
        self.set_settings({"d_model": cfg["d_model"], "epochs": cfg["epochs"], "lr": cfg["learning_rate"],
                           "weight_decay": cfg["weight_decay"], "seed": cfg["seed"]})
        self.results.delete("1.0", "end")
        self.use_model(p, model, f"loaded from {Path(path).name}")
        self.unsaved = False

    def load_dialog(self):
        path = filedialog.askopenfilename(initialdir=FA.HERE, filetypes=[("JSON", "*.json")])
        if path:
            self.load_model(path)

    def save_dialog(self):
        if self.p is None:
            return
        path = filedialog.asksaveasfilename(initialdir=FA.HERE, initialfile="flag_attention_model_new.json",
                                            defaultextension=".json", filetypes=[("JSON", "*.json")])
        if path:
            Path(path).write_text(json.dumps(self.model, indent=1), encoding="utf-8")
            self.unsaved = False
            self.status.set(self.status.get().replace("retrained here (not saved yet)", f"saved as {Path(path).name}"))


def main():
    root = tk.Tk()
    try:
        ttk.Style().theme_use("vista")
    except tk.TclError:
        pass
    FlagGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
