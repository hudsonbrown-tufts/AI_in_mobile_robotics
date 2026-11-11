"""Draw the safe's wiring diagram (button + LED on the UNO Q) as figures/wiring.png.

    python make_wiring_diagram.py
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle, Wedge  # noqa: E402

import config  # noqa: E402

BOARD, HEADER, PIN = "#00878f", "#1b1b1b", "#c9a227"
WIRE = {"D2": "#f28e2b", "D3": "#e8c51c", "GND": "#111111"}
# The UNO Q's top header, left to right as seen from above (same layout as an UNO R3).
TOP = ["SCL", "SDA", "AREF", "GND", "D13", "D12", "D11", "D10", "D9", "D8", None,
       "D7", "D6", "D5", "D4", "D3", "D2", "D1", "D0"]


def wire(ax, pts, color, lw=4):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color="white", lw=lw + 3, solid_capstyle="round", solid_joinstyle="round", zorder=4)
    ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="round", solid_joinstyle="round", zorder=5)


def main():
    fig, ax = plt.subplots(figsize=(15, 9), dpi=130)
    ax.set_xlim(0, 140)
    ax.set_ylim(0, 92)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # ---- the board
    ax.add_patch(FancyBboxPatch((5, 30), 60, 45, boxstyle="round,pad=0.5,rounding_size=3", fc=BOARD, ec="#055",
                                lw=2, zorder=1))
    ax.text(35, 37, "Arduino UNO Q", ha="center", fontsize=16, color="white", weight="bold", zorder=2)
    for r in range(8):                              # the built-in LED matrix
        for c in range(13):
            ax.add_patch(Circle((22.5 + c * 2.0, 51.5 + r * 1.6), 0.45, color="#7fd0d4", zorder=2))
    ax.text(35, 47.5, "LED matrix (shows LOCKED / CODE / OPEN ...)", ha="center", fontsize=8.5, color="white", zorder=2)
    ax.add_patch(Rectangle((2.5, 36), 4, 7, fc="#999", ec="#333", lw=1.5, zorder=2))   # USB-C
    ax.annotate("USB-C → hub:\nUSB camera + power", (2.5, 39.5), (1, 22), fontsize=9, ha="left",
                arrowprops={"arrowstyle": "->", "color": "#333"})

    # header + pins
    ax.add_patch(Rectangle((7.5, 70.5), 56, 3.2, fc=HEADER, zorder=2))
    x, pin_x = 9.5, {}
    for name in TOP:
        if name is None:
            x += 1.2
            continue
        pin_x[name] = x
        used = name in ("D2", "D3", "GND")
        ax.add_patch(Rectangle((x - 0.7, 71.4), 1.4, 1.4, fc=PIN if used else "#666", zorder=3))
        ax.text(x, 69.6, name.replace("D", "") if name.startswith("D") else name, ha="center", va="top",
                fontsize=7 if not used else 9, color="#ffe08a" if used else "white",
                rotation=90 if not name.startswith("D") else 0, weight="bold" if used else "normal", zorder=3)
        x += 2.85
    for name, dx, ha in (("D2", 0.9, "left"), ("D3", -0.9, "right"), ("GND", -0.9, "right")):
        ax.text(pin_x[name] + dx, 76.5, name, ha=ha, fontsize=11, weight="bold", color=WIRE[name]
                if name != "GND" else "#111", zorder=6,
                bbox={"fc": "white", "ec": "none", "pad": 0.5})

    # ---- the breadboard
    ax.add_patch(FancyBboxPatch((75, 22), 60, 44, boxstyle="round,pad=0.4,rounding_size=1.5", fc="#efefef",
                                ec="#bbb", lw=1.5, zorder=1))
    for yy in range(31, 63, 3):                     # holes
        for xx in range(78, 134, 3):
            ax.add_patch(Rectangle((xx - 0.35, yy - 0.35), 0.7, 0.7, fc="#cfcfcf", zorder=1))
    ax.plot([77, 133], [27, 27], color="#1f5fbf", lw=3, zorder=2)          # GND rail
    ax.text(134, 27, "−", fontsize=14, color="#1f5fbf", va="center", weight="bold")
    ax.text(105, 24, "GND rail (−)", ha="center", fontsize=9, color="#1f5fbf")
    ax.text(122, 63.5, "breadboard", ha="center", fontsize=9, color="#888")

    # button at (90, 50): legs at 86 and 94
    ax.add_patch(Rectangle((87, 46.5), 6, 7, fc="#333", ec="#000", zorder=6))
    ax.add_patch(Circle((90, 50), 2.0, fc="#d63a2f", ec="#600", zorder=7))
    ax.plot([86, 87], [50, 50], color="#999", lw=3, zorder=6)
    ax.plot([93, 94], [50, 50], color="#999", lw=3, zorder=6)
    ax.text(87.5, 56, "push button", ha="left", fontsize=11, weight="bold")
    ax.text(90, 41.5, "no resistor needed\n(internal pull-up)", ha="center", fontsize=8.5, color="#444")

    # resistor 105 -> 117 at y 40
    ax.plot([104, 106.5], [40, 40], color="#999", lw=2.5, zorder=6)
    ax.plot([115.5, 118], [40, 40], color="#999", lw=2.5, zorder=6)
    ax.add_patch(FancyBboxPatch((106.5, 38.6), 9, 2.8, boxstyle="round,pad=0.2,rounding_size=1.2", fc="#e3c79a",
                                ec="#8a6d3b", zorder=7))
    for bx, col in ((108, "#d33"), (109.6, "#d33"), (111.2, "#7a4a1a"), (113.8, "#c9a227")):   # red red brown gold
        ax.add_patch(Rectangle((bx, 38.6), 0.7, 2.8, fc=col, zorder=8))
    ax.text(111, 35.2, "220 Ω resistor", ha="center", fontsize=11, weight="bold")
    ax.text(111, 32.4, "(red-red-brown-gold)", ha="center", fontsize=8.5, color="#444")

    # LED: legs at 121 (+, long) and 126 (−, short)
    ax.plot([118, 121], [40, 40], color="#999", lw=2.5, zorder=6)
    ax.plot([121, 121], [40, 46], color="#999", lw=2.5, zorder=6)       # long leg
    ax.plot([126, 126], [40, 44], color="#999", lw=2.5, zorder=6)       # short leg
    ax.add_patch(Wedge((123.5, 48.5), 3.0, 0, 180, fc="#ff4040", ec="#900", zorder=7))
    ax.add_patch(Rectangle((120.5, 45.5), 6, 3, fc="#ff4040", ec="#900", zorder=7))
    ax.text(123.5, 54, "LED", ha="center", fontsize=11, weight="bold")
    ax.text(120.2, 46.8, "+ long leg", ha="right", fontsize=8.5, color="#900")
    ax.text(125.4, 36.6, "− short leg", ha="right", fontsize=8.5, color="#900")

    # ---- wires
    wire(ax, [(pin_x["D2"], 72), (pin_x["D2"], 81), (86, 81), (86, 50)], WIRE["D2"])
    wire(ax, [(pin_x["D3"], 72), (pin_x["D3"], 84.5), (104, 84.5), (104, 40)], WIRE["D3"])
    wire(ax, [(pin_x["GND"], 72), (pin_x["GND"], 88), (131, 88), (131, 27)], WIRE["GND"])
    wire(ax, [(94, 50), (98, 50), (98, 27)], WIRE["GND"], lw=3)          # button -> GND rail
    wire(ax, [(126, 40), (126, 27)], WIRE["GND"], lw=3)                  # LED − -> GND rail
    ax.text(64, 78.6, "D2 → button", fontsize=10, color="#b85d00", weight="bold")
    ax.text(64, 85.6, "D3 → 220 Ω → LED +", fontsize=10, color="#9a8100", weight="bold")
    ax.text(22, 89.2, "GND → breadboard GND rail (button and LED − both go to it)", fontsize=10, weight="bold")

    # ---- notes
    notes = ("Pins are 3.3 V logic.   Button: pressed = LOW (the sketch turns on the pull-up).   "
             "LED: about 5 mA with 220 Ω (220-330 Ω is fine).\n"
             f"LEGO Single Motor: no wires (Bluetooth to the laptop, {config.MOTOR_CARD_COLOR} card "
             f"{config.MOTOR_CARD_SERIAL}).   USB camera: through the USB-C hub, pointing down at the white paper.")
    ax.text(70, 12, notes, ha="center", va="center", fontsize=10, color="#333",
            bbox={"fc": "#fff8e1", "ec": "#c77800", "boxstyle": "round,pad=0.6"})
    ax.set_title("Finger safe wiring: button on D2, LED on D3", fontsize=18, weight="bold", pad=4)

    out = config.FIGURES_DIR / "wiring.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
