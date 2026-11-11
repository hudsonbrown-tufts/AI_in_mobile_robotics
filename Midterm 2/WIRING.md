# Wiring: button + LED on the UNO Q

Two parts on the UNO Q's digital header:

| Part | UNO Q pin | Other side | Notes |
|---|---|---|---|
| push button | **D2** | **GND** | No resistor: the sketch turns on the board's internal pull-up, so the pin reads LOW while pressed. Either way round. |
| LED | **D3** → **220 Ω resistor** → LED **long leg (+)** | LED **short leg (−)** → **GND** | The pins are 3.3 V: 220–330 Ω gives about 5 mA, bright enough. The LED's flat side is the short (−) leg. |

![Wiring: button from D2 to GND, LED from D3 through a 220 ohm resistor to GND](figures/wiring.png)

The GND pin is on the same header, 4 pins in from the left (after SCL, SDA, AREF). One wire from it to the breadboard's GND rail; the button and the LED's short leg both go to that rail.
(Redraw the picture with `python make_wiring_diagram.py`.)

## What they do
**Button:**
- **Short press:**
  - when the safe is closed: start entering the code (the LED turns on);
  - while entering: cancel;
  - when the safe is open: close it, with no code needed.
- **Hold 2.5 s:** recalibrate the paper. Take your hand off the paper first.

**LED:**

| Pattern | Meaning |
|---|---|
| off | idle (closed or open) |
| on | entering the code |
| two quick blinks, then on | **a right digit** (it matches its place in the code) |
| **dark** right after a digit | **a wrong digit**: the attempt ends (press the button to try again; in the lockout, the special code starts over) |
| **5 flashes**: on 0.25 s, off 1 s (about 6 s), then off | **unlocked**: the right code was shown and the lock turns open |
| fast blink | time ran out |
| **flashing** (twice a second: slower than the wrong-code blink, faster than closing) | **locked out by a pinky**: waiting for the special code |
| slow blink | closing |

**LED matrix** (built into the board):
- `LOCKED` / `OPEN` when idle;
- `CODE` while entering, with one `-` per digit entered so far;
- `LOCKOUT` (with dashes) while waiting for the special code, and `UNLOCK` when it's right;
- the digit itself for half a second when it's accepted;
- `OPEN`, `NO` (wrong code), `TIME` (ran out of time), `CLOSED`, `CAL OK` / `CAL NO`;
- error messages:
  - `NO CAM`: no camera picture;
  - `NO MOTOR` / `MOTOR`: the LEGO lock didn't follow;
  - `WAIT`: the Python side isn't running yet.

## The rest of the hardware
- **USB camera** → a **USB-C hub** on the UNO Q's single USB-C port, with the hub's power input feeding the board. The camera stays pointed straight down at the white paper, as when you took the training photos.
- **LEGO Single Motor:** no wires. It talks to the **laptop** over Bluetooth, paired with the purple Connection Card (serial 5164, set in `config.py`). The laptop runs `safe_laptop.py`, which turns it when the board says so over MQTT.
