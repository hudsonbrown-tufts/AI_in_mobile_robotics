# The safe on the Arduino UNO Q

Part 2 is written: the app is `finger-safe/`. The hardware is in [WIRING.md](WIRING.md).

## How it fits together
```
 USB camera ──► UNO Q Linux side: finger-safe/python/main.py
                 camera.py (auto-finds /dev/video*) -> paper_box.py (crop, hand?) -> finger_net.py (CNN, numpy)
                 -> Stabilizer -> safe.py (button, 3 digits, open/closed, saved in safe_state.json)
                    │ Bridge: get_button / set_led / set_display
                 UNO Q microcontroller: finger-safe/sketch/sketch.ino (button D2, LED D3, LED matrix)
                    │ MQTT, broker on the board (HW6's Mosquitto container), 172.17.0.1 from the app
 laptop: safe_laptop.py  ◄── ME193/hudson/safe/door "open"/"closed" (retained)
           │                ──► ME193/hudson/safe/motor where the lock is (retained)
           │ Bluetooth (purple card 5164)
         LEGO Single Motor: turns OPEN_DEGREES in OPEN_DIRECTION to open, back to close
```

## Files
| On the board (`finger-safe/python/`) | Where it comes from |
|---|---|
| `main.py`, `requirements.txt` (numpy, paho-mqtt; OpenCV is already in App Lab's container, and listing it made the install fail) | written for the board (live in the app) |
| `config.py`, `camera.py`, `paper_box.py`, `finger_net.py`, `safe.py` | **copied** from `Midterm 2/` by `deploy_safe.py`: edit the originals, never the copies (the copies are git-ignored) |
| `models/finger_cnn.json` | copied from `Midterm 2/models/` (train with `train.py` first) |
| `calibration.json`, `calibration_empty.png` | copied from the laptop; used the **first** time, then copied to `board_calibration*` |
| `board_calibration.json`, `board_calibration_empty.png` | made on the board (and replaced by a 2.5 s button hold). A deploy never overwrites them; `deploy_safe.py --use-laptop-calibration` deletes them. |
| `safe_state.json` | made on the board: open / closed. **No file = closed.** |

Laptop only: `collect.py`, `dataset.py`, `model.py`, `train.py`, `evaluate.py`, `test_live.py`, `safe_laptop.py` (+ its `lock_state.json`), `testing/`.

## Deploying
- **Startup:** Finger Safe is the board's **default app** (`arduino-app-cli properties set default /home/arduino/ArduinoApps/finger-safe`, done 2026-11-11, replacing HW7's step counter), so it starts when the board boots.
- **Over USB** `deploy.py` uses App Lab's own `adb` (`Arduino15/packages/arduino/tools/adb/`), so no adb install is needed.

1. Train if needed (`python train.py`). The board uses `models/finger_cnn.json`.
2. `python deploy_safe.py`. This copies the shared files and the model into `finger-safe/python/`, then runs `tools/deploy.py finger-safe`.
   - The first start installs numpy and paho-mqtt (a few seconds); OpenCV 4.13 is already there.
   - Read the output: the model's date, `camera: /dev/videoN`, `MQTT connected`.
3. On the laptop: `python safe_laptop.py`. It connects the LEGO motor and the broker and follows the board. Leave it running.
4. `python safe_laptop.py watch` shows the board's view of the paper and what the safe is doing. Use it to check the camera and crop. In its window, **C** recalibrates and **B** is a virtual button.

## Things to check on the board (in order)
- **The broker runs:** `python tools/deploy.py --cmd "docker ps"` should list `mqtt-broker` (from HW6; see HW6/README.md section 7 if not).
- **The camera:** `python tools/deploy.py --cmd "ls /dev/video*"` with the camera plugged in through the hub.
  - The board's own video decoder can also show up as `/dev/video0` / `/dev/video1`, so `config.BOARD_CAMERA = "auto"` tries each one until one gives a colour picture.
- **Camera inside the app:** checked 2026-11-11, the app's container **does** see the board's `/dev/video*`.
  - `/dev/video0` and `/dev/video1` are the board's own video encoder/decoder (`qcom-venus-*`); `camera.py` skips them by name.
  - **The USB camera must be plugged in (through the hub) before the app starts.** The container gets the devices present when it starts, so after plugging the camera in, reboot the board or restart the app (`python tools/deploy.py --cmd "arduino-app-cli app restart /home/arduino/ArduinoApps/finger-safe"`).
- **Speed:** the network is about 3 ms per frame on the laptop, so expect tens of ms on the board. While no code is being entered, `main.py` only looks at the camera twice a second.
- **Recalibrate on the board** if the crop looks wrong in `watch`, because the board's camera image may differ a little from the laptop's. Hold the button 2.5 s with nothing on the paper.

## Settings (all in `config.py`)
| Setting | What |
|---|---|
| `SECRET_CODE = (2, 5, 3)` | the code: 0–5 each (0 = a fist), never the same digit twice in a row |
| `SPECIAL_CODE = (5, 0, 2)` | the code that ends a pinky lockout (same rules) |
| `ENTRY_TIMEOUT_S = 30` | time to show the code after the button press |
| `OPEN_DIRECTION = "clockwise"` | which way the motor turns to **open** (`"counterclockwise"` for the other way) |
| `OPEN_DEGREES = 20`, `MOTOR_SPEED = 30` | how far and how fast |
| `MOTOR_CARD_COLOR = "purple"`, `MOTOR_CARD_SERIAL = "5164"` | the LEGO Connection Card |
| `CONFIDENCE_MIN = 0.80`, `STABLE_S = 0.5` | how steady and sure a finger count must be to count as a digit |

**After changing `config.py`:**
- run `python deploy_safe.py` again (the board has its own copy);
- restart `safe_laptop.py` if you changed the motor settings.

## If the lock and the safe disagree
- The board decides where the lock should be. The laptop remembers where the lock is (`lock_state.json`), so restarting either never turns it twice.
- **If you moved the lock by hand,** tell both: `python safe_laptop.py --set closed` (or `open`). This updates the laptop and sends `door:closed` to the board, without moving anything.
- The matrix shows `NO MOTOR` if the laptop script isn't running, and `MOTOR` if the lock didn't reach the door state within 10 s.
