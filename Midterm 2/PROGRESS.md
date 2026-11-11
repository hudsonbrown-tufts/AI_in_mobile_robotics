# Midterm 2 progress log

## 2026-11-04: part 1 (finger counting) coded and tested on fake images
- **Decisions** (Hudson):
  - 0 = a fist, and an empty box = "nothing" (not a network answer);
  - no repeated digits in a row in the code;
  - right hand only (no flip augmentation);
  - colour images.
- **Written:**
  - `config.py`, `camera.py`, `paper_box.py`, `dataset.py`, `collect.py`, `model.py`, `finger_net.py`, `train.py`, `test_live.py`, `evaluate.py`;
  - testing: `testing/fake_hand.py` (a fake camera with drawn right hands) and `testing/make_fake_data.py`;
  - docs: README, PORTING.
- **"Nothing" in the box** is decided before the network. The box is compared with a photo of the empty box taken at calibration: a hand is there if more than 5% of the box changed.
  - Without a calibration, it falls back to "not plain paper" (coloured or dark pixels).
- **Tested (no real camera yet):**
  - The red box is found on fake camera frames with perspective, and the crops look right.
  - Hand fraction: 16–26% with a hand vs 0% empty.
  - `collect.py` with scripted key presses: calibrate, a 15-photo burst auto-stops, undo deletes it, and empty-box bursts save.
  - The network has 48,934 weights; the output shape is checked.
  - `train.py` on 960 fake photos from 2 fake people, leave-one-person-out, 25 epochs:
    - 86% on the held-out person (2 vs 3 and 3 vs 4 get mixed up the most; still improving at 25 epochs);
    - numpy matches PyTorch to 4e-7;
    - about 3 minutes on the GPU.
  - `evaluate.py`: 96% on those fake photos (mostly trained on). The "not plain paper" hand check: 94% on hand photos, 100% on empty.
  - `test_live.py --camera fake` (no window): it locks in 0, 1, 4, 5 and "nothing" correctly as the fake hand changes. The network takes 3.3 ms per frame in numpy.
  - The OpenCV windows open on this laptop.

## 2026-11-04 (later): collecting in a window
- `collect.py` is now a tkinter window (Hudson asked for a simple GUI), replacing the OpenCV window with keys.
  - A person box (type a name, or pick an existing one).
  - A camera picker: it searches indexes 0–5 in the background and lists them plus `fake`, then Open.
  - The live feed with the box outlined, the cropped photo, and "hand in the box / box empty".
  - Finger-count buttons, photos per burst, seconds between photos.
  - Start/Stop burst, Undo, Calibrate, and a table of photos per person and count. The same keyboard shortcuts work.
  - Frames are read on a background thread, so the window never freezes.
- **Tested** by driving the window from a script with the fake camera and scratch folders (the real `data/` and calibration were untouched):
  - the camera search found cameras 0 and 1 (the USB camera was plugged in) and opened 1;
  - calibrate works, a 12-photo burst auto-stops, and Undo deletes it.
  - **Bug found and fixed:** the first version handed the camera-search result to Tk from the background thread, which crashed. The window now picks it up itself.

## 2026-11-04 (later): the box is the white paper, not a red border
- Hudson changed the setup: the box is a plain white sheet of paper, and its outer edges are the edges of the box.
- **New detection** in `paper_box.find_box`:
  - keep bright, nearly colourless pixels (Otsu brightness threshold plus saturation below 70);
  - take the biggest region and its convex hull (an arm crossing the edge doesn't cut a notch);
  - fit 4 corners and pull them in 3% so the paper's edge isn't in the photos.
  - The paper must lie on something darker than it.
- The fake camera now draws plain white paper on a darker table.
- **Tested** on 3 fake set-ups: the paper is found with and without a hand (arm crossing the edge), and the crops have no table in them.
  - Hand fraction with the calibrated empty-paper photo: 14–27% with a hand, 0% empty.
  - Without a calibration, a pale fist only reached 4% (the threshold is 5%), so calibrate.
- **The old calibration** (`calibration.json` + `calibration_empty.png`, made with the red-border method) had corners off the frame, a thin slanted strip. It's renamed to `calibration_old_red_border.*` so it isn't used. Calibrate again with the white paper.

## Next
1. Lay white paper on a darker surface under the camera, then `python collect.py`, open the camera and press Calibrate with nothing on the paper.
2. `python collect.py`: type your name, open the camera, calibrate, then about 150 photos per count in several bursts.
3. `python train.py`, then `python test_live.py`.
4. Part 2: the safe state machine (see PORTING.md), then the move to the UNO Q.

## 2026-11-04 (later): train on chosen people
- `train.py --people NAME [NAME ...]` trains on just those people; the default is everyone in `data/`. An unknown name is refused, with the list of people who have photos. With one person, the test split is that person's newest burst of each count (or the last 25% of each burst); with two or more, leave-one-person-out.
- Data so far: hudson and lucy, 40 photos per count each (one burst each).

## 2026-11-04 (later): 80 epochs, 2 edited versions per photo per epoch, augmentation on the GPU
- **Why:** Hudson's real model (15:23) had its best held-out epoch at 39 of 40, so it was still improving when training stopped. Its leave-one-person-out score was 45% (hudson 80 photos per count from 2 bursts, lucy 40 per count from 1 burst).
- **Changes:**
  - `EPOCHS` 40 → 80;
  - `VERSIONS_PER_EPOCH = 2` (new `--versions` option);
  - each photo gets 2 freshly edited versions per epoch, 160 in a full run.
- **Augmentation now runs on the GPU,** all photos at once (affine_grid + grid_sample for rotation, shift and zoom, plus brightness / contrast / saturation and a 20% blur). The ranges are the same as before; the small hue change was dropped. 960 photos take 25 ms, against about 2 s per epoch on the CPU before. Edges fill by repeating the paper.
- **Fake data, leave-one-person-out:** 99.9% (was 86% at 25 epochs on the CPU version), 37 s for the whole run.
- The real model hasn't been retrained yet. The real data is still small: more bursts per count (different lighting and hand positions) would help more than more epochs.

## 2026-11-05: part 2, the safe on the UNO Q (written; board offline, so not run on it yet)
- **Hudson's setup:**
  - the camera points down at the white paper, as in training;
  - a button and an LED on the board;
  - a LEGO Single Motor (purple card 5164) as the lock, driven by the laptop over the same MQTT as HW6/HW7 (the broker on the board).
  - The safe starts closed. The right code turns the motor 90 deg (direction in `config.OPEN_DIRECTION`); the next press closes it without a code.
- **Written:**
  - `finger-safe/` (app.yaml, `sketch/sketch.ino` (button D2, LED D3, LED matrix text), `python/main.py`, requirements: numpy, opencv-python-headless, paho-mqtt);
  - `safe.py` (the state machine, saved in `safe_state.json`);
  - `safe_laptop.py` (LEGO lock + `watch` / `press` / `calibrate`; the lock's position is saved in `lock_state.json`);
  - `deploy_safe.py` (copies the shared files and the model into the app, then deploys);
  - `WIRING.md`, and PORTING.md rewritten;
  - `camera.py` gained "auto" (tries each `/dev/video*`).
  - The `Stabilizer` moved from `test_live.py` into `finger_net.py`, so the board uses the same one.
- **Design choices:**
  - A digit counts when a count 1–5 locks in (steady at 80%+ for 0.5 s) and differs from the digit before it.
  - The board publishes where the lock should be (retained); the laptop turns the motor only when the lock's saved position differs. That way a restart of either side never turns it twice.
  - The board keeps its own calibration (`board_calibration*`), so a deploy doesn't overwrite one made on the board. Holding the button 2.5 s recalibrates.
  - The matrix shows one dash per digit entered, plus the digit itself for 0.6 s as feedback.
- **Tested** with `testing/test_safe_end_to_end.py`: the real `main.py` and `LockController` in one process with an in-memory MQTT, a fake sketch, the fake camera and a fake motor, using a model trained on the fake hands. 4 of 4 checks pass:
  - the right code opens (the motor turns open);
  - a press while open closes (the motor turns back);
  - a wrong code stays closed;
  - the right code works again after a wrong one.
  - The long-press calibration also ran. `deploy_safe.py --copy-only` fills the app folder correctly.
- **Not tested** (the board was offline at every `HOSTS` address):
  - compiling the sketch (there's no arduino-cli on the laptop; App Lab compiles it on the board);
  - opencv installing on the board;
  - **whether the app's container can see the USB camera**, the biggest unknown (see PORTING.md);
  - the real LEGO motor (`safe_laptop.py --test` checks it).

## 2026-11-09: pinky lockout
- **Asked for by Hudson:**
  - showing only the **pinky** after the button press locks the normal code out;
  - the LED flashes, and the safe waits for a separate code;
  - that code returns it to normal mode (LED on, waiting for the normal code);
  - pinky is trained separately and the old photos are kept.
- **Network:** a 7th answer, `"pinky"` (`config.PINKY`; `CLASSES = [0..5, "pinky"]`).
  - Pinky photos go in `data/<person>/pinky/` (a new "pinky" button and the `P` key in `collect.py`). The existing 0–5 photos are unchanged.
  - `train.py` trains the pinky answer only if pinky photos exist, otherwise 0–5 as before. The model JSON stores its `classes`.
  - `finger_net`, `test_live` and `evaluate` read the classes from the model, so the current 6-answer model still works everywhere (checked: 98.8% on its own training photos, as before).
- **Safe** (`safe.py`):
  - a pinky while entering → lockout (saved in `safe_state.json`; a timeout, the button or a restart doesn't clear it);
  - LED mode 5 (flashing, new in the sketch) and matrix `LOCKOUT`;
  - `SPECIAL_CODE = (5, 1, 4)` uses the same digit rules. Right → back to normal entry (timer restarts); wrong → `NO`, keep waiting.
  - The board's state messages carry `lockout` and `pinky_known`; `safe_laptop.py watch` shows LOCKED OUT.
- **Tested:**
  - 13/13 logic checks with a fake clock: lockout, normal code ignored, wrong special code, timeout and restart keep the lockout, the special code returns to normal, then the normal code opens.
  - Fake hands with a drawn pinky (`fake_hand.py`): a 7-answer model scored 100% on pinky for the held-out fake person.
  - End to end: 6/6 with it, including the lockout. 4/4 with the old 6-answer model, which reports "no pinky answer" and works without the lockout.
- **Next:** collect pinky bursts (several, both people if possible), retrain, `python deploy_safe.py`.

## 2026-11-10: lock turns 20 deg
- `OPEN_DEGREES` 90 -> 20 (Hudson). Change it only while the lock is closed: closing turns back OPEN_DEGREES, so a lock opened with the old angle would not fully close.

## 2026-11-11: pick the box by hand
- The camera is fixed, so the box can be picked by clicking its 4 corners:
  - `collect.py`: a "Pick box (click 4 corners)" button, clicks on the live feed, Esc to cancel;
  - `paper_box.py` preview: the `M` key.
- `calibration.json` now records `manual` and `saved` (time). With a box picked by hand, `BoxCropper.calibrate()` (Calibrate in the window, `C`, the board's 2.5 s button hold) keeps the corners and only retakes the empty-box photo. "Auto-find paper" goes back to automatic.
- The board (`main.py`) now uses the laptop's calibration whenever it's **newer** than the board's own (by the `saved` time), so a box picked on the laptop reaches the board with the next `deploy_safe.py`. Before, the board kept its own calibration once it had one.
- **Tested:**
  - 8/8 checks: picking saves, click order doesn't matter, Calibrate keeps the picked corners, auto-find replaces them, the collect window's clicks save a picked box, and Esc cancels;
  - the safe end to end, 6/6;
  - the existing calibration (old format, no `manual`) still loads.

## 2026-11-11 (later): on the board, and set to start at boot
- The board wasn't reachable over WiFi at any `HOSTS` address. Over USB it was: `adb` comes with App Lab (`AppData/Local/Arduino15/packages/arduino/tools/adb/32.0.0/`), and `tools/deploy.py` now finds it by itself when `adb` isn't on PATH.
- **Board checks:** the clock is correct; the `mqtt-broker` container is up.
  - `/dev/video0` / `/dev/video1` are `qcom-venus-encoder/decoder`, not cameras. `camera.py` now skips them by name.
  - No USB camera was attached (the single USB-C port was plugged into the laptop).
- **Deployed with `deploy_safe.py`.** The sketch compiled and flashed.
  - Listing `opencv-python-headless` in requirements.txt made uv fail ("no solution found"). The container already has cv2 4.13 + numpy, so it's removed; numpy and paho-mqtt now install fine.
- **The app runs:** model made 2026-11-11 13:35 with answers 0–5 + pinky; the box picked by hand (the laptop's calibration, newer than the board's, was used); MQTT connected; `NO CAM` until the camera is attached.
- **The container sees `/dev/video*`**, so the camera question is mostly answered. It still has to be confirmed with the real USB camera through the hub, plugged in before the app starts.
- **Set as the board's default app** (`arduino-app-cli properties set default /home/arduino/ArduinoApps/finger-safe`), replacing HW7's Ankle Step Counter, so it runs at startup.

## 2026-11-11 (later): unlock signal
- When the safe unlocks, the LED flashes on 0.25 s, then off 1 s, 5 times (6.25 s), then goes off.
  - This is sketch LED mode 6 (`UNLOCK_ON_MS` / `UNLOCK_OFF_MS` / `UNLOCK_FLASHES`); `safe.py` shows it as `LED_UNLOCKED` for `UNLOCKED_S` = 6.25 s with `OPEN` on the matrix. Before, the LED stayed on for 2.5 s.
- Checked:
  - the safe gives mode 6 for 6.25 s, then off;
  - the sketch's pattern, simulated, gives 5 flashes of 250 ms and is off after 6.25 s.
- Deployed over USB (the sketch compiled and flashed). The board picked up the 13:56 model. Finger Safe is still the default app.

## 2026-11-11 (later): each digit checked as it's shown
- **Right digit** (it matches its place in the code): the LED flashes (sketch mode 4, now two quick blinks), then stays on for the next digit.
- **Wrong digit:** the LED goes dark at once, the matrix shows `NO`, and the attempt ends (press the button to try again). Before, the code was only checked after all 3 digits.
- In the pinky lockout, the special code works the same way: a right digit flashes, a wrong one makes the LED dark for 1.5 s and the special code starts over (still locked out). The special code's last digit flashes too.
- Checked: 12/12 logic checks and the safe end to end, 6/6. Deployed over USB; Finger Safe is still the default app.
- Note: per-digit feedback tells someone which digit was wrong, so the code is easier to guess digit by digit (at most 5 + 5 + 5 tries instead of 125).

## 2026-11-11 (later): a fist (0) can be a code digit
- `config.check_code` allowed only 1-5, so Hudson could not use a fist (0). It now allows 0-5, still with no digit twice in a row; `safe.py` counts a locked-in 0 as a digit. Hudson's `SPECIAL_CODE` is (5, 0, 2).
- Checked: a code with fists, (0, 3, 0), opens; the special code (5, 0, 2) ends a lockout; (0, 0, 3) is still refused. Deployed.
