# Midterm 2: Finger-Count Safe

A camera looks down at a plain white sheet of paper (the box) lying on a darker surface. A convolutional neural network counts how many fingers of your right hand are up: 0 (a fist) to 5. On the Arduino UNO Q it's a safe: press the button, show the 3-number code in `config.py`, and a LEGO Single Motor (driven by the laptop over MQTT) turns to open it; press again to close. **Part 1 (finger counting) and part 2 (the safe on the board) are written; part 2 hasn't run on the board yet.**

- Plan: [PLAN.md](PLAN.md) · log: [PROGRESS.md](PROGRESS.md) · the safe on the board: [PORTING.md](PORTING.md) · button and LED: [WIRING.md](WIRING.md)

## Setup
Plug in the USB camera, fix it at a set height looking straight down at a plain white sheet of paper, and keep the paper still. The paper's edges are the box, so it must lie on something **darker** than it (a desk, a table, a dark cloth); a white desk won't work.

All commands run from this folder with the repo's Python: `..\.venv\Scripts\python <script>.py`.

## 1. Take photos (a window)
```
python collect.py
```
1. **Person:** type a name, or pick one already in `data/`. Every person gets their own folder.
2. **Camera:** the cameras it finds are listed (plus `fake`, drawn hands for testing). Pick one and press **Open**. The live feed shows the box outlined: green once calibrated, orange while it's still searching each frame.
3. **Set the box**, with your hand out of it. Either way, the box corners and a photo of the empty box are saved (`calibration.json`, `calibration_empty.png`).
   - **Pick box (click 4 corners):** click the box's 4 corners on the camera picture, in any order (Esc cancels). Since the camera is fixed, this box then **stays put**: **Calibrate** only retakes the empty-box photo, and so does holding the board's button for 2.5 s. Use this if the automatic search ever grabs the wrong area.
   - **Auto-find paper:** finds the white paper automatically. After this, **Calibrate** searches for the paper again each time.
   - Pick again (or auto-find) if the camera or paper moves. `python paper_box.py` can do the same: `M`, then click the 4 corners.
4. Pick a finger count (0 = a fist, right hand; **pinky** = only the little finger out, the lockout signal) and press **Start burst**:
   - a 3 s countdown, then one photo every "seconds between photos" (0.25 s) until "photos per burst" (40);
   - move and turn your hand during it;
   - **Stop burst** ends it early, and **Undo last burst** deletes it.
   - Photos are only saved when the hand check agrees: a hand in the box for 0–5, an empty box for "empty box". The window says so when it's skipping.
5. The table shows the photos so far for each person and count.

- **Keyboard** (when not typing in a box): `0`–`5`, `P` = pinky, `E`, `Space` = start/stop, `U` = undo, `C` = calibrate.
- **Pinky photos** go in their own `data/<person>/pinky/` folder; the 0–5 photos are untouched. Take a few bursts of the pinky, then train again (`train.py` adds the pinky answer when it finds pinky photos, and trains 0–5 only if there are none).
- **Aim for about 150 photos per count**, from more than one burst (e.g. 4 bursts at different times or lighting). That's about 4 minutes. A few empty-box bursts help check the "nothing in the box" detection.
- `python paper_box.py` is a bare preview of the box crop with the same calibration (key C), and `python camera.py --list` shows each camera for 2 s.

## 2. Train
```
python train.py                          # everyone in data/
python train.py --people hudson          # just one person
python train.py --people hudson lucy     # just these people
```
- Uses the GPU: up to 80 epochs (`--epochs`), each showing 2 freshly edited versions of every photo (`--versions`), so 160 versions per photo in a full run. About a minute for a few hundred photos.
- First it checks on photos it didn't learn from:
  - with 2 or more people, leave-one-person-out;
  - with one person, the newest burst of each count (or, if a count has only one burst, the last 25% of each burst).
- It prints the accuracy and a confusion matrix, then trains on everything.
- It saves `models/finger_cnn.pt` and `models/finger_cnn.json` (the board version, checked against PyTorch).

## 3. Test
```
python test_live.py        # live: count, the 6 probabilities, "locked in" when steady for 0.5 s at 80%+
python evaluate.py         # saved photos: accuracy, confusion matrix, figures/mistakes.png
python evaluate.py --people anna     # e.g. a person who wasn't in the training set
```

## 4. The safe on the UNO Q
1. Wire the button to D2 and the LED (with a 220 Ω resistor) to D3: [WIRING.md](WIRING.md).
2. Set the code (`SECRET_CODE`) and the motor's opening direction (`OPEN_DIRECTION`) in `config.py`.
3. `python deploy_safe.py`: copies the shared files and the trained model into `finger-safe/` and deploys it.
4. `python safe_laptop.py`: connects the LEGO Single Motor (purple card) and follows the board. Leave it running.
   - `python safe_laptop.py --test` turns open and back once, to check the direction.
5. `python safe_laptop.py watch`: the board's view of the paper and what the safe is doing.
6. **Using it:**
   - press the button, then show the 3 digits one after another, holding each steady for about half a second;
   - the safe opens on the right code;
   - press again to close.
   - Hold the button 2.5 s (nothing on the paper) to recalibrate.
7. **Pinky lockout:**
   - After pressing the button, showing a **pinky** locks the normal code out: the LED **flashes** and the matrix shows `LOCKOUT`.
   - Then show the **special code** (`SPECIAL_CODE` in `config.py`). The safe goes back to normal: LED on, waiting for the normal code.
   - A wrong special code shows `NO` and keeps waiting.
   - The lockout is saved: a timeout, the button or a restart doesn't clear it, only the special code does.
   - It needs a model trained with pinky photos.

Everything else (MQTT topics, files, troubleshooting) is in [PORTING.md](PORTING.md).

## The network (`model.py`, numpy copy in `finger_net.py`)
| Layer | Output |
|---|---|
| input: the box, 64 × 64 colour | 3 × 64 × 64 |
| conv 16 filters 5×5 → ReLU → max-pool | 16 × 32 × 32 |
| conv 32 filters 3×3 → ReLU → max-pool | 32 × 16 × 16 |
| conv 64 filters 3×3 → ReLU → max-pool | 64 × 8 × 8 |
| flatten → dropout 0.3 → linear | 7 scores: 0–5 fingers and pinky (6 for a model trained without pinky photos) |

- 48,934 weights.
- **Loss:** cross-entropy, with each count weighted equally.
- **Optimizer:** Adam, learning rate 0.001, up to 80 epochs (it keeps the epoch that scores best on the held-out photos).
- **Augmentation, 2 fresh versions of every photo each epoch (done on the GPU, a whole batch at once):**
  - rotation ±25°;
  - shift ±12%;
  - scale 0.85–1.15;
  - brightness, contrast and colour ±25%;
  - a slight blur on 20% of them.
- No left-right flip, since it's for the right hand only.

## Files
| File | What | Board? |
|---|---|---|
| `config.py` | the code `SECRET_CODE`, camera, sizes, thresholds | yes |
| `camera.py` | opens the USB camera (or `fake`) | yes |
| `paper_box.py` | finds the white paper (the box), crops it, "is there a hand?" | yes |
| `finger_net.py` | the trained network in numpy, and the Stabilizer ("locks in" a steady count) | yes |
| `safe.py` | the safe's state machine: button, 3 digits, open/closed (saved) | yes |
| `finger-safe/` | the UNO Q app: `python/main.py`, `sketch/sketch.ino`; the shared files are copied in by `deploy_safe.py` | board |
| `deploy_safe.py` | copy into the app + deploy | laptop |
| `safe_laptop.py`, `mqttlib.py` | turns the LEGO lock when the board says so; `watch` / `press` / `calibrate` | laptop |
| `collect.py`, `dataset.py` | taking and loading photos | laptop |
| `model.py`, `train.py` | PyTorch network and training | laptop |
| `test_live.py`, `evaluate.py` | testing | laptop |
| `testing/fake_hand.py`, `testing/make_fake_data.py`, `testing/test_safe_end_to_end.py` | drawn hands, and the whole safe with fake hardware | laptop |

## Testing without the camera
```
python testing/make_fake_data.py                  # drawn hands -> testing/data_fake/
python train.py --data testing/data_fake --out-pt fake.pt --out-json fake.json
python evaluate.py --data testing/data_fake --model fake.json
python test_live.py --camera fake --model fake.json
```
Don't train the real model on the fake images; they're only for checking the code.

The whole safe without hardware: `python testing/test_safe_end_to_end.py --model fake.json`. It runs the real board `main.py` and the laptop's lock controller with a fake button, camera, motor and MQTT, then checks: the right code opens, a press while open closes, a wrong code stays closed.
