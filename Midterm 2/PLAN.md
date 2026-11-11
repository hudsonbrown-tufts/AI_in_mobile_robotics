# Midterm 2: Finger-Count Safe (camera + CNN)

**Status:** plan v2 (2026-11-04). Part 1 (finger counting) works with real photos. Part 2 (the safe on the UNO Q, the button/LED, the LEGO lock over MQTT) is written and tested with fake hardware (2026-11-05); see PORTING.md and WIRING.md.

## Decisions (2026-11-04)
| Question | Answer |
|---|---|
| What is "0"? | **a fist**. An **empty box is "nothing"**: not a network answer. A quick check against a photo of the empty box (taken when calibrating) runs before the network. |
| Repeated digits | the code can't have the **same digit twice in a row** (e.g. (2, 2, 5) is refused); it may repeat later, e.g. (2, 5, 2). `config.check_code()` enforces it. |
| Hands | **right hand only**, so the augmentation does **not** flip left-right |
| Colour | **colour** 64 x 64, so the hand stands out against the paper |

## The final goal (later phases)
Walk up to the safe → press a button → the LEDs light up → show 3 numbers (1–5) with your fingers under the camera, one after another → the safe unlocks if they match the code, otherwise it stays locked. It runs on the Arduino UNO Q in the end; for now everything runs on the laptop with an external USB camera.

## This phase: count fingers
1. Find the white sheet of paper in the camera image and crop to it (the paper is the box).
2. A training app that takes photos fast: pick a person and a finger count, then it takes one photo every N seconds until you switch.
3. A CNN trained on those photos (with rotation/shift augmentation), with a held-out check.
4. A live test: point the camera, see the predicted finger count and how sure it is.

The safe's 3-number code is a constant in `config.py` now, so it's ready for phase 2.

---

## 1. Setup
- External USB camera at a fixed height, looking straight down at a plain **white sheet of paper** on a darker surface. The paper's edges are the box; the hand stays on the paper. (Changed 2026-11-04 from a red border.)
- `config.py` has `CAMERA_INDEX` (the USB camera is usually 1; the laptop's built-in one is 0). `--list-cameras` shows which index is which.

## 2. Cropping to the paper (`paper_box.py`)
1. Keep the pixels that look like paper: bright (automatic Otsu threshold) and nearly colourless. Take the biggest region's convex hull (so an arm over the edge doesn't cut a notch) and fit 4 corners, pulled in 3% so the paper's edge isn't in the photo.
2. **Perspective-warp** the paper to a square, so the hand image is the same size and straight even if the camera is a little tilted.
3. Resize to **64 × 64 colour pixels** for the network (from ~640×480: about 70× fewer numbers).
4. Since the camera and paper don't move, pressing `C` saves the 4 corners to `calibration.json`. Then the crop no longer depends on finding the paper every frame: faster, steadier, and simpler on the board. If no calibration is saved, it detects the box every frame.
- The preview window draws the detected box so you can see it's right.

## 3. Collecting photos (`collect.py`)
- An OpenCV window with the live camera, the cropped 64×64 view, and a status line.
- Type the **person's name** at the start (`--person hudson`). Each person gets their own folder, so the dataset can hold many people's hands.
- Keys:
  - `0`–`5`: choose the finger count
  - `Space`: start / stop a burst, which takes one photo every `CAPTURE_INTERVAL_S` (default 0.25 s, so 4 photos a second)
  - `C`: calibrate the box
  - `Q`: quit
- During a burst: a 3-2-1 countdown, then photos. A counter shows how many photos each finger count has for this person and for everyone.
- Move the hand around, turn it a little, and switch between left and right hands during a burst. That variety is worth more than extra photos.
- **Saved as:** `data/<person>/<count>/<session>_<n>.png`, the cropped 64×64 image. The full camera frame isn't kept, which keeps the dataset small.
- **Suggested amount:** about 150 photos per count per person: 6 counts × 150 at 4 photos/s ≈ 4 minutes of photos.

## 4. The network (`model.py`), as you asked
| Layer | Output (for a 3 × 64 × 64 input) | Why |
|---|---|---|
| Conv 3→16, kernel 5, ReLU, MaxPool 2 | 16 × 32 × 32 | big 5×5 filters for edges of fingers vs paper |
| Conv 16→32, kernel 3, ReLU, MaxPool 2 | 32 × 16 × 16 | finger shapes (combinations of edges) |
| Conv 32→64, kernel 3, ReLU, MaxPool 2 | 64 × 8 × 8 | whole hand layouts (how many fingers stick out) |
| Flatten → Dropout 0.3 → **Linear 4096 → 6** | 6 scores | one score per answer: 0, 1, 2, 3, 4, 5 fingers |

- **3 convolution layers of different sizes**: 16, 32 and 64 filters, with kernels 5, 3 and 3. Each is followed by ReLU and **max-pooling**, and one **linear layer** at the end combines everything into **6 answers**.
- Padding keeps each conv layer the same size, and each pool halves it.
- About 49,000 weights.
- **Loss:** `CrossEntropyLoss` (classification, not a number), weighted so each finger count counts equally even if it has more photos. Softmax on the 6 scores gives "how sure" for the live test.

## 5. Augmentation (making more data from your photos)
Every epoch, each photo gets a fresh random variation (torchvision transforms):

| Change | Range | Stands in for |
|---|---|---|
| rotate | ±25° | hand turned |
| shift | ±12% of the box | hand not centred |
| scale | 0.85–1.15 | hand closer / bigger |
| brightness / contrast / colour | ±25% | room lighting, skin tone |
| a little blur | sometimes | camera focus |

## 6. Training (`train.py`)
- Reads every person's photos.
- **Honest test split.** Photos in one burst are nearly identical, so a random split would test on near-copies of the training photos.
  - With 2 or more people: **leave-one-person-out**, so you can see whether it works on a new hand.
  - With 1 person: the **last burst of each finger count** is held out.
- Adam optimizer (lr 0.001), batches of 64, up to 40 epochs, keeping the epoch with the best held-out accuracy. Uses the laptop's GPU if there is one (there is: CUDA works).
- Prints a **confusion matrix** (true count vs predicted), so it's clear which counts get mixed up, e.g. 3 vs 4.
- Then trains on all the data and saves `models/finger_cnn.pt` (PyTorch) and `models/finger_cnn.json` (plain weights, for the board). It checks that the numpy version gives the same answers as PyTorch.

## 7. Testing
- **`test_live.py`:** the live camera with the crop.
  - Shows the predicted finger count in big text, the 6 probabilities as bars, and the frames per second.
  - A count only "locks in" when it's the same for about 0.5 s with at least 80% confidence. This is the same rule the safe will use for each digit.
  - Uses the numpy model by default, so it tests exactly what will run on the board.
- **`evaluate.py`:** accuracy and confusion matrix on any saved photos, e.g. a new person's, without retraining. It also saves a grid of the photos it got wrong, to show where it struggles.

## 8. Files and moving to the UNO Q
Everything is split into the part that will move to the board and laptop-only tools:

| File | Moves to the board? | Purpose |
|---|---|---|
| `config.py` | yes | `SECRET_CODE = (2, 5, 3)`, camera index, image size, timings, confidence threshold |
| `paper_box.py` | yes | red-box detection + crop |
| `finger_net.py` | yes | numpy forward pass of the trained CNN (no PyTorch needed on the board) |
| `models/finger_cnn.json`, `calibration.json` | yes | the trained network, the saved box corners |
| `collect.py`, `model.py`, `train.py`, `evaluate.py` | no | laptop: photos, PyTorch training |
| `test_live.py` | (becomes the board's `main.py` in phase 2) | live camera + prediction |
| `PLAN.md`, `PROGRESS.md`, `README.md` | | plan, dated log, how to use it |
| **`PORTING.md`** | | step-by-step notes for the move. It's updated as I build, so moving is a checklist, not detective work. |

Planned for `PORTING.md`:
- the UNO Q app layout (`app.yaml`, `python/main.py`, `sketch/` for the button and LEDs over the Bridge);
- the camera on the board's USB port;
- which Python packages it needs (`opencv-python-headless`, `numpy`);
- running the network with numpy, like HW7 (no PyTorch on the board);
- expected speed (a 64×64 CNN in numpy should take tens of ms per frame on the board);
- what changes (no preview window on the board; the LEDs show the state instead).

**Phase 2 (later, when you say so):** `safe.py`, the state machine. LOCKED → button → LEDs on → read digit 1, 2, 3 → compare with `SECRET_CODE` → UNLOCKED or back to LOCKED. A digit counts after it's steady for a moment, and you show a fist / move your hand out of the box between digits. Then move it to the UNO Q.

## 9. Build order
1. `config.py`, `paper_box.py` + a quick preview (`python paper_box.py`): check that the paper is found and cropped. **You check it with the real camera and paper.**
2. `collect.py`. **You take photos.**
3. `model.py`, `train.py` (+ numpy `finger_net.py` and its check).
4. `test_live.py`, `evaluate.py`.
5. README, PORTING, PROGRESS.

Before you've taken any photos, I'll test everything on fake images (drawn "hands" with N fingers), so the code is known to work when you start.

## 10. Questions (my default in **bold**)
1. The network has 6 answers. Should **0 mean "fist or empty box"** (both "no number")? It will also be the signal between digits in phase 2.
2. Default code: **`(2, 5, 3)`**. You can change it in `config.py`. Should repeated digits like (2, 2, 5) be allowed later? **No** ("three different numbers", as you said).
3. Augmentation includes **left-right flip**, so either hand works. Or do you want one hand only?
4. **64 × 64 colour** input: small and fast, and enough to see fingers. Or grayscale, to make it even smaller?
