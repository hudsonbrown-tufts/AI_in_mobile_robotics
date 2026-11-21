# HW8 stair step tracker: progress log

HW7's log is in `HW7/PROGRESS.md`.

## 2026-11-21: copied from HW7 and upgraded for stairs (not on the board yet)
- **Copied** `HW7/` to `HW8/stair_step_tracker/`. Not copied: the animation build (49 MB) and the synthetic test data, which `testing/synth.py` regenerates.
  - The app was renamed `stair-step-wearable` and the topics moved to `ME193/hudson/hw8/steps/*`, so it can't clash with HW7's app.
  - `config.py` finds the repo root two levels up (for `tools/` and `HW6/data`).
  - HW7's recordings and its installed model came along. The model is also kept in `model_history/hw7_original/`.
- **Stairs upgrade:**
  - `stepnet.py`:
    - third head = climbing speed;
    - `StepAccumulator` adds up height ± (random + systematic), metres up and down, and terrain;
    - level gate at 0.06 m/s;
    - old models still load (height shown as "-").
  - `dataset.py`: new `stairs` kind and `staircase.json`; `height_m` on every recording (0 on level ground).
  - `labels.py`: stairs labelled like hallway walks; rise per stride. The shin-swing axis and the uncounted-walk threshold still come from level walks only.
  - `train_stepnet.py`:
    - climb head and loss;
    - 3-way balancing (standing / level / stairs);
    - leave-one-out over hallway walks **and** stairs;
    - `k_climb`, `c_climb` and `s_height` (5% floor); height columns in the held-out table and reliability rows;
    - the gradient check includes the climb head;
    - a failed worker (the CUDA "device busy" error, seen once more today) retries up to 2 times.
  - `gui.py`:
    - Live tab: purple height tile, terrain light, height plot, height in the uncertainty bars.
    - Record tab: Part 1 (level, marked as already done) and Part 2 (stairs: staircase size, Record stairs UP / DOWN, asks steps + stairs walked).
  - `main.py` prints the height; `replay.py` shows true vs. network height; `testing/synth.py` makes synthetic stairs (shin leans forward going up, back going down; 16 stairs of 17 × 28 cm).
- **Tested on synthetic data** (6 hallway walks, long walk, standing, 3 up + 3 down):
  - Labels: every recording `ok`.
  - Training: 199 s (36 fold networks + 5).
  - Held out:
    - hallway walks: 1.3% step error, 3.3% distance error, height exactly 0;
    - stairs: 4.5% step error, 4.8% distance error, 0.12 m mean height error on 2.72 m.
    - Calibration: k_climb 1.04, c_climb 0.57, s_height 5% (fit 4.2%).
  - Gradient check: 5e-7. numpy vs. PyTorch: 4e-7.
  - Long test walk: 315 ± 20 steps vs. 316 (inside the range).
  - Replay: stairs heights +2.63 to +2.75 and −2.61 to −2.70 (true ±2.72); hallway walks 0.00 m.
  - Real `main.py` with stubbed MQTT and Bridge, on hallway → stairs up → stairs down: 67 of 68 steps, height −0.07 ± 0.45 m (true 0), 2.8 ms per window.
  - GUI screenshots of both tabs look right.
  - `make_figures.py` still runs.
  - HW7's model in the new code: the long walk gives 110 steps (as before), and the height shows "-".

## 2026-11-21: deployed
- Deployed `stair-step-wearable` (Finger Safe stopped first: one app at a time) and set it as the board's **default app**, replacing Finger Safe (`arduino-app-cli properties set default ...`).
- It runs HW7's model: reads 0 steps standing, about 50 rows/s, 0 dropped, about 60 ms per window for the 5 networks (each window comes every 240 ms). Height shows 0 / "-" until a stairs model is installed.

## Next
1. Open the GUI and check that it shows "board online".
2. Part 2: measure the staircase, record 3 up + 3 down, Train, check the stairs rows, Install and deploy.
3. A counted test on the stairs with the live GUI (steps and height inside the 95% range?).
4. Then the navigation tracker (behavior cloning) on top of this.
