# HW8 Stair Step Tracker (HW7's step counter, upgraded for stairs)

This is a copy of the HW7 ankle step counter, upgraded to also work on stairs. It is the base for the HW8 navigation tracker (behavior cloning). The UNO Q with an MPU-6050 on the right ankle tracks four things live:
- **Steps**, on level ground and on stairs.
- **Distance walked**, which is now *horizontal* distance (on stairs, the depth of each stair).
- **Height climbed** (new). It goes up on the way up the stairs and down on the way down.
- **Terrain right now**: standing, level, stairs up, or stairs down.

Steps, distance and height each come with an uncertainty: a ± range, a 95% interval, and a breakdown of where the uncertainty comes from. An ensemble of 5 small 1D CNNs does all of it. They are trained with PyTorch by backpropagation and run on the board with numpy.

- **HW7's original:** `HW7/` is unchanged.
- **How the network works:** [HOW_THE_NET_WORKS.md](HOW_THE_NET_WORKS.md). Sections 1–10 are HW7's explanation; section 11 is the stairs upgrade.
- **Plan / log:** [PLAN.md](PLAN.md), [PROGRESS.md](PROGRESS.md)

## 1. What changed from HW7
| | HW7 | HW8 stair step tracker |
|---|---|---|
| Network outputs | stride rate, walking speed (each mean ± spread) | the same two, **plus climbing speed** (m/s, + up, − down) |
| Distance | along the path | horizontal (on stairs: stairs × stair depth) |
| New readouts | – | height ± 95%, metres up and down, terrain light |
| Calibration | Part 1: hallway + long walk + standing | Part 1 **kept**: your HW7 recordings were copied into `data/`. **Part 2 (new): stairs**, about 6 recordings |
| Leave-one-out check | 6 hallway walks | hallway walks **and** stairs recordings |
| App / topics | `step-counter-wearable`, `ME193/hudson/hw7/*` | `stair-step-wearable`, `ME193/hudson/hw8/steps/*` |

Until you record stairs and train, the app runs HW7's model unchanged. In that state the height shows "-" and the GUI says to record stairs.

## 2. Hardware
The same as HW6/HW7: GY-521 (MPU-6050) on the UNO Q's I2C header, strapped to the outside of the right ankle, with a power bank and WiFi. The MQTT broker is the Mosquitto container on the board (HW6/README.md section 7).

## 3. How it fits together
```
[MPU-6050] --I2C--> [sketch: 200 Hz -> 50 Hz rows, LED matrix text]          (HW6's sketch)
                          | Bridge: get_samples() / set_display(text, 0)
                    [board python: main.py + stepnet.py]
                      every 0.24 s: last 2 s -> 5 networks -> rate ±, speed ±, climb ±
                      StepAccumulator -> steps ±, distance ±, height ±, terrain
                          | MQTT ME193/hudson/hw8/steps/state  (about 4/s)  -> GUI
                          |      ME193/hudson/hw8/steps/raw    (rows, 5/s)  -> recordings
                          | <-   ME193/hudson/hw8/steps/cmd    "reset"
[laptop: gui.py]  Live tab  |  Record and train tab (Part 1 level, Part 2 stairs -> train -> install + deploy)
```

## 4. Files
| Path | Purpose |
|---|---|
| `stair-step-wearable/` | the UNO Q app (`app.yaml`) |
| `.../python/stepnet.py` | numpy network (3 heads), ensemble, `Windower`, `StepAccumulator` (steps, distance, height) |
| `.../python/main.py`, `.../sketch/` | the same as HW7, apart from the topics and the printed height |
| `.../python/stepnet_model.json` | the installed model (HW7's until you train with stairs) |
| `gui.py` | laptop GUI |
| `dataset.py` | recordings: `hall`, `long`, `standing`, and new `stairs` (+ `staircase.json`) |
| `labels.py` | stride times from typed step counts; height and distance per stride |
| `train_stepnet.py` | training, leave-one-out check, calibration (k, c, s for steps, distance and height), export |
| `replay.py`, `make_figures.py` | run recordings through the board code; figures |
| `testing/synth.py` | synthetic walks **and stairs** with known truth; `testing/fake_board.py` |
| `data/hudson/` | HW7's recordings (copied) + your stairs recordings |
| `model_history/hw7_original/` | HW7's model, kept for comparison |

## 5. Running it
```
python tools/deploy.py stair-step-wearable                       # deploy (stops whatever app is running)
.venv/Scripts/python HW8/stair_step_tracker/gui.py               # laptop GUI
```
Press **Reset count to 0** on the Live tab before a walk.

## 6. Calibration
On the GUI's **Record and train** tab.

**Part 1, level ground: already done.** Your 6 hallway walks, the long test walk and the standing recording from HW7 are in `data/hudson/`, along with the hallway length (11 m). HW6's standing and walking recordings are still added automatically. Record more only if you want to.

**Part 2, stairs (new, about 10 minutes):**
1. Measure the staircase once:
   - count its stairs;
   - measure one stair's **height** (rise) and **depth** (tread) in cm;
   - type them in and press Save.

   A longer staircase is better. If the building has several flights in a row, walking them all as one recording is fine: type the total number of stairs.
2. Record **3 up and 3 down**, at different speeds (slow, normal, a bit fast). For each one:
   - Press **Record stairs UP** (or DOWN) and wait for the beep.
   - Stand still at the bottom (or top).
   - Walk the whole staircase, **counting every step**.
   - Stop and stand still. Recording stops by itself 3 s later.
   - Type the steps you counted (it starts at the number of stairs) and how many stairs you walked.

   Don't skip stairs or stop halfway. Holding the rail is fine.
3. The GUI checks each recording with an independent automatic count and offers a redo if they disagree.
4. Press **Train**. It takes about 3–4 minutes: 3 networks for each of the 12 held-out recordings, then 5 final ones. Check the log:
   - every recording's labels say `ok`;
   - in the held-out table, the stairs rows have a "true h" and "predicted h";
   - the hallway rows should keep a height of about 0;
   - check the reliability table and the long-walk test.
5. **Install and deploy** (or **Discard**). The old model is kept in `model_history/`.

From the command line: `.venv/Scripts/python HW8/stair_step_tracker/train_stepnet.py --install`.

## 7. Testing without the board
```
.venv/Scripts/python HW8/stair_step_tracker/testing/synth.py     # synthetic walks + 6 stairs recordings
.venv/Scripts/python HW8/stair_step_tracker/train_stepnet.py --data HW8/stair_step_tracker/testing/data_synthetic --no-hw6 --out m.json
.venv/Scripts/python HW8/stair_step_tracker/replay.py --data HW8/stair_step_tracker/testing/data_synthetic --no-hw6 --model m.json --plot
.venv/Scripts/python HW8/stair_step_tracker/testing/fake_board.py --model m.json --topic-prefix test/hw8
```

## 8. MQTT messages
`ME193/hudson/hw8/steps/state` has every field HW7 had (see HW7/README.md section 7), plus:

| Field | Meaning |
|---|---|
| `height_m`, `height_sd`, `height_lo`, `height_hi` | height change since reset (m, + up), 1σ, 95% range |
| `height_sd_parts` | `random`, `systematic` (1σ, m) |
| `up_m`, `down_m` | total metres climbed up / down |
| `climb`, `climb_sd` | climbing speed of the current window (m/s) |
| `terrain` | `standing`, `level`, `stairs up`, `stairs down` |
| `stairs_model` | false while the installed model has no climb head (HW7's) |
| `members_climb`, `stairs_s` | each network's climbing speed; seconds counted as stairs |

`.../raw` and `.../cmd` (`reset`) are the same as HW7.

## 9. Troubleshooting
- **Training stops with a CUDA "device busy" error:** a worker process sometimes hits it. A failed network now retries by itself. If training still stops, press Train again.
- **A stairs recording's labels say TOO FAR OFF:** the gyro peaks don't match the typed count within 1 stride. Recount and redo it.
- **Height creeps on level ground:** windows climbing slower than 0.06 m/s count as level, so this shouldn't happen. If it does, record more stairs at different speeds and retrain.
- The rest is the same as HW7's README section 8 (board unreachable → `HOSTS` in `tools/board_secrets.py`, `NO MODEL` → train and deploy).
