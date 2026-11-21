# HW8 Route Guide: plan

**Status:** written 2026-11-21, **not run yet** (Hudson was training the stair step tracker at the time). Next: test (see "Testing" below).

## Goal
- Guide a person along **one specific route**, for example:
  > walk 5 steps, turn left, go down 5 stairs, turn right, walk 12 steps, arrive.
- The guide uses the **stair step tracker** (steps, stairs up/down) plus the **raw IMU** (the gyro gives the heading, so it sees turns).
- **Training:** walk the route at most **10 times**.
  - A **phone web page** (`/train`) is used to type in the route (step numbers and turns) and to correct the guide while walking: **DAgger**.
  - Then **behavior cloning** trains the model on everything recorded.
- **Running:** a different, simple **phone web page** (`/guide`) only says where to go next.

## Pieces
```
UNO Q: stair-step-wearable (unchanged)  --MQTT-->  laptop: server.py
   .../hw8/steps/state  (steps, up_m, down_m, climb, cadence, terrain; ~4/s)
   .../hw8/steps/raw    (50 Hz IMU rows, 5 chunks/s)
                                                    | features.py: FeatureTracker
                                                    |   steps, up/down m since start, heading from the gyro,
                                                    |   total turning, cadence, climb, turn rate (one row per state msg)
                                                    | policy.py: BC network -> P(route step k | features)
                                                    |            RouteFollower: forward filter over route steps
phone (same WiFi)  <-- http://<laptop>:8080 -->     | /train  route editor, recording walks, DAgger corrections, Train
                                                    | /guide  "Turn left", "Walk 5 more steps", ...
```
- Everything runs on the **laptop**. The board app is not touched: the laptop already gets its MQTT messages, and the raw rows are published all the time.
- The phone only needs the laptop's address on the same WiFi. The laptop stays put; the board and the phone roam on the WiFi.

## The behavior cloning problem
- **State (observation)**, one row every state message (about 4/s), all measured since the walk started (`features.py`):

  | # | feature | why |
  |---|---|---|
  | 0 | steps | progress along the route |
  | 1 | metres climbed up | stairs up done |
  | 2 | metres climbed down | stairs down done |
  | 3 | heading (deg, + left) | which turns are done (left vs right) |
  | 4 | total turning (deg, only above 15 deg/s) | progress that never goes back |
  | 5 | cadence / 120 | walking or stopped |
  | 6 | climb speed (m/s) | on stairs right now |
  | 7 | turn rate, last 1 s (deg/s) | turning right now |
  | 8 | heading change, last 3 s (deg) | just turned |

  - **Heading:** the gyro projected on the "up" direction. "Up" comes from the accelerometer, low-passed, with the gyro bias removed while still. Positive means counter-clockwise from above, which is a left turn.
- **Action** = the instruction to give = which **route step k** the person is on: walk / turn left / turn right / turn around / stairs up / stairs down / arrived, plus the count from the route ("5 steps"). The network is a classifier: `P(k | state)`.
- **Expert labels** come from the phone. While walking, Hudson taps **Next** each time a route step is finished, so every state row gets the route step he was really on.
- **Behavior cloning** = supervised learning on those (state, expert action) pairs: a small MLP (9 → 64 → 64 → K), cross-entropy loss, Adam. Trained in PyTorch; run with numpy (`policy.py`).
- **DAgger:**
  - Walk 1 is a pure demonstration: the phone shows the route.
  - From walk 2 on, if a model exists, the phone shows the **model's** instruction (the learner drives) and Hudson follows it. When it's wrong, the page shows "model: X / you: Y" in red, and his taps are the correction.
  - Those corrected states, which only the learner's mistakes lead to, are added to the data (aggregation), and the model is retrained on **all** walks. Repeat, up to 10 walks.
- **RouteFollower** (run time): the raw classifier can flicker, so the guide keeps a belief over route steps and only lets it move forward (k → k, or k → k+1, rarely k+2). Each tick it multiplies by the network's `P(k | state) / prior(k)`. This is a forward filter of a left-to-right hidden Markov model, with the BC network as its observation model. The training report compares the raw policy and the filtered one on held-out walks.
- **Remaining counts:** "Walk 3 more steps" = the typed count minus the steps since entering that route step. The typed count is rescaled by how many steps that route step really took in the training walks.

## Decisions (mine; easy to change)
| Question | Choice |
|---|---|
| Where it runs | Laptop server (Python standard library HTTP + paho via the tracker's `mqttlib`). No changes to the board. |
| Phone pages | Plain HTML/JS, no internet needed, polling every 0.3 s. Voice (speechSynthesis) and vibration when the instruction changes. |
| Route entry | Typed in before the first walk on `/train`. The structure is locked once walks exist; counts can still be edited. |
| Labels | Hudson taps Next at the end of every route step, including turns. Back undoes; tapping a route step in the list jumps to it. |
| Walk limit | 10 per route (`MAX_WALKS`). The page refuses an 11th until one is deleted. |
| Recordings | An event log per walk (`walks/walk_NN.jsonl`): raw rows, state messages, taps, the model's shown step, with 5 s of pre-roll. Features are recomputed from the log, so changing `features.py` never needs new walks. |
| Train | Any time from the `/train` page (or `train_policy.py`). Leave-one-walk-out once there are 2+ walks. |

## Testing (when told to)
1. `testing/sim_route.py`: synthetic walks of a test route, made from the tracker's `testing/synth.py` and `stepnet.py` with a trained model → `walk_*.jsonl`, then `train_policy.py` on them.
2. `server.py` on the laptop with the board; open `/train` and `/guide` on the phone; check that the live numbers move.
3. Record walk 1 (demonstration), Train, walk 2 in DAgger mode, and so on.
