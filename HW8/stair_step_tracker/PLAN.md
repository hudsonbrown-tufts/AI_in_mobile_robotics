# HW8 Stair Step Tracker: plan (stairs upgrade of HW7)

**Status:** coded and tested on synthetic data, 2026-11-21. Next: record stairs (README section 6, Part 2), train, deploy.
HW7's full plan is in `HW7/PLAN.md`. This file lists only what changed.

## Goal
- A copy of HW7's step tracker inside HW8, as the base for the HW8 navigation tracker (behavior cloning).
- Upgraded to work on **stairs**: count steps on stairs, keep distance honest, and track **height climbed**.
- Recording stairs is a **separate part of the calibration**. HW7's level-ground recordings are reused, so they don't need to be recorded again.

## Decisions
| Question | Answer |
|---|---|
| Where | `HW8/stair_step_tracker/`. App `stair-step-wearable` (app names must be unique on the board). Topics `ME193/hudson/hw8/steps/*`. |
| Old calibration | HW7's `data/hudson/` (6 hallway walks, the long walk, standing, `hallway.json`) copied in unchanged. HW6's extra recordings are still added. |
| What "works on stairs" means | 1. steps on stairs counted right; 2. distance = **horizontal** (stair depth per stair); 3. new **height** ± (signed) and a terrain readout (standing / level / stairs up / stairs down). |
| How the net learns height | A third output head, **climbing speed** (m/s, signed, no softplus), mean ± spread like the other two, β-NLL loss. Level ground = 0 m/s, so every recording teaches it. |
| Stairs labels | Each stairs recording is labelled like a hallway walk: the threshold is tuned to the typed step count. Rise per stride = height / strides, and run per stride = horizontal distance / strides. |
| Stairs calibration | Measure the staircase once (number of stairs, rise cm, depth cm), then 3 up + 3 down recordings at different speeds. Type the steps and the stairs walked. |
| Balancing | Standing, level and stairs windows each get 1/3 of the training weight (the stairs are only about 1–2 minutes of data). |
| Uncertainty for height | The same three-part recipe as HW7: random part from the window spreads (`c_climb`), bias correction `k_climb` from the held-out stairs, systematic `s_height` × √(up² + down²) with a 5% floor. |
| Level gate | Windows with \|climb\| < 0.06 m/s add no height, so height doesn't drift on level ground (the same idea as HW7's standing gate). |
| Old model | Still loads: height shows "-" until a model with a climb head is installed. |

## Limits / things to check with real stairs
- Each staircase recording is short (a 16-stair flight is about 8 strides). The window lag (about 1 s) at the start and end is a big share of it. `k_rate` and `k_climb` correct the average, and the leave-one-out table shows what's left. Longer staircases or several flights per recording help.
- Only one staircase: a different rise or depth elsewhere will be slightly off. The height ± doesn't cover a different building.
- On synthetic stairs the plain peak counter double-counts going up (34 vs 16); the network doesn't. Real stairs will show whether that holds.
