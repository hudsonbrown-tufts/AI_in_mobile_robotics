# Final project plan: Smart Glasses (an on-device LLM on the UNO Q)

Status: **Stages 0–3 done** (see PROGRESS.md); Stage 4 is next, when the board is on.
Updated 2026-12-03: **no speaker.** The spoken answers go through the board's
website to Hudson's phone (its speaker or a headset): section 4, "Sound out".
Hudson writes the write-up (Notion page). This folder keeps everything the
write-up and the two movies need: measurements, figures, photos, logs.

## 1. The idea (Hudson's words, cleaned up)
**Smart Glasses**: chemistry goggles (built: everything taped on; the 3D-printed frame was not used) with a camera (the Midterm 2
webcam, which has a microphone), an IMU, and a 5 mm LED, wired to an Arduino
UNO Q. A blind person nods their head in a specific way, and the glasses say
out loud what object is in front of them, through the wearer's phone (its
speaker or a headset), which keeps the board's website open. They can also say
a wake word they choose, then ask a question out loud. The 5 mm LED shows other
people that the camera is on; the UNO Q's LED matrix shows what the glasses are
doing. The board also serves a website: the settings, and the page that plays
the spoken answers on the phone. The board also takes typed
commands over MQTT, runs them through an on-device LLM, does the task, and
answers.

## 2. Constraints, stated up front (Kat's advice)
- **On the device, offline.** Every model runs on the UNO Q: no cloud API, no
  laptop in the loop. The only network use is the MQTT broker the assignment
  requires, and the glasses must still work with no network at all (nod → answer).
- **A 4 GB board.** The UNO Q has 4 GB of RAM shared with Linux, App Lab, Docker
  and the MQTT broker, and 4 slow ARM cores (Cortex-A53). So we use small,
  quantized models only, and we measure RAM and time for every one.
- **Safety.** The user can't see. A confident wrong answer is worse than "I'm
  not sure". The rules are in section 8.
- **One USB-C port.** The camera (with its microphone) and power share it
  through a powered USB-C hub.

## 3. The assignment, as a checklist
| Requirement | Where it's met |
|---|---|
| Commands from `ws://test.mosquitto.org:8080`, topic `ME193/q/hudson/cmd` | Stage 1: MQTT over websockets (paho-mqtt `transport="websockets"`) |
| Answer on MQTT, e.g. "I am done" on topic `hudson` | Stage 1: replies on `ME193/q/hudson/cmd` (Hudson's choice; see section 5 on ignoring its own replies). The topic can be changed on the settings website |
| A `/status` option: things are running, and what it is doing now | Stage 1: `/status` command plus a retained heartbeat on `ME193/q/hudson/status` |
| Run commands through an LLM, which does what's asked by building up skills | Stages 2–4: LLM → grammar-checked JSON plan → skills |
| Return requested information (yaw etc.) or just "done" | Stage 4: the `report` skill, e.g. "tell me the yaw over MQTT" |
| "Write Hi on the LED matrix and then tell me over MQTT that it is done" works | It is test case #1 in the test suite, run every stage |
| Wrapped up into a totally cool application | Stage 5: the glasses, with a wake word you choose and a settings website |
| Works every time (8/10) | Stage 6: an automated test suite of about 100 MQTT commands, with pass rates |
| Knows its limitations and doesn't return garbage outside its domain (9/10) | The "can't do" skill, confidence thresholds, "I'm not sure" (section 8), with out-of-domain test cases |
| Compare at least two models and say why we chose one | Section 6: measured on the board, results kept in `results/` |
| 1-min stop-action movie of the whole system (no voice-over) | Section 10: material collected while building |
| 2–4 min stop-action movie of how the transformer works (voice-over) | Section 10: real token, attention and output data from *our* LLM |
| Limitations, successes, next steps, intro, GitHub link, reflection, everything needed to replicate (CAD etc.) | Hudson writes these. This folder provides README, parts list, wiring, CAD, and the measurement tables |

## 4. Hardware
| Part | Plan | Question |
|---|---|---|
| Glasses frame | **Chemistry goggles with the camera and IMU taped on** (changed 2026-12-09; the planned 3D-printed frame was not used) | built |
| Camera with microphone | **The Midterm 2 USB webcam** (it has the mic), on the bridge of the glasses | decided |
| IMU | MPU-6050 on the temple (the arm of the glasses), on I2C to the STM32 side, as in HW6–HW8 (`Wire`, 0x68). Its sketch code is reused | decided |
| Camera-on light | **A standard 5 mm LED** + resistor on the front of the frame, on a sketch pin. It is on whenever the camera or microphone is recording | decided |
| LED matrix | The UNO Q's built-in matrix: text from commands, plus icons for listening / thinking / speaking | decided |
| Sound out | **Hudson's phone**, its speaker or a headset (wired or Bluetooth), playing the answers from the board's website. No speaker, amp or USB audio adapter on the glasses | decided 2026-12-03 |
| UNO Q, hub, battery | In a small box on the belt or in a pocket; a powered USB-C hub; a USB power bank | decided (Hudson has both) |

**Sound out: through the phone (decided 2026-12-03).** The glasses have no speaker.
The board's website has a **Listen page**; the phone keeps it open, and every
spoken answer is played there, on the phone's speaker or a headset connected
to the phone.
- **How it works:** the page keeps a live connection to the board (a websocket,
  or server-sent events). When a skill says something, the board pushes it to
  the page and the phone plays it. Browsers only allow sound after a tap, so the
  page has one big "Start audio" button. It plays a short tone when connected,
  and it reconnects by itself.
- **Who makes the voice** (compared in Stage 4, see 6c):
  - **A. the board** makes the audio (text-to-speech on the board, e.g. Piper)
    and sends a short audio clip; the phone only plays it. Everything stays
    under our control and on the device.
  - **B. the phone** speaks the text with its own built-in voice (the browser's
    `speechSynthesis`); the board only sends the text. Nothing to run on the
    board, and good voices, but the voice depends on the phone.
- **Network:** the phone must reach the board.
  - Same WiFi (Tufts_Robot in the lab), or the board joins the **phone's
    hotspot**. The board already has "Hudson's Phone" saved, and the hotspot
    also gives the board internet for the MQTT broker.
  - The board's own hotspot (HW8) is not suitable: no internet, so
    test.mosquitto.org can't be reached.
- **Things to test, because phones pause web pages:**
  - when the screen locks or the browser goes to the background (iOS is
    strict), sound and the connection may stop;
  - the plan is to keep the screen on (auto-lock off while wearing the glasses).
    The Wake Lock API needs HTTPS, which the board's plain-http page doesn't
    have;
  - test with the real phone and a headset.
- **Safety:** if no Listen page is connected, the glasses can't talk. Then:
  - the answer goes on the LED matrix;
  - the 5 mm LED blinks a "no audio" pattern;
  - `/status` and the status topic say "no audio page connected".
  The page also keeps a written list of recent answers.
- **History:** the Stage 0 sound findings (the A0 DAC, the Bridge's 6.4 kB/s,
  the board's own line-out on JMISC) stay in PROGRESS.md. They're no longer
  needed.

Replication materials, kept up to date in this folder:
- `cad/`: mount files (STL + the source, e.g. an Onshape link);
- `WIRING.md` + a wiring diagram figure, made the same way as in Midterm 2;
- `BOM.md`: parts list with links and prices.

## 5. The software design
```
        MQTT (test.mosquitto.org, websockets)            head nod (IMU)        wake word + question
        ME193/q/hudson/cmd                                    |                       |
               |                                        gesture detector       speech-to-text
               v                                              |                       |
        +-----------------------------------------------------------------------------------+
        |  main app on the UNO Q (Python, App Lab app "smart-glasses")                       |
        |    command text --> LLM (llama.cpp, grammar-constrained) --> JSON plan of skills   |
        |    plan --> checked against the skill list --> skills run one at a time             |
        +-----------------------------------------------------------------------------------+
           |          |            |              |             |              |
       matrix text  5 mm LED  identify object   read IMU     speak (TTS)        reply / status
       (STM32)    (STM32)      (vision model)   (yaw ...)    (website →         (MQTT + website)
                                                              phone/headset)
```
- **Typed commands go through the LLM.** It turns free text into a small JSON
  plan, for example `[{"skill":"matrix_text","text":"Hi"},{"skill":"reply","text":"I am done"}]`.
- **A grammar (GBNF in llama.cpp) forces the output** to be valid JSON using only
  real skills with valid arguments, so the model physically can't produce
  garbage or an unknown action. There is also a `cannot_do` skill with a reason,
  for requests outside what the glasses can do.
- **The head nod doesn't need the LLM.** The gesture runs the identify → speak
  path directly, which keeps it fast. A spoken question goes through the LLM,
  like a typed command.
- **Wake word.** The microphone listens all the time, for the wake word only.
  After the wake word, the 5 mm LED turns on and it records the question, turns
  it into text, and sends it through the LLM like a typed command. Nothing is
  recorded or kept before the wake word. The wake word is set on the settings
  website and works at once, so the wake-word model must take a typed word, not
  need training for each word (6c).
- **Replies on the command topic.** Hudson picked `ME193/q/hudson/cmd` for
  replies too. The board would then hear its own replies as new commands, so
  every reply is marked (e.g. `{"from":"smart-glasses", ...}`) and the board
  ignores messages it sent itself. The plain text ("I am done") stays readable.
- **The website,** served by the board (the App Lab web page on port 7000, or
  our own server). It has two parts:
  - the **Listen page**, which the phone keeps open: it plays the spoken
    answers (section 4, "Sound out");
  - the **settings**, saved on the board and taking effect without a restart:
  - wake word;
  - voice speed and which voice (volume is the phone's own);
  - the "not sure" confidence threshold;
  - head-nod sensitivity, and nod on/off;
  - MQTT broker and topics;
  - which object model / LLM to use;
  - whether photos are kept for debugging (off by default).
  It also shows live status: what the glasses are doing, the last commands and
  answers, and errors (camera missing, IMU not answering ...).
- **Skills** (first list; each one is tested on its own):
  - `matrix_text(text)`;
  - `matrix_icon(name)` and `led(on/off/blink)` (the 5 mm LED);
  - `say(text)`;
  - `identify()`: what object is in front of the camera, with a confidence;
  - `describe()`: a longer answer, if the scene model is fast enough;
  - `imu(what)`: yaw / pitch / roll / still or moving;
  - `listen(seconds)`;
  - `reply(text or value)`;
  - `wait(seconds)`;
  - `status()`;
  - `cannot_do(reason)`.
- **Where things run.** The App Lab app holds the main program and the sketch
  (matrix, LEDs, IMU). Stage 0 showed the App Lab container can use the webcam
  and its microphone. The LLM runs in its own container (`llm-server`), like
  `route-guide` in HW8.

## 6. Models: candidates, and how we choose (measured on the board)
We don't train an LLM from scratch; that would need far more data and compute
than we have. We use small pretrained models and measure them on the board.
Each choice compares at least two models with the same tests, and the
results tables go in `results/` for the write-up.

### 6a. The "what is this object" model (the core of the glasses)
| Candidate | How it works | Expected strength | Expected weakness |
|---|---|---|---|
| **A. Open-vocabulary image–text model** (e.g. MobileCLIP-S0/S1 or a small CLIP), with a list of a few thousand everyday object names | The image and every name are turned into vectors, and the closest name wins. The names' vectors are computed once on the laptop and saved | A large "database" of objects without training; fast (around a second, to measure); gives a similarity score we can use for "I'm not sure" | Names one main object; can confuse similar things |
| **B. Small vision-language model** (e.g. SmolVLM-256M/500M or Moondream 0.5B, in llama.cpp) | Looks at the image and writes a sentence | Open-ended: "a red mug on a table"; can answer questions about the image | Probably slow on these cores (tens of seconds, to measure); can make things up confidently |
| C. Object detector (e.g. YOLO11n, 80 COCO classes) | Boxes around known objects | Fast; can say where ("to your left") | Only 80 kinds of objects |

This option A is the "dictionary" idea done better: the dictionary is just
names, and the model knows what they look like, so nothing is trained by hand.

**Test:** about 100–150 photos of real objects taken *through the glasses
camera* at home and in the lab, plus "nothing useful" photos (a wall, a blurry
frame, the floor). For each model, measure:
- top-1 / top-3 accuracy;
- seconds per answer on the board;
- RAM;
- how often it says something wrong *with* confidence, at the threshold we pick;
- how often it correctly says "not sure" on the junk photos.

Our guess is A as the main answer, with B as an optional "describe more" skill
if its time is bearable, but the measurements decide.

### 6b. The command LLM
| Candidate (4-bit quantized, llama.cpp) | Why it's a candidate |
|---|---|
| Qwen2.5-0.5B-Instruct | Very small and fast; may miss multi-step commands |
| Qwen2.5-1.5B-Instruct (or Llama 3.2 1B / Gemma 3 1B) | Better at following instructions; slower, more RAM |

**Test:** about 60 written commands with the correct plan for each. They cover
one-step, multi-step and "tell me X" commands, odd wording and typos, and
out-of-domain requests ("book me a flight", "what's 2+2", "delete your files").
For each model, measure:
- the plan is exactly right;
- out-of-domain requests are refused with `cannot_do`;
- seconds per command (time to first token, tokens per second);
- RAM.

Each runs with and without the grammar, to show what the grammar fixes. If
neither is good enough, a small LoRA fine-tune on generated example commands
(trained on the laptop, run on the board) is the fallback.

### 6c. Speech and gesture (also measured and compared)
- **Speech to text:** whisper.cpp `tiny.en` vs `base.en` (or Vosk), measured on
  accuracy over 30 recorded questions and the time per question.
- **Wake word** (must accept any word typed on the website, with no training):
  - Vosk (small English model) limited to a tiny grammar: the wake word or
    "unknown". A new word only changes the grammar text, so it works at once.
  - whisper.cpp `tiny.en` on short chunks, checking the text for the wake word.
    Simpler, but more CPU.
  - (openWakeWord / Porcupine are more accurate, but each new word needs a
    trained model or an online account, so they don't fit "pick any word".)
  - Measured: detections out of 50 real wake words, false wakes per 10 minutes
    of talking or TV, CPU use while listening, and which words work badly
    (short words are worse; the website will warn about them).
- **Text to speech, played on the phone:** (A) the board makes the audio, with
  Piper (natural) or eSpeak NG (robotic, tiny), vs (B) the phone's own voice
  (browser `speechSynthesis`).
  - Measured: time from the answer to the first sound on the phone, clarity,
    and whether it keeps working with the screen locked or a headset on.
- **Head gesture:**
  - recordings from the glasses IMU of the trigger gesture, e.g. a double nod,
    and of normal head movement (looking around, walking, talking);
  - a rule-based detector vs a small 1-D CNN, like HW7;
  - measured by detections out of 50 real gestures, and false triggers per
    10 minutes of normal wear. False triggers matter: the glasses shouldn't
    talk on their own.
  - Spoken questions start with the wake word (above), not a gesture.

## 7. Building in stages (Kat's advice); each stage ends with a test and a log entry
0. **Board check:**
   - free RAM, free disk, the clock, internet (it must be in WiFi *client*
     mode for test.mosquitto.org; `HW8/route_guide/board_wifi.py client`);
   - the hub with the camera and microphone plugged in: `/dev/video*`,
     `arecord -l`, from inside the containers;
   - check that the websockets broker answers.
1. **No model yet:**
   - MQTT on `ME193/q/hudson/cmd` with a fixed parser for "type X on the
     matrix", then "I am done" on the reply topic;
   - `/status` and the heartbeat;
   - a laptop test script that sends commands and checks the answers.
2. **The LLM, no grammar:** llama.cpp on the board, both command models, the
   60-command test. Record how they fail.
3. **The grammar:** the JSON skill plan, the `cannot_do` path, and an argument
   check before anything runs. Re-run the test and compare.
4. **Skills, one at a time, each with a test:**
   - matrix and reply (the assignment's example works end to end here);
   - IMU readings (yaw, pitch, roll);
   - LEDs;
   - spoken answers through the website's Listen page on the phone (TTS
     comparison, screen-lock and headset tests, the "no audio page" fallback);
   - camera + object model (the 6a comparison);
   - microphone (STT).
5. **The glasses:**
   - mounts and wiring;
   - the gesture detector trained on real recordings;
   - the full nod → LED on → photo → identify → speak loop, with no network;
   - wake word → question → LLM → answer;
   - the settings website: change the wake word, volume and threshold, and see
     each take effect.
6. **Reliability:**
   - the full MQTT suite, about 100 commands, run several times, with pass
     rates and times;
   - repeated identify trials;
   - unplug the camera or the network, or close the phone's Listen page, and
     check it says so and doesn't crash;
   - start on boot.
7. **Wrap-up:** results tables, figures, the replication README, movie material.

## 8. Safety and "knows its limitations"
- **Not sure? Say so.** Below a measured confidence threshold the glasses say
  "I'm not sure", or "it might be a mug, but I'm not sure", never a confident
  wrong name. The threshold is picked from the test photos.
- **No safety judgments.** It names objects; it never says something is safe
  ("the road is clear", "this is safe to eat", "no stairs"). For dangerous
  objects (knife, stove, stairs, car ...) it adds "be careful".
- **Only real skills.** The grammar plus an argument check means the LLM can
  only run listed skills with sane values. It can't run shell commands, change
  files or reach the network beyond MQTT.
- **Privacy.** The camera can't take a photo, and a question can't be recorded,
  unless the 5 mm LED is already on. The photo is kept in memory only, never saved unless debug
  logging is on. There's no face recognition.
- **Honest status.** `/status` reports problems: camera missing, model still
  loading, IMU not answering.

## 9. Files (planned)
```
Final/
  PLAN.md  PROGRESS.md  README.md (replication)  BOM.md  WIRING.md
  smart-glasses/         the App Lab app: python/main.py (skills, MQTT, LLM client), sketch/ (matrix, LEDs, IMU)
  llm/                   prompts, the GBNF grammar, the command test set, benchmarks
  vision/                object-name list, embedding export, photo test set, benchmarks
  gesture/               recording tool, detector, training
  wake/                  wake-word tests and benchmarks
  web/                   the website: settings + the Listen page (spoken answers on the phone)
  testing/               MQTT test harness, fake camera / IMU for laptop tests
  results/               every measurement as CSV/JSON + figures for the write-up
  media/                 photos, diagrams, VIDEO_NOTES.md (see below)
  cad/                   mounts (STL + source)
```

## 10. Material for the two movies (collected while building)
`media/VIDEO_NOTES.md` will hold, for each movie, a scene list and where every
picture or data file is.
- **The 1-minute system movie (no voice):**
  - hardware photos at each build step;
  - the architecture diagram above as clean figures;
  - a real recorded run: the MQTT command → the plan the LLM wrote → the
    matrix, the LED and the phone speaking → the reply;
  - a nod → the photo → the answer.
- **The 2–4 min transformer movie (Hudson's voice):** follows the Midterm 2
  approach: script first, Hudson records, then build to the recording. It uses
  real data from *our* command LLM on a real command ("write Hi on the LED
  matrix ..."):
  - the tokens;
  - the embeddings;
  - attention maps from a few heads (from the same model run on the laptop with
    PyTorch, which can output attention);
  - the next-token probabilities;
  - how the grammar blocks bad tokens.
  - The Class 8 single-head flag model can open the movie as the simple version
    of one attention head.

## 11. Decisions (Hudson, 2026-12-02)
0. **2026-12-08: the 5 mm LED was removed** (it broke). There is no "camera / mic on" light any more; the privacy rule in section 8 about the LED no longer applies.
1. Camera: the Midterm 2 USB webcam (it has the microphone). Lights: a standard 5 mm LED to show the camera is on, plus the UNO Q's LED matrix. No RGB strip.
2. Topic: `ME193/q/hudson/cmd`, for commands and replies. Replies are marked, so the board ignores its own.
3. A 3D-printed glasses frame.
4. Spoken questions start with a wake word that Hudson picks, changed on a settings website the board serves.
5. Name: **Smart Glasses** (app folder `smart-glasses`).

6. IMU: the MPU-6050 again.
7. ~~Speaker through a PAM8403 amp and a USB-to-headphone adapter~~ (2026-12-02). **Replaced 2026-12-03: no speaker.** The answers are spoken through the board's website on Hudson's phone, on its speaker or a headset (section 4, "Sound out").
8. A powered USB-C hub and a power bank: Hudson has both.

### Still open
- Who makes the voice: the board (Piper) or the phone's own voice. Measured in Stage 4.
- Which network the phone and the board share for demos: Tufts_Robot, or the board on the phone's hotspot.
