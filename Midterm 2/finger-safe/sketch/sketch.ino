// Microcontroller side of the Midterm 2 finger-count safe.
//
// The sketch never decides anything; python/main.py (the Linux side) does.
// The sketch
//   1. reads the button (debounced) and counts presses for python to collect,
//   2. drives the LED in the pattern python asks for, and
//   3. scrolls the text python sends (LOCKED / CODE / 2 / OPEN ...) on the
//      13x8 LED matrix (font and scrolling copied from HW6/HW7).
//
// Wiring (see ../WIRING.md):
//   button: D2 -> button -> GND   (internal pull-up: pressed reads LOW)
//   LED:    D3 -> 220 ohm resistor -> LED long leg (+); LED short leg (-) -> GND
//
// Bridge:
//   get_button() -> String "presses,long": short presses and long presses
//                   (held >= LONG_PRESS_MS) since the last call
//   set_led(mode) -> 0 off, 1 on, 2 slow blink, 3 fast blink, 4 two quick blinks then on (a right digit),
//                    5 flashing (pinky lockout: waiting for the special code),
//                    6 unlocked: on UNLOCK_ON_MS, off UNLOCK_OFF_MS, UNLOCK_FLASHES times, then off
//   set_display(text) -> scroll `text` (A-Z, 0-9, space, '-')

#include <Arduino_RouterBridge.h>
#include <Arduino_LED_Matrix.h>

// ---------------------------------------------------------------- pins -------
const int BUTTON_PIN = 2;
const int LED_PIN = 3;
const unsigned long DEBOUNCE_MS = 30;
const unsigned long LONG_PRESS_MS = 2500;     // hold this long = long press (recalibrate)
const unsigned long UNLOCK_ON_MS = 250;       // the unlock signal: on 0.25 s, off 1 s, 5 times
const unsigned long UNLOCK_OFF_MS = 1000;
const unsigned long UNLOCK_FLASHES = 5;

bool buttonDown = false;                       // debounced state
bool lastRaw = false;
unsigned long rawChangedMs = 0;
unsigned long downSinceMs = 0;
bool longReported = false;
int shortPresses = 0;
int longPresses = 0;

int ledMode = 0;
unsigned long ledModeSinceMs = 0;

// ---------------------------------------------------------------- matrix -----
const int MATRIX_COLS = 13;
const int MATRIX_ROWS = 8;
const unsigned long SCROLL_MS = 75;           // ~13 columns/s
const int GAP_COLS = 5;                        // blank columns between repeats
const unsigned long LINK_TIMEOUT_MS = 3000;

Arduino_LED_Matrix matrix;
uint8_t frame[MATRIX_ROWS * MATRIX_COLS];

const int MAX_TEXT = 16;
char wantedText[MAX_TEXT + 1] = "SAFE";       // last text from python
char shownText[MAX_TEXT + 1] = "";
uint8_t strip[MAX_TEXT * 6 + GAP_COLS];        // one byte per column, bit 0 = top row
int stripLen = 0;
int scrollPos = 0;
unsigned long lastScrollMs = 0;
unsigned long lastBridgeMs = 0;

// 5x7 font, one byte per column, bit 0 = top row (classic glcdfont shapes).
const uint8_t FONT_DIGITS[10][5] = {
  {0x3E,0x51,0x49,0x45,0x3E}, {0x00,0x42,0x7F,0x40,0x00}, {0x42,0x61,0x51,0x49,0x46},
  {0x21,0x41,0x45,0x4B,0x31}, {0x18,0x14,0x12,0x7F,0x10}, {0x27,0x45,0x45,0x45,0x39},
  {0x3C,0x4A,0x49,0x49,0x30}, {0x01,0x71,0x09,0x05,0x03}, {0x36,0x49,0x49,0x49,0x36},
  {0x06,0x49,0x49,0x29,0x1E}};
const uint8_t FONT_LETTERS[26][5] = {
  {0x7E,0x11,0x11,0x11,0x7E}, {0x7F,0x49,0x49,0x49,0x36}, {0x3E,0x41,0x41,0x41,0x22},
  {0x7F,0x41,0x41,0x22,0x1C}, {0x7F,0x49,0x49,0x49,0x41}, {0x7F,0x09,0x09,0x09,0x01},
  {0x3E,0x41,0x49,0x49,0x7A}, {0x7F,0x08,0x08,0x08,0x7F}, {0x00,0x41,0x7F,0x41,0x00},
  {0x20,0x40,0x41,0x3F,0x01}, {0x7F,0x08,0x14,0x22,0x41}, {0x7F,0x40,0x40,0x40,0x40},
  {0x7F,0x02,0x0C,0x02,0x7F}, {0x7F,0x04,0x08,0x10,0x7F}, {0x3E,0x41,0x41,0x41,0x3E},
  {0x7F,0x09,0x09,0x09,0x06}, {0x3E,0x41,0x51,0x21,0x5E}, {0x7F,0x09,0x19,0x29,0x46},
  {0x46,0x49,0x49,0x49,0x31}, {0x01,0x01,0x7F,0x01,0x01}, {0x3F,0x40,0x40,0x40,0x3F},
  {0x1F,0x20,0x40,0x20,0x1F}, {0x3F,0x40,0x38,0x40,0x3F}, {0x63,0x14,0x08,0x14,0x63},
  {0x07,0x08,0x70,0x08,0x07}, {0x61,0x51,0x49,0x45,0x43}};
const uint8_t FONT_DASH[5] = {0x08,0x08,0x08,0x08,0x08};
const uint8_t FONT_BLANK[5] = {0, 0, 0, 0, 0};

const uint8_t* glyph(char c) {
  if (c >= 'a' && c <= 'z') c -= 32;
  if (c >= 'A' && c <= 'Z') return FONT_LETTERS[c - 'A'];
  if (c >= '0' && c <= '9') return FONT_DIGITS[c - '0'];
  if (c == '-') return FONT_DASH;
  return FONT_BLANK;
}

// ---------------------------------------------------------------- Bridge -----
String get_button() {
  lastBridgeMs = millis();
  String out = String(shortPresses) + "," + String(longPresses);
  shortPresses = 0;
  longPresses = 0;
  return out;
}

void set_led(int mode) {
  lastBridgeMs = millis();
  if (mode != ledMode) {
    ledMode = mode;
    ledModeSinceMs = millis();
  }
}

void set_display(String text) {
  lastBridgeMs = millis();
  text.toCharArray(wantedText, MAX_TEXT + 1);
}

// ---------------------------------------------------------------- button -----
void readButton() {
  bool raw = digitalRead(BUTTON_PIN) == LOW;   // pull-up: pressed = LOW
  unsigned long now = millis();
  if (raw != lastRaw) {
    lastRaw = raw;
    rawChangedMs = now;
  }
  if (raw != buttonDown && now - rawChangedMs >= DEBOUNCE_MS) {
    buttonDown = raw;
    if (buttonDown) {
      downSinceMs = now;
      longReported = false;
    } else if (!longReported) {
      shortPresses++;                          // released before it became a long press
    }
  }
  if (buttonDown && !longReported && now - downSinceMs >= LONG_PRESS_MS) {
    longReported = true;
    longPresses++;
  }
}

// ---------------------------------------------------------------- LED --------
void updateLed() {
  unsigned long t = millis() - ledModeSinceMs;
  bool on = false;
  switch (ledMode) {
    case 1: on = true; break;
    case 2: on = (t / 500) % 2 == 0; break;      // slow blink
    case 3: on = (t / 100) % 2 == 0; break;      // fast blink
    case 4: on = (t >= 120 && t < 240) || t >= 360; break;   // a right digit: two quick blinks, then on
    case 5: on = (t / 250) % 2 == 0; break;      // flashing: locked out, waiting for the special code
    case 6:                                      // unlocked: 5 x (on 0.25 s, off 1 s), then off
      on = t < UNLOCK_FLASHES * (UNLOCK_ON_MS + UNLOCK_OFF_MS) && t % (UNLOCK_ON_MS + UNLOCK_OFF_MS) < UNLOCK_ON_MS;
      break;
    default: on = false;
  }
  if (millis() - lastBridgeMs > LINK_TIMEOUT_MS) on = false;   // python not running: LED off
  digitalWrite(LED_PIN, on ? HIGH : LOW);
}

// ---------------------------------------------------------------- matrix code
void buildStrip(const char* text) {
  stripLen = 0;
  for (int i = 0; text[i] && i < MAX_TEXT; i++) {
    const uint8_t* g = glyph(text[i]);
    for (int c = 0; c < 5; c++) strip[stripLen++] = g[c];
    strip[stripLen++] = 0;                     // 1 blank column between letters
  }
  for (int c = 0; c < GAP_COLS; c++) strip[stripLen++] = 0;
  scrollPos = stripLen - 1;                    // first letter starts at column 1, readable at once
}

void updateMatrix() {
  const char* text = wantedText;
  if (millis() - lastBridgeMs > LINK_TIMEOUT_MS) text = "WAIT";   // python app not running yet

  bool changed = strcmp(text, shownText) != 0;
  if (changed) {
    strncpy(shownText, text, MAX_TEXT);
    shownText[MAX_TEXT] = '\0';
    buildStrip(shownText);
  } else if (millis() - lastScrollMs < SCROLL_MS) {
    return;
  } else {
    scrollPos = (scrollPos + 1) % stripLen;
  }
  lastScrollMs = millis();

  memset(frame, 0, sizeof(frame));
  for (int c = 0; c < MATRIX_COLS; c++) {
    uint8_t bits = strip[(scrollPos + c) % stripLen];
    for (int r = 0; r < 7; r++) {
      if (bits & (1 << r)) frame[r * MATRIX_COLS + c] = 7;
    }
  }
  matrix.draw(frame);
}

// ---------------------------------------------------------------- main -------
void setup() {
  pinMode(BUTTON_PIN, INPUT_PULLUP);
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, LOW);

  matrix.begin();
  matrix.setGrayscaleBits(3);                  // brightness values 0-7
  matrix.clear();

  Bridge.begin();
  // provide_safe: handlers run in this loop's thread, so they never race
  // with readButton() over the press counters.
  Bridge.provide_safe("get_button", get_button);
  Bridge.provide_safe("set_led", set_led);
  Bridge.provide_safe("set_display", set_display);
}

void loop() {
  readButton();
  updateLed();
  updateMatrix();
}
