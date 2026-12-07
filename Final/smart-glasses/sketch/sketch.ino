// Smart Glasses (ME193 final), STM32 side.
//
// Stage 1: the LED matrix (text, still if it fits, otherwise scrolling).
// Stage 4: matrix icons, the head IMU (MPU-6050), the 5 mm "camera on" LED.
//
// Bridge functions (all provide_safe: they run in loop()'s thread):
//   show_text(text) -> 0 = fits, shown still; 1 = scrolls. Printable ASCII,
//                      up to MAX_TEXT characters (python trims; the Bridge
//                      refuses messages over about 128 bytes).
//   show_icon(n)    -> shows icon n (see ICON_NAMES in python); 0 = ok.
//   text_passes()   -> how many full passes since show_text/show_icon (still
//                      text and icons count 1 pass after STILL_PASS_MS).
//   get_imu()       -> "ok,yaw,pitch,roll,motion,bias,gyro_std,acc_range" e.g. "1,12.3,-4.0,1.2,still,1,0.31,0.004"
//                      or "0" if the MPU-6050 isn't answering.
//                      yaw: degrees turned about "up" since start/zero (drifts slowly),
//                      pitch/roll: degrees from the accelerometer (gravity) + gyro,
//                      motion: still / moving, bias: 1 once the gyro offset is known.
//   zero_imu()      -> yaw = 0 now.
//   get_rows()      -> the head-motion stream for the nod detector (Stage 5): "seq;base64" of up to
//                      ROWS_PER_REPLY rows at 50 Hz (4 readings at 200 Hz averaged), each 6 int16:
//                      accel in counts (2048 per g) and gyro with its offset removed (16.4 counts per deg/s).
//                      seq = the number of the first row (so python can see gaps); rows are removed once sent.
//   led_mode(m)     -> the 5 mm LED on D13: 0 off, 1 on, 2 blink, 3 "no audio" pattern.
//   ping()          -> sketch version.
//
// IMU wiring (as HW6-HW8): VCC -> 3.3V, GND -> GND, SDA -> SDA, SCL -> SCL, AD0 low -> 0x68.
// LED: D13 -> 220 ohm -> LED anode, LED cathode -> GND.
// The matrix is drawn rotated 180 degrees (FLIP_180): the board sits upside down on the glasses.
#include <Arduino_RouterBridge.h>
#include <Arduino_LED_Matrix.h>
#include <Wire.h>
#include <math.h>

const int SKETCH_VERSION = 5;

// ---------------------------------------------------------------- matrix -----
const int MATRIX_COLS = 13;
const int MATRIX_ROWS = 8;
const unsigned long SCROLL_MS = 70;        // ~14 columns/s
const unsigned long STILL_PASS_MS = 1500;  // still text / icon: "seen" after 1.5 s
const int GAP_COLS = 6;                    // blank columns between repeats
const int MAX_TEXT = 100;
const bool FLIP_180 = true;                // rotate everything 180 degrees: reads right with the board upside down

Arduino_LED_Matrix matrix;
uint8_t frame[MATRIX_ROWS * MATRIX_COLS];

uint8_t strip[MAX_TEXT * 6 + GAP_COLS + MATRIX_COLS];   // one byte per column, bit 0 = top row
int stripLen = 0;
int textCols = 0;
bool scrolling = false;
int scrollPos = 0;
int passes = 0;
unsigned long shownAtMs = 0;
unsigned long lastScrollMs = 0;
bool dirty = true;

// 5x7 font for printable ASCII 0x20-0x7E, one byte per column, bit 0 = top row
// (the classic glcdfont shapes). Blank columns are trimmed when drawing.
const uint8_t FONT[95][5] = {
  {0x00,0x00,0x00,0x00,0x00}, {0x00,0x00,0x5F,0x00,0x00}, {0x00,0x07,0x00,0x07,0x00}, {0x14,0x7F,0x14,0x7F,0x14},
  {0x24,0x2A,0x7F,0x2A,0x12}, {0x23,0x13,0x08,0x64,0x62}, {0x36,0x49,0x55,0x22,0x50}, {0x00,0x05,0x03,0x00,0x00},
  {0x00,0x1C,0x22,0x41,0x00}, {0x00,0x41,0x22,0x1C,0x00}, {0x08,0x2A,0x1C,0x2A,0x08}, {0x08,0x08,0x3E,0x08,0x08},
  {0x00,0x50,0x30,0x00,0x00}, {0x08,0x08,0x08,0x08,0x08}, {0x00,0x60,0x60,0x00,0x00}, {0x20,0x10,0x08,0x04,0x02},
  {0x3E,0x51,0x49,0x45,0x3E}, {0x00,0x42,0x7F,0x40,0x00}, {0x42,0x61,0x51,0x49,0x46}, {0x21,0x41,0x45,0x4B,0x31},
  {0x18,0x14,0x12,0x7F,0x10}, {0x27,0x45,0x45,0x45,0x39}, {0x3C,0x4A,0x49,0x49,0x30}, {0x01,0x71,0x09,0x05,0x03},
  {0x36,0x49,0x49,0x49,0x36}, {0x06,0x49,0x49,0x29,0x1E}, {0x00,0x36,0x36,0x00,0x00}, {0x00,0x56,0x36,0x00,0x00},
  {0x08,0x14,0x22,0x41,0x00}, {0x14,0x14,0x14,0x14,0x14}, {0x00,0x41,0x22,0x14,0x08}, {0x02,0x01,0x51,0x09,0x06},
  {0x32,0x49,0x79,0x41,0x3E}, {0x7E,0x11,0x11,0x11,0x7E}, {0x7F,0x49,0x49,0x49,0x36}, {0x3E,0x41,0x41,0x41,0x22},
  {0x7F,0x41,0x41,0x22,0x1C}, {0x7F,0x49,0x49,0x49,0x41}, {0x7F,0x09,0x09,0x09,0x01}, {0x3E,0x41,0x49,0x49,0x7A},
  {0x7F,0x08,0x08,0x08,0x7F}, {0x00,0x41,0x7F,0x41,0x00}, {0x20,0x40,0x41,0x3F,0x01}, {0x7F,0x08,0x14,0x22,0x41},
  {0x7F,0x40,0x40,0x40,0x40}, {0x7F,0x02,0x0C,0x02,0x7F}, {0x7F,0x04,0x08,0x10,0x7F}, {0x3E,0x41,0x41,0x41,0x3E},
  {0x7F,0x09,0x09,0x09,0x06}, {0x3E,0x41,0x51,0x21,0x5E}, {0x7F,0x09,0x19,0x29,0x46}, {0x46,0x49,0x49,0x49,0x31},
  {0x01,0x01,0x7F,0x01,0x01}, {0x3F,0x40,0x40,0x40,0x3F}, {0x1F,0x20,0x40,0x20,0x1F}, {0x3F,0x40,0x38,0x40,0x3F},
  {0x63,0x14,0x08,0x14,0x63}, {0x07,0x08,0x70,0x08,0x07}, {0x61,0x51,0x49,0x45,0x43}, {0x00,0x7F,0x41,0x41,0x00},
  {0x02,0x04,0x08,0x10,0x20}, {0x00,0x41,0x41,0x7F,0x00}, {0x04,0x02,0x01,0x02,0x04}, {0x40,0x40,0x40,0x40,0x40},
  {0x00,0x01,0x02,0x04,0x00}, {0x20,0x54,0x54,0x54,0x78}, {0x7F,0x48,0x44,0x44,0x38}, {0x38,0x44,0x44,0x44,0x20},
  {0x38,0x44,0x44,0x48,0x7F}, {0x38,0x54,0x54,0x54,0x18}, {0x08,0x7E,0x09,0x01,0x02}, {0x08,0x54,0x54,0x54,0x3C},
  {0x7F,0x08,0x04,0x04,0x78}, {0x00,0x44,0x7D,0x40,0x00}, {0x20,0x40,0x44,0x3D,0x00}, {0x00,0x7F,0x10,0x28,0x44},
  {0x00,0x41,0x7F,0x40,0x00}, {0x7C,0x04,0x18,0x04,0x78}, {0x7C,0x08,0x04,0x04,0x78}, {0x38,0x44,0x44,0x44,0x38},
  {0x7C,0x14,0x14,0x14,0x08}, {0x08,0x14,0x14,0x18,0x7C}, {0x7C,0x08,0x04,0x04,0x08}, {0x48,0x54,0x54,0x54,0x20},
  {0x04,0x3F,0x44,0x40,0x20}, {0x3C,0x40,0x40,0x20,0x7C}, {0x1C,0x20,0x40,0x20,0x1C}, {0x3C,0x40,0x30,0x40,0x3C},
  {0x44,0x28,0x10,0x28,0x44}, {0x0C,0x50,0x50,0x50,0x3C}, {0x44,0x64,0x54,0x4C,0x44}, {0x00,0x08,0x36,0x41,0x00},
  {0x00,0x00,0x7F,0x00,0x00}, {0x00,0x41,0x36,0x08,0x00}, {0x08,0x04,0x08,0x10,0x08}};

// 8x8 icons, one byte per row, bit 7 = left column. Same order as ICON_NAMES in python:
// smile, heart, check, x, question, eye, arrow_left, arrow_right.
const uint8_t ICONS[8][8] = {
  {0x3C,0x42,0xA5,0x81,0xA5,0x99,0x42,0x3C},
  {0x66,0xFF,0xFF,0xFF,0x7E,0x3C,0x18,0x00},
  {0x00,0x01,0x02,0x04,0x88,0x50,0x20,0x00},
  {0x81,0x42,0x24,0x18,0x18,0x24,0x42,0x81},
  {0x3C,0x42,0x02,0x04,0x08,0x08,0x00,0x08},
  {0x00,0x3C,0x42,0x99,0x99,0x42,0x3C,0x00},
  {0x10,0x20,0x40,0xFF,0x40,0x20,0x10,0x00},
  {0x08,0x04,0x02,0xFF,0x02,0x04,0x08,0x00}};
const int ICON_COUNT = 8;
int iconShown = -1;

int addGlyph(char ch, int col) {
  if (ch < 0x20 || ch > 0x7E) ch = '?';
  if (ch == ' ') {
    strip[col++] = 0;
    strip[col++] = 0;
    return col;
  }
  const uint8_t* g = FONT[ch - 0x20];
  int first = 0, last = 4;
  while (first < 4 && g[first] == 0) first++;
  while (last > first && g[last] == 0) last--;
  for (int c = first; c <= last; c++) strip[col++] = g[c];
  strip[col++] = 0;
  return col;
}

void buildStrip(const char* text) {
  iconShown = -1;
  int col = 0;
  for (int i = 0; text[i] && i < MAX_TEXT; i++) col = addGlyph(text[i], col);
  if (col > 0) col--;
  textCols = col;
  scrolling = textCols > MATRIX_COLS;
  if (scrolling) {
    for (int c = 0; c < GAP_COLS; c++) strip[col++] = 0;
    stripLen = col;
  } else {
    int pad = (MATRIX_COLS - textCols) / 2;
    memmove(strip + pad, strip, textCols);
    memset(strip, 0, pad);
    memset(strip + pad + textCols, 0, MATRIX_COLS - pad - textCols);
    stripLen = MATRIX_COLS;
  }
  scrollPos = 0;
  passes = 0;
  shownAtMs = millis();
  lastScrollMs = millis();
  dirty = true;
}

void drawMatrix() {
  if (scrolling && millis() - lastScrollMs >= SCROLL_MS) {
    lastScrollMs = millis();
    scrollPos++;
    if (scrollPos >= stripLen) {
      scrollPos = 0;
      passes++;
    }
    dirty = true;
  }
  if (!scrolling && passes == 0 && millis() - shownAtMs >= STILL_PASS_MS) passes = 1;
  if (!dirty) return;
  dirty = false;
  memset(frame, 0, sizeof(frame));
  if (iconShown >= 0) {
    const int left = (MATRIX_COLS - 8) / 2;
    for (int r = 0; r < 8; r++)
      for (int c = 0; c < 8; c++)
        if (ICONS[iconShown][r] & (0x80 >> c)) frame[r * MATRIX_COLS + left + c] = 7;
  } else {
    for (int c = 0; c < MATRIX_COLS; c++) {
      uint8_t bits = (stripLen > 0) ? strip[(scrollPos + c) % stripLen] : 0;
      for (int r = 0; r < 7; r++)
        if (bits & (1 << r)) frame[r * MATRIX_COLS + c] = 7;
    }
  }
  if (FLIP_180) {                            // rotate 180: pixel (r, c) -> (7 - r, 12 - c) = reverse the array
    for (int i = 0, j = MATRIX_ROWS * MATRIX_COLS - 1; i < j; i++, j--) {
      uint8_t tmp = frame[i]; frame[i] = frame[j]; frame[j] = tmp;
    }
  }
  matrix.draw(frame);
}

// ---------------------------------------------------------------- IMU --------
const uint8_t MPU_ADDR = 0x68;
const unsigned long READ_US = 5000;        // 200 Hz
const float DT = 0.005f;
const float ACC_LSB = 2048.0f;             // +-16 g
const float GYRO_LSB = 16.4f;              // +-2000 deg/s
const float GRAVITY_TAU_S = 0.5f;          // low-pass for "which way is up"
const float TILT_GYRO_WEIGHT = 0.98f;      // complementary filter for pitch/roll
const int STILL_N = 100;                   // 0.5 s window for "still"
const float STILL_STD_DPS = 2.0f;          // the gyro varies less than this when still
const float STILL_G = 0.05f;               // and |accel| changes by less than this over the window
                                           // (a change, not |accel| vs 1 g: this MPU-6050's accelerometer is
                                           // off by more than 0.08 g upside down, so the 1 g test never passed)
const float MOVING_STD_DPS = 8.0f;         // clearly moving above this

bool sensorOk = false;
unsigned long lastReadUs = 0, lastInitTryMs = 0;
int failCount = 0;
float grav[3] = {0, 0, 1};
bool gravInit = false;
float bias[3] = {0, 0, 0};
bool biasKnown = false;
float yawDeg = 0, pitchDeg = 0, rollDeg = 0;
bool tiltInit = false;
// still-window statistics
float wSum[3], wSq[3], wAccMin, wAccMax, lastAccRange = 0;
int wN = 0;
bool still = false;
float lastStd = 0;

bool writeReg(uint8_t reg, uint8_t value) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  Wire.write(value);
  return Wire.endTransmission() == 0;
}

bool mpuInit() {
  bool ok = writeReg(0x6B, 0x01);          // wake, PLL with gyro X clock
  delay(10);
  ok = ok && writeReg(0x1A, 0x03);         // DLPF ~44 Hz (head motion is slow)
  ok = ok && writeReg(0x19, 0x04);         // 200 Hz
  ok = ok && writeReg(0x1B, 0x18);         // +-2000 deg/s
  ok = ok && writeReg(0x1C, 0x18);         // +-16 g
  return ok;
}

bool mpuRead(int16_t v[6]) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom((int)MPU_ADDR, 14) != 14) return false;
  int16_t r[7];
  for (int i = 0; i < 7; i++) {
    uint8_t hi = Wire.read();
    uint8_t lo = Wire.read();
    r[i] = (int16_t)((hi << 8) | lo);
  }
  v[0] = r[0]; v[1] = r[1]; v[2] = r[2];
  v[3] = r[4]; v[4] = r[5]; v[5] = r[6];
  return true;
}

void stillWindow(const float g[3], float accNorm) {
  if (wN == 0) {
    for (int i = 0; i < 3; i++) { wSum[i] = 0; wSq[i] = 0; }
    wAccMin = wAccMax = accNorm;
  }
  for (int i = 0; i < 3; i++) { wSum[i] += g[i]; wSq[i] += g[i] * g[i]; }
  if (accNorm < wAccMin) wAccMin = accNorm;
  if (accNorm > wAccMax) wAccMax = accNorm;
  if (++wN < STILL_N) return;
  float maxStd = 0, mean[3];
  for (int i = 0; i < 3; i++) {
    mean[i] = wSum[i] / STILL_N;
    float var = wSq[i] / STILL_N - mean[i] * mean[i];
    float sd = var > 0 ? sqrtf(var) : 0;
    if (sd > maxStd) maxStd = sd;
  }
  lastStd = maxStd;
  float accRange = wAccMax - wAccMin;
  lastAccRange = accRange;
  bool isStill = maxStd < STILL_STD_DPS && accRange < STILL_G;
  if (isStill) {                            // still: the gyro average is its offset (bias)
    for (int i = 0; i < 3; i++) bias[i] = biasKnown ? bias[i] + 0.2f * (mean[i] - bias[i]) : mean[i];
    biasKnown = true;
    still = true;
  } else if (maxStd > MOVING_STD_DPS || accRange > 2 * STILL_G) {
    still = false;
  }
  wN = 0;
}

void addRow(const float a[3], const float w[3]);

void updateImu(const int16_t v[6]) {
  float a[3], g[3];
  for (int i = 0; i < 3; i++) { a[i] = v[i] / ACC_LSB; g[i] = v[3 + i] / GYRO_LSB; }
  float accNorm = sqrtf(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
  stillWindow(g, accNorm);
  float w[3];
  for (int i = 0; i < 3; i++) w[i] = g[i] - bias[i];
  addRow(a, w);

  // which way is up (low-passed accelerometer)
  if (!gravInit) { for (int i = 0; i < 3; i++) grav[i] = a[i]; gravInit = true; }
  float k = DT / GRAVITY_TAU_S;
  for (int i = 0; i < 3; i++) grav[i] += k * (a[i] - grav[i]);
  float gn = sqrtf(grav[0] * grav[0] + grav[1] * grav[1] + grav[2] * grav[2]);
  float up[3] = {0, 0, 1};
  if (gn > 0.3f) for (int i = 0; i < 3; i++) up[i] = grav[i] / gn;

  // yaw: turning about "up" (positive = left turn), only once the gyro offset is known
  if (biasKnown) {
    float rate = w[0] * up[0] + w[1] * up[1] + w[2] * up[2];
    if (still) rate = 0;                    // no drift while still
    yawDeg += rate * DT;
    if (yawDeg > 180) yawDeg -= 360;
    if (yawDeg < -180) yawDeg += 360;
  }

  // pitch / roll: gravity angles, smoothed with the gyro (complementary filter)
  float accPitch = atan2f(-a[0], sqrtf(a[1] * a[1] + a[2] * a[2])) * 57.29578f;
  float accRoll = atan2f(a[1], a[2]) * 57.29578f;
  if (!tiltInit || !biasKnown) {
    pitchDeg = accPitch; rollDeg = accRoll; tiltInit = true;
  } else {
    pitchDeg = TILT_GYRO_WEIGHT * (pitchDeg + w[1] * DT) + (1 - TILT_GYRO_WEIGHT) * accPitch;
    rollDeg = TILT_GYRO_WEIGHT * (rollDeg + w[0] * DT) + (1 - TILT_GYRO_WEIGHT) * accRoll;
  }
}

// ---------------------------------------------------------------- motion rows (Stage 5)
const int READS_PER_ROW = 4;               // 200 Hz -> 50 Hz rows
const int ROW_BUFFER = 256;                // 5 s, if python is busy (e.g. while the LLM thinks)
const int ROWS_PER_REPLY = 10;
int16_t rows[ROW_BUFFER][6];
int rowHead = 0, rowCount = 0, readsInRow = 0;
uint32_t nextSeq = 0;                      // the number of the next row made
float rowSum[6];

void addRow(const float a[3], const float w[3]) {
  for (int i = 0; i < 3; i++) { rowSum[i] += a[i]; rowSum[3 + i] += w[i]; }
  if (++readsInRow < READS_PER_ROW) return;
  if (rowCount == ROW_BUFFER) {            // python fell behind: drop the oldest
    rowHead = (rowHead + 1) % ROW_BUFFER;
    rowCount--;
  }
  int16_t* r = rows[(rowHead + rowCount) % ROW_BUFFER];
  for (int i = 0; i < 3; i++) {
    float acc = rowSum[i] / READS_PER_ROW * ACC_LSB;
    float gyr = rowSum[3 + i] / READS_PER_ROW * GYRO_LSB;
    r[i] = (int16_t)constrain(acc, -32768.0f, 32767.0f);
    r[3 + i] = (int16_t)constrain(gyr, -32768.0f, 32767.0f);
  }
  rowCount++;
  nextSeq++;
  readsInRow = 0;
  for (int i = 0; i < 6; i++) rowSum[i] = 0;
}

const char B64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

void b64(const uint8_t* in, int n, char* out) {
  int o = 0;
  for (int i = 0; i < n; i += 3) {
    uint32_t v = (uint32_t)in[i] << 16;
    if (i + 1 < n) v |= (uint32_t)in[i + 1] << 8;
    if (i + 2 < n) v |= in[i + 2];
    out[o++] = B64[(v >> 18) & 63];
    out[o++] = B64[(v >> 12) & 63];
    out[o++] = (i + 1 < n) ? B64[(v >> 6) & 63] : '=';
    out[o++] = (i + 2 < n) ? B64[v & 63] : '=';
  }
  out[o] = 0;
}

void readImu() {
  if (!sensorOk) {
    if (millis() - lastInitTryMs > 1000) {  // unplugged? retry once a second
      lastInitTryMs = millis();
      sensorOk = mpuInit();
      failCount = 0;
      lastReadUs = micros();
    }
    return;
  }
  unsigned long now = micros();
  if (now - lastReadUs < READ_US) return;
  lastReadUs = (now - lastReadUs > 4 * READ_US) ? now : lastReadUs + READ_US;
  int16_t v[6];
  if (!mpuRead(v)) {
    if (++failCount > 10) sensorOk = false;
    return;
  }
  failCount = 0;
  updateImu(v);
}

// ---------------------------------------------------------------- 5 mm LED ---
const int LED_PIN = 13;
int ledMode = 0;

void updateLed() {
  unsigned long t = millis();
  bool on = false;
  if (ledMode == 1) on = true;
  else if (ledMode == 2) on = (t / 250) % 2 == 0;                 // blink 2 Hz
  else if (ledMode == 3) on = (t % 2000) < 120 || ((t % 2000) > 240 && (t % 2000) < 360);  // double flash: no audio
  digitalWrite(LED_PIN, on ? HIGH : LOW);
}

// ---------------------------------------------------------------- Bridge -----
int show_text(String text) {
  char buf[MAX_TEXT + 1];
  text.toCharArray(buf, MAX_TEXT + 1);
  buildStrip(buf);
  return scrolling ? 1 : 0;
}

int show_icon(int n) {
  if (n < 0 || n >= ICON_COUNT) return 1;
  iconShown = n;
  scrolling = false;
  passes = 0;
  shownAtMs = millis();
  dirty = true;
  return 0;
}

int text_passes() { return passes; }

String get_imu() {
  if (!sensorOk) return String("0");
  char out[96];                             // last two numbers, for diagnosis: gyro spread (deg/s), accel change (g)
  snprintf(out, sizeof(out), "1,%.1f,%.1f,%.1f,%s,%d,%.2f,%.3f", yawDeg, pitchDeg, rollDeg,
           still ? "still" : "moving", biasKnown ? 1 : 0, lastStd, lastAccRange);
  return String(out);
}

int zero_imu() { yawDeg = 0; return 0; }

String get_rows() {
  if (!sensorOk) return String("E");
  int n = rowCount < ROWS_PER_REPLY ? rowCount : ROWS_PER_REPLY;
  uint8_t bytes[ROWS_PER_REPLY * 12];
  for (int k = 0; k < n; k++) {
    int16_t* r = rows[(rowHead + k) % ROW_BUFFER];
    for (int i = 0; i < 6; i++) {
      bytes[k * 12 + 2 * i] = (uint8_t)(r[i] & 0xFF);          // little-endian int16
      bytes[k * 12 + 2 * i + 1] = (uint8_t)((r[i] >> 8) & 0xFF);
    }
  }
  uint32_t firstSeq = nextSeq - rowCount;
  rowHead = (rowHead + n) % ROW_BUFFER;
  rowCount -= n;
  char out[16 + ROWS_PER_REPLY * 16 + 4];
  int len = snprintf(out, 16, "%lu;", (unsigned long)firstSeq);
  b64(bytes, n * 12, out + len);
  return String(out);
}

int led_mode(int m) { ledMode = (m >= 0 && m <= 3) ? m : 0; return ledMode; }

int ping() { return SKETCH_VERSION; }

// ---------------------------------------------------------------- main -------
void setup() {
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, LOW);
  matrix.begin();
  matrix.setGrayscaleBits(3);
  matrix.clear();
  buildStrip("...");

  Wire.begin();
  Wire.setClock(400000);
  sensorOk = mpuInit();
  lastInitTryMs = millis();
  lastReadUs = micros();

  Bridge.begin();
  Bridge.provide_safe("show_text", show_text);
  Bridge.provide_safe("show_icon", show_icon);
  Bridge.provide_safe("text_passes", text_passes);
  Bridge.provide_safe("get_imu", get_imu);
  Bridge.provide_safe("zero_imu", zero_imu);
  Bridge.provide_safe("get_rows", get_rows);
  Bridge.provide_safe("led_mode", led_mode);
  Bridge.provide_safe("ping", ping);
}

void loop() {
  readImu();
  drawMatrix();
  updateLed();
}
