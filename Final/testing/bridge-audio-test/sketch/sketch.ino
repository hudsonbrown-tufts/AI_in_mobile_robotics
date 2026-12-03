// Stage 0 Bridge speed test (Smart Glasses final project).
// audio(chunk) receives a block of characters standing in for 8-bit audio
// samples, keeps a running total, and returns how many it got. Nothing is
// played yet: this only measures whether the Bridge is fast enough
// (speech needs about 8000-16000 samples per second).
#include <Arduino_RouterBridge.h>

long totalBytes = 0;

int audio(String chunk) {
  totalBytes += chunk.length();
  return chunk.length();
}

int total() { return (int)totalBytes; }

void setup() {
  Bridge.begin();
  Bridge.provide("audio", audio);          // runs as soon as it arrives (not in loop())
  Bridge.provide("total", total);
}

void loop() {
  delay(10);
}
