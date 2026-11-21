// Shared helpers for the route guide's phone pages.

async function api(path, body) {
  const opts = body === undefined ? {} : {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)};
  const res = await fetch(path, opts);
  let data = {};
  try { data = await res.json(); } catch (e) { /* not JSON */ }
  if (!res.ok) throw new Error(data.error || `${res.status} ${res.statusText}`);
  return data;
}

function $(id) { return document.getElementById(id); }

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
}

function boardChip(el, board) {
  if (!board) return;
  if (!board.mqtt) { el.className = "chip bad"; el.textContent = "server: no MQTT broker"; return; }
  if (!board.online) { el.className = "chip bad"; el.textContent = "board offline"; return; }
  if (board.imu_ok === false) { el.className = "chip bad"; el.textContent = "IMU not answering"; return; }
  if (!board.stairs_model) { el.className = "chip warn"; el.textContent = "board online (no stairs model)"; return; }
  el.className = "chip ok"; el.textContent = "board online";
}

// Poll fn every ms milliseconds, never overlapping, and keep going after errors.
function poll(fn, ms) {
  let busy = false;
  async function tick() {
    if (!busy) {
      busy = true;
      try { await fn(); } catch (e) { console.warn(e); }
      busy = false;
    }
  }
  tick();
  return setInterval(tick, ms);
}

function say(text) {
  try {
    if (!window.speechSynthesis) return;
    speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text);
    u.rate = 1.05;
    speechSynthesis.speak(u);
  } catch (e) { /* no voice */ }
}

function buzz(pattern) {
  try { if (navigator.vibrate) navigator.vibrate(pattern); } catch (e) { /* no vibration */ }
}

// Keep the screen on where the browser allows it (needs https on most phones; ignored otherwise).
let wakeLock = null;
async function keepAwake(on) {
  try {
    if (on && "wakeLock" in navigator && !wakeLock) wakeLock = await navigator.wakeLock.request("screen");
    if (!on && wakeLock) { await wakeLock.release(); wakeLock = null; }
  } catch (e) { /* not allowed on http: fine */ }
}
