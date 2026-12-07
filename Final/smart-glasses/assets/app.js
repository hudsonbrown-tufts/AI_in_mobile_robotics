// Smart Glasses Listen page: speaks the glasses' answers with the phone's own voice.
// Board -> page: "say" {id, text}, "answer" {kind, text, t}, "status" {...}
// Page -> board: "listen_ping" {unlocked} every 3 s, "spoken" {id} when an answer has been spoken.
const ui = new WebUI();
let unlocked = false;
const $ = (id) => document.getElementById(id);
const store = {
  get(k, d) { try { return localStorage.getItem(k) ?? d; } catch (e) { return d; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch (e) { /* private mode */ } },
};

// ---------------------------------------------------------------- voice
const rate = $("rate"), voiceSel = $("voice");
rate.value = store.get("rate", "1.0");
$("rate-val").textContent = Number(rate.value).toFixed(1);
rate.oninput = () => { $("rate-val").textContent = Number(rate.value).toFixed(1); store.set("rate", rate.value); };

function loadVoices() {
  const voices = speechSynthesis.getVoices().filter((v) => v.lang.startsWith("en"));
  const want = store.get("voice", "");
  voiceSel.innerHTML = '<option value="">phone default</option>' +
    voices.map((v) => `<option value="${v.name}">${v.name} (${v.lang})</option>`).join("");
  voiceSel.value = voices.some((v) => v.name === want) ? want : "";
}
if ("speechSynthesis" in window) {
  loadVoices();
  speechSynthesis.onvoiceschanged = loadVoices;
}
voiceSel.onchange = () => store.set("voice", voiceSel.value);

function speak(text, onDone) {
  if (!("speechSynthesis" in window)) { onDone && onDone(); return; }
  const u = new SpeechSynthesisUtterance(text);
  u.rate = Number(rate.value);
  const v = speechSynthesis.getVoices().find((x) => x.name === voiceSel.value);
  if (v) u.voice = v;
  u.onend = () => onDone && onDone();
  u.onerror = () => onDone && onDone();
  speechSynthesis.speak(u);
}

let actx = null;
function tone(freq, seconds, vol = 0.15) {
  try {
    actx = actx || new (window.AudioContext || window.webkitAudioContext)();   // one context, reused
    const o = actx.createOscillator(), g = actx.createGain();
    o.frequency.value = freq; g.gain.value = vol;
    o.connect(g); g.connect(actx.destination);
    o.start(); o.stop(actx.currentTime + seconds);
  } catch (e) { /* no audio context */ }
}
function beep() { tone(880, 0.12, 0.08); }   // short tone: "connected"

$("start").onclick = () => {
  unlocked = true;                       // browsers only allow speech after a tap
  $("start").textContent = "Audio on ✓";
  $("start").classList.add("on");
  beep();
  speak("Audio is on.");
  ui.send_message("listen_ping", { unlocked });
};
$("test").onclick = () => speak("This is how the glasses will sound.");

// ---------------------------------------------------------------- board
function addHistory(kind, text, t) {
  const li = document.createElement("li");
  const label = { said: "said", mqtt: "MQTT reply", error: "error" }[kind] || kind;
  li.innerHTML = `<div class="meta">${t || new Date().toLocaleTimeString()} · ${label}</div>`;
  const p = document.createElement("div");
  p.textContent = text;
  li.appendChild(p);
  $("history").prepend(li);
  while ($("history").children.length > 50) $("history").lastChild.remove();
}

ui.on_connect(() => {
  $("conn").textContent = "connected"; $("conn").className = "pill on";
  ui.send_message("listen_ping", { unlocked });
  if (unlocked) beep();
});
ui.on_disconnect(() => { $("conn").textContent = "reconnecting…"; $("conn").className = "pill off"; });

ui.on_message("say", (msg) => {
  if (!unlocked) return;                 // the board only sends to unlocked pages; just in case
  speak(msg.text, () => ui.send_message("spoken", { id: msg.id }));
});
ui.on_message("answer", (msg) => addHistory(msg.kind, msg.text, msg.t));
ui.on_message("listening", () => {     // the wake word was heard: a rising tone, then ask your question
  if (unlocked) { tone(660, 0.1); setTimeout(() => tone(990, 0.14), 110); }
  addHistory("heard", "wake word: listening…");
});

// ---------------------------------------------------------------- voice settings
async function loadSettings() {
  try {
    const s = await (await fetch("/api/settings")).json();
    $("wake").value = s.wake_word || "";
    $("voice-on").checked = s.voice_on !== false;
    $("voice-state").textContent = s.voice ? `· ${s.voice}` : "";
    $("wake-msg").textContent = (s.warnings || []).join("; ");
  } catch (e) { /* board not answering yet */ }
}
async function saveSettings() {
  const q = `wake_word=${encodeURIComponent($("wake").value)}&voice_on=${$("voice-on").checked ? 1 : 0}`;
  try {
    const s = await (await fetch(`/api/settings?${q}`, { method: "POST" })).json();
    $("wake-msg").textContent = s.ok ? ("Saved." + ((s.warnings || []).length ? " " + s.warnings.join("; ") : ""))
                                     : ("Not saved: " + s.error);
    if (s.ok) $("wake").value = s.wake_word;
  } catch (e) { $("wake-msg").textContent = "The board didn't answer."; }
}
$("save-wake").onclick = saveSettings;
$("voice-on").onchange = saveSettings;
loadSettings();
setInterval(() => fetch("/api/settings").then((r) => r.json()).then((s) => {
  $("voice-state").textContent = s.voice ? `· ${s.voice}` : "";
}).catch(() => {}), 5000);

ui.on_message("nod", (msg) => {         // the same two-tone beep as the nod trainer: "your nod registered"
  if (unlocked) { tone(1320, 0.12); setTimeout(() => tone(1760, 0.12), 140); }
  addHistory("nod", msg.acting ? "nod detected: looking…" : "nod detected (busy or nod action off)");
});
ui.on_message("status", (s) => {
  $("doing").textContent = s.doing || "—";
  $("s-llm").textContent = s.llm || "—";
  $("s-imu").textContent = s.imu || "—";
  $("s-matrix").textContent = s.matrix || "—";
  $("s-audio").textContent = s.audio || "—";
  $("s-mqtt").textContent = s.mqtt || "—";
  $("s-last").textContent = s.last_command ? `${s.last_command} → ${s.last_result}` : "—";
});

setInterval(() => ui.send_message("listen_ping", { unlocked }), 3000);
