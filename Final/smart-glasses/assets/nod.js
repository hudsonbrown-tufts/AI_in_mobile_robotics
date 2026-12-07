// Nod trainer: live head motion, record nod / normal clips, train, try it.
// Board routes (web.py add_nod_api): /api/nod/live, /api/nod/record, /api/nod/undo, /api/nod/train, /api/nod/enable
const $ = (id) => document.getElementById(id);
const COLORS = ["#e5534b", "#3fb950", "#4c8dff"];
let busy = false, lastEvent = null, audio = null;

// ---------------------------------------------------------------- sound
function beep(freq = 880, ms = 150) {
  try {
    audio = audio || new (window.AudioContext || window.webkitAudioContext)();
    const o = audio.createOscillator(), g = audio.createGain();
    o.frequency.value = freq; g.gain.value = 0.15;
    o.connect(g); g.connect(audio.destination);
    o.start(); o.stop(audio.currentTime + ms / 1000);
  } catch (e) { /* no audio */ }
}
function msg(text, bad) { $("msg").textContent = text; $("msg").className = "msg" + (bad ? " bad" : " ok"); }

// ---------------------------------------------------------------- live plot
const cv = $("plot"), ctx = cv.getContext("2d");
function draw(gyro) {
  const w = cv.width = cv.clientWidth * devicePixelRatio, h = cv.height = 150 * devicePixelRatio;
  ctx.clearRect(0, 0, w, h);
  const scale = h / 2 / 250;                                // +-250 deg/s fills the plot
  ctx.strokeStyle = "#8884"; ctx.beginPath(); ctx.moveTo(0, h / 2); ctx.lineTo(w, h / 2); ctx.stroke();
  for (let a = 0; a < 3; a++) {
    ctx.strokeStyle = COLORS[a]; ctx.lineWidth = 2 * devicePixelRatio; ctx.beginPath();
    gyro.forEach((r, i) => {
      const x = i / Math.max(1, gyro.length - 1) * w, y = h / 2 - Math.max(-250, Math.min(250, r[a])) * scale;
      i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    });
    ctx.stroke();
  }
}

function show(d) {
  $("imu").textContent = d.ok ? "· IMU ok" : "· no IMU data";
  $("n-nod").textContent = `· ${d.counts.nod} recorded`;
  $("n-normal").textContent = `· ${d.counts.normal} recorded`;
  if (d.score !== null && d.score !== undefined) {
    $("score").style.width = `${Math.round(100 * d.score)}%`;
    $("thr").style.left = `${Math.round(100 * d.threshold)}%`;
    $("scoretext").textContent = `detector score ${d.score.toFixed(2)} (fires at ${d.threshold})`;
  }
  $("enabled").checked = d.enabled;
  if (d.model) showModel(d.model);
  if (lastEvent !== null && d.event_id > lastEvent) {        // a new detection
    beep(1320, 120); setTimeout(() => beep(1760, 120), 140);
    $("flash").textContent = "NOD!"; $("flash").classList.add("on");
    setTimeout(() => { $("flash").textContent = "nod?"; $("flash").classList.remove("on"); }, 1200);
  }
  lastEvent = d.event_id;
}

async function tick() {
  try {
    const d = await (await fetch("/api/nod/live?seconds=4")).json();
    draw(d.gyro); show(d);
  } catch (e) { $("imu").textContent = "· board not answering"; }
  setTimeout(tick, 250);
}
tick();

// ---------------------------------------------------------------- recording
async function record(kind, seconds, button) {
  if (busy) return;
  busy = true; button.disabled = true;
  beep(660, 120);
  const t0 = Date.now();
  const timer = setInterval(() => {
    const left = Math.max(0, seconds - (Date.now() - t0) / 1000);
    msg(kind === "nod" ? `Nod now! (${left.toFixed(1)} s)` : `Move normally… ${left.toFixed(0)} s left`);
  }, 100);
  try {
    const d = await (await fetch(`/api/nod/record?kind=${kind}&seconds=${seconds}`, { method: "POST" })).json();
    clearInterval(timer);
    beep(990, 90);
    if (d.ok) msg(`Saved (${d.counts.nod} nods, ${d.counts.normal} normal clips)` + (d.gaps ? ` — ${d.gaps} gap(s) in the data, maybe redo it` : ""), d.gaps > 0);
    else msg(d.error, true);
  } catch (e) { clearInterval(timer); msg("The board didn't answer.", true); }
  busy = false; button.disabled = false;
}
$("rec-nod").onclick = () => record("nod", 3, $("rec-nod"));
$("rec-normal").onclick = () => record("normal", 30, $("rec-normal"));
$("undo").onclick = async () => {
  const d = await (await fetch("/api/nod/undo", { method: "POST" })).json();
  msg(d.ok ? `Deleted the last ${d.deleted} clip.` : d.error, !d.ok);
};

// ---------------------------------------------------------------- training
function showModel(m) {
  const cvr = m.cross_validation;
  const row = (k) => `<tr${k === m.chosen ? ' class="chosen"' : ""}><td>${k}${k === m.chosen ? " ✓" : ""}</td>
    <td>${cvr[k].caught}/${cvr[k].nods}</td><td>${cvr[k].false} in ${cvr[k].minutes} min (${cvr[k].false_per_min}/min)</td></tr>`;
  $("results").innerHTML = `<table class="tbl"><tr><th>detector</th><th>nods caught</th><th>false triggers</th></tr>
    ${Object.keys(cvr).map(row).join("")}</table>
    <p class="muted small">Tested on clips it didn't train on (${m.clips.nod} nods, ${m.clips.normal} normal clips).
    Trained ${m.trained}.</p>`;
}
$("train").onclick = async () => {
  $("train").disabled = true; msg("Training…");
  try {
    const d = await (await fetch("/api/nod/train", { method: "POST" })).json();
    if (d.ok) { msg(`Trained in ${d.seconds} s: using the ${d.chosen} detector.`); showModel(d); }
    else msg(d.error, true);
  } catch (e) { msg("The board didn't answer.", true); }
  $("train").disabled = false;
};
$("enabled").onchange = () => fetch(`/api/nod/enable?on=${$("enabled").checked ? 1 : 0}`, { method: "POST" });
