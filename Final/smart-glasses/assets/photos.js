// Photo tool: live preview from the glasses camera, take labelled bursts, undo, progress.
// Talks to the board's HTTP routes (web.py add_photo_api): /api/preview.jpg, /api/photos/{take,undo,counts}.
const $ = (id) => document.getElementById(id);
const SUGGESTED = ["mug", "cup", "water bottle", "glass", "plate", "bowl", "fork", "spoon", "keys", "phone",
  "wallet", "glasses", "book", "notebook", "pen", "scissors", "laptop", "keyboard", "computer mouse",
  "remote control", "headphones", "backpack", "shoe", "hat", "chair", "door", "light switch", "trash can",
  "toothbrush", "apple", "banana", "orange", "stapler", "tape", "charger", "umbrella"];
const JUNK = { "wall": "junk_wall", "floor": "junk_floor", "ceiling": "junk_ceiling",
  "blurry (move while it shoots)": "junk_blurry", "dark (cover the lens)": "junk_dark", "just my hand": "junk_hand" };
let counts = {};

// ---------------------------------------------------------------- live preview
const img = $("preview");
function nextFrame() { img.src = "/api/preview.jpg?w=480&t=" + Date.now(); }
img.onload = () => { $("cam").textContent = "live"; $("cam").className = "badge live"; setTimeout(nextFrame, 150); };
img.onerror = () => { $("cam").textContent = "no camera picture (retrying)"; $("cam").className = "badge"; setTimeout(nextFrame, 2000); };
nextFrame();

// ---------------------------------------------------------------- taking photos
function count() { return Number(document.querySelector("input[name=count]:checked").value); }
function say(text, bad) { $("msg").textContent = text; $("msg").className = "msg" + (bad ? " bad" : " ok"); }

async function take(label, n) {
  if (!label.trim()) { say("Type what the object is first.", true); $("label").focus(); return; }
  $("take").disabled = true;
  say(`Taking ${n}… hold still`);
  try {
    const r = await fetch(`/api/photos/take?label=${encodeURIComponent(label)}&count=${n}`, { method: "POST" });
    const d = await r.json();
    if (d.ok) { say(`Saved ${d.saved} of "${d.label}" (${d.counts[d.label]} in total).`); show(d.counts); }
    else say(d.error || "Something went wrong.", true);
  } catch (e) { say("The board didn't answer. Is it on the same WiFi?", true); }
  $("take").disabled = false;
}
$("take").onclick = () => take($("label").value, count());
$("label").addEventListener("keydown", (e) => { if (e.key === "Enter") take($("label").value, count()); });
$("undo").onclick = async () => {
  const d = await (await fetch("/api/photos/undo", { method: "POST" })).json();
  say(d.deleted ? `Deleted the last ${d.deleted} photos.` : "Nothing to undo.", !d.deleted);
  show(d.counts);
};

for (const [name, label] of Object.entries(JUNK)) {
  const b = document.createElement("button");
  b.className = "chip"; b.textContent = name;
  b.onclick = () => take(label, 3);
  $("junk").appendChild(b);
}
$("suggest").innerHTML = SUGGESTED.map((s) => `<option value="${s}">`).join("");

// ---------------------------------------------------------------- progress
function show(c) {
  counts = c || {};
  const objects = Object.keys(counts).filter((k) => !k.startsWith("junk_"));
  const junkN = Object.entries(counts).filter(([k]) => k.startsWith("junk_")).reduce((a, [, v]) => a + v, 0);
  const photosN = Object.values(counts).reduce((a, v) => a + v, 0);
  $("total").textContent = `· ${objects.length} objects, ${photosN} photos, ${junkN} junk`;
  $("todo").innerHTML = "";
  for (const s of SUGGESTED) {
    const b = document.createElement("button");
    const n = counts[s] || 0;
    b.className = "chip" + (n >= 3 ? " done" : "");
    b.textContent = n ? `${s} ✓${n}` : s;
    b.onclick = () => { $("label").value = s; $("label").focus(); window.scrollTo({ top: 0, behavior: "smooth" }); };
    $("todo").appendChild(b);
  }
  $("counts").innerHTML = Object.entries(counts).map(([k, v]) => `<li>${k} <span class="muted">· ${v}</span></li>`).join("")
    || "<li class='muted'>none yet</li>";
}
fetch("/api/photos/counts").then((r) => r.json()).then((d) => show(d.counts)).catch(() => {});
