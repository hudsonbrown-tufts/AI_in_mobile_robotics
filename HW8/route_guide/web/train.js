// /train: type in the route, record walks (demonstration or DAgger), train the behavior cloning model.

const ICONS = {walk: "↑", "turn-left": "↰", "turn-right": "↱", "turn-around": "↶",
  "stairs-up": "↗", "stairs-down": "↘", arrive: "★"};

function segIcon(s) { return ICONS[s.dir ? `${s.type}-${s.dir}` : s.type] || ""; }
function segText(s) {
  if (s.type === "walk") return `Walk ${s.count} step${s.count === 1 ? "" : "s"}`;
  if (s.type === "turn") return s.dir === "around" ? "Turn around" : `Turn ${s.dir}`;
  if (s.type === "stairs") return `Go ${s.dir} ${s.count} stair${s.count === 1 ? "" : "s"}`;
  return "Arrived";
}

let S = null;              // last /api/status
let draft = [];            // route being edited (without "arrive")
let dirty = false;
let lastSpoken = "";

// ------------------------------------------------------------------ route editor
function renderDraft() {
  const ul = $("draftList");
  ul.innerHTML = "";
  draft.forEach((s, i) => {
    const li = document.createElement("li");
    li.innerHTML = `<span class="num">${i + 1}</span><span class="ico">${segIcon(s)}</span>
      <span class="lbl">${esc(segText(s))}</span>
      <button data-a="up" ${i === 0 ? "disabled" : ""}>&uarr;</button>
      <button data-a="down" ${i === draft.length - 1 ? "disabled" : ""}>&darr;</button>
      <button data-a="del" class="danger">&times;</button>`;
    li.querySelector(".lbl").onclick = () => {
      if (s.count === undefined) return;
      const v = prompt(`New count for "${segText(s)}"`, s.count);
      const n = parseInt(v, 10);
      if (n > 0) { s.count = n; dirty = true; renderDraft(); }
    };
    li.querySelectorAll("button").forEach(b => b.onclick = () => {
      const a = b.dataset.a;
      if (a === "del") draft.splice(i, 1);
      if (a === "up" && i > 0) [draft[i - 1], draft[i]] = [draft[i], draft[i - 1]];
      if (a === "down" && i < draft.length - 1) [draft[i + 1], draft[i]] = [draft[i], draft[i + 1]];
      dirty = true;
      renderDraft();
    });
    ul.appendChild(li);
  });
  const end = document.createElement("li");
  end.innerHTML = `<span class="num">${draft.length + 1}</span><span class="ico">${ICONS.arrive}</span>
    <span class="lbl muted">Arrived (added automatically)</span>`;
  ul.appendChild(end);
  $("routeState").textContent = dirty ? "not saved yet" : "";
}

function add(seg) { draft.push(seg); dirty = true; renderDraft(); }
function count() { return Math.max(1, parseInt($("count").value, 10) || 1); }
$("addWalk").onclick = () => add({type: "walk", count: count()});
$("addUp").onclick = () => add({type: "stairs", dir: "up", count: count()});
$("addDown").onclick = () => add({type: "stairs", dir: "down", count: count()});
$("addLeft").onclick = () => add({type: "turn", dir: "left"});
$("addRight").onclick = () => add({type: "turn", dir: "right"});
$("addAround").onclick = () => add({type: "turn", dir: "around"});
$("saveRoute").onclick = async () => {
  $("routeErr").textContent = "";
  try {
    await api("/api/route", {segments: draft});
    dirty = false;
    $("routeState").textContent = "saved";
    refresh();
  } catch (e) { $("routeErr").textContent = e.message; }
};

// ------------------------------------------------------------------ walking
function mode() { return document.querySelector("input[name=mode]:checked").value; }
$("startWalk").onclick = async () => {
  $("walkErr").textContent = "";
  if (dirty) { $("walkErr").textContent = "Save the route first."; return; }
  try {
    await api("/api/walk/start", {mode: mode()});
    lastSpoken = "";
    keepAwake(true);
    refresh();
  } catch (e) { $("walkErr").textContent = e.message; }
};
async function act(path, body) {
  $("liveErr").textContent = "";
  try { await api(path, body || {}); buzz(30); refresh(); } catch (e) { $("liveErr").textContent = e.message; }
}
$("nextBtn").onclick = () => act("/api/walk/next");
$("backBtn").onclick = () => act("/api/walk/back");
$("stopSave").onclick = async () => {
  const r = S && S.recording;
  if (r && r.k < r.K - 1 && !confirm("You haven't tapped through to 'Arrived'. Save anyway?")) return;
  await act("/api/walk/stop", {save: true});
  keepAwake(false);
};
$("stopDiscard").onclick = async () => {
  if (!confirm("Throw this walk away?")) return;
  await act("/api/walk/stop", {save: false});
  keepAwake(false);
};

function renderLive(r, segs, live) {
  $("liveTitle").textContent = (r.mode === "dagger" ? "DAgger walk " : "Demonstration ") + r.name.replace("walk_", "#");
  $("liveTime").textContent = `${Math.round(r.seconds)} s`;
  const model = r.model;
  let ico, txt, sub;
  if (r.mode === "dagger" && model) {
    ico = model.icon; txt = model.text; sub = (model.next_text || "") + `  (model, ${Math.round(100 * model.confidence)}% sure)`;
    if (model.text !== lastSpoken) { lastSpoken = model.text; say(model.text); buzz([60, 40, 60]); }
  } else {
    ico = r.expert_icon; txt = r.expert_text;
    const nxt = segs[r.k + 1];
    sub = nxt ? "Then: " + segText(nxt) : "";
  }
  $("bigIco").textContent = ico; $("bigTxt").textContent = txt; $("bigSub").textContent = sub;
  const d = $("disagree");
  if (r.mode === "dagger" && r.disagree && model) {
    d.classList.remove("hidden");
    d.textContent = `Model: "${model.text}"  /  you: step ${r.k + 1} "${segText(segs[r.k])}". ` +
      "Your taps are the correction.";
  } else d.classList.add("hidden");
  $("sSteps").textContent = Math.round(live.steps);
  $("sHead").textContent = `${live.heading}°`;
  $("sUp").textContent = live.up_m.toFixed(1);
  $("sDown").textContent = live.down_m.toFixed(1);
  const last = r.k >= r.K - 1;
  $("nextBtn").disabled = last;
  $("nextBtn").innerHTML = last ? "Arrived &#10003; (now Stop and save)"
    : (r.k === r.K - 2 ? "Done: arrived &#10003;" : `Done: step ${r.k + 1} &rarr; next &#10003;`);
  const ul = $("liveList");
  ul.innerHTML = "";
  segs.forEach((s, i) => {
    const li = document.createElement("li");
    const cls = [i === r.k ? "current" : "", i < r.k ? "done" : "", model && model.k === i && i !== r.k ? "model" : ""];
    li.className = cls.join(" ");
    li.innerHTML = `<span class="num">${i + 1}</span><span class="ico">${segIcon(s)}</span>
      <span class="lbl">${esc(segText(s))}${model && model.k === i ? " <span class='muted'>(model)</span>" : ""}</span>`;
    li.onclick = () => act("/api/walk/set", {k: i});
    ul.appendChild(li);
  });
}

// ------------------------------------------------------------------ walks + training
function renderWalks(walks) {
  const tb = $("walkRows");
  tb.innerHTML = "";
  $("noWalks").classList.toggle("hidden", walks.length > 0);
  if (walks.length) {
    tb.innerHTML = "<tr><th>walk</th><th>mode</th><th>steps</th><th>reached</th><th></th></tr>";
  }
  walks.forEach(w => {
    const tr = document.createElement("tr");
    const wrong = w.mode === "dagger" && w.ticks ? ` <span class="muted">(${Math.round(100 * w.wrong_ticks / w.ticks)}% corrected)</span>` : "";
    tr.innerHTML = `<td>${esc(w.name.replace("walk_", "#"))}</td><td>${esc(w.mode || "?")}${wrong}</td>
      <td>${w.steps !== undefined ? Math.round(w.steps) : "-"}</td>
      <td>${w.reached !== undefined ? `${w.reached}/${w.K}` : "-"}${w.arrived ? " &#10003;" : ""}</td>
      <td><button class="danger">&times;</button></td>`;
    tr.querySelector("button").onclick = async () => {
      if (!confirm(`Delete ${w.name}? This can't be undone.`)) return;
      try { await api("/api/walk/delete", {name: w.name}); refresh(); } catch (e) { alert(e.message); }
    };
    tb.appendChild(tr);
  });
}

$("trainBtn").onclick = async () => {
  try { await api("/api/train", {}); refresh(); } catch (e) { alert(e.message); }
};

function renderModel(m, t) {
  if (m) {
    const v = m.validation || [];
    const acc = v.length ? Math.round(100 * v.reduce((a, f) => a + f.follow_acc, 0) / v.length) : null;
    const arrived = v.filter(f => f.arrived).length;
    $("modelInfo").innerHTML = `Model made ${esc(m.created)} from ${m.walks.length} walk${m.walks.length === 1 ? "" : "s"}. ` +
      (acc !== null ? `On held-out walks the guide was on the right step ${acc}% of the time and arrived in ${arrived}/${v.length}.`
        : "Record another walk to get a held-out check.");
  } else $("modelInfo").textContent = "No model yet.";
  const log = $("trainLog");
  if (t) {
    log.classList.remove("hidden");
    const atEnd = log.scrollTop + log.clientHeight >= log.scrollHeight - 20;
    log.textContent = t.log.join("\n");
    if (atEnd) log.scrollTop = log.scrollHeight;
    $("trainState").textContent = t.running ? "training..." : (t.error ? "failed" : "done");
  }
  $("trainBtn").disabled = !!(t && t.running) || !!(S && S.recording);
}

// ------------------------------------------------------------------ status loop
async function refresh() {
  S = await api("/api/status");
  boardChip($("board"), S.board);
  $("routeName").textContent = S.route_name;
  const segs = S.route ? S.route.segments : [];
  if (!dirty) { draft = segs.filter(s => s.type !== "arrive").map(s => ({...s})); renderDraft(); }
  if (S.walks.length && !dirty) $("routeState").textContent =
    `${S.walks.length} walk(s) recorded: counts can change, the steps can't (delete the walks first).`;
  $("walkCount").textContent = `(${S.walks.length}/${S.max_walks})`;
  $("daggerRadio").disabled = !S.model;
  $("daggerNote").classList.toggle("hidden", !!S.model);
  if (!S.model && mode() === "dagger") document.querySelector("input[value=demo]").checked = true;
  $("startWalk").disabled = S.walks.length >= S.max_walks || !S.route;
  const r = S.recording;
  $("walkIdle").classList.toggle("hidden", !!r);
  $("walkLive").classList.toggle("hidden", !r);
  $("routeCard").classList.toggle("hidden", !!r);
  if (r) renderLive(r, segs, S.live);
  renderWalks(S.walks);
  renderModel(S.model, S.train);
}

poll(refresh, 300);
