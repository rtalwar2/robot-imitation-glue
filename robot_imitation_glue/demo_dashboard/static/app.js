/* Kiosk page logic: one EventSource in, pictures and charts out. No build step, no dependencies. */
"use strict";

const $ = (id) => document.getElementById(id);
const STEPS = [
  { key: "plan", name: "Find plug", sub: "look at the tray, plan the grasp" },
  { key: "pick", name: "Pick plug", sub: "descend until touch, grip lightly, check the hold with three senses" },
  { key: "hole", name: "Check hole", sub: "find the frame from its holes, hover, then look straight down and find the real hole" },
  { key: "drop", name: "Place plug", sub: "set the plug on the hole, 6 mm above the sheet" },
  { key: "tool", name: "Grab tool", sub: "see the stick, feel the flaps, pull it out" },
  { key: "seat", name: "Push plug in", sub: "push while listening: force and sound decide together" },
  { key: "return", name: "Tool back", sub: "stick in its holder, arm goes home" },
];
const PHASE_STEP = {
  "plate view": 0, plan: 0, grasp: 1, "hold check": 1, release: 1, handover: 1,
  transit: 2, lubricate: 2, "tag search": 2, sheet: 2, hover: 2, "hole check": 2, drop: 3,
  "plug pose": 3, tool: 4, seat: 5, resume: 5, "tool back": 6, done: 6,
};

const S = {
  run: { status: "standby" },
  votes: null,
  thresholds: null,
  currentStep: -1,
  force: [],  // [t, |F| N]
  sound: [],  // [t, mic RMS]
  baseline: [],
  marks: [],  // snap/plateau/cue moments: {t, label}
  log: [],
  imgts: {},
};

/* ---------- steps + banners ---------- */

const SEAT_STEP = STEPS.findIndex((st) => st.key === "seat");

function renderSteps() {
  const nav = $("steps");
  nav.innerHTML = "";
  STEPS.forEach((st, i) => {
    const d = document.createElement("div");
    d.className = "step " + (S.currentStep < 0 ? "pending" : i < S.currentStep ? "done" : i === S.currentStep ? "active" : "pending");
    d.innerHTML = `<span class="num">${i + 1}</span><span class="name">${st.name}</span>`;
    d.title = st.sub;
    nav.appendChild(d);
  });
  renderDecision();
}

// one decision card shows the hold votes up to the push and the push charts from the push on
function renderDecision() {
  const seat = S.currentStep >= SEAT_STEP;
  $("decision-title").textContent = seat ? "Decision · when is the plug in?" : "Decision · is the plug held?";
  $("decision-votes").classList.toggle("hidden", seat);
  $("decision-seat").classList.toggle("hidden", !seat);
  chartDirty = true;
}

function setStatus(status, text) {
  document.body.className = status;
  $("runpill").textContent =
    { standby: "Standby", running: "Running", waiting: "Needs a hand", done: "Run complete" }[status] || "Stopped";
  if (text !== undefined) $("actiontext").textContent = text;
}

function stepOf(name) {
  return PHASE_STEP[name] !== undefined ? PHASE_STEP[name] : S.currentStep;
}

function onPhase(ev) {
  if (ev.name === "stopped") {
    setStatus("stopped", "Stopped: " + ev.detail);
    addLog(ev, "bad");
    return;
  }
  if (ev.name === "attention") {
    setStatus("waiting", ev.detail);
    addLog(ev, "bad");
    return;
  }
  const s = stepOf(ev.name);
  // re-looks and homing mid-run never pull the tracker back to an intermediate step; a return to the tray (steps 1-2) may
  if (s > S.currentStep || s <= 1) S.currentStep = s;
  renderSteps();
  const st = STEPS[S.currentStep] || { name: ev.name };
  setStatus("running", `Step ${S.currentStep + 1}/${STEPS.length} · ${st.name}: ${ev.detail || st.sub}`);
  // only the stop lines ("snap: ...", "plateau: ...", "drop: ..."), not the push announcement that names them (white run 30)
  const stop = ev.name === "seat" ? (ev.detail || "").match(/^(snap|plateau|click|drop)/i) : null;
  if (stop) S.marks.push({ t: ev.t, label: stop[1] });
  addLog(ev, stop ? "cue" : ev.name === "done" ? "good" : "");
  chartDirty = true;
}

function addLog(ev, cls) {
  S.log.unshift({ t: ev.t, text: `${ev.name || ev.kind}: ${ev.detail || ""}`.trim(), cls });
  S.log = S.log.slice(0, 8);
  const ol = $("logevents");  // the ticker panel was dropped from the page; the log array stays for snapshot replay
  if (ol)
    ol.innerHTML = S.log
      .map((l) => `<li class="${l.cls}"><span class="t">${new Date(l.t * 1000).toLocaleTimeString()}</span>${esc(l.text)}</li>`)
      .join("");
}

const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

/* ---------- hold vote panel ---------- */

function gaugeHtml(value, thr, yes) {
  const pct = value === null || value === undefined ? 0 : Math.min(100, (value / (2 * thr)) * 100);
  return `<div class="gauge"><div class="fill ${yes ? "yes" : ""}" style="width:${pct}%"></div><div class="thr"></div></div>`;
}

function badgeHtml(v) {
  return v === true ? '<span class="badge yes">✓</span>' : v === false ? '<span class="badge no">✗</span>' : '<span class="badge nodata">–</span>';
}

function renderVotes() {
  const v = S.votes;
  const tiles = $("vote-tiles");
  const banner = $("vote-banner");
  if (!v) {
    banner.className = "vote-banner idle";
    banner.textContent = "no grasp checked yet";
    $("vote-note").classList.add("hidden");
    tiles.innerHTML = "";
    return;
  }
  const votes = v.votes || {};
  const vals = Object.values(votes);
  const yes = vals.filter(Boolean).length;
  if (v.held === null || v.held === undefined) {
    banner.className = "vote-banner checking";
    banner.textContent = "CHECKING THE GRASP…";
  } else if (v.held) {
    banner.className = "vote-banner held";
    banner.textContent = `PLUG HELD: ${yes} of ${vals.length} sensors say yes`;
  } else {
    banner.className = "vote-banner notheld";
    banner.textContent = `NO PLUG: ${vals.length - yes} of ${vals.length} sensors say so`;
  }
  const disagree = vals.length > 1 && yes > 0 && yes < vals.length;
  const note = $("vote-note");
  note.classList.toggle("hidden", !(disagree && v.held !== null && v.held !== undefined));
  note.textContent = "Sensors disagree, so the weighted majority decides (the camera counts twice).";
  const tthr = v.taxel_threshold ?? (v.taxel_thr || 500);
  const mthr = v.mic_threshold ?? (v.mic_thr || 5500);
  tiles.innerHTML = `
    <div class="vtile">
      <div class="vhead"><span class="vname">Wrist camera ×2</span>${badgeHtml(votes.camera)}</div>
      <div class="vwhat">does it see the plug in the gripper?</div>
      <div class="vimg ${S.imgts.hold_crop ? "has" : ""}"><img id="img-hold_crop" alt=""></div>
    </div>
    <div class="vtile">
      <div class="vhead"><span class="vname">Fingertip touch</span>${badgeHtml(votes.taxels)}</div>
      <div class="vval">${v.taxel_change === null || v.taxel_change === undefined ? "–" : Math.round(v.taxel_change).toLocaleString()}</div>
      <div class="vwhat">max taxel change vs threshold ${tthr.toLocaleString()}</div>
      ${gaugeHtml(v.taxel_change, tthr, votes.taxels)}
      <div class="vimg ${S.imgts.hold_taxels ? "has" : ""}"><img id="img-hold_taxels" alt=""></div>
    </div>
    <div class="vtile">
      <div class="vhead"><span class="vname">Fingertip sound</span>${badgeHtml(votes.mic)}</div>
      <div class="vval">${v.mic_rms === null || v.mic_rms === undefined ? "–" : Math.round(v.mic_rms).toLocaleString()}</div>
      <div class="vwhat">loudest 50 ms of closing vs ${mthr.toLocaleString()}</div>
      ${gaugeHtml(v.mic_rms, mthr, votes.mic)}
      <div class="vimg vimg2 ${S.imgts.hold_spec_left || S.imgts.hold_spec_right ? "has" : ""}"><img id="img-hold_spec_left" alt=""><img id="img-hold_spec_right" alt=""></div>
    </div>`;
  if (S.imgts.hold_crop) $("img-hold_crop").src = `/img/hold_crop?t=${S.imgts.hold_crop}`;
  for (const n of ["hold_taxels", "hold_spec_left", "hold_spec_right"])
    if (S.imgts[n]) $(`img-${n}`).src = `/img/${n}?t=${S.imgts[n]}`;
}

/* ---------- charts ---------- */

let chartDirty = true;

function drawChart(canvas, series, opts) {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  if (rect.width < 10) return;
  if (canvas.width !== Math.round(rect.width * dpr)) {
    canvas.width = rect.width * dpr;
    canvas.height = rect.height * dpr;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const W = rect.width, H = rect.height, padR = 46, now = Date.now() / 1000, win = opts.window || 60;
  ctx.clearRect(0, 0, W, H);
  let ymax = 1e-9;
  for (const s of series) for (const p of s.pts) if (now - p[0] <= win) ymax = Math.max(ymax, p[1]);
  for (const h of opts.hlines || []) ymax = Math.max(ymax, h.v);
  ymax *= 1.15;
  const x = (t) => ((t - (now - win)) / win) * (W - padR);
  const y = (v) => H - 4 - (v / ymax) * (H - 14);
  ctx.strokeStyle = "#232735";
  ctx.fillStyle = "#5c6273";
  ctx.font = "15px system-ui";
  ctx.lineWidth = 1;
  for (let k = 0; k <= 4; k++) {
    const gv = (ymax / 4) * k;
    ctx.beginPath(); ctx.moveTo(0, y(gv)); ctx.lineTo(W - padR + 4, y(gv)); ctx.stroke();
    ctx.fillText(Math.round(gv).toString(), W - padR + 8, y(gv) + 4);
  }
  for (const h of opts.hlines || []) {
    ctx.save();
    ctx.strokeStyle = h.color;
    ctx.setLineDash(h.dash || [6, 4]);
    ctx.beginPath(); ctx.moveTo(0, y(h.v)); ctx.lineTo(W - padR, y(h.v)); ctx.stroke();
    ctx.restore();
    if (h.label) {
      const tw = ctx.measureText(h.label).width;
      ctx.fillStyle = "rgba(14, 15, 19, .85)";
      ctx.fillRect(4, Math.max(2, y(h.v) - 19), tw + 8, 17); // dark chip so the line never strikes through the label
      ctx.fillStyle = h.color;
      ctx.fillText(h.label, 8, Math.max(14, y(h.v) - 6));
    }
  }
  for (const m of opts.marks || []) {
    ctx.strokeStyle = "#ffb703";
    ctx.setLineDash([2, 3]);
    ctx.beginPath(); ctx.moveTo(x(m.t), 4); ctx.lineTo(x(m.t), H - 4); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = "#ffb703";
    ctx.fillText(m.label, x(m.t) + 3, 12);
  }
  for (const s of series) {
    if (s.pts.length < 2) continue;
    ctx.strokeStyle = s.color;
    ctx.lineWidth = s.width || 2;
    ctx.beginPath();
    for (const p of s.pts) {
      if (now - p[0] > win) continue;
      ctx.lineTo(x(p[0]), y(p[1]));
    }
    ctx.stroke();
  }
}

function watchLine(t) {
  if (!t) return null;
  const sd = t.seat_drop;  // big round: the seating drop is watched from a lower force, past a travel
  const v = sd ? sd.min_peak_n : t.fused_min_n;
  return { v, color: "#4cc9f0", dash: [2, 4], label: sd ? `watch for the seating drop from ${Math.round(v)} N` : `watch for a snap from ${Math.round(v)} N` };
}

function drawCharts() {
  drawChart($("forceChart"), [{ pts: S.force, color: "#3dd68c", width: 2.5 }], {
    window: 60,
    hlines: [
      S.run.seat_force_n ? { v: S.run.seat_force_n, color: "#ff5d5d", label: `stop at ${Math.round(S.run.seat_force_n)} N` } : null,
      watchLine(S.thresholds),
    ].filter(Boolean),
    marks: S.marks,
  });
  const b = S.baseline.length ? S.baseline[S.baseline.length - 1][1] : null;
  const th = S.thresholds;
  drawChart($("soundChart"), [
    { pts: S.sound, color: "#ff9f43", width: 2 },
    { pts: S.baseline, color: "#3dd68c", width: 1 },
  ], {
    window: 60,
    hlines: b && th
      ? [
          { v: b * th.fused_mic_ratio, color: "#4cc9f0", label: th.mic_snap === false
            ? `${th.fused_mic_ratio}× quiet = a pop at the drop (skips the side pushes)`
            : `${th.fused_mic_ratio}× quiet = snap needs this` },
          th.fused_snap_only ? null : { v: b * th.click_ratio, color: "#ff5d5d", dash: [2, 4], label: `${th.click_ratio}× quiet = a click` },
        ].filter(Boolean)
      : [],
    marks: S.marks,
  });
}

/* ---------- images ---------- */

/* the step cards merged into one: the card shows the NEWEST detection view of the pipeline (the names arrive in pipeline order) */
const STEP_FRAMES = [
  ["robot_plan", "Grasp plan", "where to pick the plug"],
  ["robot_after_grasp", "Hold check", "is the plug really in the gripper?"],
  ["step_hole_check", "Hole view", "looking straight down at the car frame"],
  ["step_hole_check_found", "Hole found", "the detected hole (red) vs predicted"],
  ["step_tool_view", "Tool holder", "arrow = detected long axis"],
  ["step_after_push", "After the push", "is the plug seated?"],
];
const STEP_NAMES = new Set(STEP_FRAMES.map((f) => f[0]));

function refreshStepFrame() {
  let best = null;
  for (const [name] of STEP_FRAMES) if (S.imgts[name] && (!best || S.imgts[name] > S.imgts[best])) best = name;
  if (!best) return;
  const meta = STEP_FRAMES.find((f) => f[0] === best);
  const img = $("img-step");
  img.src = `/img/${best}?t=${S.imgts[best]}`;
  $("step-frame-name").textContent = meta[1];
  $("step-frame-hint").textContent = meta[2];
  img.closest(".imgbox").classList.add("has");
}

function refreshImg(name) {
  if (STEP_NAMES.has(name)) return refreshStepFrame();
  let el = $(`img-${name}`);
  if (!el) {
    const fig = document.querySelector(`[data-name="${name}"]`);
    if (!fig) return;
    el = fig.querySelector("img");
    fig.querySelector(".imgbox").classList.add("has");
  }
  el.src = `/img/${name}?t=${S.imgts[name]}`;
  const box = el.closest(".imgbox") || el.closest(".vimg");  // the vote tiles are .vimg without an .imgbox wrapper
  if (box) box.classList.add("has");
}

/* ---------- sensors ---------- */

function onSensor(s) {
  S.sensors = s;
  document.body.classList.toggle("finger-stale", !s.alive);
  for (const id of ["fig-pressure", "fig-tof", "fig-finger_cam", "fig-spec"]) $(id).classList.toggle("staleon", !s.alive);
  if (!s.alive) return;
  S.sound.push([s.t, s.mic_rms]);
  if (s.mic_baseline !== null && s.mic_baseline !== undefined) S.baseline.push([s.t, s.mic_baseline]);
  trim(S.sound);
  trim(S.baseline);
  $("taxel-readout").textContent = "mean ADC per base: " + (s.taxel_mean || []).map((m) => Math.round(m).toLocaleString()).join(" · ");
  $("tof-readout").textContent = "centre: " + (s.tof_mm === null ? "–" : s.tof_mm + " mm");
  const r = s.mic_ratio;
  $("sound-readout").innerHTML =
    `loudness <b>${Math.round(s.mic_rms).toLocaleString()}</b> · quiet ${s.mic_baseline === null ? "–" : Math.round(s.mic_baseline).toLocaleString()}` +
    (r >= 3 ? ` · <b>${r.toFixed(1)}× burst!</b>` : ` · ${r === null ? "–" : r.toFixed(1) + "×"}`);
  chartDirty = true;
}

const trim = (arr) => {
  const cutoff = Date.now() / 1000 - 70;
  while (arr.length && arr[0][0] < cutoff) arr.shift();
};

/* ---------- bus events ---------- */

function onBus(ev) {
  if (ev.kind === "meta") {
    S.run = { status: "running", ...ev };
    S.run.since = ev.t ?? Date.now() / 1000;  // tickClock needs since; live meta events carry t, not since
    S.thresholds = ev.thresholds || null;
    S.currentStep = -1;
    S.force = []; S.sound = []; S.baseline = []; S.marks = []; S.log = [];
    setStatus("running");
    $("thresholds").innerHTML = thText();
    renderSteps();
    return;
  }
  if (ev.kind === "phase") return onPhase(ev);
  if (ev.kind === "votes") {
    S.votes = ev;
    renderVotes();
    addLog({ t: ev.t, name: "hold vote", detail: `camera ${yn(ev.votes.camera)}, touch ${yn(ev.votes.taxels)}, sound ${yn(ev.votes.mic)} → ${ev.held === null ? "checking" : ev.held ? "HELD" : "NO PLUG"}` },
      ev.held === true ? "good" : ev.held === false ? "bad" : "");
    return;
  }
  if (ev.kind === "state") {
    const f = Math.hypot(ev.force[0], ev.force[1], ev.force[2]);
    S.force.push([ev.t, f]);
    trim(S.force);
    chartDirty = true;
    return;
  }
  if (ev.kind === "run_end") {
    const why = ev.reason ? `Stopped: ${ev.reason}` : "The run stopped before finishing.";
    setStatus(ev.ok ? "done" : "stopped", ev.ok ? "Done. The plug is seated and the tool is back in its holder." : why);
    addLog({ t: ev.t, name: ev.ok ? "run finished" : "run stopped", detail: ev.reason || "" }, ev.ok ? "good" : "bad");
    return;
  }
  if (ev.kind === "run_lost") {
    setStatus("stopped", "The demo stopped reporting. Is the run still alive?");
  }
}

const yn = (v) => (v === true ? "yes" : v === false ? "no" : "–");

function thText() {
  const t = S.thresholds;
  if (!t) return "waiting for a run…";
  const stop = `<span class="k">stop pushing</span> at ${Math.round(S.run.seat_force_n || 0)} N &nbsp;·&nbsp;`;
  const vote = `<span class="k">hold vote</span> = touch ${t.taxel_held} ADC / sound ${t.mic_held} RMS, camera counts twice`;
  if (t.fused_snap_only) {
    const sd = t.seat_drop;
    return `${stop}
  <span class="k">seated</span> = ${sd ? `force drops ${sd.fall_n} N once ${sd.travel_mm} mm past the touch (from ${sd.min_peak_n} N), or ` : ""}drops ${t.drop_only_n} N past ${t.fused_min_n} N${t.mic_snap === false
    ? ` (no sound snap for this plug; a pop ${t.fused_mic_ratio}× quiet at the drop skips the side pushes)`
    : `, or ${t.fused_drop_n} N while the sound is ${t.fused_mic_ratio}× the quiet level`} &nbsp;·&nbsp;
  ${vote}`;
  }
  return `${stop}
  <span class="k">snap</span> = force drops ${t.fused_drop_n} N below its peak past ${t.fused_min_n} N while the sound is ${t.fused_mic_ratio}× the quiet level &nbsp;·&nbsp;
  <span class="k">click</span> = sound ${t.click_ratio}× quiet &nbsp;·&nbsp;
  <span class="k">plateau</span> = force rises &lt;1 N over 1.5 mm past ${t.plateau_min_n} N &nbsp;·&nbsp;
  <span class="k">hold vote</span> = touch ${t.taxel_held} ADC / sound ${t.mic_held} RMS, camera counts twice`;
}

/* ---------- SSE plumbing ---------- */

function applySnapshot(st) {
  S.run = st.run || S.run;
  S.votes = st.votes || null;
  S.thresholds = (st.run && st.run.thresholds) || null;
  S.imgts = st.images || {};
  setStatus(S.run.status || "standby");
  S.log = [];
  if ($("logevents")) $("logevents").innerHTML = "";
  S.currentStep = -1;
  for (const ev of st.log || []) if (["meta", "phase", "votes", "run_end"].includes(ev.kind)) onBus(ev);
  const since = S.run.since || 0;
  for (const ev of st.states || []) if (ev.t >= since) onBus(ev);
  renderVotes();
  renderSteps();
  $("thresholds").innerHTML = thText();
  for (const name of Object.keys(S.imgts)) refreshImg(name);
}

function connect() {
  const es = new EventSource("/api/events");
  es.onmessage = (m) => {
    const msg = JSON.parse(m.data);
    if (msg.kind === "snapshot") applySnapshot(msg.state);
    else if (msg.kind === "bus") onBus(msg.ev);
    else if (msg.kind === "sensor") onSensor(msg.s);
    else if (msg.kind === "img") {
      S.imgts[msg.name] = msg.ts;
      refreshImg(msg.name);
    } else if (msg.kind === "feed_error") {
      $("feederror").textContent = "Fingertip stream error: " + msg.error;
      $("feederror").classList.remove("hidden");
    }
  };
  es.onerror = () => {
    $("feederror").textContent = "Lost the dashboard server, retrying…";
    $("feederror").classList.remove("hidden");
  };
  es.onopen = () => $("feederror").classList.add("hidden");
}

/* ---------- clock + loop ---------- */

function tickClock() {
  const now = Date.now() / 1000;
  if (S.run.status === "running" && S.run.since) {
    const e = now - S.run.since;
    $("clock").textContent = `${String(Math.floor(e / 60)).padStart(2, "0")}:${String(Math.floor(e % 60)).padStart(2, "0")}`;
  } else if (S.run.status === "done" || S.run.status === "stopped") {
    $("clock").textContent = "end";
  } else $("clock").textContent = "";
}

renderSteps();
renderVotes();

/* ---------- fullscreen: the f key or the header button ---------- */

function toggleFullscreen() {
  if (document.fullscreenElement) document.exitFullscreen();
  else document.documentElement.requestFullscreen().catch(() => {});  // kiosk blocks it; the key just does nothing there
}
$("fsbtn").addEventListener("click", toggleFullscreen);
window.addEventListener("keydown", (e) => {
  if (e.key.toLowerCase() === "f" && !e.ctrlKey && !e.metaKey && !e.altKey) toggleFullscreen();
});
document.addEventListener("fullscreenchange", () => {
  $("fsbtn").textContent = document.fullscreenElement ? "✕" : "⛶";
  chartDirty = true;
});

connect();
setInterval(tickClock, 500);
setInterval(() => {
  if (chartDirty) {
    drawCharts();
    chartDirty = false;
  }
}, 250);
window.addEventListener("resize", () => (chartDirty = true));
