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
  lastPhase: null,  // previous phase event name: distinguishes a NEW grasp descent from the rest of the close
  force: [],  // [t, |F| N]
  sound: [],  // [t, mic RMS]
  baseline: [],
  marks: [],  // snap/plateau/cue moments: {t, label}
  log: [],
  imgts: {},
};

/* ---------- steps + banners ---------- */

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
  renderVotes();  // the vote card follows the step window
}

function setStatus(status) {
  document.body.className = status;
  $("runpill").textContent =
    { standby: "Standby", running: "Running", waiting: "Needs a hand", done: "Run complete" }[status] || "Stopped";
}

function stepOf(name) {
  return PHASE_STEP[name] !== undefined ? PHASE_STEP[name] : S.currentStep;
}

function onPhase(ev) {
  if (ev.name === "stopped") {
    setStatus("stopped");
    hideVote();  // a stopped demo never keeps the grip question on screen
    addLog(ev, "bad");
    return;
  }
  if (ev.name === "attention") {
    setStatus("waiting");
    addLog(ev, "bad");
    return;
  }
  const s = stepOf(ev.name);
  // A verdict belongs to the close that produced it. Clear only when a NEW grasp descent begins -
  // that is a grasp phase whose predecessor phase was not also grasp (votes arrive inside the grasp block,
  // and every retry passes through tray phases in between).
  if (ev.name === "grasp" && S.lastPhase !== "grasp") S.votes = null;
  S.lastPhase = ev.name;
  // re-looks and homing mid-run never pull the tracker back to an intermediate step; a return to the tray (steps 1-2) may
  if (s > S.currentStep || s <= 1) S.currentStep = s;
  renderSteps();
  setStatus("running");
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

/* ---------- three-senses hold vote card ---------- */

/* shown from the start of the grasp, through placement and tool grab; the push takes the card back (force + sound), a stop hides it too */
const PICK_STEP = STEPS.findIndex((st) => st.key === "pick");
const SEAT_STEP = STEPS.findIndex((st) => st.key === "seat");

function setSense(id, verdict, pct) {
  const el = $(id);
  el.classList.toggle("yes", verdict === true);
  el.classList.toggle("no", verdict === false);
  el.querySelector(".vo-fill").style.width = pct === null ? "12%" : Math.max(12, Math.min(100, pct)) + "%";
}

// the "enough" tick sits at 50% of the bar, so the fill reaches it exactly at the threshold
const pctOf = (value, thr) => (value === null || value === undefined ? null : (value / thr) * 50);

function hideVote() {
  $("voteoverlay").classList.add("hidden");
}

function renderVotes() {
  const ov = $("voteoverlay");
  if (S.currentStep >= SEAT_STEP) return hideVote();  // the push always owns the card (force + sound charts)
  const inWindow = S.currentStep >= PICK_STEP;
  const v = S.votes;  // the verdict stands for the whole grasp: cleared only by a new grasp or a new run
  if (!v) {
    if (!inWindow) return hideVote();
    // grasping, no verdict yet: the asking state
    setSense("vo-camera", null, null);
    setSense("vo-taxels", null, null);
    setSense("vo-mic", null, null);
    ov.classList.remove("held", "notheld");
    ov.classList.add("checking");
    $("vo-verdict").textContent =
      S.currentStep === PICK_STEP ? "The gripper is closing on the plug…" : "Checking the grip…";
    ov.classList.remove("hidden");
    return;
  }
  // a failed grasp stays on screen in red, even on the way back to the tray - it explains the retry
  if (v.held === null && !inWindow) return hideVote();
  const votes = v.votes || {};
  const tthr = v.taxel_threshold ?? (v.taxel_thr || 500);
  const mthr = v.mic_threshold ?? (v.mic_thr || 5500);
  setSense("vo-camera", votes.camera, votes.camera === true ? 100 : votes.camera === false ? 20 : null);
  setSense("vo-taxels", votes.taxels, pctOf(v.taxel_change, tthr));
  setSense("vo-mic", votes.mic, pctOf(v.mic_rms, mthr));
  const state = v.held === null || v.held === undefined ? "checking" : v.held ? "held" : "notheld";
  ov.classList.toggle("checking", state === "checking");
  ov.classList.toggle("held", state === "held");
  ov.classList.toggle("notheld", state === "notheld");
  $("vo-verdict").textContent =
    state === "checking" ? "Feeling the grip…" : v.held ? "Yes, the plug is in the gripper!" : "No plug — the robot will try again";
  ov.classList.remove("hidden");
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
  ctx.fillStyle = "#9aa1b3";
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
  ["robot_plan", "Grasp plan"],
  ["robot_after_grasp", "Hold check"],
  ["step_hole_check", "Hole view"],
  ["step_hole_check_found", "Hole found"],
  ["step_tool_view", "Tool holder"],
  ["step_after_push", "After the push"],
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
    S.votes = null;  // a fresh run asks the grip question again from scratch
    setStatus("running");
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
    setStatus(ev.ok ? "done" : "stopped");
    hideVote();
    addLog({ t: ev.t, name: ev.ok ? "run finished" : "run stopped", detail: ev.reason || "" }, ev.ok ? "good" : "bad");
    return;
  }
  if (ev.kind === "run_lost") {
    setStatus("stopped");
    hideVote();
  }
}

const yn = (v) => (v === true ? "yes" : v === false ? "no" : "–");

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
