// ADL viewer page: clip list, video with overlays, 3D scene, contact timeline, metrics strip.
// Data comes from scripts/export_adl_viewer.py (data/index.json, data/views/<id>.json, ...).

const C = window.AdlCore;
const $ = (id) => document.getElementById(id);
const els = {
  clips: $("clips"), title: $("clip-title"), sub: $("clip-sub"), excluded: $("excluded"),
  message: $("message"), video: $("video"), overlay: $("overlay"), timeline: $("timeline"),
  play: $("play"), prev: $("prev"), next: $("next"), speed: $("speed"), frameLabel: $("frame-label"),
  metrics: $("metrics"), toggles: $("overlay-toggles"), legend: $("legend3d"), scene: $("scene"),
  selBody: $("sel-body"), selSource: $("sel-source"), selRepr: $("sel-repr"), selMethod: $("sel-method"),
  resetCam: $("reset-cam"),
};
const octx = els.overlay.getContext("2d");
const tctx = els.timeline.getContext("2d");
let W = els.overlay.width, H = els.overlay.height;   // set per clip by applyVideoSize

const state = {
  index: [], view: null, frame: 0, rows: [],
  sel: Object.assign({}, C.DEFAULTS),
  show: { pose: true, hands: true, gt2d: true, h23: true, banner: true,
    O1: false, O2: false, O3: true, O4: false, GT: true,
    gtBody: true, estBody: true, gtObject: true, estObject: true },
};
const meshCache = {};
let scene = null;
let sceneError = null;
let lastDrawn = -1;
const ROW_H = 16, LABEL_W = 118, PAD_T = 4, AXIS_H = 16;

function fillSelect(sel, values, current, labels) {
  sel.innerHTML = "";
  values.forEach((v) => { const o = document.createElement("option"); o.value = v; o.textContent = (labels && labels[v]) || v; sel.appendChild(o); });
  sel.value = current;
}

function swatch(color) { return '<span class="sw" style="background:' + color + '"></span>'; }

function buildControls() {
  fillSelect(els.selBody, C.BODIES, state.sel.body);
  fillSelect(els.selSource, C.MASK_SOURCES, state.sel.source, C.SOURCE_LABELS);
  fillSelect(els.selRepr, C.REPRS, state.sel.repr);
  fillSelect(els.selMethod, C.METHODS, state.sel.method);
  const items = [
    ["pose", "MediaPipe pose", C.COLORS.mpPose], ["hands", "MediaPipe hands", C.COLORS.mpHands],
    ["gt2d", "GT 2D skeleton", C.COLORS.gtSkel], ["h23", "Hands23 class", "#444"],
    ["banner", "wrong-person banner", C.COLORS.flagged],
  ].concat(["O1", "O2", "O3", "O4", "GT"].map((k) => [k, C.BOX_LABELS[k], C.BOX_COLORS[k]]));
  els.toggles.innerHTML = "";
  items.forEach(([key, label, color]) => {
    const l = document.createElement("label");
    l.innerHTML = '<input type="checkbox"' + (state.show[key] ? " checked" : "") + ">" + swatch(color) + label;
    l.firstChild.addEventListener("change", (e) => { state.show[key] = e.target.checked; redraw(); });
    els.toggles.appendChild(l);
  });
  const note = document.createElement("span");
  note.className = "sub";
  note.textContent = "boxes: solid = left hand, dashed = right hand";
  els.toggles.appendChild(note);
  els.legend.innerHTML = "";
  C.LEGEND.forEach((e) => {
    const s = document.createElement("span");
    s.innerHTML = swatch(e.color) + e.label;
    els.legend.appendChild(s);
  });
  const mk = (label, key) => {
    const l = document.createElement("label");
    l.innerHTML = '<input type="checkbox" checked>' + label;
    l.firstChild.addEventListener("change", (e) => { state.show[key] = e.target.checked; redraw(); });
    els.legend.appendChild(l);
  };
  mk("show GT body", "gtBody"); mk("show estimated body", "estBody");
  mk("show GT object", "gtObject"); mk("show estimated object", "estObject");
}

// ---------- sidebar ----------

function buildSidebar() {
  els.clips.innerHTML = "";
  const groups = {};
  state.index.forEach((e) => { (groups[e.dataset] = groups[e.dataset] || []).push(e); });
  Object.keys(groups).forEach((ds) => {
    const h = document.createElement("div");
    h.className = "group-title";
    h.textContent = ds + " (" + groups[ds].length + ")";
    els.clips.appendChild(h);
    groups[ds].forEach((e) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "clip" + (e.excluded ? " excluded" : "");
      b.dataset.id = e.id;
      b.innerHTML = '<div class="t"></div><div class="m"></div>' + (e.excluded ? '<div class="why">excluded: wrong person</div>' : "");
      b.querySelector(".t").textContent = e.title;
      b.querySelector(".m").textContent = e.action + " / " + e.object + " / " + e.T + " frames";
      b.addEventListener("click", () => { location.hash = e.id; });
      els.clips.appendChild(b);
    });
  });
}

function markActive(id) {
  els.clips.querySelectorAll(".clip").forEach((b) => b.classList.toggle("active", b.dataset.id === id));
  const a = els.clips.querySelector(".clip.active");
  if (a && a.scrollIntoView) a.scrollIntoView({ block: "nearest" });
}

// ---------- loading ----------

let loadToken = 0;
async function loadClip(id) {
  const token = ++loadToken;
  const stale = () => token !== loadToken;
  const entry = state.index.find((e) => e.id === id);
  if (!entry) return;
  markActive(id);
  els.message.hidden = true;
  setPlaying(false);
  els.title.textContent = entry.title;
  els.sub.textContent = "loading...";
  let view;
  try {
    const r = await fetch("data/views/" + id + ".json");
    if (!r.ok) throw new Error("HTTP " + r.status);
    view = await r.json();
  } catch (e) {
    if (!stale()) showMessage("Could not load data/views/" + id + ".json (" + e.message + "). Re-run scripts/export_adl_viewer.py.");
    return;
  }
  if (stale()) return;   // the user already picked another clip
  state.view = view;
  state.frame = 0;
  lastDrawn = -1;
  els.sub.textContent = view.action + " / " + view.object + " / " + view.T + " frames at " + view.fps + " fps";
  if (view.excluded) {
    els.excluded.hidden = false;
    els.excluded.textContent = "Excluded from scoring: " + (view.excluded_reason || "wrong person");
  } else els.excluded.hidden = true;
  applyVideoSize(view);
  // Keep the chosen mask source when the clip has contact under it; otherwise switch to one that does.
  state.sel.source = C.chooseSource(view.contact, state.sel.source, C.MASK_SOURCES);
  els.selSource.value = state.sel.source;
  rebuildRows();
  renderMetrics();
  await loadVideo(view, stale);
  if (stale()) return;
  await loadScene(view, stale);
  if (stale()) return;
  els.video.addEventListener("loadedmetadata", () => redraw(), { once: true });
  redraw();
}

// Square crops (CORE4D) keep the 540 x 540 canvas; a wider video (ETRI, full frame) gets a canvas and
// a video box of the same aspect, so normalised coordinates land on the displayed picture.
function applyVideoSize(view) {
  const s = C.overlaySize(view.video_size, 540);
  W = s.w; H = s.h;
  els.overlay.width = W; els.overlay.height = H;
  const wrap = els.video.parentElement;
  wrap.style.aspectRatio = s.w + " / " + s.h;
  wrap.style.width = s.aspect > 1 ? "100%" : "";
}

// python3 -m http.server ignores Range requests, and Chrome cannot seek such a stream. The clips
// are a few MB, so load the whole file and play it from a blob URL (seeking then always works).
let blobUrl = null;
async function loadVideo(view, stale) {
  if (blobUrl) { URL.revokeObjectURL(blobUrl); blobUrl = null; }
  els.video.removeAttribute("src");
  if (!view.video) { els.video.load(); return; }
  try {
    const r = await fetch("data/" + view.video);
    if (!r.ok) throw new Error("HTTP " + r.status);
    const url = URL.createObjectURL(await r.blob());
    if (stale()) { URL.revokeObjectURL(url); return; }
    blobUrl = url;
    els.video.src = blobUrl;
  } catch (e) {
    if (!stale()) showMessage("The clip video could not be loaded (data/" + view.video + ": " + e.message + ").");
  }
  els.video.playbackRate = Number(els.speed.value);
}

async function loadScene(view, stale) {
  if (!scene) return;
  let mesh = null;
  const name = view.three_d && view.three_d.gt_object && view.three_d.gt_object.mesh;
  if (name) {
    if (!meshCache[name]) {
      try { meshCache[name] = await (await fetch("data/" + name)).json(); } catch (e) { meshCache[name] = null; }
    }
    mesh = meshCache[name];
  }
  if (stale()) return;
  scene.setClip(view, mesh);
}

function showMessage(text) {
  els.message.hidden = false;
  els.message.textContent = text;
}

// ---------- drawing ----------

function drawLines(pts, edges, color, width, alpha) {
  octx.strokeStyle = color; octx.lineWidth = width; octx.globalAlpha = alpha;
  octx.beginPath();
  edges.forEach(([a, b]) => {
    const p = C.toCanvas(pts[a], W, H), q = C.toCanvas(pts[b], W, H);
    if (!p || !q) return;
    octx.moveTo(p[0], p[1]); octx.lineTo(q[0], q[1]);
  });
  octx.stroke();
  octx.globalAlpha = 1;
}

function drawDots(pts, color, r, alpha) {
  octx.fillStyle = color; octx.globalAlpha = alpha;
  pts.forEach((p) => {
    const q = C.toCanvas(p, W, H);
    if (!q) return;
    octx.beginPath(); octx.arc(q[0], q[1], r, 0, 6.2832); octx.fill();
  });
  octx.globalAlpha = 1;
}

function drawBox(b, color, width, dash, label) {
  const r = C.boxToCanvas(b, W, H);
  if (!r) return;
  octx.strokeStyle = color; octx.lineWidth = width; octx.setLineDash(dash);
  octx.strokeRect(r.x, r.y, r.w, r.h);
  octx.setLineDash([]);
  if (label) {
    octx.font = "bold 12px sans-serif";
    const tw = octx.measureText(label).width + 6;
    octx.fillStyle = color;
    octx.fillRect(r.x, Math.max(0, r.y - 15), tw, 15);
    octx.fillStyle = "#fff";
    octx.fillText(label, r.x + 3, Math.max(11, r.y - 3));
  }
}

function drawOverlay() {
  octx.clearRect(0, 0, W, H);
  const v = state.view;
  if (!v) return;
  const t = state.frame, td = v.two_d, sk = v.skeleton, show = state.show;
  if (show.gt2d && td.gt_other_person && td.gt_other_person[t]) {
    drawLines(td.gt_other_person[t], C.bones(sk.parents, 22), C.COLORS.otherPerson, 2, 0.5);
  }
  if (show.gt2d && td.gt_joints && td.gt_joints[t]) {
    const j = td.gt_joints[t];
    drawLines(j, C.bones(sk.parents, j.length), C.COLORS.gtSkel, 2.5, 0.9);
    drawDots(j.slice(0, 22), C.COLORS.gtSkel, 3, 0.9);
  }
  if (show.pose && td.mp_pose && td.mp_pose[t]) {
    drawLines(td.mp_pose[t], v.mp_pose_edges, C.COLORS.mpPose, 2, 0.9);
    drawDots(td.mp_pose[t], C.COLORS.mpPose, 2.5, 0.9);
  }
  if (show.hands && td.mp_hands && td.mp_hands[t]) {
    td.mp_hands[t].forEach((h) => {
      if (!h) return;
      drawLines(h, v.mp_hand_edges, C.COLORS.mpHands, 1.5, 0.95);
      drawDots(h, C.COLORS.mpHands, 2, 0.95);
    });
  }
  if (td.boxes) {
    ["O1", "O2", "O3", "O4"].forEach((k) => {
      if (!show[k]) return;
      ["left", "right"].forEach((side) => {
        const arr = td.boxes[side] && td.boxes[side][k];
        if (arr) drawBox(arr[t], C.BOX_COLORS[k], 2, side === "left" ? [] : [6, 4], k + (side === "left" ? " L" : " R"));
      });
    });
  }
  if (show.GT && td.gt_obj_box && td.gt_obj_box[String(t)]) {
    drawBox(td.gt_obj_box[String(t)], C.BOX_COLORS.GT, 3, [], "GT object");
  }
  if (show.h23 && td.h23_class && td.h23_class[t]) {
    td.h23_class[t].forEach((cls, h) => {
      if (!cls) return;
      const hand = td.mp_hands && td.mp_hands[t] && td.mp_hands[t][h];
      const wrist = (hand && hand[0]) || (td.mp_pose && td.mp_pose[t] && td.mp_pose[t][h === 0 ? 15 : 16])
        || (td.gt_joints && td.gt_joints[t] && td.gt_joints[t][h === 0 ? 20 : 21]);
      const p = C.toCanvas(wrist, W, H);
      if (!p) return;
      const text = (h === 0 ? "L " : "R ") + cls;
      octx.font = "bold 12px sans-serif";
      const tw = octx.measureText(text).width + 8;
      const x = Math.min(W - tw, Math.max(0, p[0] + 8)), y = Math.min(H - 6, Math.max(18, p[1] - 8));
      octx.fillStyle = "rgba(20,20,30,0.82)";
      octx.fillRect(x, y - 14, tw, 18);
      octx.fillStyle = "#fff";
      octx.fillText(text, x + 4, y);
    });
  }
  if (show.banner && v.flagged && v.flagged[t]) {
    octx.fillStyle = "rgba(209,0,0,0.88)";
    octx.fillRect(0, 0, W, 38);
    octx.fillStyle = "#fff";
    octx.font = "bold 20px sans-serif";
    octx.fillText("WRONG PERSON: frame flagged", 14, 26);
    octx.strokeStyle = C.COLORS.flagged; octx.lineWidth = 6;
    octx.strokeRect(3, 3, W - 6, H - 6);
  }
}

function rebuildRows() {
  const v = state.view;
  state.rows = v ? C.timelineRows(v.contact, state.sel.source, v.flagged, C.METHODS) : [];
  const dpr = window.devicePixelRatio || 1;
  const cssH = PAD_T + Math.max(1, state.rows.length) * ROW_H + AXIS_H;
  els.timeline.style.height = cssH + "px";
  els.timeline.width = Math.round((els.timeline.clientWidth || 900) * dpr);
  els.timeline.height = Math.round(cssH * dpr);
}

function drawTimeline() {
  const v = state.view, dpr = window.devicePixelRatio || 1;
  const w = els.timeline.width / dpr, h = els.timeline.height / dpr;
  tctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  tctx.clearRect(0, 0, w, h);
  if (!v) return;
  const T = v.T, x0 = LABEL_W, pw = w - LABEL_W - 6, fw = pw / T;
  tctx.font = "11px ui-monospace, Menlo, monospace";
  tctx.textBaseline = "middle";
  state.rows.forEach((row, i) => {
    const y = PAD_T + i * ROW_H;
    tctx.fillStyle = i % 2 ? "#faf9f5" : "#f1efe7";
    tctx.fillRect(x0, y, pw, ROW_H);
    tctx.fillStyle = "#333";
    tctx.fillText(row.label, 4, y + ROW_H / 2);
    tctx.fillStyle = row.kind === "gt" ? C.COLORS.contactGt : row.kind === "method" ? C.COLORS.contactMethod : C.COLORS.flagged;
    row.segments.forEach((s) => tctx.fillRect(x0 + s.start * fw, y + 2, Math.max(1, (s.end - s.start + 1) * fw), ROW_H - 4));
  });
  if (!state.rows.length) { tctx.fillStyle = "#777"; tctx.fillText("no contact data for this clip", x0, PAD_T + ROW_H / 2); }
  const yAxis = PAD_T + Math.max(1, state.rows.length) * ROW_H;
  tctx.fillStyle = "#666";
  const step = T > 200 ? 50 : 25;
  for (let f = 0; f < T; f += step) {
    tctx.fillRect(x0 + f * fw, yAxis, 1, 4);
    tctx.fillText(String(f), x0 + f * fw + 3, yAxis + 9);
  }
  const px = x0 + (state.frame + 0.5) * fw;
  tctx.fillStyle = "#111";
  tctx.fillRect(px - 1, 0, 2, yAxis);
  tctx.beginPath(); tctx.moveTo(px - 5, yAxis); tctx.lineTo(px + 5, yAxis); tctx.lineTo(px, yAxis - 6); tctx.fill();
}

function redraw() {
  const v = state.view;
  els.frameLabel.textContent = v ? "frame " + state.frame + " / " + (v.T - 1) : "frame 0 / 0";
  drawOverlay();
  drawTimeline();
  if (scene && v) {
    try { scene.setFrame(state.frame, state.sel, state.show); }
    catch (e) { if (!sceneError) { sceneError = e; console.error(e); showMessage("3D view error: " + e.message); } }
  }
  lastDrawn = state.frame;
}

function renderMetrics() {
  els.metrics.innerHTML = "";
  const v = state.view;
  if (!v) return;
  C.metricEntries(v.metrics, state.sel.body).forEach((e) => {
    const s = document.createElement("span");
    s.className = "chip";
    s.textContent = e.label;
    const b = document.createElement("b");
    b.textContent = e.value;
    s.appendChild(b);
    els.metrics.appendChild(s);
  });
  const po = v.three_d && v.three_d.gt_object && v.three_d.gt_object.pose_check;
  if (typeof po === "number") {
    const s = document.createElement("span");
    s.className = "chip";
    s.textContent = "GT mesh pose check (median 2D box error)";
    const b = document.createElement("b");
    b.textContent = po.toFixed(3);
    s.appendChild(b);
    els.metrics.appendChild(s);
  }
}

// ---------- playback ----------

function frameOf(mediaTime) {
  const v = state.view;
  return v ? C.frameFromTime(mediaTime, v.fps, v.T) : 0;
}

function onVideoFrame(mediaTime) {
  const f = frameOf(mediaTime);
  if (f !== lastDrawn) { state.frame = f; redraw(); }
}

function tick(_now, meta) {
  onVideoFrame(meta && meta.mediaTime != null ? meta.mediaTime : els.video.currentTime);
  if (!els.video.paused && !els.video.ended) schedule();
}

function schedule() {
  const v = els.video;
  if ("requestVideoFrameCallback" in v) v.requestVideoFrameCallback(tick);
  else requestAnimationFrame(() => tick());
}

function setPlaying(on) {
  const v = els.video;
  if (on) {
    if (state.view && state.frame >= state.view.T - 1) seek(0);
    v.playbackRate = Number(els.speed.value);
    v.play().then(schedule).catch(() => {});
  } else v.pause();
  els.play.textContent = on ? "Pause" : "Play";
}

function seek(f) {
  const v = state.view;
  if (!v) return;
  f = Math.max(0, Math.min(v.T - 1, f));
  els.video.currentTime = C.timeFromFrame(f, v.fps);
  state.frame = f;     // draw now; the seeked event confirms
  redraw();
}

els.play.addEventListener("click", () => setPlaying(els.video.paused));
els.prev.addEventListener("click", () => { setPlaying(false); seek(state.frame - 1); });
els.next.addEventListener("click", () => { setPlaying(false); seek(state.frame + 1); });
els.speed.addEventListener("change", () => { els.video.playbackRate = Number(els.speed.value); });
els.video.addEventListener("ended", () => { els.play.textContent = "Play"; });
els.video.addEventListener("seeked", () => { if (els.video.paused) onVideoFrame(els.video.currentTime); });
els.video.addEventListener("error", () => {
  if (els.video.getAttribute("src")) showMessage("The clip video could not be decoded.");
});

document.addEventListener("keydown", (e) => {
  const tag = (e.target && e.target.tagName) || "";
  if (tag === "SELECT" || tag === "INPUT" && e.target.type !== "checkbox" || tag === "TEXTAREA") return;
  if (e.key === " ") { e.preventDefault(); setPlaying(els.video.paused); }
  else if (e.key === "ArrowLeft") { e.preventDefault(); setPlaying(false); seek(state.frame - 1); }
  else if (e.key === "ArrowRight") { e.preventDefault(); setPlaying(false); seek(state.frame + 1); }
});

// timeline click or drag to seek
let dragging = false;
function seekFromEvent(e) {
  const v = state.view;
  if (!v) return;
  const rect = els.timeline.getBoundingClientRect();
  const pw = rect.width - LABEL_W - 6;
  const f = Math.floor(((e.clientX - rect.left - LABEL_W) / pw) * v.T);
  setPlaying(false);
  seek(f);
}
els.timeline.addEventListener("pointerdown", (e) => { dragging = true; els.timeline.setPointerCapture(e.pointerId); seekFromEvent(e); });
els.timeline.addEventListener("pointermove", (e) => { if (dragging) seekFromEvent(e); });
els.timeline.addEventListener("pointerup", () => { dragging = false; });
window.addEventListener("resize", () => { rebuildRows(); redraw(); });

// selectors
function onSelect(ev) {
  if (ev && ev.target && ev.target.blur) ev.target.blur();   // give the arrow keys and Space back
  state.sel = { body: els.selBody.value, source: els.selSource.value, repr: els.selRepr.value, method: els.selMethod.value };
  rebuildRows();
  renderMetrics();
  redraw();
}
[els.selBody, els.selSource, els.selRepr, els.selMethod].forEach((s) => s.addEventListener("change", onSelect));
els.resetCam.addEventListener("click", () => scene && scene.resetCamera());

// ---------- start ----------

async function main() {
  buildControls();
  // three.js comes from a CDN; import it lazily so the video, overlays and timeline still work offline.
  try {
    const { AdlScene } = await import("./scene3d.js");
    scene = new AdlScene(els.scene);
  } catch (e) {
    sceneError = e;
    scene = null;
    els.scene.textContent = "3D view unavailable (" + (e && e.message ? e.message : e) + "). It needs three.js from the internet; the video, overlays and timeline still work.";
    els.scene.classList.add("scene-off");
  }
  try {
    const r = await fetch("data/index.json");
    if (!r.ok) throw new Error("HTTP " + r.status);
    state.index = await r.json();
  } catch (e) {
    showMessage("data/index.json is missing. Run the exporter first: .venv/bin/python scripts/export_adl_viewer.py (see demo/adl_viewer/index.md).");
    return;
  }
  buildSidebar();
  const go = () => {
    const id = location.hash.slice(1);
    if (state.index.find((e) => e.id === id)) loadClip(id);
  };
  window.addEventListener("hashchange", go);
  if (!state.index.find((e) => e.id === location.hash.slice(1))) {
    const first = state.index.find((e) => !e.excluded) || state.index[0];
    if (first) location.hash = first.id;   // fires hashchange
  } else go();
}
main();
