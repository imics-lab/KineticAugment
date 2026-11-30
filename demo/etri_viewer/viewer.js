// ETRI landmark viewer: original video next to the MediaPipe landmarks extracted from it.
// Data comes from scripts/export_etri_viewer.py (clips/index.json + clips/<id>.json).
"use strict";

const POSE_EDGES = [
  [0, 1], [1, 2], [2, 3], [3, 7], [0, 4], [4, 5], [5, 6], [6, 8], [9, 10],
  [11, 12], [11, 13], [13, 15], [15, 17], [15, 19], [15, 21], [17, 19],
  [12, 14], [14, 16], [16, 18], [16, 20], [16, 22], [18, 20],
  [11, 23], [12, 24], [23, 24], [23, 25], [24, 26], [25, 27], [26, 28],
  [27, 29], [28, 30], [29, 31], [30, 32], [27, 31], [28, 32],
];
const HAND_EDGES = [
  [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10],
  [10, 11], [11, 12], [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17],
  [17, 18], [18, 19], [19, 20],
];
const POSE_LEFT = new Set([1, 2, 3, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31]);
const POSE_RIGHT = new Set([4, 5, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32]);
const VIS_MIN = 0.5;
const ROW_LABEL_W = 74;
const CANVAS_W = 960;
const CANVAS_H = 540;

const $ = (id) => document.getElementById(id);
const els = {
  clip: $("clip"), coverage: $("coverage"), left: $("left"), right: $("right"),
  rightMode: $("right-mode"), rightTitle: $("right-title"), overlay: $("overlay"),
  timeline: $("timeline"), prev: $("prev"), play: $("play"), next: $("next"),
  scrub: $("scrub"), frameLabel: $("frame-label"), speed: $("speed"),
  showPose: $("show-pose"), showHands: $("show-hands"), showFace: $("show-face"),
  crop: $("crop"), status: $("status"), video: $("video"), ds: $("ds"),
  showH23: $("show-h23"), h23List: $("h23-list"),
  showReadback: $("show-readback"), contactList: $("contact-list"),
  labelMode: $("label-mode"), labelPanel: $("label-panel"), labelHand: $("label-hand"),
  labelKind: $("label-kind"), labelMark: $("label-mark"), labelSave: $("label-save"),
  labelLoad: $("label-load"), labelStatus: $("label-status"), labelList: $("label-list"),
  labelFile: $("label-file"),
};
const lctx = els.left.getContext("2d");
const rctx = els.right.getContext("2d");
const tctx = els.timeline.getContext("2d");
for (const c of [els.left, els.right]) { c.width = CANVAS_W; c.height = CANVAS_H; }

const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const COLORS = () => ({ left: css("--left"), right: css("--right"), mid: css("--mid"), miss: css("--miss"),
  readback: css("--readback"), object: css("--contact-object"), body: css("--contact-body") });

let index = [];
let clip = null;       // exported JSON for the current clip
let entry = null;      // index entry for the current clip
let frame = 0;
let cropRect = null;   // {x, y, w, h} in source pixels
let playing = false;
const labelStates = {};  // clip id -> EtriLabels state, kept while the page is open

// ---------- geometry ----------

// Per-frame crop that follows the person: one fixed size for the whole clip (the largest
// per-frame body box plus padding) so the scale never jumps, centred on a smoothed track.
function computeCrops(c) {
  const n = c.frames.length;
  const centers = new Array(n).fill(null);
  const sizes = [];
  c.frames.forEach((f, t) => {
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    const take = (pts, vis) => {
      if (!pts) return;
      pts.forEach((p, i) => {
        if (vis && vis[i] < VIS_MIN) return;
        x0 = Math.min(x0, p[0] * c.width); y0 = Math.min(y0, p[1] * c.height);
        x1 = Math.max(x1, p[0] * c.width); y1 = Math.max(y1, p[1] * c.height);
      });
    };
    take(f.pose, f.pose_vis); take(f.left); take(f.right);
    if (!isFinite(x0)) return;
    centers[t] = [(x0 + x1) / 2, (y0 + y1) / 2];
    sizes.push(Math.max((x1 - x0) / (CANVAS_W / CANVAS_H), y1 - y0));
  });
  const full = { x: 0, y: 0, w: c.width, h: c.height };
  if (!sizes.length) return centers.map(() => full);
  // 90th percentile, so one bad detection cannot blow the box up to the whole frame
  sizes.sort((a, b) => a - b);
  const size = sizes[Math.floor(0.9 * (sizes.length - 1))];
  const h = Math.min(c.height, size * 1.35);
  const w = Math.min(c.width, h * (CANVAS_W / CANVAS_H));
  // fill gaps with the nearest known centre, then smooth with a ±12-frame box filter
  let last = centers.find((x) => x) || [c.width / 2, c.height / 2];
  const filled = centers.map((x) => (x ? (last = x) : last));
  const R = 12;
  return filled.map((_, t) => {
    let sx = 0, sy = 0, k = 0;
    for (let j = Math.max(0, t - R); j <= Math.min(n - 1, t + R); j++) {
      sx += filled[j][0]; sy += filled[j][1]; k++;
    }
    const x = Math.max(0, Math.min(c.width - w, sx / k - w / 2));
    const y = Math.max(0, Math.min(c.height - h, sy / k - h / 2));
    return { x, y, w, h };
  });
}

function view() {
  return els.crop.checked && cropRect ? cropRect[frame] : { x: 0, y: 0, w: clip.width, h: clip.height };
}

function project(p, v) {
  return [((p[0] * clip.width - v.x) / v.w) * CANVAS_W, ((p[1] * clip.height - v.y) / v.h) * CANVAS_H];
}

// ---------- drawing ----------

function drawEdges(ctx, pts, edges, colorOf, v, width, vis) {
  ctx.lineWidth = width;
  ctx.lineCap = "round";
  for (const [a, b] of edges) {
    if (vis && (vis[a] < VIS_MIN || vis[b] < VIS_MIN)) ctx.globalAlpha = 0.3;
    else ctx.globalAlpha = 1;
    const [ax, ay] = project(pts[a], v);
    const [bx, by] = project(pts[b], v);
    ctx.strokeStyle = colorOf(a, b);
    ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();
  }
  ctx.globalAlpha = 1;
}

function drawDots(ctx, pts, color, v, r, vis) {
  ctx.fillStyle = color;
  pts.forEach((p, i) => {
    ctx.globalAlpha = vis && vis[i] < VIS_MIN ? 0.3 : 1;
    const [x, y] = project(p, v);
    ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fill();
  });
  ctx.globalAlpha = 1;
}

function drawLandmarks(ctx, f) {
  const v = view();
  const col = COLORS();
  const scale = 1.5 * Math.max(1, Math.min(2.5, clip.height / v.h));  // thicker when zoomed in
  if (els.showFace.checked && f.face) drawDots(ctx, f.face, col.mid, v, 0.8 * scale);
  if (els.showPose.checked && f.pose) {
    const side = (i) => (POSE_LEFT.has(i) ? col.left : POSE_RIGHT.has(i) ? col.right : col.mid);
    drawEdges(ctx, f.pose, POSE_EDGES, (a, b) => (side(a) === side(b) ? side(a) : col.mid),
      v, 2 * scale, f.pose_vis);
    f.pose.forEach((p, i) => drawDots(ctx, [p], side(i), v, 2.5 * scale, [f.pose_vis[i]]));
  }
  if (els.showHands.checked) {
    for (const s of ["left", "right"]) {
      if (!f[s]) continue;
      drawEdges(ctx, f[s], HAND_EDGES, () => col[s], v, 1.5 * scale);
      drawDots(ctx, f[s], col[s], v, 1.8 * scale);
    }
  }
}

// Read-back: the landmarks read back from the fitted SMPL-X body (dashed, --readback colour).
// obs per pose row: 0 not observed (hollow dot), 1 observed, 2 coarse (dimmed).
function drawReadback(ctx, f) {
  const rb = clip.readback && clip.readback.frames[frame];
  if (!rb) return;
  const v = view(), col = COLORS();
  const scale = 1.5 * Math.max(1, Math.min(2.5, clip.height / v.h));
  ctx.setLineDash([6, 4]);
  if (els.showPose.checked) {
    ctx.lineWidth = 2 * scale; ctx.strokeStyle = col.readback;
    for (const [a, b] of POSE_EDGES) {
      if (!rb.pose[a] || !rb.pose[b] || rb.obs[a] === 0 || rb.obs[b] === 0) continue;
      ctx.globalAlpha = rb.obs[a] === 2 || rb.obs[b] === 2 ? 0.35 : 1;
      const [ax, ay] = project(rb.pose[a], v), [bx, by] = project(rb.pose[b], v);
      ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();
    }
    ctx.setLineDash([]);
    rb.pose.forEach((p, i) => {
      if (!p) return;
      const [x, y] = project(p, v);
      ctx.globalAlpha = rb.obs[i] === 2 ? 0.35 : 1;
      ctx.lineWidth = 1.5 * scale; ctx.strokeStyle = col.readback; ctx.fillStyle = col.readback;
      ctx.beginPath(); ctx.arc(x, y, 2.5 * scale, 0, Math.PI * 2);
      if (rb.obs[i] === 0) ctx.stroke(); else ctx.fill();
    });
    ctx.globalAlpha = 1;
  }
  ctx.setLineDash([6, 4]);
  if (els.showHands.checked) {
    for (const s of ["left", "right"]) {
      if (!rb[s]) continue;
      ctx.lineWidth = 1.5 * scale; ctx.strokeStyle = col.readback;
      for (const [a, b] of HAND_EDGES) {
        const [ax, ay] = project(rb[s][a], v), [bx, by] = project(rb[s][b], v);
        ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();
      }
    }
  }
  ctx.setLineDash([]);
}

// Contact windows (0-based frames, end inclusive) that cover frame t.
function contactAt(t) {
  return clip.readback ? clip.readback.windows.filter((w) => w.start <= t && t <= w.end) : [];
}

function h23Hands(t) {
  if (!clip.hands23 || !els.showH23.checked) return [];
  return clip.hands23.frames[t] || [];
}

function drawH23(ctx, hands) {
  const v = view(), col = COLORS();
  const rect = (b) => {
    const [x0, y0] = project([b[0], b[1]], v);
    const [x1, y1] = project([b[2], b[3]], v);
    return [x0, y0, x1 - x0, y1 - y0];
  };
  const centre = (r) => [r[0] + r[2] / 2, r[1] + r[3] / 2];
  ctx.font = "bold 14px -apple-system, sans-serif";
  ctx.textBaseline = "bottom";
  const tag = (text, x, y, bg, fg) => {
    const w = ctx.measureText(text).width;
    ctx.fillStyle = bg; ctx.fillRect(x, y - 17, w + 8, 17);
    ctx.fillStyle = fg; ctx.fillText(text, x + 4, y - 2);
  };
  for (const h of hands) {
    const hr = rect(h.box), color = col[h.side];
    ctx.strokeStyle = color; ctx.lineWidth = 3; ctx.setLineDash([]);
    ctx.strokeRect(...hr);
    const contact = h.contact.replace("_contact", "").replace(/_/g, " ");
    tag(`${h.side[0].toUpperCase()} · ${contact} · ${h.grasp}`, hr[0], hr[1], color, "#fff");
    for (const [b, dash, text] of [[h.obj_box, [], h.touch ? `${h.touch} ${h.obj_score}` : null],
      [h.second_box, [6, 4], h.second_box ? `2nd ${h.second_score}` : null]]) {
      if (!b) continue;
      const orr = rect(b);
      ctx.strokeStyle = "#fff"; ctx.lineWidth = 2.5; ctx.setLineDash(dash);
      ctx.strokeRect(...orr);
      ctx.setLineDash([]);
      const [ax, ay] = centre(hr), [bx, by] = centre(orr);
      ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();
      if (text) tag(text, orr[0], orr[1] + orr[3] + 17, "#fff", "#000");
    }
  }
}

function drawVideo(ctx, video) {
  const v = view();
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, CANVAS_W, CANVAS_H);
  if (video.readyState >= 2) ctx.drawImage(video, v.x, v.y, v.w, v.h, 0, 0, CANVAS_W, CANVAS_H);
}

function drawKinect(ctx) {
  const ds = els.ds;
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, CANVAS_W, CANVAS_H);
  if (ds.readyState < 2) return;
  const s = Math.min(CANVAS_W / ds.videoWidth, CANVAS_H / ds.videoHeight);
  const w = ds.videoWidth * s, h = ds.videoHeight * s;
  ctx.drawImage(ds, (CANVAS_W - w) / 2, (CANVAS_H - h) / 2, w, h);
}

function drawTimeline() {
  const c = els.timeline;
  const dpr = window.devicePixelRatio || 1;
  const showLabels = els.labelMode.checked || labels().windows.length > 0;
  const nRows = 4 + (clip.hands23 ? 3 : 0) + (clip.readback ? 2 : 0) + (showLabels ? 2 : 0);
  c.style.height = `${nRows * 16}px`;
  const w = c.clientWidth, h = c.clientHeight;
  if (c.width !== w * dpr || c.height !== h * dpr) { c.width = w * dpr; c.height = h * dpr; }
  tctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  tctx.clearRect(0, 0, w, h);
  const col = COLORS();
  const rows = [
    ["pose", (f) => f.pose, col.mid],
    ["left hand", (f) => f.left, col.left],
    ["right hand", (f) => f.right, col.right],
    ["face", (f) => f.face, col.mid],
  ];
  if (clip.hands23) {
    const any = (t, test) => (clip.hands23.frames[t] || []).some(test);
    rows.push(["H23 L hand", (f, t) => any(t, (h) => h.side === "left"), col.left]);
    rows.push(["H23 R hand", (f, t) => any(t, (h) => h.side === "right"), col.right]);
    rows.push(["H23 holding", (f, t) => any(t, (h) => h.obj_box), css("--ink")]);
  }
  if (clip.readback) {
    rows.push(["contact L", null, col.left], ["contact R", null, col.right]);
  }
  if (showLabels) rows.push(["label L", "label", col.left], ["label R", "label", col.right]);
  const labelW = ROW_LABEL_W, rowH = h / rows.length;
  const n = clip.n_frames, bw = (w - labelW) / n;
  tctx.font = "11px -apple-system, sans-serif";
  tctx.textBaseline = "middle";
  rows.forEach(([name, get, color], r) => {
    const y = r * rowH;
    tctx.fillStyle = css("--muted");
    tctx.fillText(name, 2, y + rowH / 2);
    if (get === "label") {  // hand-labelled windows, outlined so they read apart from the rule's
      const side = name.endsWith("L") ? "left" : "right";
      tctx.fillStyle = col.miss;
      tctx.fillRect(labelW, y + 2, n * bw, rowH - 4);
      for (const win of labels().windows) {
        if (win.hand !== side) continue;
        const x = labelW + win.start * bw, ww = Math.max((win.end - win.start + 1) * bw, 1);
        tctx.fillStyle = col[win.kind] || col.mid;
        tctx.fillRect(x, y + 2, ww, rowH - 4);
        tctx.strokeStyle = css("--ink"); tctx.lineWidth = 1.5;
        tctx.strokeRect(x, y + 2, ww, rowH - 4);
      }
      const p = labels().pending;
      if (p && p.hand === side) {
        tctx.fillStyle = css("--ink");
        tctx.fillRect(labelW + p.frame * bw, y + 1, Math.max(bw, 2), rowH - 2);
      }
      return;
    }
    if (!get) {  // contact row: one bar per window, coloured by kind
      const side = name.endsWith("L") ? "left" : "right";
      tctx.fillStyle = col.miss;
      tctx.fillRect(labelW, y + 2, n * bw, rowH - 4);
      for (const win of clip.readback.windows) {
        if (win.hand !== side) continue;
        tctx.fillStyle = col[win.kind] || col.mid;
        tctx.fillRect(labelW + win.start * bw, y + 2, Math.max((win.end - win.start + 1) * bw, 1), rowH - 4);
      }
      return;
    }
    for (let i = 0; i < n; i++) {
      tctx.fillStyle = get(clip.frames[i], i) ? color : col.miss;
      tctx.fillRect(labelW + i * bw, y + 2, Math.max(bw, 1), rowH - 4);
    }
  });
  tctx.fillStyle = css("--ink");
  tctx.fillRect(labelW + frame * bw + bw / 2 - 1, 0, 2, h);
}

function render() {
  if (!clip) return;
  const f = clip.frames[frame];
  drawVideo(lctx, els.video);
  if (els.overlay.checked) {
    drawLandmarks(lctx, f);
    if (els.showReadback.checked) drawReadback(lctx, f);
  }
  const h23 = h23Hands(frame);
  drawH23(lctx, h23);
  if (els.rightMode.value === "kinect" && entry.ds) {
    drawKinect(rctx);
  } else {
    rctx.fillStyle = "#000";
    rctx.fillRect(0, 0, CANVAS_W, CANVAS_H);
    if (els.rightMode.value === "readback") drawReadback(rctx, f);
    else {
      drawLandmarks(rctx, f);
      if (els.showReadback.checked) drawReadback(rctx, f);
    }
    drawH23(rctx, h23);
  }
  els.contactList.textContent = !clip.readback ? "No read-back for this clip"
    : "Contact: " + (contactAt(frame).map((w) => `${w.hand} ${w.kind} ${w.start}-${w.end} ` +
      `(${Number(w.confidence).toFixed(2)})`).join(" · ") || "none at this frame");
  els.h23List.textContent = !clip.hands23 ? "No Hands23 results for this clip"
    : clip.hands23.frames[frame] === null ? "Hands23: frame not processed"
    : "Hands23: " + (h23.length ? h23.map((h) => `${h.side} hand ${h.score} (${h.contact}, ${h.grasp}` +
      `${h.obj_box ? `, ${h.touch} object ${h.obj_score}` : ""})`).join(" · ") : "no hands found");
  renderLabelPanel();
  drawTimeline();
  els.scrub.value = frame;
  els.frameLabel.textContent = `frame ${frame} / ${clip.n_frames - 1} · ${(frame / clip.fps).toFixed(2)} s`;
  const vis = f.pose_vis ? f.pose_vis.reduce((a, b) => a + b, 0) / f.pose_vis.length : 0;
  const mark = (x) => (x ? "✓" : "✗");
  els.status.textContent =
    `pose ${mark(f.pose)}${f.pose ? ` (mean visibility ${vis.toFixed(2)})` : ""} · ` +
    `left hand ${mark(f.left)} · right hand ${mark(f.right)} · face ${mark(f.face)}`;
}

// ---------- contact labelling ----------

function labels() {
  if (!labelStates[entry.id]) {
    labelStates[entry.id] = EtriLabels.create(entry.id, clip.n_frames, clip.fps);
  }
  return labelStates[entry.id];
}

function renderLabelPanel() {
  els.labelPanel.hidden = !els.labelMode.checked;
  if (!els.labelMode.checked) return;
  const s = labels();
  els.labelFile.textContent = `${entry.id}_contact_labels.json`;
  els.labelStatus.textContent = s.error ? `Not added: ${s.error}`
    : s.pending ? `${s.pending.hand} ${s.pending.kind} opened at frame ${s.pending.frame}; mark the end`
    : "Ready";
  els.labelList.innerHTML = "";
  s.windows.forEach((w, i) => {
    const li = document.createElement("li");
    li.textContent = `${w.hand} ${w.kind} ${w.start}-${w.end} `;
    const b = document.createElement("button");
    b.textContent = "Remove";
    b.addEventListener("click", () => { labelStates[entry.id] = EtriLabels.remove(labels(), i); render(); });
    li.appendChild(b);
    els.labelList.appendChild(li);
  });
}

function markLabel() {
  labelStates[entry.id] = EtriLabels.mark(labels(), els.labelHand.value, els.labelKind.value, frame);
  render();
}

function saveLabels() {
  const text = JSON.stringify(EtriLabels.toJSON(labels()), null, 2) + "\n";
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], { type: "application/json" }));
  a.download = `${entry.id}_contact_labels.json`;
  a.click();
  URL.revokeObjectURL(a.href);
}

async function loadLabels(file) {
  try {
    const loaded = EtriLabels.fromJSON(JSON.parse(await file.text()));
    if (String(loaded.clip) !== String(entry.id) || loaded.nFrames !== clip.n_frames) {
      throw new Error(`file is for clip ${loaded.clip} (${loaded.nFrames} frames), not clip ${entry.id}`);
    }
    labelStates[entry.id] = loaded;
  } catch (err) {
    labelStates[entry.id] = Object.assign({}, labels(), { error: String(err.message || err) });
  }
  els.labelLoad.value = "";
  render();
}

// ---------- time sync ----------

function frameOf(t) {
  return Math.max(0, Math.min(clip.n_frames - 1, Math.floor(t * clip.fps + 1e-3)));
}

function syncDs() {
  const ds = els.ds, v = els.video;
  if (!entry.ds || !ds.duration || !v.duration) return;
  const target = (v.currentTime / v.duration) * ds.duration;
  if (Math.abs(ds.currentTime - target) > 0.08) ds.currentTime = target;
}

function seek(t) {
  if (!clip) return;
  frame = Math.max(0, Math.min(clip.n_frames - 1, t));
  els.video.currentTime = (frame + 0.5) / clip.fps;
}

function tick(now, meta) {
  if (!playing) return;
  frame = frameOf(meta ? meta.mediaTime : els.video.currentTime);
  syncDs();
  render();
  schedule();
}

function schedule() {
  const v = els.video;
  if ("requestVideoFrameCallback" in v) v.requestVideoFrameCallback(tick);
  else requestAnimationFrame(() => tick());
}

function setPlaying(on) {
  playing = on;
  els.play.textContent = on ? "Pause" : "Play";
  const rate = Number(els.speed.value);
  if (on) {
    els.video.playbackRate = rate;
    if (entry.ds && els.ds.duration && els.video.duration) {
      els.ds.playbackRate = rate * (els.ds.duration / els.video.duration);
      els.ds.play().catch(() => {});
    }
    els.video.play().then(schedule).catch(() => setPlaying(false));
  } else {
    els.video.pause();
    els.ds.pause();
  }
}

// ---------- loading ----------

async function loadClip(id) {
  setPlaying(false);
  entry = index.find((e) => e.id === id);
  clip = await (await fetch(entry.landmarks)).json();
  cropRect = computeCrops(clip);
  frame = 0;
  els.scrub.max = clip.n_frames - 1;
  els.rightMode.querySelector('option[value="kinect"]').disabled = !entry.ds;
  els.rightMode.querySelector('option[value="readback"]').disabled = !entry.readback;
  if (els.rightMode.value === "readback" && !entry.readback) els.rightMode.value = "landmarks";
  els.showReadback.disabled = !entry.readback;
  els.coverage.innerHTML = Object.entries(clip.coverage)
    .map(([k, v]) => `<span class="chip${v < 0.5 ? " low" : ""}">${k} <b>${Math.round(v * 100)}%</b></span>`)
    .join("");
  const loaded = (el) => new Promise((res) => {
    el.addEventListener("loadeddata", res, { once: true });
    el.addEventListener("error", res, { once: true });
  });
  const waits = [loaded(els.video)];
  els.video.src = entry.rgb;
  if (entry.ds) { waits.push(loaded(els.ds)); els.ds.src = entry.ds; } else els.ds.removeAttribute("src");
  await Promise.all(waits);
  seek(0);
  render();
}

async function init() {
  index = await (await fetch("clips/index.json")).json();
  els.clip.innerHTML = index
    .map((e) => `<option value="${e.id}">Clip ${e.id} (${e.n_frames} frames)</option>`)
    .join("");
  await loadClip(index[0].id);
}

// ---------- events ----------

els.clip.addEventListener("change", () => loadClip(els.clip.value));
els.play.addEventListener("click", () => setPlaying(!playing));
els.prev.addEventListener("click", () => { setPlaying(false); seek(frame - 1); });
els.next.addEventListener("click", () => { setPlaying(false); seek(frame + 1); });
els.scrub.addEventListener("input", () => { setPlaying(false); seek(Number(els.scrub.value)); });
els.speed.addEventListener("change", () => { if (playing) setPlaying(true); });
els.video.addEventListener("seeked", () => { syncDs(); if (!playing) render(); });
els.ds.addEventListener("seeked", () => { if (!playing) render(); });
els.video.addEventListener("ended", () => setPlaying(false));
els.rightMode.addEventListener("change", () => {
  els.rightTitle.textContent = { kinect: "Kinect render", readback: "Read-back landmarks" }[
    els.rightMode.value] || "Extracted landmarks";
  syncDs();
  render();
});
for (const el of [els.overlay, els.showPose, els.showHands, els.showFace, els.crop, els.showH23, els.showReadback]) {
  el.addEventListener("change", render);
}
els.labelMode.addEventListener("change", render);
els.labelMark.addEventListener("click", markLabel);
els.labelSave.addEventListener("click", saveLabels);
els.labelLoad.addEventListener("change", () => els.labelLoad.files[0] && loadLabels(els.labelLoad.files[0]));
els.timeline.addEventListener("click", (ev) => {
  const r = els.timeline.getBoundingClientRect();
  const labelW = ROW_LABEL_W;
  const t = Math.floor(((ev.clientX - r.left - labelW) / (r.width - labelW)) * clip.n_frames);
  setPlaying(false);
  seek(t);
});
document.addEventListener("keydown", (ev) => {
  if (ev.target.tagName === "SELECT") return;
  if (ev.key === " ") { ev.preventDefault(); setPlaying(!playing); }
  else if (ev.key === "ArrowLeft") { setPlaying(false); seek(frame - 1); }
  else if (ev.key === "ArrowRight") { setPlaying(false); seek(frame + 1); }
  else if (els.labelMode.checked && !ev.metaKey && !ev.ctrlKey && !ev.altKey) {
    const k = ev.key.toLowerCase();
    if (k === "l" || k === "r") { els.labelHand.value = k === "l" ? "left" : "right"; render(); }
    else if (k === "o" || k === "b") { els.labelKind.value = k === "o" ? "object" : "body"; render(); }
    else if (k === "m") markLabel();
  }
});
window.addEventListener("resize", () => clip && drawTimeline());

init().catch((err) => { els.status.textContent = `Failed to load: ${err}`; });
