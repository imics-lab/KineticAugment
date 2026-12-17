// Pure logic of the ADL viewer: no DOM, no three.js, so node can test it.
// Browser global: window.AdlCore. Node: require("./core.js").
(function () {
  "use strict";

  var HANDS = ["left", "right"];
  var MM = 0.001;

  // Video frame index from playback time, clamped to [0, T-1]. The small epsilon keeps a time that
  // sits exactly on a frame boundary (3 / 15 s) from falling to the previous frame.
  function frameFromTime(time, fps, T) {
    if (!(T > 0)) return 0;
    var f = Math.floor(time * fps + 1e-6);
    if (!(f >= 0)) return 0;
    return Math.min(f, T - 1);
  }

  function timeFromFrame(frame, fps) { return (frame + 0.5) / fps; }

  // [true,false,true,true] -> [{start:0,end:0},{start:2,end:3}] (end inclusive). Non-booleans
  // (null) count as false.
  function runs(bools) {
    var out = [], start = -1;
    for (var i = 0; i < bools.length; i++) {
      if (bools[i] === true) { if (start < 0) start = i; }
      else if (start >= 0) { out.push({ start: start, end: i - 1 }); start = -1; }
    }
    if (start >= 0) out.push({ start: start, end: bools.length - 1 });
    return out;
  }

  // Column h (0 left, 1 right) of a T x 2 array, or null if the array is missing.
  function column(arr, h) {
    if (!arr) return null;
    return arr.map(function (row) { return row ? row[h] === true : false; });
  }

  // Timeline rows: [{key, label, hand, kind, segments}]. GT rows first, then one row per hand for
  // each contact method of the mask source, then the flagged-frames row.
  function timelineRows(contact, source, flagged, methods) {
    var rows = [];
    if (contact && contact.gt) {
      HANDS.forEach(function (hand, h) {
        rows.push({ key: "gt_" + hand, label: "GT " + hand, hand: hand, kind: "gt",
          segments: runs(column(contact.gt, h)) });
      });
    }
    var bySrc = contact && contact.methods && contact.methods[source];
    if (bySrc) {
      methods.forEach(function (m) {
        if (!bySrc[m]) return;
        HANDS.forEach(function (hand, h) {
          rows.push({ key: m + "_" + hand, label: m + " " + hand, hand: hand, kind: "method",
            method: m, segments: runs(column(bySrc[m], h)) });
        });
      });
    }
    if (flagged) {
      rows.push({ key: "flagged", label: "wrong person", hand: null, kind: "flagged",
        segments: runs(flagged) });
    }
    return rows;
  }

  // Overlay canvas size for a video of [width, height] pixels: width fixed at `baseW`, height from the
  // aspect ratio, so normalised coordinates cover the displayed video rect exactly. CORE4D views have
  // no video_size (square crops). Anything unusable falls back to a square.
  function overlaySize(videoSize, baseW) {
    var w = baseW || 540;
    if (!videoSize || !(videoSize[0] > 0) || !(videoSize[1] > 0)) return { w: w, h: w, aspect: 1 };
    var aspect = videoSize[0] / videoSize[1];
    return { w: w, h: Math.round(w / aspect), aspect: aspect };
  }

  // Crop-normalised [0,1] point to canvas pixels; null in, null out.
  function toCanvas(p, w, h) {
    if (!p || p[0] == null || p[1] == null) return null;
    return [p[0] * w, p[1] * h];
  }

  // Box [x0,y0,x1,y1] normalised -> {x, y, w, h} canvas pixels, or null.
  function boxToCanvas(b, w, h) {
    if (!b || b.some(function (v) { return v == null; })) return null;
    return { x: b[0] * w, y: b[1] * h, w: (b[2] - b[0]) * w, h: (b[3] - b[1]) * h };
  }

  // Camera frame (x right, y down, z forward, mm) to three.js (y up, metres): negate y and z.
  function camToThree(p) {
    return [p[0] * MM, -p[1] * MM, -p[2] * MM];
  }

  // Rotation in the camera frame to the same rotation in the flipped frame: F R F, F = diag(1,-1,-1).
  // Row-major 3x3 in, row-major 3x3 out.
  function flipRot(R) {
    var f = [1, -1, -1], out = [];
    for (var i = 0; i < 3; i++) {
      out.push([]);
      for (var j = 0; j < 3; j++) out[i].push(R[i][j] * f[i] * f[j] + 0);
    }
    return out;
  }

  // Display transform of a model-frame point v posed in the camera frame as R v + c (c in mm):
  // flip(R v + c) = F R v + F c. Returns row-major 3x4 [[m00 m01 m02 tx], ...] in metres, with
  // column j of the rotation scaled by scale[j] (0.001 for a mm mesh, half extents for a unit box).
  function poseRows(R, centre, scale) {
    var f = [1, -1, -1], p = camToThree(centre), rows = [];
    for (var i = 0; i < 3; i++) {
      rows.push([R[i][0] * f[i] * scale[0] + 0, R[i][1] * f[i] * scale[1] + 0,
        R[i][2] * f[i] * scale[2] + 0, p[i]]);
    }
    return rows;
  }

  function isPoint(p) { return !!p && p[0] != null && p[1] != null && p[2] != null; }

  // Bones [child, parent] of a skeleton whose both joints exist in a frame with `nJoints` joints.
  function bones(parents, nJoints) {
    var out = [];
    for (var j = 0; j < Math.min(parents.length, nJoints); j++) {
      if (parents[j] >= 0 && parents[j] < nJoints) out.push([parents[j], j]);
    }
    return out;
  }

  // Which hand joints exist (hands are 25-54 on the 55 joint body only).
  function hasHands(nJoints) { return nJoints >= 55; }

  // ---- legend tables (the same colours serve overlay, legend and 3D) ----
  var BOX_COLORS = {
    O1: "#e6194b", O2: "#f58231", O3: "#3cb44b", O4: "#911eb4", GT: "#111111",
  };
  var BOX_LABELS = {
    O1: "O1 detector box", O2: "O2 box", O3: "O3 box", O4: "O4 box", GT: "GT object box",
  };
  var COLORS = {
    gtBody: "#2b2b2b", estBody: "#1f5fd6", gtObject: "#8a8f98", estObject: "#f08a1c",
    contactGt: "#17a34a", contactMethod: "#d6249f", otherPerson: "#9aa3b2", flagged: "#d10000",
    mpPose: "#1f5fd6", mpHands: "#00a3a3", gtSkel: "#2b2b2b",
  };
  var LEGEND = [
    { key: "gtBody", label: "GT body", color: COLORS.gtBody },
    { key: "estBody", label: "estimated body", color: COLORS.estBody },
    { key: "gtObject", label: "GT object", color: COLORS.gtObject },
    { key: "estObject", label: "estimated object", color: COLORS.estObject },
    { key: "contactGt", label: "GT contact (hand)", color: COLORS.contactGt },
    { key: "contactMethod", label: "method contact (ring)", color: COLORS.contactMethod },
  ];
  var BODIES = ["full", "arms", "mediapipe", "b1_one_euro", "b2_head_clamp", "b3_foot_pin"];
  var MASK_SOURCES = ["o3", "o4fb"];
  var SOURCE_LABELS = { o3: "O3: SAM 2 mask", o4fb: "O4: SAM 2 + person filter (ETRI: O4)" };
  var REPRS = ["R1", "R2", "R3", "R4"];
  var METHODS = ["C1", "C1_any", "C2", "C3", "C3_3D", "C4", "C4_alt"];
  var DEFAULTS = { body: "full", source: "o3", repr: "R3", method: "C1" };

  // Mask source to show for a clip: keep `current` when the clip has contact methods under it,
  // otherwise the first source that does (ETRI has contact only under o4fb), else `current`.
  function chooseSource(contact, current, sources) {
    var by = contact && contact.methods;
    if (!by) return current;
    function has(k) { return !!by[k] && Object.keys(by[k]).some(function (m) { return !!by[k][m]; }); }
    if (has(current)) return current;
    for (var i = 0; i < sources.length; i++) if (has(sources[i])) return sources[i];
    return current;
  }

  // Metrics strip: [{label, value}] picked from the view's nested metrics for the selected
  // estimated body. Anything absent is left out.
  function metricEntries(metrics, body) {
    var out = [];
    if (!metrics) return out;
    function num(v, d) { return typeof v === "number" ? v.toFixed(d) : null; }
    function add(label, value) { if (value !== null && value !== undefined) out.push({ label: label, value: String(value) }); }
    var b = metrics.body;
    if (b) {
      add("frames", b.frames);
      add("flagged frames", b.flagged);
      add("camera pitch", num(b.camera_pitch_deg, 1) && num(b.camera_pitch_deg, 1) + " deg");
      var per = b.root_mpjpe_median_mm && b.root_mpjpe_median_mm[body];
      if (per) {
        Object.keys(per).forEach(function (k) { add(body + " " + k + " MPJPE", num(per[k], 0) + " mm"); });
      }
    }
    var o = metrics.objects;
    if (o) {
      add("mask frames", o.mask_frames);
      ["O1", "O2", "O3", "O4"].forEach(function (k) {
        if (!o[k]) return;
        var r = num(o[k].recall, 2);
        add(k + " recall", r === null ? null : r + (o[k].verdict ? " (" + o[k].verdict + ")" : ""));
      });
    }
    if (metrics.contact) add("GT contact rate", num(metrics.contact.gt_positive_rate, 2));
    return out;
  }

  var api = {
    HANDS: HANDS, frameFromTime: frameFromTime, timeFromFrame: timeFromFrame, runs: runs,
    overlaySize: overlaySize, column: column, timelineRows: timelineRows, toCanvas: toCanvas, boxToCanvas: boxToCanvas,
    camToThree: camToThree, flipRot: flipRot, poseRows: poseRows, isPoint: isPoint, bones: bones, hasHands: hasHands,
    BOX_COLORS: BOX_COLORS, BOX_LABELS: BOX_LABELS, COLORS: COLORS, LEGEND: LEGEND, BODIES: BODIES,
    MASK_SOURCES: MASK_SOURCES, SOURCE_LABELS: SOURCE_LABELS, chooseSource: chooseSource, REPRS: REPRS, METHODS: METHODS, DEFAULTS: DEFAULTS,
    metricEntries: metricEntries,
  };
  if (typeof window !== "undefined") window.AdlCore = api;
  if (typeof module !== "undefined") module.exports = api;
})();
