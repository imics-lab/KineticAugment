// Contact labelling for the ETRI viewer: pure functions, no DOM, so node can test them.
// The JSON from toJSON() is the labels file read by kinetic_augment.augmentations.contact.load_labels:
// {"clip", "n_frames", "fps", "windows": [{"hand", "kind", "start", "end"}]}, frames 0-based, end inclusive.
(function () {
  "use strict";
  var HANDS = ["left", "right"];
  var KINDS = ["object", "body"];

  function copy(s, changes) {
    var out = { clip: s.clip, nFrames: s.nFrames, fps: s.fps, windows: s.windows.slice(),
      pending: s.pending, error: null };
    for (var k in changes) out[k] = changes[k];
    return out;
  }

  function create(clipId, nFrames, fps) {
    return { clip: String(clipId), nFrames: nFrames, fps: fps, windows: [], pending: null, error: null };
  }

  // First call opens a window at `frame`; the next call for the same hand and kind closes it.
  // A call for another hand or kind restarts the open window there. Marks are swapped if reversed.
  // Overlap with a window of the same hand is refused: `error` is set and windows stay as they were.
  function mark(s, hand, kind, frame) {
    if (HANDS.indexOf(hand) < 0 || KINDS.indexOf(kind) < 0) throw new Error("bad hand or kind");
    if (!(frame >= 0 && frame < s.nFrames)) return copy(s, { error: "frame " + frame + " is out of range" });
    var p = s.pending;
    if (!p || p.hand !== hand || p.kind !== kind) {
      return copy(s, { pending: { hand: hand, kind: kind, frame: frame } });
    }
    var start = Math.min(p.frame, frame), end = Math.max(p.frame, frame);
    var clash = s.windows.filter(function (w) { return w.hand === hand && w.start <= end && start <= w.end; })[0];
    if (clash) {
      return copy(s, { pending: null, error: "overlaps the " + hand + " window " + clash.start + "-" + clash.end });
    }
    return copy(s, { windows: s.windows.concat([{ hand: hand, kind: kind, start: start, end: end }]), pending: null });
  }

  function remove(s, index) {
    return copy(s, { windows: s.windows.filter(function (_, i) { return i !== index; }) });
  }

  function toJSON(s) {
    var ws = s.windows.map(function (w) { return { hand: w.hand, kind: w.kind, start: w.start, end: w.end }; });
    ws.sort(function (a, b) {
      return HANDS.indexOf(a.hand) - HANDS.indexOf(b.hand) || a.start - b.start;
    });
    return { clip: s.clip, n_frames: s.nFrames, fps: s.fps, windows: ws };
  }

  function fromJSON(o) {
    var s = create(o.clip, o.n_frames, o.fps);
    (o.windows || []).forEach(function (w) {
      if (HANDS.indexOf(w.hand) < 0) throw new Error("bad hand " + w.hand);
      if (KINDS.indexOf(w.kind) < 0) throw new Error("bad kind " + w.kind);
      if (!(Number.isInteger(w.start) && Number.isInteger(w.end) && w.start >= 0 && w.start <= w.end &&
            w.end < o.n_frames)) {
        throw new Error("window " + w.start + "-" + w.end + " is out of range for n_frames " + o.n_frames);
      }
      s.windows.push({ hand: w.hand, kind: w.kind, start: w.start, end: w.end });
    });
    return s;
  }

  var api = { create: create, mark: mark, remove: remove, toJSON: toJSON, fromJSON: fromJSON };
  if (typeof window !== "undefined") window.EtriLabels = api;
  if (typeof module !== "undefined") module.exports = api;
})();
