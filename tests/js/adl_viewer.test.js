// Pure logic of the ADL viewer (demo/adl_viewer/core.js).
const test = require('node:test');
const assert = require('node:assert/strict');

const C = require('../../demo/adl_viewer/core.js');

test('frameFromTime floors, clamps and survives boundary times', () => {
  assert.equal(C.frameFromTime(0, 15, 100), 0);
  assert.equal(C.frameFromTime(0.0667, 15, 100), 1);
  assert.equal(C.frameFromTime(3 / 15, 15, 100), 3);
  assert.equal(C.frameFromTime(99, 15, 100), 99);
  assert.equal(C.frameFromTime(-1, 15, 100), 0);
  assert.equal(C.frameFromTime(1, 15, 0), 0);
  assert.equal(C.frameFromTime(NaN, 15, 10), 0);
});

test('runs turns booleans into inclusive segments', () => {
  assert.deepEqual(C.runs([]), []);
  assert.deepEqual(C.runs([false, false]), []);
  assert.deepEqual(C.runs([true, false, true, true]), [{ start: 0, end: 0 }, { start: 2, end: 3 }]);
  assert.deepEqual(C.runs([null, true, true]), [{ start: 1, end: 2 }]);
});

test('timelineRows: GT rows, method rows per hand, flagged row; GT null is skipped', () => {
  const contact = {
    gt: [[true, false], [true, false], [false, false]],
    methods: { o3: { C1: [[false, true], [false, true], [false, false]], C2: null } },
  };
  const rows = C.timelineRows(contact, 'o3', [false, true, false], C.METHODS);
  assert.deepEqual(rows.map((r) => r.key), ['gt_left', 'gt_right', 'C1_left', 'C1_right', 'flagged']);
  assert.deepEqual(rows[0].segments, [{ start: 0, end: 1 }]);
  assert.deepEqual(rows[3].segments, [{ start: 0, end: 1 }]);
  assert.deepEqual(rows[4].segments, [{ start: 1, end: 1 }]);
  const noGt = C.timelineRows({ gt: null, methods: contact.methods }, 'o3', null, ['C1']);
  assert.deepEqual(noGt.map((r) => r.key), ['C1_left', 'C1_right']);
  assert.deepEqual(C.timelineRows(null, 'o3', null, C.METHODS), []);
});

test('toCanvas and boxToCanvas scale and pass nulls', () => {
  assert.deepEqual(C.toCanvas([0.5, 0.25], 540, 540), [270, 135]);
  assert.equal(C.toCanvas(null, 10, 10), null);
  assert.equal(C.toCanvas([null, 1], 10, 10), null);
  assert.deepEqual(C.boxToCanvas([0.25, 0.5, 0.75, 1], 100, 200), { x: 25, y: 100, w: 50, h: 100 });
  assert.equal(C.boxToCanvas([0, 0, null, 1], 1, 1), null);
});

test('camToThree negates y and z and converts mm to metres; flipRot is F R F', () => {
  assert.deepEqual(C.camToThree([1000, 2000, 3000]), [1, -2, -3]);
  const R = [[1, 2, 3], [4, 5, 6], [7, 8, 9]];
  assert.deepEqual(C.flipRot(R), [[1, -2, -3], [-4, 5, 6], [-7, 8, 9]]);
  const I = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  assert.deepEqual(C.flipRot(I), I);
});

test('bones keeps only bones whose both joints exist', () => {
  const parents = [-1, 0, 0, 1, 3];
  assert.deepEqual(C.bones(parents, 5), [[0, 1], [0, 2], [1, 3], [3, 4]]);
  assert.deepEqual(C.bones(parents, 3), [[0, 1], [0, 2]]);
  assert.equal(C.hasHands(55), true);
  assert.equal(C.hasHands(22), false);
});

test('legend tables: defaults exist, every box and legend entry has a colour', () => {
  assert.equal(C.DEFAULTS.body, 'full');
  assert.equal(C.DEFAULTS.source, 'o3');
  assert.equal(C.DEFAULTS.repr, 'R3');
  assert.equal(C.DEFAULTS.method, 'C1');
  assert.ok(C.BODIES.includes(C.DEFAULTS.body));
  ['O1', 'O2', 'O3', 'O4', 'GT'].forEach((k) => assert.match(C.BOX_COLORS[k], /^#[0-9a-f]{6}$/));
  assert.equal(new Set(Object.values(C.BOX_COLORS)).size, 5);
  C.LEGEND.forEach((e) => assert.match(e.color, /^#[0-9a-f]{6}$/));
});

test('metricEntries picks the selected body, objects and contact rate; tolerates gaps', () => {
  const m = { body: { source: 'x', frames: 144, flagged: 0, camera_pitch_deg: 39.34,
      root_mpjpe_median_mm: { full: { P8: 154.33, P22: 148.4 }, arms: { P8: 170.4 } } },
    objects: { mask_frames: 48, O1: { recall: 0.6458, verdict: 'fails' }, O2: { recall: 0.75 } },
    contact: { gt_positive_rate: 0.27083 } };
  const e = C.metricEntries(m, 'full');
  const get = (l) => (e.find((x) => x.label === l) || {}).value;
  assert.equal(get('frames'), '144');
  assert.equal(get('camera pitch'), '39.3 deg');
  assert.equal(get('full P8 MPJPE'), '154 mm');
  assert.equal(get('full P22 MPJPE'), '148 mm');
  assert.equal(get('arms P8 MPJPE'), undefined);
  assert.equal(get('O1 recall'), '0.65 (fails)');
  assert.equal(get('O2 recall'), '0.75');
  assert.equal(get('GT contact rate'), '0.27');
  assert.deepEqual(C.metricEntries(null, 'full'), []);
  assert.deepEqual(C.metricEntries({}, 'full'), []);
});

test('poseRows: a posed vertex equals the flipped camera-frame point R v + c', () => {
  const R = [[0, -1, 0], [1, 0, 0], [0, 0, 1]];      // 90 deg about z (camera frame)
  const c = [100, 200, 3000], v = [10, 20, 30];      // mm
  const m = C.poseRows(R, c, [0.001, 0.001, 0.001]);
  const disp = m.map((r) => r[0] * v[0] + r[1] * v[1] + r[2] * v[2] + r[3]);
  const cam = [0, 1, 2].map((i) => R[i][0] * v[0] + R[i][1] * v[1] + R[i][2] * v[2] + c[i]);
  const want = [cam[0] * 0.001, -cam[1] * 0.001, -cam[2] * 0.001];
  want.forEach((x, i) => assert.ok(Math.abs(disp[i] - x) < 1e-12, 'axis ' + i));
  // identity rotation: a vertex offset along +y (down) must end up lower, not mirrored in x
  const I = C.poseRows([[1, 0, 0], [0, 1, 0], [0, 0, 1]], [0, 0, 0], [1, 1, 1]);
  assert.deepEqual(I.map((r) => r.slice(0, 3)), [[1, 0, 0], [0, -1, 0], [0, 0, -1]]);
  // box scaling goes per column
  const B = C.poseRows(I.map(() => [0, 0, 0]).map((_, i) => [0, 1, 2].map((j) => (i === j ? 1 : 0))), [0, 0, 0], [2, 3, 4]);
  assert.deepEqual([B[0][0], B[1][1], B[2][2]], [2, -3, -4]);
});

test('overlaySize keeps square crops and fits non-square videos', () => {
  assert.deepEqual(C.overlaySize(undefined, 540), { w: 540, h: 540, aspect: 1 });
  assert.deepEqual(C.overlaySize([540, 540], 540), { w: 540, h: 540, aspect: 1 });
  const s = C.overlaySize([960, 540], 540);
  assert.equal(s.w, 540);
  assert.equal(s.h, 304);
  assert.ok(Math.abs(s.aspect - 16 / 9) < 1e-9);
  assert.deepEqual(C.overlaySize([0, 540], 540), { w: 540, h: 540, aspect: 1 });
  // normalised (0.5, 0.5) of a 16:9 video lands in the middle of the canvas
  assert.deepEqual(C.toCanvas([0.5, 0.5], s.w, s.h), [270, 152]);
});

test('chooseSource keeps a source that has contact data and switches when it has none', () => {
  const core4d = { gt: null, methods: { o3: { C1: [[false, false]] }, o4fb: { C1: [[false, false]] } } };
  const etri = { gt: null, methods: { o3: null, o4fb: { C1: [[true, false]], C2: null } } };
  assert.equal(C.chooseSource(core4d, 'o4fb', C.MASK_SOURCES), 'o4fb');
  assert.equal(C.chooseSource(etri, 'o3', C.MASK_SOURCES), 'o4fb');
  assert.equal(C.chooseSource(etri, 'o4fb', C.MASK_SOURCES), 'o4fb');
  assert.equal(C.chooseSource({ methods: { o3: {}, o4fb: {} } }, 'o3', C.MASK_SOURCES), 'o3');
  assert.equal(C.chooseSource(null, 'o3', C.MASK_SOURCES), 'o3');
  assert.ok(C.SOURCE_LABELS.o3 && C.SOURCE_LABELS.o4fb);
});
