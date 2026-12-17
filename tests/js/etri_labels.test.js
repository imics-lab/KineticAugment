// Contact labelling logic of the ETRI viewer (demo/etri_viewer/labels.js).
const test = require('node:test');
const assert = require('node:assert/strict');

const EtriLabels = require('../../demo/etri_viewer/labels.js');

const fresh = () => EtriLabels.create('7', 100, 15);
const win = (hand, kind, start, end) => ({ hand, kind, start, end });

test('mark opens then closes a window', () => {
  let s = fresh();
  s = EtriLabels.mark(s, 'left', 'object', 10);
  assert.deepEqual(s.windows, []);
  assert.equal(s.pending.frame, 10);
  s = EtriLabels.mark(s, 'left', 'object', 40);
  assert.deepEqual(s.windows, [win('left', 'object', 10, 40)]);
  assert.equal(s.pending, null);
  assert.equal(s.error, null);
});

test('reversed marks are ordered', () => {
  let s = fresh();
  s = EtriLabels.mark(s, 'right', 'body', 40);
  s = EtriLabels.mark(s, 'right', 'body', 10);
  assert.deepEqual(s.windows, [win('right', 'body', 10, 40)]);
});

test('overlapping window on the same hand is rejected', () => {
  let s = fresh();
  s = EtriLabels.mark(EtriLabels.mark(s, 'left', 'object', 10), 'left', 'object', 40);
  const before = s.windows.slice();
  s = EtriLabels.mark(EtriLabels.mark(s, 'left', 'body', 40), 'left', 'body', 60);
  assert.equal(typeof s.error, 'string');
  assert.deepEqual(s.windows, before);
  // the other hand may overlap in time
  s = EtriLabels.mark(EtriLabels.mark(s, 'right', 'object', 20), 'right', 'object', 30);
  assert.equal(s.windows.length, 2);
  assert.equal(s.error, null);
});

test('remove drops the window at the index', () => {
  let s = fresh();
  s = EtriLabels.mark(EtriLabels.mark(s, 'left', 'object', 10), 'left', 'object', 20);
  s = EtriLabels.mark(EtriLabels.mark(s, 'left', 'object', 30), 'left', 'object', 40);
  s = EtriLabels.remove(s, 0);
  assert.deepEqual(s.windows, [win('left', 'object', 30, 40)]);
});

test('toJSON sorts windows by hand then start and has the labels-file keys', () => {
  let s = fresh();
  s = EtriLabels.mark(EtriLabels.mark(s, 'right', 'body', 5), 'right', 'body', 9);
  s = EtriLabels.mark(EtriLabels.mark(s, 'left', 'object', 50), 'left', 'object', 60);
  s = EtriLabels.mark(EtriLabels.mark(s, 'left', 'body', 10), 'left', 'body', 20);
  const o = EtriLabels.toJSON(s);
  assert.deepEqual(Object.keys(o), ['clip', 'n_frames', 'fps', 'windows']);
  assert.equal(o.clip, '7');
  assert.equal(o.n_frames, 100);
  assert.equal(o.fps, 15);
  assert.deepEqual(o.windows, [
    win('left', 'body', 10, 20), win('left', 'object', 50, 60), win('right', 'body', 5, 9),
  ]);
});

test('toJSON / fromJSON round trip and validation', () => {
  let s = fresh();
  s = EtriLabels.mark(EtriLabels.mark(s, 'left', 'object', 10), 'left', 'object', 99);
  const back = EtriLabels.fromJSON(JSON.parse(JSON.stringify(EtriLabels.toJSON(s))));
  assert.deepEqual(EtriLabels.toJSON(back), EtriLabels.toJSON(s));
  const bad = (w) => ({ clip: '7', n_frames: 100, fps: 15, windows: [w] });
  assert.throws(() => EtriLabels.fromJSON(bad(win('left', 'object', 10, 100))), /n_frames|range/);
  assert.throws(() => EtriLabels.fromJSON(bad(win('left', 'object', -1, 5))));
  assert.throws(() => EtriLabels.fromJSON(bad(win('left', 'object', 20, 10))));
  assert.throws(() => EtriLabels.fromJSON(bad(win('middle', 'object', 1, 5))), /hand/);
  assert.throws(() => EtriLabels.fromJSON(bad(win('left', 'tool', 1, 5))), /kind/);
});
