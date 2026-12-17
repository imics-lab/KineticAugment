// Pure helpers of the methods comparison page (demo/adl_viewer/compare_core.js).
const test = require('node:test');
const assert = require('node:assert/strict');

const C = require('../../demo/adl_viewer/compare_core.js');

test('val and source unwrap {v, source} and pass bare values', () => {
  assert.equal(C.val({ v: 3, source: 'a#b' }), 3);
  assert.equal(C.val(4), 4);
  assert.equal(C.val(null), null);
  assert.equal(C.val({ v: null, source: 'x' }), null);
  assert.equal(C.source({ v: 3, source: 'a#b' }), 'a#b');
  assert.equal(C.source(4), '');
});

test('fmt rounds, uses a true minus, and shows n/a for missing numbers', () => {
  assert.equal(C.fmt(1234.5), '1235');
  assert.equal(C.fmt({ v: 0.2234, source: 's' }, 2), '0.22');
  assert.equal(C.fmt(-0.06, 2), '−0.06');
  assert.equal(C.fmt(-0.001, 2), '0.00');
  assert.equal(C.fmt(null), 'n/a');
  assert.equal(C.fmt(NaN), 'n/a');
  assert.equal(C.fmt(Infinity), 'n/a');
  assert.equal(C.fmt('x'), 'n/a');
});

test('fmtSigned and fmtPct', () => {
  assert.equal(C.fmtSigned(12.75, 1), '+12.8');
  assert.equal(C.fmtSigned(-14.36, 1), '−14.4');
  assert.equal(C.fmtSigned(0, 1), '0.0');
  assert.equal(C.fmtSigned(null), 'n/a');
  assert.equal(C.fmtPct(0.1227, 1), '12.3%');
  assert.equal(C.fmtPct(0.5), '50%');
  assert.equal(C.fmtPct(undefined), 'n/a');
});

test('verdictClass maps the metrics verdict words', () => {
  assert.equal(C.verdictClass('works'), 'pass');
  assert.equal(C.verdictClass('fails'), 'fail');
  assert.equal(C.verdictClass('needs owner review'), 'review');
  assert.equal(C.verdictClass({ v: 'Fails', source: 's' }), 'fail');
  assert.equal(C.verdictClass(true), 'pass');
  assert.equal(C.verdictClass(false), 'fail');
  assert.equal(C.verdictClass(null), 'review');
});

test('barClass respects the direction of the bar and missing values', () => {
  assert.equal(C.barClass(0.63, 0.5, true), 'pass');
  assert.equal(C.barClass(0.5, 0.5, true), 'pass');
  assert.equal(C.barClass(0.15, 0.5, true), 'fail');
  assert.equal(C.barClass(221, 150, false), 'fail');
  assert.equal(C.barClass({ v: 120 }, { v: 150 }, false), 'pass');
  assert.equal(C.barClass(null, 0.5, true), 'review');
});

test('niceMax gives headroom over the data and the drawn bar on a 1/2/2.5/5 step', () => {
  assert.equal(C.niceMax([0.85], [0.5]), 1);
  assert.equal(C.niceMax([0.4], [0.7]), 1);
  assert.equal(C.niceMax([798, 723], [150, 300]), 1000);
  assert.equal(C.niceMax([187], [45]), 250);
  assert.equal(C.niceMax([{ v: 0.51 }, { v: 0.22 }], [{ v: 0.7 }]), 1);
  assert.equal(C.niceMax([], []), 1);
  assert.equal(C.niceMax([null, NaN], []), 1);
  assert.ok(C.niceMax([1000], []) >= 1000 * 1.12);
});

test('niceMin is zero without negatives and a nice negative otherwise', () => {
  assert.equal(C.niceMin([1, 2]), 0);
  assert.equal(C.niceMin([-351, 221]), -500);
  assert.equal(C.niceMin([]), 0);
});

test('tipText names the value, the pass/fail word and the source', () => {
  const lines = C.tipText('O3', { v: 0.85, source: 'f.json#a.b' }, '', 'pass');
  assert.deepEqual(lines, ['O3: 0.85', 'passes', 'source: f.json#a.b']);
  const noSrc = C.tipText('x', 5, 'mm');
  assert.deepEqual(noSrc, ['x: 5.00 mm']);
});

test('barClass with a fail bar returns review between the two bars', () => {
  assert.equal(C.barClass(100, 150, false, 300), 'pass');
  assert.equal(C.barClass(221, 150, false, 300), 'review');
  assert.equal(C.barClass(350, 150, false, 300), 'fail');
  assert.equal(C.barClass(350, 150, false), 'fail');
  assert.equal(C.barClass(0.6, 0.5, true), 'pass');
  assert.equal(C.barClass(0.22, 0.5, true, 0.1), 'review');
  assert.equal(C.barClass(0.05, 0.5, true, 0.1), 'fail');
});
