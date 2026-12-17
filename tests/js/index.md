# JS tests index

Node tests (`node --test tests/js/*.test.js`) for the Lab page's classic scripts; `tests/test_lab_js.py` runs them under pytest on freshly written fixtures (skips without `node`).

- `make_fixture.py` — Writes the fixtures with `bundle.encode_pane` and `PaneRequest.key()` (`python tests/js/make_fixture.py [out_dir]`).
- `bundle.test.js` — `Lab.decodePane` against `decode_pane` (dtypes, NaN points, wrapping int16 delta, unaligned bytes) and `Lab.gunzip`.
- `sources.test.js` — `Lab.ShareSource` (manifest keyed by Python's `PaneRequest.share_key`, found from UI requests with or without default values and edges; misses; stops, base, frames) and `Lab.LiveSource` (pane POST, 422 detail), `Lab.watchJob`.
- `timeline.test.js` — The clock maths: nearest frames, playback vs source-time lengths, "ended", wall-clock playback.
- `knobs.test.js` — `Lab.knobMath` (bands as fractions, snapping to stops, range markers, the share one-knob rule, the 150 ms scheduler) and `Lab.KnobPanel` rendered into a stub element (plain then technical text, locked knobs, live and share behaviour).
- `explain.test.js` — `Lab.explainHtml`, `Lab.readoutHtml` and `Lab.unchangedReason`.
- `yaml_edit.test.js` — `Lab.buildSavedYaml` on `configs/slr_week4_default.yaml` (comments kept, `# viewer: was`, `enabled: true`, dotted face keys, flow ranges), `Lab.savedEdits`, `Lab.parseYaml`, `Lab.valuesFromProfile`.
- `build_saved.js` — Helper for `tests/test_lab_yaml_edit.py` (not a test): writes the saved YAML of every lab entry.
- `panes.test.js` — The panes' per-frame buffers with the vendored three.js (axis flip, missing points, no-body frames draw points but no mesh, mirrored winding, ghost vs solid meshes).
- `knob_keys.test.js` — Range-knob parity with `share.range_from_marker`, marker arrow keys (`Lab.knobMath.markerKey`) and which keys the timeline leaves alone (`Lab.keyIsForControl`).
- `share_lazy.test.js` — `ShareSource` loads blob scripts on first use (`Lab.loadScript`), once, frees them after decoding, rejects missing ones.
- `etri_labels.test.js` — The ETRI viewer's contact labelling (`demo/etri_viewer/labels.js`): open/close marks, reversed marks, same-hand overlap refusal, remove, sorted `toJSON`, `fromJSON` validation. `tests/test_etri_labels_js.py` checks Python's `load_labels` accepts what it writes.
- `adl_viewer.test.js` — The ADL viewer's pure logic (`demo/adl_viewer/core.js`): frame from time, boolean runs, timeline rows, crop to canvas, camera to three.js flip, bones, legend tables, metrics strip, overlay canvas size for square and 16:9 videos.
- `compare_core.test.js` — The comparison page's pure helpers (`demo/adl_viewer/compare_core.js`): `{v, source}` unwrapping, number formatting with a true minus, verdict and pass-bar classes, axis maxima, tooltip text.
- `fixtures/` — Generated fixtures, committed so `node --test` runs alone (see `fixtures/index.md`).
- `index.md` — Index of this folder.
