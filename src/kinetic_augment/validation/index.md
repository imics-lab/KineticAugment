# src/kinetic_augment/validation/

| Item | Description |
|---|---|
| `__init__.py` | Re-exports the core names (`Status`, `CheckResult`, `StepSnapshot`, `CheckContext`, helpers) and `validate_run` / `validate_sample` |
| `results.py` | `Status`, `worst`, `CheckResult`, `to_jsonable`, `compare_draws` |
| `snapshots.py` | `fingerprint`, `StepSnapshot`, `CheckContext`, `PARTS`, `part_points` |
| `manifest.py` | `sample_id`, `derive_seed`, source/sample `.npz` snapshots, `ManifestRecord`, `read_manifest`, `generate_run` |
| `replay.py` | `replay` and `ReplayResult`: reruns a manifest record with its recorded draws, per-step `StepSnapshot`s and the four `replay.*` checks |
| `validate.py` | `validate_sample` and `validate_run`: replay, run every step's checks, write `validation/<id>.json`, `summary.json` and `summary.md` |
| `checks/` | Check registry, the universal checks and the per-entry checks |
| `index.md` | This index |
