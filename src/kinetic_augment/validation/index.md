# src/kinetic_augment/validation/

| Item | Description |
|---|---|
| `__init__.py` | Re-exports the core names (`Status`, `CheckResult`, `StepSnapshot`, `CheckContext`, helpers) |
| `results.py` | `Status`, `worst`, `CheckResult`, `to_jsonable`, `compare_draws` |
| `snapshots.py` | `fingerprint`, `StepSnapshot`, `CheckContext`, `PARTS`, `part_points` |
| `manifest.py` | `sample_id`, `derive_seed`, source/sample `.npz` snapshots, `ManifestRecord`, `read_manifest`, `generate_run` |
| `replay.py` | `replay` and `ReplayResult`: reruns a manifest record with its recorded draws, per-step `StepSnapshot`s and the four `replay.*` checks |
| `checks/` | Check registry and the universal checks |
| `index.md` | This index |
