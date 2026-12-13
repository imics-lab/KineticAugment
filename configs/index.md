# configs/

| Item | Description |
|---|---|
| `slr_profile.yaml` | Valid SLR config for `Pipeline.from_yaml` (generated from the `moderate` preset, no PoseFlipping) |
| `mirror_blacklist.yaml` | WLASL glosses that must not be mirrored, by category (docs/Mirror_Unsafe_Signs.md) |
| `left_handed_signers.yaml` | WLASL signers with a left dominant hand; the chunk generator mirrors their clips back to right-handed |
| `slr_week4_default.yaml` | Week-4 default profile: scene augmentations, uniform duration, arm and finger joint coupled noise and frame dropping at the used (about 25% past proven) ranges; the rest present but off |
| `slr_week4_ambitious.yaml` | Week-4 profile with every augmentation on at the used ranges (mouth/jaw and Tier 1 arm joints off) |
| `slr_week4_literature.yaml` | Week-4 baseline: the default profile's augmentations at the proven ranges |
| `generation_limits.yaml` | Calibrated limits for the generate-check-fix loop (angle bands, speed, acceleration, fit residuals; written by `scripts/calibrate_checks.py`) |
| `generation_limits_v2.yaml` | Checker v2 limits (windowed fits, 1% frame budget, narrow angle margin); default `--limits` of `scripts/run_fixer_comparison.py` |
| `generation_limits_v2_cv.yaml` | Checker v2 limits with the angle margin chosen by signer-grouped cross-validation (`scripts/calibrate_checks.py --cv-target`) |
| `plausibility_limits.yaml` | Plausibility limits for the guided fixer (C), calibrated on training clips by `scripts/run_fixer_comparison.py` |
| `plausibility_limits_rh.yaml` | The same limits calibrated on right-handed clips (left-handed signers mirrored); used by the 2026-12 fixer runs |
| `viewer_saved/` | Settings saved from the Lab (full profiles, one YAML each); see its `index.md` |
| `legacy/` | **Legacy.** Configs in the deprecated `AugmentationPipeline` format |
| `index.md` | This index |
