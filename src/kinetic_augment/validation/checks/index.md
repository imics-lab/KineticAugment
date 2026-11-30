# src/kinetic_augment/validation/checks/

| Item | Description |
|---|---|
| `__init__.py` | `register`, `CHECKS`, `Registration` and `run_step` (gated steps get only `no_mutation`, an unregistered name FAILs) |
| `universal.py` | Universal checks: `no_mutation`, `draw_in_range`, `missingness`, `coverage`, `untouched_parts` |
| `scene.py` | Scene checks: `scene.mirror` (independent reflection and side swaps; blacklisted glosses never mirrored), `scene.view` (Kabsch yaw/pitch, distances), `scene.scale` (3-D and image distance ratios), `scene.uncentre` (constant image shift, hands stay in frame); registered on import |
| `body.py` | Body checks: `body.tier1_arm_joints`, `body.joint_coupled_noise` (bone lengths, hand rigidity, recomputed `wrist_moved_mm_max`, joint angles), `body.limb_length_scaling` (bone ratios, wrists stay), `body.movement_size`, `body.location_jitter` (torso-frame wrist paths); registered on import |
| `hands_face.py` | Finger and face checks: `fingers.joint_coupled_noise` (signed flexion per joint, hand bone lengths), `fingers.handshape_jitter` (features unchanged, offset truncation, fallback identity), `face.expression_jitter` (blendshape offsets, disabled groups, rigid points); registered on import |
| `timing.py` | Temporal checks: `temporal.time_warp` (expected length and per-frame source times from the drawn rates, frame clock, shared duration), `temporal.frame_drop` (keep list, max gap, effective min fps, times and frames per fill, interpolate fill checked against an independent slerp), `temporal.hand_dropout` (runs on detected frames, exact masking); registered on import |
| `_geometry.py` | Shared axis-angle helpers (Rodrigues, relative angle, parent-frame rotation vector) |
| `index.md` | This index |
