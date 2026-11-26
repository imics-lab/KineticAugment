"""
Week-4 finger augmentations on the SMPL-X hand joints.

`FingerCoupledNoise` draws one flexion offset per finger MCP and PIP for the clip (constant over
time). Index, middle, ring and pinky are coupled to their neighbour in that order
(`x_f = c * x_(f-1) + sqrt(1 - c^2) * z_f`); the thumb is independent. The DIP follows the PIP at
`dip_ratio` (`dip_ratio_pinky` for the pinky); a draw is accepted only when `handshape_preserved`
holds on every valid hand, else redrawn at `0.5**k` strength (same fallback as HandshapeJitter).
`HandshapeJitter` follows the finger anatomy: index to pinky get one total flexion (smaller for
the selected fingers, see `handshape.selected_fingers`, larger for the others) split between MCP
and PIP, a DIP that follows the PIP at a per-finger ratio plus a small residual, and MCP abduction;
twist and PIP/DIP abduction stay 0 (hinge joints). Each finger's flexion cap shrinks to stay
`boundary_margin_deg` short of its class threshold (`handshape.bend_margins`). The thumb moves by
an open or closed set of sigmas. Optional `drift_fraction` adds slow low-passed flexion drift
(`drift_hz`) over the frames. A draw is accepted when `handshape.handshape_preserved` holds on
every valid hand, else it is redrawn at half the strength (sigmas, caps and drift, `0.5**k`);
after `max_redraws` redraws it gives up and returns the identity offsets with
`draw["fallback"] = "no_valid_redraw"`.

Both apply their offsets to every frame with finite hand rotations, on each hand that is valid in
at least one frame, in the convention of `handshape.apply_finger_offsets` (the same offsets move
both hands as mirror images). Draws are plain lists, so they are JSON-serialisable.
"""

from typing import Any, Dict, Optional

import numpy as np

from .base import AugmentationRegistry, ClipAugmentation
from .clip import ChainContext, ClipData
from .handshape import (
    FINGER_SLOTS,
    FINGERS,
    HAND_START,
    THUMB_THRESHOLD_DEG,
    apply_finger_offsets,
    bend_margins,
    feature_signature,
    handshape_features,
    handshape_preserved,
    selected_fingers,
)
from .ranges import lowpass_noise, truncated_normal

SIDES = ("left", "right")
_NEIGHBOUR_CHAIN = (1, 2, 3, 4)  # index -> middle -> ring -> pinky in FINGERS order
_DIP_RATIO = {"index": 0.75, "middle": 0.75, "ring": 0.75, "pinky": 0.57}


def _check_non_negative(ranges: Dict[str, Any], *keys: str) -> None:
    for k in keys:
        if float(ranges[k]) < 0:
            raise ValueError(f"{k} must be >= 0, got {ranges[k]!r}")


def _valid_hands(clip: ClipData):
    """The sides that are valid in at least one frame."""
    return [s for i, s in enumerate(SIDES) if bool(np.asarray(clip.hand_valid)[:, i].any())]


def _zeros() -> np.ndarray:
    return np.zeros((15, 3))


def _hand_state(clip: ClipData, side: str, ctx: Any):
    """(frame mask, features) of one hand over its valid, finite frames, or None."""
    start = HAND_START[side]
    i = SIDES.index(side)
    finite = np.isfinite(clip.rotations[:, start : start + 15]).all(axis=(1, 2))
    frames = np.asarray(clip.hand_valid)[:, i].astype(bool) & finite
    if not frames.any():
        return None
    feats = handshape_features(clip.rotations[frames], clip.rest_joints, ctx.parents, side)
    return frames, feats


@AugmentationRegistry.register("fingers.joint_coupled_noise")
class FingerCoupledNoise(ClipAugmentation):
    """Coupled flexion noise on every finger's MCP and PIP, DIP following the PIP."""

    key = "joint_coupled_noise"
    regions = ("fingers",)
    DEFAULT_RANGES = {
        "sigma_deg": 3.75,
        "truncate_deg": 7.5,
        "finger_coupling": 0.5,
        "dip_ratio": 0.75,
        "dip_ratio_pinky": 0.57,
        "max_redraws": 5,
        "feature_margin_deg": 5.0,
    }

    def __init__(self, ranges: Optional[Dict[str, Any]] = None, probability: float = 1.0):
        super().__init__(ranges=ranges, probability=probability)
        _check_non_negative(
            self.ranges,
            "sigma_deg",
            "truncate_deg",
            "dip_ratio",
            "dip_ratio_pinky",
            "max_redraws",
            "feature_margin_deg",
        )
        if not 0.0 <= float(self.ranges["finger_coupling"]) <= 1.0:
            raise ValueError("finger_coupling must be in [0, 1]")

    def _chain(self, rng: np.random.Generator, scale: float = 1.0) -> np.ndarray:
        """One joint level's offsets for the five fingers (FINGERS order), before truncation."""
        sigma, c = float(self.ranges["sigma_deg"]) * scale, float(self.ranges["finger_coupling"])
        z = rng.normal(0.0, sigma, size=5)
        x = z.copy()
        for prev, f in zip((None,) + _NEIGHBOUR_CHAIN[:-1], _NEIGHBOUR_CHAIN):
            if prev is not None:
                x[f] = c * x[prev] + np.sqrt(1.0 - c**2) * z[f]
        return x

    def _offsets(self, mcp, pip, ratio: float, ratio_pinky: float) -> np.ndarray:
        offsets = _zeros()
        for f, name in enumerate(FINGERS):
            s0, s1, s2 = FINGER_SLOTS[name]
            r = ratio_pinky if name == "pinky" else ratio
            offsets[s0, 0], offsets[s1, 0], offsets[s2, 0] = mcp[f], pip[f], r * pip[f]
        return offsets

    def sample(self, rng: np.random.Generator, clip: ClipData, ctx: Any) -> Dict[str, Any]:
        r = self.ranges
        draw = self.identity_draw()
        state = {}
        for side in _valid_hands(clip):
            hand = _hand_state(clip, side, ctx)
            if hand is not None:
                state[side] = hand
        if not state:
            return draw
        margin = float(r["feature_margin_deg"])
        ratio, ratio_pinky = float(r["dip_ratio"]), float(r["dip_ratio_pinky"])
        max_redraws = int(r["max_redraws"])
        for attempt in range(max_redraws + 1):
            scale = 0.5**attempt
            limit = float(r["truncate_deg"]) * scale
            mcp = np.clip(self._chain(rng, scale), -limit, limit)
            pip = np.clip(self._chain(rng, scale), -limit, limit)
            offsets = self._offsets(mcp, pip, ratio, ratio_pinky)
            ok = True
            for side, (frames, before) in state.items():
                moved = apply_finger_offsets(clip.rotations, clip.rest_joints, side, offsets)
                after = handshape_features(moved[frames], clip.rest_joints, ctx.parents, side)
                if not handshape_preserved(before, after, margin):
                    ok = False
                    break
            if ok:
                draw["mcp_deg"] = [float(v) for v in mcp]
                draw["pip_deg"] = [float(v) for v in pip]
                draw["redraws"] = attempt
                draw["scale"] = scale
                return draw
        draw["fallback"] = "no_valid_redraw"
        draw["redraws"] = max_redraws
        draw["scale"] = 0.5**max_redraws
        return draw

    def apply(self, target: ClipData, draw: Dict[str, Any], ctx: ChainContext) -> ClipData:
        ratio = float(draw.get("dip_ratio", self.ranges["dip_ratio"]))
        ratio_pinky = float(draw.get("dip_ratio_pinky", self.ranges["dip_ratio_pinky"]))
        offsets = self._offsets(draw["mcp_deg"], draw["pip_deg"], ratio, ratio_pinky)
        rotations = np.array(target.rotations, dtype=np.float64, copy=True)
        for side in _valid_hands(target):
            rotations = apply_finger_offsets(rotations, target.rest_joints, side, offsets)
        return target.replace(rotations=rotations)

    def identity_draw(self) -> Dict[str, Any]:
        return {
            "mcp_deg": [0.0] * 5,
            "pip_deg": [0.0] * 5,
            "dip_ratio": float(self.ranges["dip_ratio"]),
            "dip_ratio_pinky": float(self.ranges["dip_ratio_pinky"]),
            "redraws": 0,
            "scale": 1.0,
        }


@AugmentationRegistry.register("fingers.handshape_jitter")
class HandshapeJitter(ClipAugmentation):
    """Hinge-aware finger jitter that leaves the handshape class (fingers, spread, thumb) alone."""

    key = "handshape_jitter"
    regions = ("fingers",)
    DEFAULT_RANGES = {
        "nonselected_flexion_sigma_deg": 10.0,
        "nonselected_cap_deg": 20.0,
        "selected_flexion_sigma_deg": 3.0,
        "selected_cap_deg": 6.0,
        "nonselected_abduction_sigma_deg": 6.0,
        "selected_abduction_sigma_deg": 4.0,
        "thumb_open_sigma_deg": 10.0,
        "thumb_twist_sigma_deg": 5.0,
        "thumb_closed_sigma_deg": 3.0,
        "boundary_margin_deg": 10.0,
        "dip_residual_sigma_deg": 1.5,
        "drift_fraction": 0.0,
        "drift_hz": 1.0,
        "max_redraws": 5,
        "feature_margin_deg": 5.0,
    }

    def __init__(self, ranges: Optional[Dict[str, Any]] = None, probability: float = 1.0):
        super().__init__(ranges=ranges, probability=probability)
        _check_non_negative(self.ranges, *self.DEFAULT_RANGES)
        if not 0.0 <= float(self.ranges["drift_fraction"]) <= 1.0:
            raise ValueError("drift_fraction must be in [0, 1]")

    def _draw_hand(
        self,
        rng: np.random.Generator,
        features,
        selected,
        thumb_open: bool,
        scale: float,
        frames: int,
        fps: float,
    ) -> Dict[str, Any]:
        """One hand's draw at `scale`: offsets (15, 3), the MCP/PIP split u and optional drift."""
        r = self.ranges
        offsets = _zeros()
        margins = bend_margins(features)
        split = np.full(5, 0.5)
        caps = np.zeros(5)
        for f, name in enumerate(FINGERS):
            if name == "thumb":
                continue
            sel = bool(selected[f])
            sigma = float(
                r["selected_flexion_sigma_deg" if sel else "nonselected_flexion_sigma_deg"]
            )
            cap = float(r["selected_cap_deg" if sel else "nonselected_cap_deg"])
            if np.isfinite(margins[f]):
                cap = min(cap, max(0.0, float(margins[f]) - float(r["boundary_margin_deg"])))
            sigma, cap = sigma * scale, cap * scale
            caps[f] = cap
            # sigma capped at cap keeps the rejection sampling fast when cap is tiny
            delta = float(truncated_normal(rng, min(sigma, cap), cap)) if cap > 0 else 0.0
            u = float(rng.uniform(0.3, 0.7))
            split[f] = u
            s0, s1, s2 = FINGER_SLOTS[name]
            ratio = _DIP_RATIO[name]
            pip = (1.0 - u) * delta
            res_sigma = float(r["dip_residual_sigma_deg"]) * scale
            residual = float(truncated_normal(rng, res_sigma, 2.0 * res_sigma))
            offsets[s0, 0], offsets[s1, 0], offsets[s2, 0] = u * delta, pip, ratio * pip + residual
            abd = float(
                r["selected_abduction_sigma_deg" if sel else "nonselected_abduction_sigma_deg"]
            )
            abd *= scale
            offsets[s0, 2] = float(truncated_normal(rng, abd, 2.0 * abd))
        if thumb_open:
            flex = abd_t = float(r["thumb_open_sigma_deg"]) * scale
            twist = float(r["thumb_twist_sigma_deg"]) * scale
        else:
            flex = abd_t = twist = float(r["thumb_closed_sigma_deg"]) * scale
        c0, c1, c2 = FINGER_SLOTS["thumb"]
        offsets[c0, 0] = float(truncated_normal(rng, flex, 2.0 * flex))
        offsets[c0, 1] = float(truncated_normal(rng, twist, 2.0 * twist))
        offsets[c0, 2] = float(truncated_normal(rng, abd_t, 2.0 * abd_t))
        offsets[c1, 0] = float(truncated_normal(rng, flex, 2.0 * flex))
        offsets[c2, 0] = float(truncated_normal(rng, flex, 2.0 * flex))
        caps[0] = 2.0 * flex
        out = {"offsets": offsets, "split": split, "drift": None}
        fraction = float(r["drift_fraction"])
        if fraction > 0 and frames >= 2:
            noise = lowpass_noise(rng, frames, 5, fps, float(r["drift_hz"]))
            amp = fraction * caps
            out["drift"] = np.clip(noise * amp, -amp, amp)
        return out

    def _hand_state(self, clip: ClipData, side: str, ctx: Any):
        return _hand_state(clip, side, ctx)

    @staticmethod
    def _move(rotations, rest_joints, side, offsets, drift=None, split=None, frames=None):
        """Offsets (and optional per-frame flexion drift) turned into one hand."""
        if drift is None:
            return apply_finger_offsets(rotations, rest_joints, side, offsets, frames=frames)
        out = np.array(rotations, dtype=np.float64, copy=True)
        sel = np.arange(len(out)) if frames is None else np.arange(len(out))[np.asarray(frames)]
        rest = rest_joints
        for t in sel:
            per = np.array(offsets, dtype=np.float64, copy=True)
            for f, name in enumerate(FINGERS):
                d = float(drift[t, f])
                s0, s1, s2 = FINGER_SLOTS[name]
                if name == "thumb":
                    per[s0, 0] += d
                else:
                    pip = (1.0 - float(split[f])) * d
                    per[s0, 0] += float(split[f]) * d
                    per[s1, 0] += pip
                    per[s2, 0] += _DIP_RATIO[name] * pip
            out[t : t + 1] = apply_finger_offsets(out[t : t + 1], rest, side, per)
        return out

    def sample(self, rng: np.random.Generator, clip: ClipData, ctx: Any) -> Dict[str, Any]:
        margin = float(self.ranges["feature_margin_deg"])
        state = {}
        for side in _valid_hands(clip):
            hand = self._hand_state(clip, side, ctx)
            if hand is not None:
                state[side] = hand
        draw = self.identity_draw()
        if not state:
            return draw
        selected = {s: selected_fingers(f) for s, (_, f) in state.items()}
        thumb_open = {}
        for s, (_, f) in state.items():
            ab = f.thumb_abduction_deg[np.isfinite(f.thumb_abduction_deg)]
            thumb_open[s] = bool(len(ab) and np.median(ab) >= THUMB_THRESHOLD_DEG)
        symmetric = len(state) == 2 and feature_signature(state["left"][1]) == feature_signature(
            state["right"][1]
        )
        draw["symmetric"] = bool(symmetric)
        draw["selected"] = {s: list(v) for s, v in selected.items()}
        draw["thumb_open"] = dict(thumb_open)
        total = len(clip.rotations)
        max_redraws = int(self.ranges["max_redraws"])
        for attempt in range(max_redraws + 1):
            scale = 0.5**attempt

            def one(side):
                _, feats = state[side]
                return self._draw_hand(
                    rng, feats, selected[side], thumb_open[side], scale, total, clip.fps
                )

            if symmetric:
                shared = one("left")
                hands = {s: shared for s in state}
            else:
                hands = {s: one(s) for s in state}
            ok = True
            for side, (frames, before) in state.items():
                h = self._hand_state_moved(clip, side, hands[side], frames)
                after = handshape_features(h, clip.rest_joints, ctx.parents, side)
                if not handshape_preserved(before, after, margin):
                    ok = False
                    break
            if ok:
                for side in state:
                    draw["offsets_deg"][side] = hands[side]["offsets"].tolist()
                if any(h["drift"] is not None for h in hands.values()):
                    draw["drift_deg"] = {s: hands[s]["drift"].tolist() for s in state}
                    draw["drift_split"] = {s: hands[s]["split"].tolist() for s in state}
                draw["redraws"] = attempt
                draw["scale"] = scale
                return draw
        draw["fallback"] = "no_valid_redraw"
        draw["redraws"] = max_redraws
        draw["scale"] = 0.5**max_redraws
        return draw

    def _hand_state_moved(self, clip, side, hand, frames):
        moved = self._move(
            clip.rotations, clip.rest_joints, side, hand["offsets"], hand["drift"], hand["split"]
        )
        return moved[frames]

    def apply(self, target: ClipData, draw: Dict[str, Any], ctx: ChainContext) -> ClipData:
        rotations = np.array(target.rotations, dtype=np.float64, copy=True)
        drift = draw.get("drift_deg")
        for side in _valid_hands(target):
            offsets = np.asarray(draw["offsets_deg"][side], dtype=np.float64)
            if drift is not None:
                d = np.asarray(drift[side], dtype=np.float64)
                split = np.asarray(draw["drift_split"][side], dtype=np.float64)
                rotations = self._move(rotations, target.rest_joints, side, offsets, d, split)
            else:
                rotations = apply_finger_offsets(rotations, target.rest_joints, side, offsets)
        return target.replace(rotations=rotations)

    def identity_draw(self) -> Dict[str, Any]:
        zeros = _zeros().tolist()
        return {
            "offsets_deg": {"left": zeros, "right": [list(r) for r in zeros]},
            "symmetric": True,
            "redraws": 0,
            "scale": 1.0,
        }
