"""Scoring helpers for the CORE4D contact experiment: frame confusion, windows, verdicts.

Pure numpy; no model files. Window ends are inclusive, as in ``contact.ContactWindow``.
"""

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

MATCH_IOU = 0.3  # the same temporal IoU as contact.MATCH_IOU


def flag_runs(flags) -> List[Tuple[int, int]]:
    """Inclusive (start, end) runs of True in a 1-D bool signal."""
    f = np.asarray(flags, bool)
    out, start = [], None
    for t, v in enumerate(f):
        if v and start is None:
            start = t
        elif not v and start is not None:
            out.append((start, t - 1))
            start = None
    if start is not None:
        out.append((start, len(f) - 1))
    return out


def window_iou(a: Tuple[int, int], b: Tuple[int, int]) -> float:
    """Temporal IoU of two inclusive windows."""
    inter = min(a[1], b[1]) - max(a[0], b[0]) + 1
    if inter <= 0:
        return 0.0
    union = (a[1] - a[0] + 1) + (b[1] - b[0] + 1) - inter
    return inter / union


def match_windows(pred: Sequence, gt: Sequence, min_iou: float = MATCH_IOU) -> Dict:
    """Greedy one-to-one matching of predicted to GT windows by IoU (best first).

    Returns ``pairs`` (dicts: pred and gt index, iou, onset_error and offset_error in frames,
    prediction minus GT, sorted by prediction index), ``missed`` GT indices and ``false``
    prediction indices.
    """
    cand = sorted(
        ((window_iou(p, g), i, j) for i, p in enumerate(pred) for j, g in enumerate(gt)),
        key=lambda c: (-c[0], c[1], c[2]),
    )
    used_p, used_g, pairs = set(), set(), []
    for iou, i, j in cand:
        if iou < min_iou or i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        pairs.append(
            {
                "pred": i,
                "gt": j,
                "iou": float(iou),
                "onset_error": int(pred[i][0] - gt[j][0]),
                "offset_error": int(pred[i][1] - gt[j][1]),
            }
        )
    pairs.sort(key=lambda p: p["pred"])
    return {
        "pairs": pairs,
        "missed": [j for j in range(len(gt)) if j not in used_g],
        "false": [i for i in range(len(pred)) if i not in used_p],
    }


def confusion(pred, truth, keep: Optional[np.ndarray] = None) -> Dict[str, int]:
    """tp, fp, fn, tn of a bool signal against truth on the ``keep`` frames (default all)."""
    p, t = np.asarray(pred, bool), np.asarray(truth, bool)
    if keep is not None:
        k = np.asarray(keep, bool)
        p, t = p[k], t[k]
    return {
        "tp": int(np.sum(p & t)),
        "fp": int(np.sum(p & ~t)),
        "fn": int(np.sum(~p & t)),
        "tn": int(np.sum(~p & ~t)),
    }


def add_counts(*counts: Dict[str, int]) -> Dict[str, int]:
    return {k: int(sum(c[k] for c in counts)) for k in ("tp", "fp", "fn", "tn")}


def scores(c: Dict[str, int]) -> Dict[str, float]:
    """Precision, recall, F1 and Cohen's kappa from confusion counts (NaN where undefined)."""
    nan = float("nan")
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    n = tp + fp + fn + tn
    prec = tp / (tp + fp) if tp + fp else nan
    rec = tp / (tp + fn) if tp + fn else nan
    f1 = (
        2 * prec * rec / (prec + rec)
        if np.isfinite(prec) and np.isfinite(rec) and prec + rec
        else nan
    )
    kappa = nan
    if n and (tp + fp) not in (0, n) and (tp + fn) not in (0, n):
        po = (tp + tn) / n
        pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n**2
        kappa = (po - pe) / (1 - pe) if pe < 1 else nan
    return {"precision": prec, "recall": rec, "f1": f1, "kappa": kappa}


def verdict(f1: float, kappa: float) -> str:
    """works: F1 >= 0.7 and kappa >= 0.5; fails: F1 < 0.4 (or undefined); else needs owner review."""
    if not np.isfinite(f1) or f1 < 0.4:
        return "fails"
    if f1 >= 0.7 and np.isfinite(kappa) and kappa >= 0.5:
        return "works"
    return "needs owner review"


LOW_KAPPA = 0.5


def low_kappa_warning(f1: float, kappa: float) -> bool:
    """True when the F1 rule says "needs owner review" but kappa is below 0.5 (or undefined)."""
    if verdict(f1, kappa) != "needs owner review":
        return False
    return not (np.isfinite(kappa) and kappa >= LOW_KAPPA)
