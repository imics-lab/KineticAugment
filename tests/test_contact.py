"""Hands23 contact track, contact windows and the labelled comparison (pure numpy)."""

import json

import numpy as np

from kinetic_augment.augmentations.contact import (
    BODY,
    NONE,
    OBJECT,
    UNKNOWN,
    ContactTrack,
    ContactWindow,
    build_track,
    compare_windows,
    contact_windows,
    labels_filename,
    load_labels,
    match_sides,
)

K = {"o": OBJECT, "n": NONE, "b": BODY, "u": UNKNOWN}


def _kinds(spec):
    return np.array([K[c] for c in spec], dtype=int)


def _track(left, right=None, score=0.9, windows=()):
    kl = _kinds(left)
    kr = _kinds(right) if right is not None else np.full(len(kl), NONE)
    T = len(kl)
    kind = np.stack([kl, kr], axis=1)
    return ContactTrack(
        raw=tuple({"hands": []} for _ in range(T)),
        found=kind != UNKNOWN,
        kind=kind,
        label=tuple((None, None) for _ in range(T)),
        score=np.full((T, 2), score),
        box=np.full((T, 2, 4), np.nan),
        obj_box=np.full((T, 2, 4), np.nan),
        obj_score=np.full((T, 2), np.nan),
        wrist_gap=np.zeros((T, 2)),
        windows=tuple(windows),
    )


def _still(T):
    return np.zeros((T, 2, 3))


def _moving(T):
    w = np.zeros((T, 2, 3))
    w[:, :, 0] = np.arange(T)[:, None] * 0.02  # 0.6 m/s at 30 fps
    return w


FAR_NOSE = lambda T: np.full((T, 3), 5.0)  # noqa: E731


def _w(hand, kind, start, end, conf=1.0):
    return ContactWindow(hand, kind, start, end, conf, np.full((end - start + 1, 4), np.nan))


def test_short_gap_is_filled_into_one_window():
    t = _track("oooooo" + "nn" + "oooooo")
    ws = contact_windows(t, _still(14), FAR_NOSE(14), 30)
    assert [(w.start, w.end) for w in ws] == [(0, 13)]


def test_long_gap_splits_windows():
    t = _track("oooooo" + "nnnnnn" + "oooooo")
    ws = contact_windows(t, _still(18), FAR_NOSE(18), 30)
    assert [(w.start, w.end) for w in ws] == [(0, 5), (12, 17)]


def test_window_end_is_last_contact_frame():
    t = _track("ooooonnnnnnnn")
    ws = contact_windows(t, _still(13), FAR_NOSE(13), 30)
    assert [(w.start, w.end) for w in ws] == [(0, 4)]


def test_long_unknown_run_closes_but_short_one_is_filled():
    short = _track("ooo" + "u" * 15 + "ooo")
    assert len(contact_windows(short, _still(21), FAR_NOSE(21), 30)) == 1
    long = _track("ooo" + "u" * 16 + "ooo")
    assert len(contact_windows(long, _still(22), FAR_NOSE(22), 30)) == 2


def test_mixed_none_and_unknown_gap_closes_the_window():
    # Neither run is long on its own; both rules count from the last contact frame.
    t = _track("ooo" + "nu" * 6 + "ooo")
    ws = contact_windows(t, _still(18), FAR_NOSE(18), 30)
    assert [(w.start, w.end) for w in ws] == [(0, 2), (15, 17)]
    # Fewer than CLOSE_FRAMES NONE frames in a short mixed gap still fills it.
    t = _track("ooo" + "nuun" + "ooo")
    assert len(contact_windows(t, _still(10), FAR_NOSE(10), 30)) == 1


def test_single_frame_and_two_frame_blips_never_open():
    t = _track("nnonnnnoonnnnn")
    assert contact_windows(t, _still(14), FAR_NOSE(14), 30) == ()


def test_self_and_other_person_merge_to_body():
    raw = [
        {"hands": [{"box": [0.4, 0.4, 0.5, 0.5], "side": "left", "score": 0.9, "contact": c}]}
        for c in ["self_contact"] * 4 + ["other_person_contact"] * 4
    ]
    pose = np.zeros((8, 33, 3))
    pose[:, 15, :2] = [0.45, 0.45]
    vis = np.ones((8, 33))
    t = build_track({"frames": raw}, pose, vis, 100, 100, 8)
    assert set(t.kind[:, 0]) == {BODY}
    ws = contact_windows(t, _still(8), FAR_NOSE(8), 30)
    assert {w.kind for w in ws} == {"body"}


def test_far_box_counts_as_unknown():
    raw = [
        {
            "hands": [
                {
                    "box": [0.1, 0.1, 0.2, 0.2],
                    "side": "left",
                    "score": 0.9,
                    "contact": "object_contact",
                }
            ]
        }
        for _ in range(10)
    ]
    pose = np.zeros((10, 33, 3))
    pose[:, 15:17, :2] = [0.9, 0.9]  # both wrists far from the box (gap >> 0.5 diagonals)
    vis = np.ones((10, 33))
    t = build_track({"frames": raw}, pose, vis, 100, 100, 10)
    assert (t.kind[:, 0] == UNKNOWN).all() and t.found[:, 0].all()
    assert (t.wrist_gap[:, 0] > 0.5).all()
    assert contact_windows(t, _still(10), FAR_NOSE(10), 30) == ()


def test_still_wrist_raises_object_confidence():
    t = _track("o" * 10)
    still = contact_windows(t, _still(10), FAR_NOSE(10), 30)[0]
    moving = contact_windows(t, _moving(10), FAR_NOSE(10), 30)[0]
    assert still.confidence > moving.confidence
    assert still.confidence == 1.0  # 0.9 + 0.15, clipped


def test_confidence_value_follows_the_formula():
    t = _track("o" * 10, score=0.6)
    still = contact_windows(t, _still(10), FAR_NOSE(10), 30)[0]
    moving = contact_windows(t, _moving(10), FAR_NOSE(10), 30)[0]
    assert np.isclose(still.confidence, 0.75) and np.isclose(moving.confidence, 0.45)


def test_near_head_raises_body_confidence():
    t = _track("b" * 10, score=0.6)
    near = contact_windows(t, _still(10), np.full((10, 3), 0.1), 30)[0]
    far = contact_windows(t, _still(10), FAR_NOSE(10), 30)[0]
    assert np.isclose(near.confidence, 0.75) and np.isclose(far.confidence, 0.6)


def test_kind_is_majority_with_tie_to_object():
    assert contact_windows(_track("ooobb"), _still(5), FAR_NOSE(5), 30)[0].kind == "object"
    assert contact_windows(_track("oobbb"), _still(5), FAR_NOSE(5), 30)[0].kind == "body"
    assert contact_windows(_track("ooobbb"), _still(6), FAR_NOSE(6), 30)[0].kind == "object"


def test_null_frames_are_unknown():
    pose = np.zeros((4, 33, 3))
    vis = np.ones((4, 33))
    t = build_track({"frames": [None, None, None, None]}, pose, vis, 100, 100, 4)
    assert (t.kind == UNKNOWN).all() and not t.found.any()
    assert t.raw == (None, None, None, None)
    t2 = build_track(None, pose, vis, 100, 100, 4)
    assert (t2.kind == UNKNOWN).all() and np.isnan(t2.wrist_gap).all()


def test_raw_frames_are_kept_unchanged():
    frame = {
        "hands": [
            {
                "box": [0.4, 0.4, 0.5, 0.5],
                "side": "right",
                "score": 0.9,
                "contact": "object_contact",
                "obj_box": [0.4, 0.5, 0.5, 0.6],
                "obj_score": 0.4,
            }
        ]
    }
    pose = np.zeros((1, 33, 3))
    pose[:, 16, :2] = [0.45, 0.45]
    t = build_track({"frames": [frame]}, pose, np.ones((1, 33)), 100, 100, 1)
    assert t.raw[0] is frame
    assert t.found[0].tolist() == [False, True] and t.kind[0, 1] == OBJECT
    assert np.allclose(t.obj_box[0, 1], [0.4, 0.5, 0.5, 0.6]) and t.obj_score[0, 1] == 0.4
    assert t.label[0] == (None, "object_contact")


def _hand(cx, cy, side):
    return {"box": [cx - 0.05, cy - 0.05, cx + 0.05, cy + 0.05], "side": side}


def test_match_sides_swaps_mislabelled_hand():
    wr = np.array([[0.2, 0.5], [0.8, 0.5]])
    # Hands23 says "left" for the box at the right wrist.
    assert match_sides([_hand(0.8, 0.5, "left")], wr, np.array([True, True])) == [1]
    assert match_sides(
        [_hand(0.8, 0.5, "left"), _hand(0.2, 0.5, "right")], wr, np.array([True, True])
    ) == [1, 0]


def test_third_hand_is_dropped():
    wr = np.array([[0.2, 0.5], [0.8, 0.5]])
    hands = [_hand(0.2, 0.5, "left"), _hand(0.8, 0.5, "right"), _hand(0.5, 0.9, "left")]
    assert match_sides(hands, wr, np.array([True, True])) == [0, 1, None]


def test_invisible_wrist_falls_back_to_hands23_side():
    wr = np.array([[0.2, 0.5], [0.0, 0.0]])
    ok = np.array([True, False])
    hands = [_hand(0.2, 0.5, "left"), _hand(0.7, 0.5, "right")]
    assert match_sides(hands, wr, ok) == [0, 1]
    # A label naming the already matched side does not steal it.
    assert match_sides([_hand(0.2, 0.5, "left"), _hand(0.7, 0.5, "left")], wr, ok) == [0, None]


def test_take_remaps_windows_and_drops_empty():
    w = ContactWindow("left", "object", 2, 5, 0.8, np.arange(16, dtype=float).reshape(4, 4))
    gone = _w("right", "body", 7, 9)
    track = _track("n" * 10, windows=[w, gone])
    t2 = track.take(np.array([0, 2, 4, 6]))
    assert len(t2.windows) == 1
    got = t2.windows[0]
    assert (got.start, got.end, got.hand) == (1, 2, "left")
    assert np.array_equal(got.obj_boxes, w.obj_boxes[[0, 2]])
    assert t2.kind.shape == (4, 2) and len(t2.raw) == 4


def test_mirror_swaps_sides_and_window_hands():
    track = _track("oooonn", "nnbbbb", windows=[_w("left", "object", 0, 3)])
    track = ContactTrack(**{**track.__dict__, "label": tuple(("a", "b") for _ in range(6))})
    m = track.mirror()
    assert np.array_equal(m.kind[:, 0], track.kind[:, 1])
    assert np.array_equal(m.kind[:, 1], track.kind[:, 0])
    assert m.windows[0].hand == "right" and m.mirrored and not track.mirrored
    assert m.label[0] == ("b", "a")
    assert m.mirror().windows[0].hand == "left" and not m.mirror().mirrored


def test_compare_counts_misses_false_contacts_and_timing():
    c = compare_windows(
        [_w("left", "object", 12, 38), _w("right", "body", 50, 60)],
        [_w("left", "object", 10, 40), _w("left", "object", 80, 90)],
        fps=30,
    )
    assert c.verified and (c.labels, c.rule) == (2, 2)
    assert (c.matched, c.missed, c.false_contacts, c.kind_mismatch) == (1, 1, 1, 0)
    assert np.isclose(c.start_error_s[0], 2 / 30) and np.isclose(c.end_error_s[0], -2 / 30)


def test_compare_flags_kind_mismatch_and_low_overlap():
    c = compare_windows(
        [_w("left", "body", 10, 40), _w("right", "object", 0, 10)],
        [_w("left", "object", 10, 40), _w("right", "object", 9, 40)],
        fps=30,
    )
    assert c.matched == 1 and c.kind_mismatch == 1 and c.missed == 1 and c.false_contacts == 1


def test_compare_without_labels_is_unverified():
    c = compare_windows([_w("left", "object", 0, 9)], None, 30)
    assert c.verified is False and (c.labels, c.rule, c.matched, c.missed) == (0, 0, 0, 0)
    assert c.false_contacts == 0 and c.start_error_s == []


def test_window_json_round_trip():
    boxes = np.array([[0.1, 0.2, 0.3, 0.4], [np.nan] * 4, [0.5, 0.5, 0.6, 0.7]])
    w = ContactWindow("right", "object", 4, 6, 0.7, boxes)
    d = json.loads(json.dumps(w.to_json()))
    assert d["obj_boxes"][1] is None
    w2 = ContactWindow.from_json(d)
    assert (w2.hand, w2.kind, w2.start, w2.end, w2.confidence) == ("right", "object", 4, 6, 0.7)
    assert np.array_equal(w2.obj_boxes, boxes, equal_nan=True)
    assert w2.to_json() == w.to_json()


def test_load_labels(tmp_path):
    assert load_labels(tmp_path / labels_filename("1")) is None
    p = tmp_path / labels_filename("1")
    p.write_text(
        json.dumps(
            {
                "clip": "1",
                "n_frames": 143,
                "fps": 29.97,
                "windows": [{"hand": "left", "kind": "object", "start": 10, "end": 40}],
            }
        )
    )
    (w,) = load_labels(p)
    assert (w.hand, w.kind, w.start, w.end, w.confidence) == ("left", "object", 10, 40, 1.0)
    assert w.obj_boxes.shape == (31, 4) and np.isnan(w.obj_boxes).all()
    assert labels_filename("1") == "1_contact_labels.json"
