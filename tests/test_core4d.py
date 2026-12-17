"""CORE4D helpers on synthetic data (no CORE4D files needed)."""

import numpy as np
import pytest

from kinetic_augment.augmentations import core4d


def _camera():
    K = np.array([[900.0, 0, 960], [0, 900.0, 540], [0, 0, 1]])
    R = np.array([[0, -1.0, 0], [0, 0, -1.0], [1.0, 0, 0]])
    cam_to_world = np.eye(4)
    cam_to_world[:3, :3] = R
    cam_to_world[:3, 3] = [-2.0, 0.3, 1.2]
    return K, np.linalg.inv(cam_to_world), cam_to_world


def test_projection_round_trip():
    K, w2c, c2w = _camera()
    rng = np.random.default_rng(0)
    cam_pts = np.column_stack(
        [rng.uniform(-1, 1, 20), rng.uniform(-1, 1, 20), rng.uniform(2, 3, 20)]
    )
    world = cam_pts @ c2w[:3, :3].T + c2w[:3, 3]
    uv, z = core4d.project(world, K, w2c)
    np.testing.assert_allclose(z, cam_pts[:, 2], atol=1e-9)
    back = np.column_stack([(uv - K[:2, 2]) / K[0, 0] * z[:, None], z])
    np.testing.assert_allclose(back, cam_pts, atol=1e-9)
    np.testing.assert_allclose(core4d.to_camera(world, w2c), cam_pts, atol=1e-9)


def test_pa_mpjpe_recovers_similarity_and_root_relative_ignores_translation():
    rng = np.random.default_rng(1)
    gt = rng.normal(size=(3, 22, 3))
    th = 0.7
    R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1.0]])
    pred = 1.3 * gt @ R.T + np.array([0.4, -0.2, 1.0])
    assert core4d.pa_mpjpe(pred, gt).max() < 1e-6
    assert core4d.mpjpe_root_relative(pred, gt).max() > 10.0  # rotation and scale remain
    shifted = gt + np.array([5.0, 1.0, -2.0])
    assert core4d.mpjpe_root_relative(shifted, gt).max() < 1e-6
    bad = gt.copy()
    bad[1, 0, 0] = np.nan
    assert (
        np.isnan(core4d.pa_mpjpe(bad, gt)[1]).all()
        and np.isfinite(core4d.pa_mpjpe(bad, gt)[0]).all()
    )


def test_contact_distance_known_geometry_and_densify():
    verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
    faces = np.array([[0, 1, 2]])
    pts = core4d.densify_surface(verts, faces, spacing=0.01)
    assert len(pts) > 3000
    from scipy.spatial import cKDTree

    tree = cKDTree(pts)
    assert tree.query(np.array([[0.4, 0.4, 0.0]]))[0][0] < 0.01  # face interior is covered
    hand = np.array([[0.3, 0.3, 0.05], [5.0, 5.0, 5.0]])
    assert core4d.contact_distance(hand, pts) == pytest.approx(0.05, abs=0.01)
    stack = np.stack([hand, hand + [0, 0, 1.0]])
    got = core4d.contact_distance(stack, tree)
    assert got.shape == (2,) and got[0] < got[1]
    c = core4d.gt_contact(np.array([0.01, 0.02, 0.03, np.nan]), 0.02)
    assert c.tolist() == [True, False, False, False]
    assert core4d.gt_contact(np.array([0.04]), 0.05).tolist() == [True]


def test_hand_vertex_ids_rule():
    w = np.zeros((6, 55))
    for v, j in enumerate([20, 25, 39, 21, 54, 15]):
        w[v, j] = 1.0
    w[2, 39], w[2, 3] = 0.4, 0.6  # largest weight is not a finger: excluded
    ids = core4d.hand_vertex_ids(w)
    assert ids["left"].tolist() == [0, 1] and ids["right"].tolist() == [3, 4]


def test_crop_constant_size_inside_frame():
    T, shape = 60, (1080, 1920)
    t = np.arange(T)
    centres = np.stack(
        [100 + 25 * t, 540 + 200 * np.sin(t / 5.0)], axis=1
    )  # runs off the right edge
    centres[10] = np.nan
    sizes = 300 + 50 * np.sin(t / 7.0)
    boxes = core4d.crop_track(centres, sizes, shape)
    side = boxes[:, 2] - boxes[:, 0]
    assert (side == side[0]).all() and (boxes[:, 3] - boxes[:, 1] == side[0]).all()
    assert boxes[:, 0].min() >= 0 and boxes[:, 1].min() >= 0
    assert boxes[:, 2].max() <= 1920 and boxes[:, 3].max() <= 1080
    assert side[0] == round(np.percentile(sizes, 95) * 1.25)
    huge = core4d.crop_track(centres, sizes * 10, shape)
    assert huge[0, 2] - huge[0, 0] == 1080


def test_crop_to_full_mapping_round_trip():
    box = np.array([400, 100, 900, 600])
    pts = np.array([[10.0, 20.0], [511.0, 0.0]])
    full = core4d.crop_to_full(pts, box, 512)
    np.testing.assert_allclose(core4d.full_to_crop(full, box, 512), pts, atol=1e-9)
    np.testing.assert_allclose(core4d.crop_to_full(np.array([0.0, 0.0]), box, 512), [400, 100])
    norm = np.array([[0.25, 0.5], [1.0, 0.0]])
    f = core4d.crop_norm_to_full_norm(norm, box, (1080, 1920))
    assert f[0, 0] == pytest.approx((400 + 125) / 1920) and f[0, 1] == pytest.approx(350 / 1080)
    np.testing.assert_allclose(core4d.full_norm_to_crop_norm(f, box, (1080, 1920)), norm, atol=1e-9)


def test_obj_loader_extents_and_mask_box(tmp_path):
    p = tmp_path / "box001_m.obj"
    p.write_text("v 0 0 0\nv 2 0 0\nv 2 1 0\nv 0 1 0\nf 1/1/1 2/2/2 3/3/3 4/4/4\n")
    v, f = core4d.load_obj(p)
    assert v.shape == (4, 3) and f.tolist() == [[0, 1, 2], [0, 2, 3]]
    c, dims = core4d.oriented_box_extents(v)
    assert c.tolist() == [1.0, 0.5, 0.0] and dims.tolist() == [2.0, 1.0, 0.0]
    m = np.zeros((100, 200), np.uint8)
    m[10:30, 50:80] = 3
    np.testing.assert_allclose(core4d.mask_box_norm(m, 3), [0.25, 0.1, 0.4, 0.3])
    assert core4d.mask_box_norm(m, 2) is None
    assert core4d.object_mesh_path("/r", "Box001").as_posix() == "/r/object_models/box/box001_m.obj"


def _load_build_gt():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "core4d" / "build_gt.py"
    spec = importlib.util.spec_from_file_location("core4d_build_gt", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_build_gt_skips_sequences_without_masks(tmp_path):
    b = _load_build_gt()
    seg = tmp_path / "human_object_segmentations" / "20230101"
    (seg / "001").mkdir(parents=True)
    (seg / "002").mkdir(parents=True)
    for c in range(1, 5):
        (seg / "001" / f"camera{c}_mask.npz").write_bytes(b"x")
    (seg / "002" / "camera1_mask.npz").write_bytes(b"x")  # incomplete
    usable, skipped = b.split_by_masks(tmp_path, ["20230101/001", "20230101/002", "20230101/003"])
    assert usable == ["20230101/001"] and skipped == ["20230101/002", "20230101/003"]
    assert b.missing_masks(tmp_path, "20230101/002") == [2, 3, 4]
    assert b.pick_views([]) == []


def test_joint_box_track_and_crop_out_size():
    uv = np.full((3, 4, 2), np.nan)
    uv[0] = [[100, 200], [300, 260], [200, 400], [np.nan, np.nan]]
    uv[1] = [[0, 0], [10, 20], [5, 5], [2, 2]]
    centres, sizes = core4d.joint_box_track(uv)
    np.testing.assert_allclose(centres[0], [200, 300])
    assert sizes[0] == pytest.approx(200.0)  # longer side: height 200 vs width 200
    np.testing.assert_allclose(sizes[1], 20.0)
    assert np.isnan(centres[2]).all() and np.isnan(sizes[2])
    assert core4d.crop_out_size(300) == 512
    assert core4d.crop_out_size(713) == 712  # even (libx264)
    assert core4d.crop_out_size(2000) == 1080


def test_wrong_person_flags():
    own = np.zeros((3, 2, 2))
    other = np.full((3, 2, 2), 100.0)
    pose = np.array([[[1.0, 0], [0, 1.0]], [[99.0, 100], [100, 99.0]], [[np.nan, np.nan]] * 2])
    flag, d_own, d_other = core4d.wrong_person_flags(pose, own, other)
    assert flag.tolist() == [False, True, False]
    assert np.isnan(d_own[2]) and np.isnan(d_other[2])
    assert d_own[0] == pytest.approx(1.0)
    # a missing landmark is ignored, not counted as far away
    pose[0, 1] = np.nan
    assert core4d.wrong_person_flags(pose, own, other)[1][0] == pytest.approx(1.0)


def test_map_landmarks_to_full_scales_xy_and_z():
    boxes = np.array([[480, 0, 1080, 600], [0, 480, 600, 1080]])
    lm = np.zeros((2, 2, 3))
    lm[:, 0] = [0.5, 0.5, 0.1]
    lm[:, 1] = [1.0, 0.0, np.nan]
    out = core4d.map_landmarks_to_full(lm, boxes, (1080, 1920))
    np.testing.assert_allclose(out[0, 0, :2], [(480 + 300) / 1920, 300 / 1080])
    np.testing.assert_allclose(out[1, 0, :2], [300 / 1920, (480 + 300) / 1080])
    assert out[0, 0, 2] == pytest.approx(0.1 * 600 / 1920)
    assert np.isnan(out[0, 1, 2])
    np.testing.assert_allclose(out[0, 1, :2], [1080 / 1920, 0.0])
    assert core4d.MP_TO_SMPLX[15] == 20 and set(core4d.CHECK_MP) <= set(core4d.MP_TO_SMPLX)


def _load_body_fit():
    import importlib.util
    from pathlib import Path

    pytest.importorskip("torch")
    path = Path(__file__).resolve().parents[1] / "scripts" / "core4d" / "body_fit.py"
    spec = importlib.util.spec_from_file_location("core4d_body_fit", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_body_fit_metric_helpers():
    b = _load_body_fit()
    T = 12
    t = np.arange(T, dtype=float)
    # mp_joints puts MediaPipe landmarks into SMPL-X slots and leaves the rest NaN
    world = np.zeros((T, 33, 3))
    world[:, 15] = [1.0, 2.0, 3.0]
    mpj = b.mp_joints(world)
    np.testing.assert_allclose(mpj[:, 20], np.tile([1.0, 2.0, 3.0], (T, 1)))
    assert np.isnan(mpj[:, 0]).all() and mpj.shape == (T, 22, 3)
    # acceleration error: GT is static, the fit shakes by 1 mm at 15 fps on one joint
    gt = np.zeros((T, 22, 3))
    pred = gt.copy()
    pred[:, 5, 0] = 0.001 * (-1.0) ** t
    ok = np.ones(T, bool)
    acc = b.acceleration_error(pred, gt, 15.0, ok)
    assert acc.shape == ((T - 2) * 22,)
    assert acc.max() == pytest.approx(0.004 * 15.0**2)  # |x[t+1] - 2 x[t] + x[t-1]| = 4 mm
    ok[5] = False  # a gap removes the three triples that include it
    assert len(b.acceleration_error(pred, gt, 15.0, ok)) == (T - 2 - 3) * 22
    # skate: a foot sliding 2 mm per frame along x on the floor, plus a vertical move that the
    # plane projection must ignore; stance only on frames 2..9
    up = np.array([0.0, -1.0, 0.0])
    foot = np.zeros((T, 2, 3))
    foot[:, 0, 0] = 0.002 * t
    foot[:, 0, 1] = 0.01 * t
    stance = np.zeros((T, 2), bool)
    stance[2:10, 0] = True
    steps = b.skate_steps(foot, stance, up)
    assert len(steps) == 7 and steps == pytest.approx(2.0)
    # GT stance: still frames in a run of 5 or more, outside scored frames not counted
    gfeet = np.zeros((T, 2, 3))
    gfeet[:, 1, 0] = 0.1 * t  # fast
    scored = np.ones(T, bool)
    scored[:3] = False
    st = b.gt_stance(gfeet, 15.0, scored)
    assert st[:, 0].tolist() == [False] * 3 + [True] * (T - 3) and not st[:, 1].any()


def test_rotation_aligned_mpjpe_removes_rotation_only():
    rng = np.random.default_rng(1)
    gt = rng.normal(size=(3, 8, 3)) * 0.3
    gt[:, 1] = [0.1, 0, 0]
    gt[:, 2] = [-0.1, 0, 0]
    ang = np.radians(30.0)
    rot = np.array([[np.cos(ang), 0, np.sin(ang)], [0, 1, 0], [-np.sin(ang), 0, np.cos(ang)]])
    pred = gt @ rot.T + np.array([1.0, 2.0, 3.0])  # rotated about the origin, then shifted
    # the shift is removed by the mid-hip subtraction; the rotation by the alignment
    err, angle = core4d.rotation_aligned_mpjpe(pred, gt)
    assert err.max() < 1e-6
    np.testing.assert_allclose(angle, 30.0, atol=1e-6)
    # scale is not removed (unlike PA)
    err_s, _ = core4d.rotation_aligned_mpjpe(pred * 1.1, gt)
    assert err_s.min() > 1.0 and core4d.pa_mpjpe(pred * 1.1, gt).max() < 1e-6
    bad = pred.copy()
    bad[1, 4] = np.nan
    e2, a2 = core4d.rotation_aligned_mpjpe(bad, gt)
    assert np.isnan(e2[1]).all() and np.isnan(a2[1]) and np.isfinite(e2[0]).all()


def test_union_box_and_mask_helpers():
    assert core4d.union_box([[np.nan] * 4, [np.nan] * 4]) is None
    np.testing.assert_allclose(
        core4d.union_box([[0, 1, 2, 3], [np.nan] * 4, [1, 0, 4, 2]]), [0, 0, 4, 3]
    )
    a = np.zeros((4, 4), bool)
    b = np.zeros((4, 4), bool)
    a[:2, :2] = True
    b[:2, 1:3] = True
    assert core4d.mask_iou(a, b) == pytest.approx(2 / 6)
    assert core4d.mask_iou(np.zeros((2, 2), bool), np.zeros((2, 2), bool)) == 0.0
    assert core4d.mask_body_fraction(a, b) == pytest.approx(0.5)
    assert core4d.mask_body_fraction(np.zeros((2, 2), bool), b[:2, :2]) is None


def test_correlations():
    x = np.arange(10.0)
    assert core4d.pearson(x, 2 * x + 1) == pytest.approx(1.0)
    assert core4d.pearson(x, x**3) < 1.0 and core4d.spearman(x, x**3) == pytest.approx(1.0)
    assert core4d.pearson(x, np.ones(10)) is None
    assert core4d.pearson(x[:2], x[:2]) is None
    y = x.copy()
    y[3] = np.nan  # non-finite pairs are dropped
    assert core4d.pearson(x, y) == pytest.approx(1.0)
    ties = core4d.spearman([1, 1, 2, 3], [1, 1, 2, 3])
    assert ties == pytest.approx(1.0)


def test_localisation_summary_and_verdict():
    iou = np.array([0.8, 0.6, np.nan, 0.2, np.nan, 0.9])
    out = np.array([True, True, False, True, True, True])
    vis = np.array([True, True, True, True, False, False])
    s = core4d.localisation_summary(iou, out, vis)
    assert s["visible_frames"] == 4 and s["invisible_frames"] == 2
    assert s["recall"] == pytest.approx(3 / 4)
    assert s["false_output_rate"] == pytest.approx(1.0) and s["false_output_frames"] == 2
    assert s["median_iou"] == pytest.approx(0.6) and s["frac_iou_ge_05"] == pytest.approx(2 / 3)
    assert s["median_iou_all"] == pytest.approx(0.4)  # 0.8, 0.6, 0 (missing), 0.2
    assert s["frac_iou_ge_05_all"] == pytest.approx(0.5)
    empty = core4d.localisation_summary([np.nan], [False], [False])
    assert empty["recall"] is None and empty["median_iou"] is None
    assert core4d.object_verdict(0.5, 0.6) == "works"
    assert core4d.object_verdict(0.49, 0.9) == "needs owner review"
    assert core4d.object_verdict(0.29, 0.9) == "fails"
    assert core4d.object_verdict(0.8, 0.29) == "fails"
    assert core4d.object_verdict(None, 0.0) == "fails"
    assert core4d.object_verdict(None, 0.5) == "needs owner review"


def _object_scores():
    import sys
    from pathlib import Path

    pytest.importorskip("cv2")
    root = Path(__file__).resolve().parents[1] / "scripts"
    for sub in ("core4d", "adl_objects"):
        sys.path.insert(0, str(root / sub))
    return pytest.importorskip("object_scores")


def test_contact_frame_sets_split_pooled_scores():
    osc = _object_scores()
    # frames 0-2 in contact, 3-5 not; the method locates well only in contact
    rows = {
        "k": np.arange(6),
        "visible": np.ones(6, bool),
        "flagged": np.zeros(6, bool),
        "contact": np.array([True, True, True, False, False, False]),
    }
    per = {
        m: {"iou": np.array([0.9, 0.8, 0.7, 0.0, 0.1, 0.0]), "out": np.ones(6, bool)}
        for m in osc.METHODS
    }
    res = {"rows": rows, "per": per}
    results = {"v": res}
    assert osc.frame_set_mask(rows, "all").all()
    assert osc.frame_set_mask(rows, "contact").sum() == 3
    assert (osc.frame_set_mask(rows, "no_contact") == ~rows["contact"]).all()
    allf = osc.pool(results, "O3", fs="all")
    con = osc.pool(results, "O3", fs="contact")
    non = osc.pool(results, "O3", fs="no_contact")
    assert allf["frames"] == 6 and con["frames"] == 3 and non["frames"] == 3
    assert con["median_iou"] == pytest.approx(0.8) and con["verdict"] == "works"
    assert non["median_iou"] == pytest.approx(0.0) and non["verdict"] == "fails"
    # default argument keeps the all-frame numbers
    assert osc.pool(results, "O3") == allf
    assert osc.method_summary(res, "O3", fs="contact")["median_iou"] == pytest.approx(0.8)


def test_rankable_views_needs_min_visible_frames():
    osc = _object_scores()

    def res(n):
        return {"rows": {"visible": np.array([True] * n + [False] * 5)}}

    results = {"a": res(3), "b": res(osc.MIN_VISIBLE_FRAMES), "c": res(40)}
    assert osc.rankable_views(results, results) == ["b", "c"]


# --------------------------------------------------------------------------------------------
# Task 4 helpers (core4d_depth)
# --------------------------------------------------------------------------------------------
from kinetic_augment.augmentations import core4d_depth as cd  # noqa: E402


def test_zbuffer_pinhole_nearest_wins():
    K = np.array([[400.0, 0, 480], [0, 400.0, 270], [0, 0, 1]])  # full res 960x540
    far = np.array([[-0.5, -0.5, 4.0], [0.5, -0.5, 4.0], [0.0, 0.5, 4.0]])
    near = np.array([[-0.1, -0.1, 2.0], [0.1, -0.1, 2.0], [0.0, 0.1, 2.0]])
    verts = np.concatenate([far, near])
    faces = np.array([[0, 1, 2], [3, 4, 5]])
    zb = cd.zbuffer_pinhole(verts, faces, K, (270, 480), 0.5)
    assert zb[135, 240] == pytest.approx(2.0)  # near triangle covers the centre
    assert zb[135, 240 - 9] == pytest.approx(4.0)  # only the far one out there
    assert zb[5, 5] > 1e8


def test_metric_inverse_fit_recovers_params():
    rng = np.random.default_rng(1)
    z = rng.uniform(2.0, 4.0, 500)
    inv = (1.0 / z - 0.05) / 3.0  # 1/z = 3 inv + 0.05
    a, b = cd.fit_metric_inverse(inv, z)
    assert (a, b) == pytest.approx((3.0, 0.05), abs=1e-6)
    np.testing.assert_allclose(cd.predict_metric(inv, a, b), z, rtol=1e-6)
    assert np.isnan(cd.predict_metric(np.array([-10.0]), a, b)).all()


def test_alignment_scores_gain():
    z = np.linspace(2.0, 3.0, 200)
    perfect = cd.alignment_scores(z, z)
    assert perfect["rel"] == pytest.approx(0.0) and perfect["gain"] == pytest.approx(1.0)
    const = cd.alignment_scores(z, np.full_like(z, np.median(z)))
    assert const["gain"] == pytest.approx(0.0)
    assert const["span_mm"] == pytest.approx(900.0, rel=0.01)


def test_centre_errors_absolute_and_root_relative():
    gt = np.array([[0.0, 0, 3.0], [0, 0, 3.0]])
    pred = gt + [0.0, 0.0, 0.1]
    a, r = cd.centre_errors(pred, gt, pred - [1, 0, 0], gt)  # fit root is 1 m away from GT root
    np.testing.assert_allclose(a, 100.0)
    np.testing.assert_allclose(r, 1000.0)  # the root offset, z error cancels in the root-relative
    a2, r2 = cd.centre_errors(pred + [5, 5, 5], gt, pred + [5, 5, 5], gt)
    np.testing.assert_allclose(r2, 0.0)  # a rigid offset of the whole fit cancels
    assert np.isnan(cd.centre_errors(pred, gt)[1]).all()


def test_size_error_sorted_and_nan():
    ext = np.array([0.6, 0.8, 0.5])
    half = np.array([[0.4, 0.25, 0.3], [np.nan] * 3])  # dims 0.8 0.5 0.6 in another order
    err = cd.size_error(half, ext)
    assert err[0] == pytest.approx(0.0) and np.isnan(err[1])
    assert cd.size_error(np.array([[0.2, 0.2, 0.2]]), ext)[0] == pytest.approx(
        (0.1 / 0.5 + 0.2 / 0.6 + 0.4 / 0.8) / 3
    )


def test_relative_pose_rigid_has_no_drift():
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(2)
    n = 30
    wr = Rotation.from_rotvec(rng.normal(size=(n, 3))).as_matrix()
    wp = rng.normal(size=(n, 3))
    off = np.array([0.1, -0.2, 0.3])
    r_rel = Rotation.from_rotvec([0.3, 0.1, -0.2]).as_matrix()
    oc = np.einsum("nij,j->ni", wr, off) + wp  # object rigidly attached to the wrist
    orot = wr @ r_rel
    tr, ro = cd.relative_pose(oc, orot, wp, wr)
    d = cd.drift(tr, ro)
    assert d["trans_std_mm"] < 1e-6 and d["rot_std_deg"] < 1e-4 and d["n"] == n
    oc2 = oc + rng.normal(scale=0.05, size=oc.shape)  # a loose object drifts
    d2 = cd.drift(*cd.relative_pose(oc2, orot, wp, wr))
    assert d2["trans_std_mm"] > 50
    assert cd.drift(tr, ro, select=np.arange(n) < 3) is None
    tr_nan = tr.copy()
    tr_nan[0] = np.nan
    assert cd.drift(tr_nan, ro)["n"] == n - 1


def test_verdict_3d_rules():
    assert cd.verdict_3d(100.0, 0.2) == "works"
    assert cd.verdict_3d(100.0, 0.5) == "needs owner review"
    assert cd.verdict_3d(200.0, 0.1) == "needs owner review"
    assert cd.verdict_3d(350.0, 0.1) == "fails"
    assert cd.verdict_3d(float("nan"), 0.1) == "needs owner review"


def test_error_components_split_lateral_and_signed_z():
    gt = np.array([[0.0, 0.0, 3.0], [1.0, 1.0, 3.0]])
    pred = gt + np.array([[0.3, 0.4, -0.5], [0.0, 0.0, 0.2]])
    c = cd.error_components(pred, gt)
    assert np.allclose(c["lateral_abs"], [500.0, 0.0])
    assert np.allclose(c["z_abs"], [-500.0, 200.0])
    assert np.isnan(c["z_rel"]).all()
    # a common root offset on the prediction cancels in the root-relative components
    c2 = cd.error_components(pred + [2, 2, 2], gt, pred_root=[2, 2, 2], gt_root=[0, 0, 0])
    assert np.allclose(c2["lateral_rel"], c["lateral_abs"])
    assert np.allclose(c2["z_rel"], c["z_abs"])
    assert np.allclose(c2["z_abs"], c["z_abs"] + 2000.0)
    # consistency with centre_errors
    ab, _ = cd.centre_errors(pred, gt)
    assert np.allclose(np.hypot(c["lateral_abs"], c["z_abs"]), ab)
