"""
Guards the arms-only path: today's outputs must not change while the full-body mode is added.

The numpy-only keys are compared exactly and need no assets. The rest come from torch and the
licensed models, so they compare with a tight tolerance (BLAS order can differ across machines).
"""

import numpy as np
import pytest

from tests.arms_golden import GOLDEN, NUMPY_KEYS, REPO, compute_arms_outputs, compute_numpy_outputs
from tests.face_assets import HAVE_FACE_ASSETS
from tests.hand_assets import requires_mano, requires_smplx

needs_golden = pytest.mark.skipif(not GOLDEN.exists(), reason="golden fixture absent")


@needs_golden
def test_numpy_only_outputs_match_golden_exactly():
    golden = np.load(GOLDEN)
    current = compute_numpy_outputs()
    assert set(current) == set(NUMPY_KEYS)
    for key in NUMPY_KEYS:
        assert np.array_equal(current[key], golden[key], equal_nan=True), key


@needs_golden
@requires_smplx
@requires_mano
@pytest.mark.skipif(not HAVE_FACE_ASSETS, reason="face assets absent")
@pytest.mark.skipif(
    not (REPO / "data" / "test_output" / "01991_hands.npz").exists(), reason="pilot clip absent"
)
def test_arms_mode_outputs_match_golden():
    golden = np.load(GOLDEN)
    current = compute_arms_outputs()
    assert set(current) == set(golden.files)
    for key in golden.files:
        if key in NUMPY_KEYS or current[key].dtype == bool:
            assert np.array_equal(current[key], golden[key], equal_nan=True), key
        else:
            np.testing.assert_allclose(
                current[key], golden[key], rtol=0, atol=1e-9, equal_nan=True, err_msg=key
            )
