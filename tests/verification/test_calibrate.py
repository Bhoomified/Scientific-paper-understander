import pytest

from papertrace.verification.calibrate import calibrate_threshold


def test_calibrate_threshold_hand_computed():
    t, b = calibrate_threshold([0, 0, 1, 1], [0.1, 0.3, 0.6, 0.8])
    assert b == pytest.approx(1.0) and 0.3 < t < 0.6
    assert t == pytest.approx(0.45)
    t, b = calibrate_threshold([0, 1, 0, 1], [0.2, 0.4, 0.6, 0.8])
    assert b == pytest.approx(0.75)
    with pytest.raises(ValueError):
        calibrate_threshold([], [])
