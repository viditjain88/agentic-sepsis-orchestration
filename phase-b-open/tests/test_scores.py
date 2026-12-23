import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from features import aggregate, news2_approx, qsofa_approx, sirs  # noqa: E402


def test_sirs():
    assert sirs(38.5, 100, 24, 13) == 4
    assert sirs(37.0, 80, 16, 8) == 0
    assert sirs(np.nan, np.nan, np.nan, np.nan) == 0
    assert sirs(35.5, 80, 16, 3.5) == 2


def test_qsofa_approx_max2():
    assert qsofa_approx(24, 95) == 2
    assert qsofa_approx(18, 120) == 0


def test_news2_approx():
    assert news2_approx(16, 98, False, 120, 70, 37.0) == 0
    assert news2_approx(26, 90, True, 95, 120, 38.5) == 3 + 3 + 2 + 2 + 2 + 1
    assert news2_approx(np.nan, np.nan, False, np.nan, np.nan, np.nan) == 0


def test_aggregate():
    last, mean, lo, hi, slope, frac = aggregate(
        np.array([1.0, np.nan, 3.0, 5.0]))
    assert (last, lo, hi) == (5.0, 1.0, 5.0)
    assert abs(mean - 3.0) < 1e-9 and abs(frac - 0.75) < 1e-9
    assert slope > 0
    assert aggregate(np.array([np.nan, np.nan]))[-1] == 0.0
