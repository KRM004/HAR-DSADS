"""Contrats physiques et indépendance temporelle."""

import numpy as np
from numpy.testing import assert_allclose

from src.preprocessing import clean, jerk, magnitude, separate_gravity, subwindows


def test_norm_jerk_and_gravity():
    assert magnitude(np.array([3.0, 4.0, 0.0])) == 5
    ramp = (np.arange(125) / 25)[None, :, None]
    assert_allclose(jerk(ramp, 25), 1)
    assert_allclose(jerk(np.ones_like(ramp), 25), 0)
    gravity, body = separate_gravity(9.81 + np.sin(2 * np.pi * 5 * ramp), 25, 0.3, 3)
    assert_allclose(gravity + body, 9.81 + np.sin(2 * np.pi * 5 * ramp))
    assert np.std(body) > np.std(gravity)
    g, m = separate_gravity(np.full_like(ramp, 9.81), 25, 0.3, 3)
    assert_allclose(g, 9.81)
    assert_allclose(m, 0, atol=1e-10)


def test_clean_and_subwindows_are_local():
    data = np.array([[np.nan, 1, np.inf, 3, np.nan], [np.nan] * 5, [7] * 5], float)[
        ..., None
    ]
    fixed = clean(data)
    assert_allclose(fixed[:, :, 0], [[1, 1, 2, 3, 3], [0] * 5, [7] * 5])
    windows = subwindows(fixed, 3, 2)
    assert windows.shape == (3, 2, 3, 1)
    assert_allclose(windows[0, 1, :, 0], [2, 3, 3])
