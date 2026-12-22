"""Signaux de référence indépendants des données UCI."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from src.features import WindowFeatures, correlations, extract, spectral, temporal
from src.utils import load_config


@pytest.mark.parametrize("n", [125, 100])
def test_sine_parseval(n):
    X = (2 * np.sin(2 * np.pi * 2 * np.arange(n) / 25))[None, :, None]
    F = spectral(X, 25, ["dominant", "bands", "entropy"], [[0, 1], [1, 3], [3, 12.5]])
    assert_allclose(F["dominant"], 2)
    assert_allclose(F["band_1_3"], 2)
    assert_allclose(F["entropy"], 0, atol=1e-12)
    T = temporal(X, ["mean", "energy", "std"])
    assert_allclose(T["mean"], 0, atol=1e-12)
    assert_allclose(T["std"], np.sqrt(2))
    assert_allclose(T["energy"], 2)


def test_white_noise_and_constant():
    X = np.random.default_rng(39).normal(size=(256, 125, 1))
    F = spectral(X, 25, ["entropy", "bands"], [[0, 12.5]])
    assert F["entropy"].mean() > 0.85
    assert abs(F["band_0_12.5"].mean() - 1) < 0.04
    assert_allclose(F["band_0_12.5"], X.var(1))
    assert abs(temporal(X, ["zcr"])["zcr"].mean() - 0.5) < 0.01
    flat = np.full_like(X, 3.14)
    F = spectral(flat, 25, ["dominant", "entropy", "bands"], [[0, 12.5]])
    assert_allclose(list(F.values()), 0)
    assert_allclose(correlations(np.ones((1, 125, 1, 3))), 0)


def test_vectorization_and_catalog():
    cfg = load_config()
    pre = dict(cfg["preprocessing"], subwindow=50, stride=25)
    ft = cfg["features"]
    X = np.random.default_rng(42).normal(size=(4, 125, 45))
    X[1] = 0
    X[2, 0, 1] = np.nan
    X[3, :, 0] = np.inf
    batch, catalog = extract(X, 25, pre, ft)
    assert np.isfinite(batch).all()
    assert batch.shape == (4, len({f["name"] for f in catalog}))
    np.testing.assert_allclose(
        batch, np.vstack([extract(x[None], 25, pre, ft)[0] for x in X])
    )
    ra = WindowFeatures(25, 5, pre, ft, ("RA",)).transform(X[:, :, 9:18])
    assert_allclose(ra, batch[:, [f["imu"] == "RA" for f in catalog]])
    with pytest.raises(ValueError):
        WindowFeatures(25, 5, pre, ft).transform(X[:, :124])
