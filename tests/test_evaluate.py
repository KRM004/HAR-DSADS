"""Mesures vérifiées sur des partitions et des distributions connues."""

import numpy as np
from numpy.testing import assert_allclose
from sklearn.metrics import mutual_info_score

from src.evaluate import metrics, paired, redundancy, stability
from src.model import anova_score, mutual_information


def test_metrics_and_paired_ties():
    y = np.array([0, 0, 1, 1])
    result = metrics(y, np.array([0, 0, 0, 1]), 2)
    assert result["confusion"] == [[2, 0], [1, 1]]
    assert_allclose(result["per_class"], [0.8, 2 / 3])
    assert result["accuracy"] == result["balanced"] == 0.75
    results = {key: [result] * 8 for key in ("a", "b", "c")}
    stats = paired(results, list(results))
    assert stats["friedman_p"] == 1
    assert all(r["p_holm"] == 1 for r in stats["wilcoxon"])


def test_stability_and_redundancy():
    assert_allclose(stability([{"support": [0, 1]}, {"support": [1, 2]}]), 1 / 3)
    x = np.arange(10)
    corr, mean = redundancy(np.column_stack([x, -x, 0 * x]))
    assert_allclose(corr, [[1, -1, 0], [-1, 1, 0], [0, 0, 0]], atol=1e-12)
    assert_allclose(mean, 1 / 3)


def test_mutual_information_matches_sklearn():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(80, 4))
    X[:, 0] = 0
    labels = rng.integers(0, 3, len(X))
    scores = mutual_information(X, labels, 4)
    for col, score in zip(X.T, scores, strict=True):
        bins = np.quantile(col, [0.25, 0.5, 0.75])
        codes = np.digitize(col, bins, right=True)
        assert_allclose(score, mutual_info_score(labels, codes), atol=1e-12)
    scores = anova_score(X, labels)
    assert np.isfinite(scores).all() and scores.argmin() == 0
