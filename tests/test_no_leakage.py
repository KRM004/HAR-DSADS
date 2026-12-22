"""Vérifications adversariales des opérations apprises dans les plis."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from sklearn.model_selection import GroupKFold

from src.experiments import Scenario
from src.train import fit_train, outer_splits, run_fold
from src.utils import load_config


def sample():
    groups = np.repeat(np.arange(1, 9), 24)
    y = np.tile([0, 1, 2], len(groups) // 3)
    X = np.random.default_rng(5).normal(size=(len(y), 8))
    X[:, 2] += y
    return X, y, groups


def test_nested_subjects():
    _, _, groups = sample()
    folds = outer_splits(groups)
    assert len(folds) == 8
    for train, test in folds:
        assert not set(groups[train]) & set(groups[test])
        assert len(np.unique(groups[test])) == 1
        for a, b in GroupKFold(3).split(train, groups=groups[train]):
            assert not set(groups[train[a]]) & set(groups[train[b]])


def test_adversarial_test_windows():
    X, y, g = sample()
    cfg = load_config()
    cfg["validation"]["anova_budgets"] = [2, "all"]
    split = outer_splits(g)[-1]
    case = Scenario("knn", "benchmark", "knn", np.arange(X.shape[1]))
    first, model = run_fold(X, y, g, split, case, cfg)
    X[split[1]] += 10000
    y[split[1]] = (y[split[1]] + 1) % 3
    second, other = run_fold(X, y, g, split, case, cfg)
    assert first["details"] == second["details"]
    assert_allclose(
        model["scale"].mean_, X[split[0]][:, model["reduce"].get_support()].mean(0)
    )
    assert_allclose(model["scale"].mean_, other["scale"].mean_)
    assert_allclose(model.predict(X[split[0]]), other.predict(X[split[0]]))


@pytest.mark.parametrize(
    "method",
    ["anova", "variance", "mi", "rfe", "trees", "sequential", "l1", "pca", "lda"],
)
def test_fold_transforms(method):
    X, y, g = sample()
    train, test = outer_splits(g)[0]
    case = Scenario(method, "selection", "tree", np.arange(8), method, 2)
    cfg = load_config()
    model, _ = fit_train(X[train], y[train], g[train], case, cfg)
    assert model[:-1].transform(X[test]).shape == (len(test), 2)
    if method not in ("lda", "pca"):
        assert model["reduce"].get_support().sum() == 2
