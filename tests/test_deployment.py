"""Test d'intégration hors ligne sur fenêtres synthétiques."""

from itertools import product

import joblib
import numpy as np

from src.features import extract
from src.train import evaluate_loso, save_deployment
from src.utils import initialize, load_config


def test_raw_roundtrip(tmp_path):
    cfg = load_config()
    cfg["paths"] = {k: tmp_path / v.name for k, v in cfg["paths"].items()}
    cfg["models"] = {"tree": cfg["models"]["tree"]}
    cfg["experiments"].update(
        reference="tree", families=[], selection={}, reduction={}, placements=[5]
    )
    cfg["validation"]["anova_budgets"] = [10]
    cfg["features"].update(signals=["raw"], temporal=["std"], frequency=[])
    initialize(cfg)
    ids = np.array(list(product(range(1, 20), range(1, 9), [60])))
    raw = np.random.default_rng(5).normal(size=(len(ids), 125, 45)).astype(np.float32)
    X, cat = extract(raw, 25, cfg["preprocessing"], cfg["features"])
    _, results, model = evaluate_loso(X, ids, cat, cfg)
    save_deployment(model, results, raw, ids, cfg, {}, "synthetic")
    reloaded = joblib.load(cfg["paths"]["model"])
    with np.load(cfg["paths"]["samples"]) as examples:
        assert np.all(examples["ids"][:, 1] == 8)
        assert 8 not in results["nested"][-1]["train_subjects"]
        np.testing.assert_array_equal(
            reloaded.predict(examples["X"]), model.predict(X[ids[:, 1] == 8])
        )
