"""Contrats entre les sorties Python et les vues KinéLab."""
import base64
import json

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from src.dashboard import encode_windows
from src.utils import load_config


def test_portable_data_matches_demo_and_loso():
    paths = load_config()["paths"]
    source = paths["dashboard"].read_text(encoding="utf-8")
    data = json.loads(source.removeprefix("const DATA = ").strip().removesuffix(";"))
    assert len(data["samples"]) == data["subjects"] * len(data["labels"])
    with np.load(paths["samples"]) as demo:
        for window, (activity, person, segment) in zip(demo["X"], demo["ids"], strict=True):
            assert person == data["held"] and segment == data["segment"]
            item = data["samples"][(activity - 1) * data["subjects"] + person - 1]
            signal = np.frombuffer(base64.b64decode(item["raw"]), dtype="<f4")
            np.testing.assert_array_equal(signal.reshape(window.shape), window)
            if "scores" in item:
                assert np.isclose(sum(item["scores"]), 1)
    for scenario in data["summary"]:
        folds = data["folds"][scenario["name"]]
        assert len(folds) == data["subjects"]
        assert np.isclose(np.mean([f["f1"] for f in folds]), float(scenario["f1"]))
        assert sum(np.sum(f["confusion"]) for f in folds) == 9120


def test_encoding_matches_classifier():
    X = np.array([[0., 1.], [3., 2.]], dtype=np.float32)
    model = DecisionTreeClassifier(random_state=1).fit(X, [0, 1])
    encoded = encode_windows(model, X)
    assert [row["scores"] for row in encoded] == [[1., 0.], [0., 1.]]
