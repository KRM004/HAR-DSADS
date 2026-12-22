"""Inférence indépendante à partir de fenêtres brutes .npz ou .npy."""

import argparse
import json
import logging
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score
from threadpoolctl import threadpool_limits

from src.utils import DEFAULT_CONFIG, load_config


def read_input(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    """Lit un tableau brut ou une archive contenant X et éventuellement y indexé à zéro."""
    if path.suffix == ".npy":
        return np.load(path, allow_pickle=False), None
    with np.load(path, allow_pickle=False) as data:
        return data["X"], data.get("y")


def main() -> None:
    """Recharge uniquement le modèle et ses métadonnées, puis décode les classes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--input", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    paths = load_config(args.config)["paths"]
    meta = json.loads(paths["metadata"].read_text(encoding="utf-8"))
    X, y = read_input(args.input or paths["samples"])
    if X.ndim == 2:
        X = X[None]
    model = joblib.load(paths["model"])
    with threadpool_limits(limits=1):
        predictions = model.predict(X)
    for i, label in enumerate(predictions, start=1):
        logging.info("%02d  a%02d  %s", i, label + 1, meta["classes"][label])
    if y is not None:
        logging.info(
            "Exactitude sur %d segments : %.2f %%",
            len(y),
            100 * accuracy_score(y, predictions),
        )


if __name__ == "__main__":
    main()
