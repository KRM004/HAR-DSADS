"""Préparation des observations portables à partir des sorties d'entraînement."""
import base64
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from .data import CHANNELS, SEGMENT, verify
from .utils import Config, load_config


def index_archive(archive: ZipFile) -> dict[tuple[int, int, int], str]:
    """Associe les identifiants UCI aux entrées du ZIP sans décompression globale."""
    return {
        tuple(map(int, match.groups())): name
        for name in archive.namelist()
        if (match := SEGMENT.search(name))
    }


def encode_windows(model, windows: np.ndarray) -> list[dict]:
    """Encode les signaux et les probabilités, ou les classes si le modèle ne fournit aucun score."""
    with threadpool_limits(limits=1):
        if not hasattr(model, "predict_proba"):
            return [
                {"raw": base64.b64encode(window.astype("<f4").tobytes()).decode("ascii"),
                 "label": int(label)}
                for window, label in zip(windows, model.predict(windows), strict=True)
            ]
        probabilities = model.predict_proba(windows)
    return [
        {
            "raw": base64.b64encode(window.astype("<f4").tobytes()).decode("ascii"),
            "scores": scores.round(7).tolist(),
        }
        for window, scores in zip(windows, probabilities, strict=True)
    ]


def build(cfg: Config) -> Path:
    """Génère la vue statique des sujets au segment de démonstration et les scores LOSO."""
    paths, ds = cfg["paths"], cfg["dataset"]
    out = paths["artifacts"]
    meta = json.loads(paths["metadata"].read_text(encoding="utf-8"))
    verify(paths["archive"], meta["dataset_sha256"])
    segment = meta["demo_segment"]
    with ZipFile(paths["archive"]) as archive:
        index = index_archive(archive)
        rows = [
            np.loadtxt(archive.open(index[a, p, segment]), delimiter=",", dtype=np.float32)
            for a in range(1, len(meta["classes"]) + 1)
            for p in range(1, ds["subjects"] + 1)
        ]
    windows = np.stack(rows)
    if windows.shape[1:] != (meta["fs"] * meta["seconds"], len(CHANNELS)):
        raise ValueError("Dimensions des fenêtres incompatibles avec le modèle")
    with (out / "summary.csv").open(encoding="utf-8") as fp:
        summary = list(csv.DictReader(fp))
    folds = json.loads((out / "folds.json").read_text(encoding="utf-8"))
    payload = {
        "labels": meta["classes"], "model": meta["model"], "fs": meta["fs"],
        "seconds": meta["seconds"], "channels": meta["channels"], "imus": meta["imus"],
        "held": meta["test_subject"], "segment": segment, "segments": ds["segments"],
        "subjects": ds["subjects"], "summary": summary,
        "folds": {
            name: [{k: fold[k] for k in ("f1", "accuracy", "subject", "confusion")} for fold in runs]
            for name, runs in folds.items()
        },
        "samples": encode_windows(joblib.load(paths["model"]), windows),
    }
    target = paths["dashboard"]
    target.parent.mkdir(exist_ok=True, parents=True)
    content = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    target.write_text("const DATA = " + content + ";\n", encoding="utf-8")
    return target


if __name__ == "__main__":
    build(load_config())
