"""Lecture stricte de l'archive UCI 256, sans extraction sur disque."""

import hashlib
import logging
import re
import shutil
from itertools import product
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

from .utils import Config, table, write_json

IMUS = ("T", "RA", "LA", "RL", "LL")
SENSORS = ("acc", "gyro", "mag")
AXES = ("x", "y", "z")
CHANNELS = tuple("_".join(parts) for parts in product(IMUS, SENSORS, AXES))
SEGMENT = re.compile(r"(?:^|/)a(\d{2})/p(\d+)/s(\d{2})\.txt$")


def verify(path: Path, expected: str | None) -> str:
    """Calcule le SHA-256 du fichier et refuse un contenu différent de la référence."""
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if expected and digest.lower() != expected.lower():
        raise ValueError(f"SHA-256 incorrect pour {path} ({digest})")
    return digest


def acquire(cfg: Config) -> tuple[Path, str]:
    """Renvoie le chemin et l'empreinte du ZIP local, téléchargé au besoin."""
    archive, ds = cfg["paths"]["archive"], cfg["dataset"]
    if not archive.exists():
        archive.parent.mkdir(exist_ok=True, parents=True)
        tmp = archive.with_suffix(".part")
        logging.info("Téléchargement depuis %s", ds["url"])
        with (
            urlopen(ds["url"], timeout=ds["timeout"]) as response,
            tmp.open("wb") as out,
        ):
            shutil.copyfileobj(response, out)
        verify(tmp, ds["sha256"])
        tmp.replace(archive)
    return archive, verify(archive, ds["sha256"])


def read_segments(archive: Path, ds: dict) -> tuple[np.ndarray, np.ndarray]:
    """Lit les fichiers du ZIP en ordre (activité, sujet, segment).

    Renvoie le tenseur float32 N × T × 45 et les identifiants entiers N × 3
    dans la numérotation UCI. Chaque fichier doit exister exactement une fois.
    """
    expected = set(
        product(
            range(1, len(ds["activities"]) + 1),
            range(1, ds["subjects"] + 1),
            range(1, ds["segments"] + 1),
        )
    )
    with ZipFile(archive) as z:
        files = {}
        for entry in z.infolist():
            match = SEGMENT.search(entry.filename)
            if match:
                key = tuple(map(int, match.groups()))
                if key in files:
                    raise ValueError(f"Doublon {key}")
                files[key] = entry
        if files.keys() != expected:
            raise ValueError(
                f"Segments manquants {len(expected - files.keys())}, inattendus {len(files.keys() - expected)}"
            )
        ids = sorted(files)
        shape = (ds["seconds"] * ds["fs"], len(CHANNELS))
        X = np.empty((len(ids), *shape), dtype=np.float32)
        # Une opération d'E/S par fichier, sans parsing numérique en Python.
        for i, key in enumerate(ids):
            with z.open(files[key]) as stream:
                window = np.loadtxt(stream, delimiter=",", dtype=np.float32)
            if window.shape != shape:
                raise ValueError(
                    f"{files[key].filename} de forme {window.shape}, attendu {shape}"
                )
            X[i] = window
    return X, np.asarray(ids, dtype=int)


def audit(X: np.ndarray, ids: np.ndarray, out: Path, digest: str) -> dict:
    """Journalise dimensions, effectifs croisés et anomalies par fenêtre et canal."""
    if X.ndim != 3 or X.shape[2] != len(CHANNELS) or ids.shape != (len(X), 3):
        raise ValueError("Tenseur ou index incohérent")
    a, p, _ = ids.T
    counts = np.zeros((a.max(), p.max()), dtype=int)
    np.add.at(counts, (a - 1, p - 1), 1)
    report = dict(
        sha256=digest,
        shape=list(X.shape),
        channels=CHANNELS,
        per_activity=counts.sum(1).tolist(),
        per_subject=counts.sum(0).tolist(),
        activity_subject=counts.tolist(),
    )
    anomalies = []
    for label, values in (
        ("nan", np.isnan(X).sum(1)),
        ("inf", np.isinf(X).sum(1)),
        ("constant", ((X.max(1) == X.min(1)) & np.isfinite(X[:, 0])).astype(int)),
    ):
        report[label] = int(values.sum())
        rows, cols = np.nonzero(values)
        anomalies.extend(
            dict(
                activity=int(ids[r, 0]),
                subject=int(ids[r, 1]),
                segment=int(ids[r, 2]),
                channel=CHANNELS[c],
                kind=label,
                count=int(values[r, c]),
            )
            for r, c in zip(rows, cols, strict=True)
        )
    write_json(out / "audit.json", report)
    table(out / "anomalies", anomalies)
    logging.info("Audit DSADS %s", report)
    return report
