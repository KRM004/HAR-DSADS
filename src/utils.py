"""Configuration, traces d'exécution et sorties tabulaires."""

import csv
import json
import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/config.yaml"
Config = dict[str, Any]


def load_config(path: Path = DEFAULT_CONFIG) -> Config:
    """Lit le YAML demandé, vérifie les invariants physiques et résout les chemins."""
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    ds, pre, ft = (cfg[k] for k in ("dataset", "preprocessing", "features"))
    if (
        ds["fs"],
        ds["seconds"],
        ds["subjects"],
        ds["segments"],
        len(ds["activities"]),
    ) != (25, 5, 8, 60, 19):
        raise ValueError("Schéma DSADS incompatible")
    nyquist = ds["fs"] / 2
    for key in ("cutoff_hz", "gravity_hz"):
        if key == "cutoff_hz" and pre[key] is None:
            continue
        if not 0 < pre[key] < nyquist:
            raise ValueError(key)
    if (
        not 2 <= pre["subwindow"] <= ds["fs"] * ds["seconds"]
        or not 1 <= pre["stride"] <= pre["subwindow"]
    ):
        raise ValueError("Sous-fenêtrage invalide")
    if any(not 0 <= a < b <= nyquist for a, b in ft["bands_hz"]):
        raise ValueError("Bandes hors spectre")
    val = cfg["validation"]
    if not (
        1 <= val["deployment_subject"] <= ds["subjects"]
        and 1 <= val["demo_segment"] <= ds["segments"]
        and 2 <= val["inner_folds"] < ds["subjects"]
    ):
        raise ValueError("Découpage sujets/segments invalide")
    if not cfg["models"][cfg["experiments"]["reference"]]["enabled"]:
        raise ValueError("Activer le modèle de référence")
    if cfg["workers"] < 1 or pre["order"] < 1 or cfg["selectors"]["mi_bins"] < 2:
        raise ValueError(
            "Nombre de workers, ordre du filtre ou discrétisation invalide"
        )
    if not val["anova_budgets"] or any(
        k != "all" and (not isinstance(k, int) or k < 1) for k in val["anova_budgets"]
    ):
        raise ValueError("Indiquer au moins un budget ANOVA positif ou all")
    if not 0 <= cfg["experiments"]["tolerance"] <= 1:
        raise ValueError("Tolérance de F1 hors de [0, 1]")
    if set(cfg["experiments"]["placements"]) - {1, 2, 5}:
        raise ValueError("Les placements comparés utilisent 1, 2 ou 5 IMU")
    for key in ("signals", "temporal", "frequency"):
        if len(ft[key]) != len(set(ft[key])):
            raise ValueError(f"Doublon dans features.{key}")
    if len(set(map(tuple, ft["bands_hz"]))) != len(ft["bands_hz"]):
        raise ValueError("Bandes de fréquence dupliquées")
    cfg["paths"] = {k: ROOT / v for k, v in cfg["paths"].items()}
    return cfg


def initialize(cfg: Config) -> None:
    """Fixe les graines à partir du YAML et prépare les répertoires de sortie."""
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    out = cfg["paths"]["artifacts"]
    out.mkdir(parents=True, exist_ok=True)
    for path in cfg["paths"].values():
        path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(out / "run.log", mode="w", encoding="utf-8"),
        ],
    )


def write_json(path: Path, value: Any) -> None:
    """Écrit un rapport UTF-8 strict, en refusant les nombres non finis."""
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False, default=str),
        encoding="utf-8",
    )


def table(path: Path, rows: list[dict], publish: bool = False) -> None:
    """Exporte les lignes en CSV et, si demandé, en Markdown et LaTeX."""
    if not rows:
        return
    keys = list(rows[0])
    with path.with_suffix(".csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    if publish:
        values = [keys] + [
            [f"{v:.4f}" if isinstance(v, float) else str(v) for v in row.values()]
            for row in rows
        ]
        md = ["| " + " | ".join(line) + " |" for line in values]
        md.insert(1, "|" + "---|" * len(keys))
        path.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
        tex = [" & ".join(line).replace("_", r"\_") + r" \\" for line in values]
        tex.insert(1, r"\hline")
        path.with_suffix(".tex").write_text(
            r"\begin{tabular}{l"
            + "r" * (len(keys) - 1)
            + "}\n"
            + "\n".join(tex)
            + "\n"
            + r"\end{tabular}"
            + "\n",
            encoding="utf-8",
        )
