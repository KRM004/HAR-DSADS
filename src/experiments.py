"""Plan expérimental fixé avant consultation des scores externes."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .data import IMUS
from .utils import Config


@dataclass(frozen=True)
class Scenario:
    """Décrit une variante, son sous-ensemble de colonnes et son budget éventuel."""

    name: str
    category: str
    model: str
    columns: np.ndarray
    method: str = "none"
    k: int = 0
    imus: tuple[str, ...] = IMUS


def scenarios(cfg: Config, catalog: list[dict]) -> list[Scenario]:
    """Génère les comparaisons à classifieur fixe et le benchmark à CV interne."""
    exp = cfg["experiments"]
    reference = exp["reference"]
    all_cols = np.arange(len(catalog))
    if any(k != "all" and k > len(catalog) for k in cfg["validation"]["anova_budgets"]):
        raise ValueError("Budget ANOVA supérieur à la taille du catalogue")
    plan = [
        Scenario(name, "benchmark", name, all_cols)
        for name, spec in cfg["models"].items()
        if spec["enabled"]
    ]
    plan.append(Scenario("all", "reference", reference, all_cols))
    for family in exp["families"]:
        if family in ("temporal", "frequency"):
            mask = [item["family"] == family for item in catalog]
        elif family in ("raw", "derived"):
            mask = [(item["signal"] == "raw") == (family == "raw") for item in catalog]
        else:
            raise ValueError(f"Famille inconnue {family}")
        plan.append(Scenario(family, "family", reference, np.flatnonzero(mask)))
    for category in ("reduction", "selection"):
        for method, budgets in exp[category].items():
            for k in budgets:
                limit = (
                    len(cfg["dataset"]["activities"]) - 1
                    if method == "lda"
                    else len(catalog)
                )
                if method == "sequential":
                    limit -= 1
                if not 1 <= k <= min(limit, len(catalog)):
                    raise ValueError(f"Budget invalide {method} {k}")
                plan.append(
                    Scenario(f"{method}_{k}", category, reference, all_cols, method, k)
                )
    for size in exp["placements"]:
        for imus in combinations(IMUS, size):
            if imus == IMUS:  # déjà mesuré par la référence
                continue
            cols = np.flatnonzero([item["imu"] in imus for item in catalog])
            plan.append(
                Scenario("+".join(imus), "placement", reference, cols, imus=imus)
            )
    if any(not len(s.columns) for s in plan) or len(set(s.name for s in plan)) != len(
        plan
    ):
        raise ValueError("Scénario vide ou dupliqué")
    return plan
