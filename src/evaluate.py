"""Mesures appariées par sujet, traçabilité et figures de synthèse."""

from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import friedmanchisquare, wilcoxon
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)

from .data import IMUS
from .experiments import Scenario
from .preprocessing import clean, lowpass, magnitude
from .utils import Config, table, write_json


def metrics(y: np.ndarray, pred: np.ndarray, n_classes: int) -> dict:
    """Mesure un pli sur un vocabulaire fixe, y compris les classes non prédites."""
    labels = np.arange(n_classes)
    scores = f1_score(y, pred, labels=labels, average=None, zero_division=0)
    return dict(
        f1=float(scores.mean()),
        accuracy=float(accuracy_score(y, pred)),
        balanced=float(balanced_accuracy_score(y, pred)),
        per_class=scores.tolist(),
        confusion=confusion_matrix(y, pred, labels=labels).tolist(),
    )


def stability(folds: list[dict]) -> float:
    """Moyenne de Jaccard sur toutes les paires de supports appris."""
    sets = [set(f["support"]) for f in folds]
    return float(np.mean([len(a & b) / len(a | b) for a, b in combinations(sets, 2)]))


def redundancy(X: np.ndarray) -> tuple[np.ndarray, float]:
    """Renvoie la matrice de Pearson et la moyenne absolue hors diagonale."""
    centered = X.astype(float) - X.mean(0, dtype=float)
    norms = np.linalg.norm(centered, axis=0)
    unit = np.divide(centered, norms, out=np.zeros_like(centered), where=norms > 0)
    corr = (unit.T @ unit).clip(-1, 1)
    return corr, float(np.abs(corr[np.triu_indices(len(corr), 1)]).mean()) if len(
        corr
    ) > 1 else 0.0


def paired(results: dict, names: list[str]) -> dict:
    """Compare les modèles par sujet avec Friedman puis Wilcoxon bilatéral et Holm."""
    scores = {name: np.array([r["f1"] for r in results[name]]) for name in names}
    tests = []
    for a, b in combinations(names, 2):
        delta = scores[a] - scores[b]
        p = float(wilcoxon(delta).pvalue) if np.any(delta) else 1.0
        tests.append(dict(a=a, b=b, p=p, mean_delta=float(delta.mean())))
    adjusted = 0.0
    for i, row in enumerate(sorted(tests, key=lambda r: r["p"])):
        adjusted = max(adjusted, (len(tests) - i) * row["p"])
        row["p_holm"] = min(1.0, adjusted)
    p = None
    if len(names) >= 3:
        p = (
            float(friedmanchisquare(*scores.values()).pvalue)
            if np.ptp(list(scores.values()), axis=0).any()
            else 1.0
        )
    return dict(friedman_p=p, wilcoxon=tests)


def summarize(folds: list[dict]) -> dict:
    """Moyennes non pondérées et écarts-types échantillonnaux entre personnes."""
    output = {}
    for key in ("f1", "accuracy", "balanced", "fit_s", "predict_s"):
        scores = [fold[key] for fold in folds]
        output[key] = float(np.mean(scores))
        output[key + "_sd"] = float(np.std(scores, ddof=1))
    return output


def save_plot(fig, path: Path, dpi: int) -> None:
    """Enregistre une figure en PNG et PDF vectoriel, puis libère la mémoire."""
    from matplotlib import pyplot as plt

    for suffix in (".png", ".pdf"):
        fig.savefig(path.with_suffix(suffix), dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def signal_report(raw: np.ndarray, ids: np.ndarray, cfg: Config) -> None:
    """Compare les spectres et amplitudes de l'accélération hors sujet de déploiement.

    Les mesures portent sur la norme de l'accélération avant et après filtrage
    des trois axes. Le diagnostic descriptif ne pilote aucun réglage.
    """
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    style, ds, pre = cfg["report"], cfg["dataset"], cfg["preprocessing"]
    out = cfg["paths"]["artifacts"]
    start = 9 * IMUS.index(style["signal_imu"])
    mask = ids[:, 1] != cfg["validation"]["deployment_subject"]
    acc = clean(raw[mask, :, start : start + 3].astype(float))
    before = magnitude(acc)
    after = magnitude(lowpass(acc, ds["fs"], pre["cutoff_hz"], pre["order"]))
    n = before.shape[1]
    frequencies = np.fft.rfftfreq(n, 1 / ds["fs"])[1:]
    spectrum = (
        np.abs(np.fft.rfft(before - before.mean(1, keepdims=True), axis=1)[:, 1:] / n)
        ** 2
        * 2
    )
    if n % 2 == 0:
        spectrum[:, -1] /= 2
    rows = []
    fig, ax = plt.subplots(
        figsize=(style["figure_width"], style["figure_height"]), layout="constrained"
    )
    for code, activity in enumerate(ds["activities"], start=1):
        selected = ids[mask, 0] == code
        raw_std = before[selected].std(axis=1)
        filtered_std = after[selected].std(axis=1)
        power = spectrum[selected].mean(0)
        rows.append(
            dict(
                activity=activity,
                windows=int(selected.sum()),
                std_median=float(np.median(raw_std)),
                std_filtered_median=float(np.median(filtered_std)),
                peak_hz=float(frequencies[power.argmax()]) if power.any() else 0.0,
            )
        )
        if code in style["signal_activities"]:
            ax.plot(frequencies, power, label=activity, linewidth=2)
    ax.set(
        yscale="log",
        xlabel="Fréquence (Hz)",
        ylabel="Puissance moyenne par fréquence (échelle log)",
        title=f"Norme de l’accélération brute · IMU {style['signal_imu']} · sujets d’apprentissage",
    )
    if pre["cutoff_hz"] is not None:
        ax.axvline(
            pre["cutoff_hz"], ls="--", color="#394656", label="Coupure du filtre"
        )
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False)
    table(out / "signal_stats", rows)
    save_plot(fig, out / "signals", style["dpi"])


def figures(
    rows: list[dict],
    results: dict,
    correlation: np.ndarray,
    labels: list[str],
    cfg: Config,
) -> None:
    """Trace courbes de dimension, placements, matrice de confusion et redondance."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    out, style = cfg["paths"]["artifacts"], cfg["report"]
    w, h, dpi = style["figure_width"], style["figure_height"], style["dpi"]
    fig, ax = plt.subplots(figsize=(w, h), layout="constrained")
    methods = sorted({r["method"] for r in rows if r["method"] != "none"})
    for method in methods:
        series = sorted(
            (r for r in rows if r["method"] == method), key=lambda r: r["dimension"]
        )
        ax.plot(
            [r["dimension"] for r in series],
            [r["f1"] for r in series],
            marker="o",
            label=method.upper(),
        )
    ref = next(r["f1"] for r in rows if r["name"] == "all")
    ax.axhline(ref, ls="--", color="#394656", label="Toutes les variables")
    ax.set(
        title="Réduction et sélection à classifieur fixe",
        xlabel="Nombre de variables ou composantes",
        ylabel="F1 macro moyen · LOSO",
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
    save_plot(fig, out / "dimension", dpi)
    sensors = sorted(
        (r for r in rows if r["category"] in ("reference", "placement")),
        key=lambda r: (r["imus"], r["f1"]),
    )
    fig, ax = plt.subplots(figsize=(w, h), layout="constrained")
    ax.bar(
        [r["name"] for r in sensors],
        [r["f1"] for r in sensors],
        yerr=[r["f1_sd"] for r in sensors],
        capsize=3,
        color=[{1: "#6286ad", 2: "#148579", 5: "#243952"}[r["imus"]] for r in sensors],
    )
    ax.tick_params(axis="x", rotation=50)
    ax.set(
        ylabel="F1 macro moyen ± écart-type",
        title="Placements des centrales inertielles · LOSO",
        ylim=(0, 1.05),
    )
    save_plot(fig, out / "placements", dpi)
    cm = np.sum([f["confusion"] for f in results["nested"]], axis=0)
    for name, matrix, ticks, title in [
        (
            "confusion",
            cm / cm.sum(1, keepdims=True),
            [f"a{i + 1:02d}" for i in range(len(cm))],
            "Prédictions hors sujet · proportion par classe réelle",
        ),
        (
            "correlation",
            correlation,
            labels,
            "Corrélation des variables retenues sur les sujets d’apprentissage",
        ),
    ]:
        is_cm = name == "confusion"
        fig, ax = plt.subplots(figsize=(w, w), layout="constrained")
        plot = ax.imshow(
            matrix, vmin=0 if is_cm else -1, vmax=1, cmap="Blues" if is_cm else "RdBu_r"
        )
        ax.set_xticks(range(len(ticks)), ticks, rotation=90, fontsize=8)
        ax.set_yticks(range(len(ticks)), ticks, fontsize=8)
        if is_cm:
            ax.set(xlabel="Prédiction", ylabel="Classe réelle")
        ax.set_title(title, pad=15)
        fig.colorbar(plot, ax=ax, shrink=0.7)
        save_plot(fig, out / name, dpi)


def report(
    plan: list[Scenario],
    results: dict,
    X: np.ndarray,
    ids: np.ndarray,
    catalog: list[dict],
    cfg: Config,
) -> dict:
    """Exporte mesures, supports, tests et compromis descriptif de placement."""
    out = cfg["paths"]["artifacts"]
    write_json(out / "folds.json", results)
    rows, selection_rows, classes = [], [], []
    target = cfg["validation"]["deployment_subject"]
    for case in [
        *plan,
        Scenario("nested", "nested", "inner_cv", np.arange(X.shape[1])),
    ]:
        folds = results[case.name]
        row = dict(
            name=case.name,
            category=case.category,
            model=case.model,
            method=case.method,
            dimension=float(np.mean([f["dimension"] for f in folds]))
            if "dimension" in folds[0]
            else case.k or len(case.columns),
            imus=len(case.imus),
            **summarize(folds),
        )
        rows.append(row)
        scores = np.array([f["per_class"] for f in folds])
        for j, activity in enumerate(cfg["dataset"]["activities"]):
            classes.append(
                dict(
                    scenario=case.name,
                    activity=activity,
                    class_id=j + 1,
                    f1=float(scores[:, j].mean()),
                    sd=float(scores[:, j].std(ddof=1)),
                )
            )
        if case.category == "selection":
            values = [
                redundancy(X[np.ix_(ids[:, 1] != f["subject"], f["support"])])[1]
                for f in folds
            ]
            selection_rows.append(
                dict(
                    method=case.method,
                    k=case.k,
                    jaccard=stability(folds),
                    abs_correlation=float(np.mean(values)),
                    sd=float(np.std(values, ddof=1)),
                )
            )
    table(out / "summary", rows)
    table(out / "per_class", classes)
    table(out / "stability", selection_rows, True)
    table(
        out / "comparison",
        [
            {
                k: r[k]
                for k in (
                    "name",
                    "dimension",
                    "f1",
                    "f1_sd",
                    "accuracy",
                    "balanced",
                    "fit_s",
                    "predict_s",
                )
            }
            for r in rows
        ],
        True,
    )
    write_json(
        out / "statistics.json",
        paired(results, [s.name for s in plan if s.category == "benchmark"]),
    )
    placements = [r for r in rows if r["category"] in ("reference", "placement")]
    baseline = next(r["f1"] for r in placements if r["name"] == "all")
    threshold = baseline - cfg["experiments"]["tolerance"]
    minimum = min(
        (r for r in placements if r["f1"] >= threshold),
        key=lambda r: (r["imus"], -r["f1"]),
    )
    write_json(
        out / "placement.json",
        dict(threshold=threshold, reference=baseline, minimum=minimum),
    )
    budget = cfg["report"]["correlation_features"]
    candidates = [s for s in plan if s.category == "selection"]
    chosen = (
        min(candidates, key=lambda s: (s.method != "anova", abs(s.k - budget)))
        if candidates
        else None
    )
    indices = (
        next(f["support"] for f in results[chosen.name] if f["subject"] == target)[
            :budget
        ]
        if chosen
        else list(range(min(budget, X.shape[1])))
    )
    corr, _ = redundancy(X[ids[:, 1] != target][:, indices])
    names = [catalog[i]["name"] for i in indices]
    write_json(
        out / "correlation.json",
        dict(
            excluded_subject=target,
            scenario=chosen.name if chosen else "all",
            features=names,
            matrix=corr.tolist(),
        ),
    )
    figures(rows, results, corr, names, cfg)
    return rows[-1]
