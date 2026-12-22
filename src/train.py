"""Évaluation imbriquée et déploiement du pli prédéfini."""

import logging
import platform
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from time import perf_counter

import joblib
import numpy as np
import sklearn
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from .data import CHANNELS, IMUS
from .evaluate import metrics
from .experiments import Scenario, scenarios
from .features import WindowFeatures
from .model import pipeline
from .utils import Config, write_json


def outer_splits(groups: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Retourne un pli test par personne, dans l'ordre de ses identifiants."""
    return list(LeaveOneGroupOut().split(groups, groups=groups))


def fit_train(
    X: np.ndarray, y: np.ndarray, groups: np.ndarray, case: Scenario, cfg: Config
) -> tuple[Pipeline, dict]:
    """Ajuste sur les seules lignes d'apprentissage, avec tuning groupé du benchmark.

    Retourne le pipeline ajusté et les scores internes nécessaires au choix de modèle.
    """
    if case.category == "benchmark":
        grid = {"model__" + k: v for k, v in cfg["models"][case.model]["grid"].items()}
        val = cfg["validation"]
        budgets = val["anova_budgets"]
        estimator = pipeline(case.model, cfg, "anova", budgets[0])
        grid["reduce__k"] = budgets
        search = GridSearchCV(
            estimator,
            grid,
            cv=GroupKFold(val["inner_folds"]),
            scoring=val["scoring"],
            error_score="raise",
            refit=True,
        )
        search.fit(X, y, groups=groups)
        return search.best_estimator_, dict(
            best_params=search.best_params_,
            inner=float(search.best_score_),
            candidates=search.cv_results_["params"],
            scores=search.cv_results_["mean_test_score"].tolist(),
        )
    estimator = pipeline(case.model, cfg, case.method, case.k)
    kw = {"reduce__groups": groups} if case.method == "sequential" else {}
    return estimator.fit(X, y, **kw), {}


def run_fold(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    split: tuple,
    case: Scenario,
    cfg: Config,
) -> tuple[dict, Pipeline | None]:
    """Apprend le scénario sur un pli et ne consulte le test que pour l'évaluation."""
    train, test = split
    subject = int(groups[test[0]])
    start = perf_counter()
    model, details = fit_train(X[train], y[train], groups[train], case, cfg)
    fit_seconds = perf_counter() - start
    start = perf_counter()
    pred = model.predict(X[test])
    inference = perf_counter() - start
    result = dict(
        name=case.name,
        subject=subject,
        train_subjects=np.unique(groups[train]).tolist(),
        fit_s=fit_seconds,
        predict_s=inference,
        details=details,
        **metrics(y[test], pred, len(cfg["dataset"]["activities"])),
    )
    if case.category == "selection":
        result["support"] = case.columns[
            model.named_steps["reduce"].get_support()
        ].tolist()
    if case.category == "benchmark":
        result["dimension"] = int(model["reduce"].get_support().sum())
    if case.method == "pca":
        result["variance_explained"] = float(
            model.named_steps["reduce"].explained_variance_ratio_.sum()
        )
    keep = (
        subject == cfg["validation"]["deployment_subject"]
        and case.category == "benchmark"
    )
    return result, model if keep else None


def evaluate_loso(
    X: np.ndarray, ids: np.ndarray, catalog: list[dict], cfg: Config
) -> tuple[list[Scenario], dict, Pipeline]:
    """Évalue le plan sur les mêmes partitions et choisit par score interne dans chaque pli."""
    y, groups = ids[:, 0] - 1, ids[:, 1]
    folds = outer_splits(groups)
    plan = scenarios(cfg, catalog)
    results, saved = {}, {}
    with (
        threadpool_limits(limits=1),
        ThreadPoolExecutor(max_workers=cfg["workers"]) as pool,
    ):
        for case in plan:
            values = (
                X
                if len(case.columns) == X.shape[1]
                else np.ascontiguousarray(X[:, case.columns])
            )
            jobs = [
                pool.submit(run_fold, values, y, groups, fold, case, cfg)
                for fold in folds
            ]
            results[case.name] = []
            for future in jobs:
                result, model = future.result()
                results[case.name].append(result)
                if model is not None:
                    saved[case.name] = model
            logging.info(
                "%s | F1 macro %.4f",
                case.name,
                np.mean([f["f1"] for f in results[case.name]]),
            )
    selected = []
    for i in range(len(folds)):
        candidates = [results[name][i] for name in saved]
        winner = max(candidates, key=lambda f: f["details"]["inner"])
        selected.append(
            dict(
                winner,
                chosen=winner["name"],
                name="nested",
                fit_s=sum(f["fit_s"] for f in candidates),
            )
        )
    results["nested"] = selected
    deployment = next(
        f for f in selected if f["subject"] == cfg["validation"]["deployment_subject"]
    )
    return plan, results, saved[deployment["chosen"]]


def save_deployment(
    estimator: Pipeline,
    results: dict,
    raw: np.ndarray,
    ids: np.ndarray,
    cfg: Config,
    summary: dict,
    digest: str,
) -> None:
    """Sérialise le modèle du pli désigné, sa provenance et un segment test par classe."""
    ds, val, paths = cfg["dataset"], cfg["validation"], cfg["paths"]
    subject = val["deployment_subject"]
    record = next(r for r in results["nested"] if r["subject"] == subject)
    features = WindowFeatures(
        ds["fs"], ds["seconds"], cfg["preprocessing"], cfg["features"]
    )
    full = Pipeline([("features", features), *estimator.steps])
    mask = (ids[:, 1] == subject) & (ids[:, 2] == val["demo_segment"])
    if subject in record["train_subjects"] or mask.sum() != len(ds["activities"]):
        raise ValueError("Séparation de la démonstration invalide")
    np.savez_compressed(
        paths["samples"], X=raw[mask], y=ids[mask, 0] - 1, ids=ids[mask]
    )
    joblib.dump(full, paths["model"], compress=3)
    meta = dict(
        created_utc=datetime.now(UTC).isoformat(),
        seed=cfg["seed"],
        python=platform.python_version(),
        sklearn=sklearn.__version__,
        dataset_sha256=digest,
        classes=ds["activities"],
        imus=IMUS,
        channels=CHANNELS,
        fs=ds["fs"],
        seconds=ds["seconds"],
        train_subjects=record["train_subjects"],
        test_subject=subject,
        demo_segment=val["demo_segment"],
        model=record["chosen"],
        parameters=estimator.named_steps["model"].get_params(),
        inner_search=record["details"],
        nested_loso=summary,
        held_out_f1=record["f1"],
        preprocessing=cfg["preprocessing"],
        features=cfg["features"],
    )
    write_json(paths["metadata"], meta)
    logging.info(
        "Modèle %s sauvegardé, p%s exclu de son apprentissage", meta["model"], subject
    )
