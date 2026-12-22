"""Fabrique des modèles classiques et des pipelines ajustés dans chaque pli."""

from functools import partial
from importlib import import_module

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.feature_selection import (
    RFE,
    SelectFromModel,
    SelectKBest,
    SequentialFeatureSelector,
    f_classif,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier

from .utils import Config

REGISTRY = {
    "knn": KNeighborsClassifier,
    "svm": SVC,
    "logistic": LogisticRegression,
    "tree": DecisionTreeClassifier,
    "random_forest": RandomForestClassifier,
    "extra_trees": ExtraTreesClassifier,
    "gradient_boosting": GradientBoostingClassifier,
    "xgboost": ("xgboost", "XGBClassifier"),
    "lightgbm": ("lightgbm", "LGBMClassifier"),
}


def classifier(name: str, cfg: Config) -> BaseEstimator:
    """Instancie un classifieur activé avec les paramètres et la graine du YAML."""
    spec = cfg["models"][name]
    if not spec["enabled"]:
        raise ValueError(f"Modèle désactivé {name}")
    factory = REGISTRY[name]
    if isinstance(factory, tuple):
        module, cls = factory
        factory = getattr(import_module(module), cls)
    params = dict(spec["params"])
    if name != "knn":
        params["random_state"] = cfg["seed"]
    return factory(**params)


def variance_score(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Classe les colonnes par variance avant mise à l'échelle."""
    return X.var(0, dtype=float)


def mutual_information(X: np.ndarray, y: np.ndarray, bins: int) -> np.ndarray:
    """Estime I(Xj,Y) après discrétisation par quantiles du seul pli courant."""
    edges = np.quantile(X, np.arange(1, bins) / bins, axis=0)
    codes = np.zeros(X.shape, dtype=np.int32)
    for edge in edges:
        codes += X > edge
    # Une table de contingence par variable, construite en une seule passe.
    labels, inverse = np.unique(y, return_inverse=True)
    classes = len(labels)
    codes += bins * np.arange(X.shape[1], dtype=np.int32)
    codes *= classes
    codes += inverse[:, None].astype(np.int32)
    size = X.shape[1] * bins * classes
    joint = np.bincount(codes.ravel(), minlength=size).reshape(-1, bins, classes) / len(
        y
    )
    independent = joint.sum(1, keepdims=True) * joint.sum(2, keepdims=True)
    ratio = np.divide(joint, independent, out=np.ones_like(joint), where=joint > 0)
    return (joint * np.log(ratio)).sum((1, 2))


def anova_score(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Calcule F en double précision, les colonnes constantes étant classées en dernier."""
    valid = np.ptp(X, axis=0) > 0
    scores = np.full(X.shape[1], -1.0)
    if valid.any():
        with np.errstate(divide="ignore", invalid="ignore"):
            f, _ = f_classif(X[:, valid].astype(float), y)
        scores[valid] = np.nan_to_num(f, nan=-1.0)
    return scores


class GroupSequential(TransformerMixin, BaseEstimator):
    """Sélection avant par CV groupée avec normalisation interne à chaque essai."""

    def __init__(self, k: int, folds: int, params: dict, scoring: str):
        self.k, self.folds, self.params, self.scoring = k, folds, params, scoring

    def fit(self, X: np.ndarray, y: np.ndarray, groups: np.ndarray):
        """Construit les partitions des seuls sujets fournis et apprend le support."""
        splits = list(GroupKFold(self.folds).split(X, y, groups))
        estimator = make_pipeline(StandardScaler(), KNeighborsClassifier(**self.params))
        self.selector_ = SequentialFeatureSelector(
            estimator, n_features_to_select=self.k, cv=splits, scoring=self.scoring
        ).fit(X, y)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Restreint X aux variables retenues à l'apprentissage."""
        return self.selector_.transform(X)

    def get_support(self) -> np.ndarray:
        """Masque booléen du catalogue d'entrée."""
        return self.selector_.get_support()


def reducer(method: str, k: int | str, cfg: Config) -> BaseEstimator:
    """Crée une projection de dimension k ou un sélecteur de k variables."""
    spec, seed, val = cfg["selectors"], cfg["seed"], cfg["validation"]
    if method == "pca":
        return PCA(n_components=k, svd_solver="randomized", random_state=seed)
    if method == "lda":
        return LinearDiscriminantAnalysis(n_components=k)
    if method == "sequential":
        return GroupSequential(k, val["inner_folds"], spec[method], val["scoring"])
    if method == "rfe":
        return RFE(
            DecisionTreeClassifier(random_state=seed, **spec["rfe_estimator"]),
            n_features_to_select=k,
            step=spec["rfe_step"],
        )
    if method in ("l1", "trees"):
        estimator = (
            LinearSVC(penalty="l1", dual=False, random_state=seed, **spec["l1"])
            if method == "l1"
            else ExtraTreesClassifier(random_state=seed, **spec["trees"])
        )
        return SelectFromModel(estimator, threshold=-np.inf, max_features=k)
    scores = {
        "variance": variance_score,
        "anova": anova_score,
        "mi": partial(mutual_information, bins=spec["mi_bins"]),
    }
    return SelectKBest(score_func=scores[method], k=k)


def pipeline(
    name: str, cfg: Config, method: str = "none", k: int | str = 0
) -> Pipeline:
    """Renvoie un pipeline neuf pour une matrice de descripteurs non normalisés."""
    steps = [("scale", StandardScaler())]
    if method != "none":
        transform = ("reduce", reducer(method, k, cfg))
        # Standardiser avant le filtre de variance annulerait son critère.
        steps.insert(
            0
            if method in ("variance", "sequential", "mi", "anova", "trees", "rfe")
            else 1,
            transform,
        )
    return Pipeline([*steps, ("model", classifier(name, cfg))])
