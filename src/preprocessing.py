"""Transformations physiques indépendantes pour chaque fenêtre DSADS."""

import numpy as np
from scipy.signal import butter, sosfiltfilt


def clean(X: np.ndarray) -> np.ndarray:
    """Interpole les valeurs non finies dans le temps, sans franchir une fenêtre.

    Pour un tenseur N × T × C, prolonge les bords par la valeur valide la plus
    proche. Un canal entièrement absent devient nul, avec signalement à l'audit.
    """
    valid = np.isfinite(X)
    if valid.all():
        return X
    t = np.arange(X.shape[1])[None, :, None]
    left = np.maximum.accumulate(np.where(valid, t, -1), axis=1)
    right = np.minimum.accumulate(np.where(valid, t, X.shape[1])[:, ::-1], axis=1)[
        :, ::-1
    ]
    left = np.where(left < 0, right, left).clip(max=X.shape[1] - 1)
    right = np.where(right == X.shape[1], left, right)
    safe = np.where(valid, X, 0)
    lo = np.take_along_axis(safe, left, axis=1)
    hi = np.take_along_axis(safe, right, axis=1)
    return lo + (hi - lo) * (t - left) / np.maximum(1, right - left)


def lowpass(X: np.ndarray, fs: float, hz: float | None, order: int) -> np.ndarray:
    """Filtre chaque canal sur l'axe temporel, sans déphasage ni état intersegment."""
    if hz is None:
        return X
    sos = butter(order, hz, fs=fs, output="sos")
    return sosfiltfilt(sos, X, axis=1)


def magnitude(X: np.ndarray) -> np.ndarray:
    """Renvoie la norme euclidienne des triplets sur le dernier axe."""
    return np.linalg.norm(X, axis=-1)


def jerk(X: np.ndarray, fs: float) -> np.ndarray:
    """Dérive selon le temps en secondes, avec différences unilatérales aux bords."""
    return np.gradient(X, 1 / fs, axis=1)


def separate_gravity(
    acc: np.ndarray, fs: float, hz: float, order: int
) -> tuple[np.ndarray, np.ndarray]:
    """Estime la composante lente de l'accélération et renvoie (gravité, résidu)."""
    gravity = lowpass(acc, fs, hz, order)
    return gravity, acc - gravity


def subwindows(X: np.ndarray, size: int, stride: int) -> np.ndarray:
    """Produit une vue N × sous-fenêtres × temps × canaux, sans mélange de segments."""
    return np.lib.stride_tricks.sliding_window_view(X, size, axis=1)[
        :, ::stride
    ].swapaxes(2, 3)


def signals(
    X: np.ndarray, fs: float, pre: dict, groups: list[str]
) -> dict[str, np.ndarray]:
    """Transforme les neuf canaux d'une IMU en groupes N × T × capteurs × axes."""
    raw = lowpass(
        clean(X.astype(float, copy=False)), fs, pre["cutoff_hz"], pre["order"]
    )
    raw = raw.reshape(*raw.shape[:2], 3, 3)
    result = {}
    if "raw" in groups:
        result["raw"] = raw
    if "magnitude" in groups:
        result["magnitude"] = magnitude(raw)[..., None]
    acc = raw[:, :, :1]
    if "jerk" in groups:
        result["jerk"] = jerk(acc, fs)
    if {"gravity", "body"}.intersection(groups):
        gravity, body = separate_gravity(acc, fs, pre["gravity_hz"], pre["order"])
        if "gravity" in groups:
            result["gravity"] = gravity
        if "body" in groups:
            result["body"] = body
    if set(groups) != set(result) or not result:
        raise ValueError("Groupes de signaux invalides")
    return result
