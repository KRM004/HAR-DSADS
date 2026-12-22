"""Descripteurs vectorisés et traçabilité des colonnes jusqu'au canal physique."""

from itertools import combinations

import numpy as np
from scipy.fft import rfft, rfftfreq
from scipy.special import xlogy
from sklearn.base import BaseEstimator, TransformerMixin

from .data import AXES, CHANNELS, IMUS, SENSORS
from .preprocessing import signals, subwindows


def temporal(X: np.ndarray, stats: list[str]) -> dict[str, np.ndarray]:
    """Calcule des statistiques N × C de signaux N × T × C, sur l'axe temps."""
    output = {}
    if "mean" in stats:
        output["mean"] = X.mean(1)
    if "std" in stats:
        output["std"] = X.std(1)
    if "energy" in stats:
        output["energy"] = np.mean(X * X, axis=1)
    if "zcr" in stats:
        signs = np.signbit(X)
        output["zcr"] = (signs[:, 1:] != signs[:, :-1]).mean(1)
    percentiles = [s for s in stats if s.startswith("p") and s[1:].isdigit()]
    if percentiles:
        output.update(
            zip(
                percentiles,
                np.percentile(X, [int(s[1:]) for s in percentiles], axis=1),
                strict=True,
            )
        )
    unknown = set(stats) - output.keys() - {"correlation"}
    if unknown:
        raise ValueError(f"Statistiques inconnues {unknown}")
    return output


def correlations(X: np.ndarray) -> np.ndarray:
    """Renvoie les coefficients xy, xz, yz par triplet. Convention 0 si axe constant."""
    centered = X - X.mean(axis=1, keepdims=True)
    scale = np.linalg.norm(centered, axis=1, keepdims=True)
    normed = np.divide(centered, scale, out=np.zeros_like(centered), where=scale > 0)
    normed *= np.ptp(X, axis=1, keepdims=True) > 0
    gram = np.einsum("ntsi,ntsj->nsij", normed, normed)
    i, j = np.triu_indices(3, k=1)
    return gram[:, :, i, j].reshape(len(X), -1).clip(-1, 1)


def spectral(
    X: np.ndarray, fs: float, stats: list[str], bands: list[list[float]]
) -> dict[str, np.ndarray]:
    """Spectre unilatéral centré, énergie moyenne par bande et entropie normalisée.

    Les bandes sont semi-ouvertes, sauf à Nyquist. La composante continue est
    exclue. Fréquence et entropie valent zéro pour un signal sans oscillation.
    """
    if not stats:
        return {}
    n = X.shape[1]
    freq = rfftfreq(n, 1 / fs)[1:]
    power = np.abs(rfft(X - X.mean(1, keepdims=True), axis=1)[:, 1:] / n) ** 2
    power *= 2
    if n % 2 == 0:
        power[:, -1] /= 2
    power *= np.ptp(X, axis=1, keepdims=True) > 0
    total = power.sum(1, keepdims=True)
    output = {}
    if "dominant" in stats:
        output["dominant"] = np.where(total[:, 0] > 0, freq[power.argmax(1)], 0)
    if "entropy" in stats:
        prob = np.divide(power, total, out=np.zeros_like(power), where=total > 0)
        output["entropy"] = -xlogy(prob, prob).sum(1) / np.log(max(2, len(freq)))
    if "bands" in stats:
        for low, high in bands:
            mask = (freq >= low) & ((freq < high) if high < fs / 2 else (freq <= high))
            output[f"band_{low}_{high}"] = power[:, mask].sum(1)
    if set(stats) - {"dominant", "entropy", "bands"}:
        raise ValueError("Descripteur fréquentiel inconnu")
    return output


def extract(
    X: np.ndarray,
    fs: float,
    pre: dict,
    ft: dict,
    imus: tuple[str, ...] = IMUS,
    family: str = "all",
) -> tuple[np.ndarray, list[dict]]:
    """Extrait une ligne par segment et son catalogue, sans ajustement statistique.

    X suit l'ordre DSADS complet ou contient uniquement les IMU indiquées dans
    cet ordre. Les sous-fenêtres sont moyennées au sein du segment d'origine.
    """
    if X.ndim != 3 or X.shape[2] not in (len(CHANNELS), 9 * len(imus)) or len(X) == 0:
        raise ValueError("Entrée attendue N × T × canaux")
    blocks, catalog = [], []
    groups = [
        g
        for g in ft["signals"]
        if family == "all"
        or family in ("temporal", "frequency")
        or (family == "raw" and g == "raw")
        or (family == "derived" and g != "raw")
    ]
    # Boucles sur les types de signaux uniquement, mémoire bornée à une IMU.
    for j, imu in enumerate(imus):
        offset = 9 * (IMUS.index(imu) if X.shape[2] == len(CHANNELS) else j)
        values = signals(X[:, :, offset : offset + 9], fs, pre, groups)
        for group, tensor in values.items():
            sensors = SENSORS[: tensor.shape[2]]
            axes = AXES if tensor.shape[3] == 3 else ("norm",)
            windows = subwindows(
                tensor.reshape(*tensor.shape[:2], -1), pre["subwindow"], pre["stride"]
            )
            n, m, t, c = windows.shape
            flat = windows.reshape(n * m, t, c)
            for domain in ("temporal", "frequency"):
                if family in ("temporal", "frequency") and family != domain:
                    continue
                if domain == "temporal":
                    result = temporal(flat, ft[domain])
                    if "correlation" in ft[domain] and len(axes) == 3:
                        result["correlation"] = correlations(
                            flat.reshape(n * m, t, -1, 3)
                        )
                else:
                    result = spectral(flat, fs, ft[domain], ft["bands_hz"])
                for name, block in result.items():
                    if group == "magnitude" and name == "zcr":
                        # Une norme ne peut pas traverser zéro en changeant de signe.
                        continue
                    labels = (
                        ["".join(pair) for pair in combinations(axes, 2)]
                        if name == "correlation"
                        else axes
                    )
                    blocks.append(block.reshape(n, m, -1).mean(1).astype(np.float32))
                    for sensor in sensors:
                        for axis in labels:
                            catalog.append(
                                dict(
                                    name="_".join((imu, group, sensor, axis, name)),
                                    imu=imu,
                                    sensor=sensor,
                                    axis=axis,
                                    signal=group,
                                    family=domain,
                                    statistic=name,
                                )
                            )
    matrix = np.concatenate(blocks, axis=1)
    if matrix.shape[1] != len(catalog) or not np.isfinite(matrix).all():
        raise ValueError("Catalogue incohérent ou descripteur non fini")
    return matrix, catalog


class WindowFeatures(TransformerMixin, BaseEstimator):
    """Adaptateur sklearn sans état appris, des fenêtres brutes à la matrice 2D."""

    def __init__(
        self,
        fs: float,
        seconds: int,
        pre: dict,
        ft: dict,
        imus: tuple[str, ...] = IMUS,
        family: str = "all",
    ):
        self.fs, self.seconds, self.pre, self.ft, self.imus, self.family = (
            fs,
            seconds,
            pre,
            ft,
            imus,
            family,
        )

    def fit(self, X: np.ndarray, y=None):
        """Renvoie le transformeur inchangé, sans observer les données."""
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Vérifie la longueur physique du segment et renvoie ses descripteurs."""
        if X.ndim != 3 or X.shape[1] != self.fs * self.seconds:
            raise ValueError("Longueur de segment incompatible")
        return extract(X, self.fs, self.pre, self.ft, self.imus, self.family)[0]
