"""Entraînement DSADS reproductible depuis l'archive UCI."""

import argparse
import logging
import os
from pathlib import Path
from time import perf_counter


def main() -> None:
    """Orchestre acquisition, audit, représentations, LOSO et export du modèle."""
    # Plafonner les threads avant de charger NumPy, le parallélisme est entre plis.
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"

    from src.dashboard import build
    from src.data import acquire, audit, read_segments
    from src.evaluate import report, signal_report
    from src.features import extract
    from src.train import evaluate_loso, save_deployment
    from src.utils import DEFAULT_CONFIG, initialize, load_config, table, write_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    cfg = load_config(parser.parse_args().config)
    initialize(cfg)
    out, ds = cfg["paths"]["artifacts"], cfg["dataset"]
    start = perf_counter()
    path, digest = acquire(cfg)
    raw, ids = read_segments(path, ds)
    audit(raw, ids, out, digest)
    loaded = perf_counter()
    X, catalog = extract(raw, ds["fs"], cfg["preprocessing"], cfg["features"])
    extracted = perf_counter()
    table(out / "catalog", catalog)
    logging.info("Matrice %s en %.2f s", X.shape, extracted - loaded)
    plan, results, estimator = evaluate_loso(X, ids, catalog, cfg)
    evaluated = perf_counter()
    summary = report(plan, results, X, ids, catalog, cfg)
    save_deployment(estimator, results, raw, ids, cfg, summary, digest)
    signal_report(raw, ids, cfg)
    build(cfg)
    write_json(
        out / "timing.json",
        dict(
            load_audit_s=loaded - start,
            extract_s=extracted - loaded,
            extract_ms_per_window=1000 * (extracted - loaded) / len(raw),
            loso_s=evaluated - extracted,
            total_s=perf_counter() - start,
        ),
    )
    logging.info(
        "LOSO imbriqué | F1 macro %.4f ± %.4f", summary["f1"], summary["f1_sd"]
    )


if __name__ == "__main__":
    main()
