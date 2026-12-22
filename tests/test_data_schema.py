"""Contrôle des fichiers, identifiants et anomalies."""

from zipfile import ZipFile

import numpy as np
import pytest

from src.data import CHANNELS, audit, read_segments, verify
from src.utils import load_config


def test_schema_and_audit(tmp_path):
    assert len(set(CHANNELS)) == 45
    assert (CHANNELS[0], CHANNELS[4], CHANNELS[9], CHANNELS[-1]) == (
        "T_acc_x",
        "T_gyro_y",
        "RA_acc_x",
        "LL_mag_z",
    )
    ds = dict(load_config()["dataset"], activities=["A"], subjects=1, segments=2)
    path = tmp_path / "sample.zip"
    with ZipFile(path, "w") as z:
        for i in [2, 1]:
            z.writestr(
                f"data/a01/p1/s{i:02}.txt", (",".join([str(i)] * 45) + "\n") * 125
            )
    X, ids = read_segments(path, ds)
    assert X.shape == (2, 125, 45)
    assert ids.tolist() == [[1, 1, 1], [1, 1, 2]]
    X[0, 0, :2] = [np.nan, np.inf]
    result = audit(X, ids, tmp_path, verify(path, None))
    assert (result["nan"], result["inf"], result["constant"]) == (1, 1, 88)
    with pytest.raises(ValueError, match="SHA"):
        verify(path, "bad")
    with pytest.raises(ValueError, match="manquants"):
        read_segments(path, dict(ds, segments=3))
    with pytest.raises(ValueError, match="forme"):
        read_segments(path, dict(ds, seconds=4))
