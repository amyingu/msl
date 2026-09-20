from pathlib import Path

import numpy as np

from msl.discovery.fingerprints import write_fingerprint_csv
from msl.discovery.visualization import pca_coordinates, plot_unit


def test_pca_is_deterministic_and_shared():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(20, 6)).astype(np.float32)
    a = pca_coordinates(x)
    b = pca_coordinates(x)
    assert a.shape == (20, 2)
    np.testing.assert_allclose(a, b)


def test_plot_unit_writes_before_and_isodata(tmp_path: Path):
    dest = tmp_path / "unit"
    fp = dest / "fingerprints"
    fp.mkdir(parents=True)
    ids = [f"c{i}" for i in range(6)]
    matrix = np.stack([np.full(3, i, dtype=np.float32) for i in range(6)])
    write_fingerprint_csv(fp / "standardized.csv", ids, matrix, num_classes=3)
    part = dest / "partition"
    part.mkdir()
    (part / "true-modality.csv").write_text(
        "client_id,true_modality_id,true_modality_name\n"
        + "".join(f"c{i},{i % 2},mod{i % 2}\n" for i in range(6)),
        encoding="utf-8",
    )
    iso = dest / "discovery" / "isodata"
    iso.mkdir(parents=True)
    (iso / "assignments.csv").write_text(
        "client_id,pred_cluster\n" + "".join(f"c{i},{i % 2}\n" for i in range(6)),
        encoding="utf-8",
    )
    written = plot_unit(dest)
    assert written["before"].is_file()
    assert written["isodata"].is_file()
    coords = np.load(fp / "pca_coordinates.npy")
    assert coords.shape[0] == 6
