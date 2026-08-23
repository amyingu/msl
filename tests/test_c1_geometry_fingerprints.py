import numpy as np

from experiments.c1_geometry_fingerprint_screening import (
    FINGERPRINTS,
    _fingerprint_shapes,
    _leakage_audit,
    aggregate,
    build_client_geometry_fingerprints,
    latent_covariance_spectrum,
)


def _latent_fixture():
    labels = np.asarray([0, 0, 1, 1, 2, 2], dtype=int)
    z = np.asarray(
        [
            [0.0, 0.0, 1.0, 0.0],
            [0.2, 0.0, 1.0, 0.1],
            [2.0, 0.0, 0.0, 1.0],
            [2.2, 0.1, 0.0, 1.1],
            [0.0, 3.0, 1.0, 1.0],
            [0.1, 3.1, 1.1, 1.0],
        ],
        dtype=np.float32,
    )
    return z, labels


def test_geometry_fingerprints_have_expected_fixed_dimensions():
    z, labels = _latent_fixture()
    fingerprints, meta = build_client_geometry_fingerprints(z, labels, num_classes=3, hidden_dim=4)
    expected = _fingerprint_shapes(num_classes=3, hidden_dim=4)

    assert tuple(fingerprints) == FINGERPRINTS
    assert meta["all_classes_present"] is True
    for name, row in fingerprints.items():
        assert row.shape == (expected[name],)
        assert np.all(np.isfinite(row))


def test_geometry_fingerprints_fail_fast_on_missing_class():
    z, labels = _latent_fixture()
    labels = labels.copy()
    labels[labels == 2] = 1

    try:
        build_client_geometry_fingerprints(z, labels, num_classes=3, hidden_dim=4)
    except ValueError as exc:
        assert "Missing classes" in str(exc)
    else:
        raise AssertionError("missing class did not fail fast")


def test_covariance_spectrum_is_sorted_normalized_and_fixed_length():
    z, _ = _latent_fixture()
    spectrum = latent_covariance_spectrum(z, hidden_dim=4)

    assert spectrum.shape == (4,)
    assert np.all(spectrum[:-1] >= spectrum[1:] - 1e-7)
    assert float(spectrum.sum()) == np.float32(1.0)


def test_leakage_audit_marks_forbidden_cues_false():
    audit = _leakage_audit()
    forbidden = [
        "reads_hidden_modality_id",
        "reads_hidden_modality_name",
        "reads_input_shape_as_feature",
        "reads_channel_count_as_feature",
        "uses_raw_signal_statistics",
        "uses_padding",
        "uses_true_Q_during_fingerprint_generation",
    ]

    assert audit["status"] == "passed"
    for item in audit["candidates"].values():
        for field in forbidden:
            assert item[field] is False


def test_geometry_aggregate_verdicts():
    rows = []
    for dataset in ["a", "b"]:
        rows.append(
            {
                "dataset": dataset,
                "fingerprint": "geometry_hybrid",
                "status": "success",
                "ARI": 1.0,
                "NMI": 1.0,
                "Hungarian_ACC": 1.0,
                "exact_partition": True,
                "KMeans_Q": 2,
            }
        )

    summary = aggregate(rows)["geometry_hybrid"]

    assert summary["all_datasets_separable"] is True
    assert summary["strongly_separable"] is True
