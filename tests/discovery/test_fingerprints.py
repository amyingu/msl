import numpy as np

from MSL.discovery.fingerprints import class_centroid_distance, fingerprint_dim, standardize_features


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


def test_class_centroid_distance_has_expected_fixed_dimension():
    z, labels = _latent_fixture()
    row, meta = class_centroid_distance(z, labels, num_classes=3)
    assert row.shape == (fingerprint_dim(3),)
    assert np.all(np.isfinite(row))
    assert meta["fingerprint_name"] == "class_centroid_distance"
    assert meta["all_classes_present"] is True


def test_class_centroid_distance_fail_fast_on_missing_class():
    z, labels = _latent_fixture()
    labels = labels.copy()
    labels[labels == 2] = 1
    try:
        class_centroid_distance(z, labels, num_classes=3)
    except ValueError as exc:
        assert "Missing classes" in str(exc)
    else:
        raise AssertionError("missing class did not fail fast")


def test_class_centroid_distance_leakage_metadata_marks_forbidden_cues_false():
    z, labels = _latent_fixture()
    _, meta = class_centroid_distance(z, labels, num_classes=3)
    assert meta["uses_hidden_modality_metadata"] is False
    assert meta["uses_true_Q_during_fingerprint_generation"] is False


def test_standardize_features_is_feature_wise():
    x = np.asarray([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]], dtype=np.float32)
    z = standardize_features(x)
    np.testing.assert_allclose(z.mean(axis=0), [0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(z.std(axis=0), [0.999999, 1.0], atol=1e-5)
