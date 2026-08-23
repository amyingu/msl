import numpy as np
import pytest

from MSL.preprocessing.iemocap import normalize_emotion_label, parse_session_id, validate_feature_recipe
from MSL.preprocessing.pamap2 import fill_nan_columns, modality_columns, window_params, window_subject


def test_preprocess_pamap2_synthetic_window_behavior():
    params = window_params()
    data = np.zeros((220, 54), dtype=np.float32)
    data[:, 1] = 1
    data[0, 4] = np.nan
    modalities, labels = window_subject(data, params=params, columns=modality_columns())
    assert labels.tolist() == [1]
    assert [x.shape for x in modalities] == [(1, 9, 200), (1, 9, 200), (1, 9, 200)]
    assert np.isfinite(modalities[0]).all()


def test_preprocess_pamap2_nan_fill_is_subject_feature_mean():
    x = np.asarray([[1.0, np.nan], [3.0, 5.0]], dtype=np.float32)
    filled = fill_nan_columns(x)
    assert filled[0, 1] == 5.0


def test_preprocess_iemocap_core_helpers_are_frozen():
    assert parse_session_id("Ses05F_impro01_F000") == 5
    assert normalize_emotion_label("hap") == 1
    assert normalize_emotion_label("exc") == 1
    assert normalize_emotion_label("xxx") is None
    validate_feature_recipe("mfcc_mobilevit_xs_distilbert_v1")
    with pytest.raises(ValueError):
        validate_feature_recipe("other")
