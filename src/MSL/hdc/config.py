"""Static-HDC protocol constants; no hyperparameter selection on test data."""

from MSL.models.encoders import LATENT_DIM, encoder_spec

HD_DIM = 1000
OUTPUT_DIM = LATENT_DIM
REFERENCE_URL = "https://github.com/QuanlingZhao/DATE-24-MultimodalHD/blob/main/MultimodalHD/src/encoder.py"


def sequence_layout(dataset: str, encoder_type: str) -> str:
    architecture = encoder_spec(dataset, encoder_type).encoder_type
    return "channels_first" if architecture == "temporal_conv_gru" else "time_first"
