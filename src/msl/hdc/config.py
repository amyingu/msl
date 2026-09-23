"""MultimodalHD-encoder baseline constants."""

from msl.encoders import LATENT_DIM, encoder_spec

HD_DIM = 1000
OUTPUT_DIM = LATENT_DIM
PROTOCOL_NAME = "msl_multimodalhd_preencoded_v3"
CACHE_VERSION = "multimodalhd-packed-cache-v1"
RUN_DIRNAME = "hdc_multimodalhd"
REFERENCE_URL = "https://github.com/QuanlingZhao/DATE-24-MultimodalHD/blob/main/MultimodalHD/src/encoder.py"
REFERENCE_COMMIT = "229aaa0c8ed4c3c6259b02317dbaebc4caed9064"


def sequence_layout(dataset: str, encoder_type: str) -> str:
    architecture = encoder_spec(dataset, encoder_type).encoder_type
    return "channels_first" if architecture == "temporal_conv_gru" else "time_first"
