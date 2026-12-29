"""Validate the native lowering contract separately from lazy checkpoint ingestion."""

import json
import math

from sima_lmm.hf.lfm3_audio import Lfm3AudioCheckpoint


PREPROCESSING = dict(
    feature_type="log_mel", sample_rate=16000, waveform_dtype="float32", channel_reduction="mean",
    n_mels=128, n_fft=400, win_length=400, hop_length=160, window="hann", window_periodic=True,
    center=False, normalized=False, onesided=True, power=2., f_min=0., f_max=8000.,
    mel_scale="slaney", mel_norm="slaney", log_base=10, logmel_floor=-12.,
    normalization={"type": "affine", "offset": 4., "divisor": 4.},
    padding={"side": "right", "mode": "constant", "value": 0., "minimum_samples": 400,
             "length_alignment_offset": 400, "length_alignment_multiple": 160},
)
CODEC = dict(n_q=12, fsq_levels=[8, 7, 6, 6], stft_n_fft=1280, stft_hop_length=320,
             stft_win_length=1280, stft_frame_stack=6, quantizer_dim=256, encoder_dim=512,
             sampling_rate=24000, sample_rate=24000, frame_samples=1920)


def validate_configuration(config: dict, codec: dict, generation: dict):
    if type(config.get("format_version")) is not int or config["format_version"] != 1:
        raise ValueError("Native LFM3 Audio requires format_version 1 audio prompting")
    for name, actual, expected in (("preprocessor", config["preprocessor"], PREPROCESSING),
                                   ("LiquidCodec", codec, CODEC)):
        for key, value in expected.items():
            if actual.get(key) != value:
                raise ValueError(f"Unsupported native LFM3 Audio {name}.{key}: expected {value!r}")
    for name in ("lfm", "depthformer"):
        for rotary in config[name]["rope_parameters"].values():
            if rotary.get("rope_type", "default") != "default":
                raise ValueError("Native LFM3 Audio currently supports default rotary frequencies only")
    local_rope = config["lfm"]["rope_parameters"].get("sliding_attention", {})
    if local_rope.get("partial_rotary_factor", 1.) != 1.:
        raise ValueError("Native LFM3 sliding attention requires full-head rotary embeddings")
    encoder_rope = config["encoder"]["lfm"]["rope_parameters"]
    if encoder_rope.get("rope_type", "default") != "default":
        raise ValueError("Native LFM3 encoder requires default rotary frequencies")
    if encoder_rope.get("partial_rotary_factor", 1.) != 1.:
        raise ValueError("Native LFM3 encoder requires full-head rotary embeddings")
    if config["lfm"].get("use_sandwich_norm") is not True:
        raise ValueError("Native LFM3 Audio requires explicit backbone sandwich norms")
    if config.get("maskgit_schedule", [4, 4, 4]) != [4, 4, 4]:
        raise ValueError("Native LFM3 Audio requires a [4, 4, 4] codebook reveal schedule")
    depth = config["depthformer"]
    if depth.get("use_sandwich_norm") is not False or any(kind != "full_attention" for kind in depth["layer_types"]):
        raise ValueError("Native LFM3 depth requires full bidirectional attention without sandwich norms")
    if depth["rope_parameters"].get("full_attention", {}).get("partial_rotary_factor", 1.) != 1.:
        raise ValueError("Native LFM3 depth requires full-head rotary embeddings")
    if generation.get("do_sample", False) or generation.get("repetition_penalty", 1.) != 1.:
        raise ValueError("Native LFM3 Audio currently requires greedy text without a repetition penalty")
    if set(generation.get("eos_token_id", [])) != {124900, 125014}:
        raise ValueError("Native LFM3 Audio requires the pinned text EOS token IDs")
    for key in ("audio_temperature", "audio_repetition_penalty"):
        value = generation.get(key)
        if not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Native LFM3 Audio requires positive finite {key}")
    if type(generation.get("audio_top_k")) is not int or not 1 <= generation["audio_top_k"] <= 2017:
        raise ValueError("Native LFM3 Audio audio_top_k must be in [1, 2017]")
    if type(generation.get("audio_repetition_window")) is not int or generation["audio_repetition_window"] < 0:
        raise ValueError("Native LFM3 Audio audio_repetition_window must be nonnegative")


def load_supported_checkpoint(directory):
    checkpoint = Lfm3AudioCheckpoint.from_directory(directory)
    generation = json.loads((checkpoint.directory / "generation_config.json").read_text())
    validate_configuration(checkpoint.config, checkpoint.detokenizer_source().config, generation)
    return checkpoint
