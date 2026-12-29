"""Static compiler-unit planning for LFM3 Audio, with BF16 state interfaces."""

from copy import deepcopy
from pathlib import Path

from sima_lmm.config.vlm_config import ModelFormat, VlmConfig
from sima_lmm.hf.lfm3_audio import Lfm3AudioCheckpoint, lfm3_configuration
from sima_lmm.model.language_conv_model import LanguageConvModel
from sima_lmm.model.language_pre_model import LanguagePreModel
from sima_lmm.model.lfm2_audio_compiler import AudioCompileUnit
from sima_lmm.model.lfm2_audio_model import (
    AudioAdapterModel, AudioCacheModel, AudioFinalConvModel, AudioLanguagePostModel, AudioProjectionModel,
)
from sima_lmm.model.lfm3_audio_model import (
    Lfm3AudioPreModel, Lfm3AudioDepthModel, Lfm3AudioSubsamplingModel, Lfm3CodecInputModel,
    Lfm3AudioBackbonePreModel, Lfm3AudioBackboneConvModel,
    Lfm3AudioBackbonePostModel, Lfm3AudioBackboneFinalModel,
)


def plan_lfm3_audio_components(checkpoint: Lfm3AudioCheckpoint, output: Path, *, context_length=1024,
                               group_size=64, audio_frames=1501, decoder_frames=1):
    for name, value in (("context_length", context_length), ("group_size", group_size),
                        ("audio_frames", audio_frames), ("decoder_frames", decoder_frames)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if group_size > context_length:
        raise ValueError("group_size cannot exceed context_length")
    if audio_frames < 9:
        raise ValueError("audio_frames must be at least 9 for the native encoder attention mask")
    units = []

    def add(component, role, model):
        units.append(AudioCompileUnit(component, role, model))

    def language(component, source, cfg, lengths, capacity):
        cfg = deepcopy(cfg)
        cfg.pipeline_cfg.max_num_tokens = capacity
        cfg.pipeline_cfg.future_token_mask_size = capacity
        cfg.pipeline_cfg.quantize_embeddings = cfg.pipeline_cfg.quantize_kv_cache = False
        pre = Lfm3AudioPreModel if source.config["model_type"] == "lfm3" else LanguagePreModel
        if component == "backbone":
            pre = Lfm3AudioBackbonePreModel
        conv = Lfm3AudioBackboneConvModel if component == "backbone" else LanguageConvModel
        post = Lfm3AudioBackbonePostModel if component == "backbone" else AudioLanguagePostModel
        final = Lfm3AudioBackboneFinalModel if component == "backbone" else AudioFinalConvModel
        for length in sorted(set(lengths)):
            for index, kind in enumerate(cfg.lm_cfg.layer_types):
                prefix = f"{component}_n{length}_layer{index}"
                common = dict(sima_path=output, hf_model=source, num_tokens=length, layer_idx=index)
                if kind == "conv":
                    add(component, "conv", conv(cfg, prefix + "_conv", final_softcapping=None, **common))
                    if index == cfg.lm_cfg.num_hidden_layers - 1:
                        add(component, "final", final(cfg, prefix + "_final", final_softcapping=None, **common))
                else:
                    add(component, "pre", pre(cfg, prefix + "_pre", **common))
                    add(component, "post", post(cfg, prefix + "_post", final_softcapping=None, **common))
            add(component, "cache", AudioCacheModel(cfg, f"{component}_n{length}_cache{capacity}", sima_path=output,
                                                    hf_model=source, num_tokens=length, token_idx=capacity - length,
                                                    logit_softcapping=None))

    cfg = lfm3_configuration(checkpoint.backbone_config, checkpoint.directory)
    backbone = checkpoint.language_backbone()
    language("backbone", backbone, cfg, [1, group_size], context_length)
    source = checkpoint.audio_source()
    for index in range(cfg.lm_cfg.lm_head_num_splits):
        begin = index * cfg.lm_cfg.lm_head_split_dim
        end = min(begin + cfg.lm_cfg.lm_head_split_dim, cfg.lm_cfg.token_cfg.vocab_size)
        add("backbone", "text_head", AudioProjectionModel(cfg, f"backbone_text_head{index}", sima_path=output,
            hf_model=source, num_tokens=1, input_dim=cfg.lm_cfg.hidden_size,
            weight_name="lfm.model.embed_tokens.weight", output_begin=begin, output_end=end))

    encoder = checkpoint.encoder_backbone()
    encoder_cfg = VlmConfig.from_hf_config(ModelFormat.FORMAT_HF, checkpoint.directory, encoder.config)
    encoder_cfg.lm_cfg.layer_types = ["sliding_attention" if kind == "full_attention" else kind
                                    for kind in encoder_cfg.lm_cfg.layer_types]
    encoder_cfg.lm_cfg.attn_cfg.swa_enable = True
    encoder_cfg.lm_cfg.attn_cfg.sliding_window = checkpoint.config["encoder"]["sliding_window"]
    encoded = (audio_frames + 7) // 8
    language("encoder", encoder, encoder_cfg, [encoded], encoded)
    add("encoder", "subsampling", Lfm3AudioSubsamplingModel(cfg, f"encoder_subsampling_f{audio_frames}",
        sima_path=output, hf_model=source, input_frames=audio_frames,
        feature_size=checkpoint.config["encoder"]["dim_in"], channels=checkpoint.config["encoder"]["dim_conv"]))
    add("encoder", "adapter", AudioAdapterModel(cfg, f"encoder_n{encoded}_adapter", sima_path=output,
        hf_model=source, num_tokens=encoded, input_dim=encoder.config["hidden_size"], base_name="mlp.model"))

    depth = checkpoint.depth_backbone()
    depth_cfg = lfm3_configuration(depth.config, checkpoint.directory)
    add("depth", "input", AudioProjectionModel(cfg, "depth_input", sima_path=output, hf_model=source,
        num_tokens=1, input_dim=cfg.lm_cfg.hidden_size, weight_name="depth_linear.weight"))
    add("depth", "prediction", Lfm3AudioDepthModel(depth_cfg, "depth_prediction", sima_path=output,
        hf_model=depth, num_slots=checkpoint.config["codebooks"], with_heads=True))

    decoder = checkpoint.detokenizer_backbone()
    decoder_cfg = lfm3_configuration(decoder.config, decoder.hf_cache)
    tokens = decoder_frames * 6
    capacity = max(128, tokens + decoder_cfg.lm_cfg.attn_cfg.sliding_window - 1)
    language("detokenizer", decoder, decoder_cfg, [tokens], capacity)
    decoder_source = checkpoint.detokenizer_source()
    add("detokenizer", "input", Lfm3CodecInputModel(decoder_cfg, "detokenizer_input", sima_path=output,
        hf_model=decoder_source, num_tokens=decoder_frames))
    add("detokenizer", "spectrum", AudioProjectionModel(decoder_cfg, f"detokenizer_n{tokens}_spectrum", sima_path=output,
        hf_model=decoder_source, num_tokens=tokens, input_dim=512, weight_name="decoder.lin.weight"))
    return units
