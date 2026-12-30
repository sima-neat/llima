import json
import logging
import numpy as np
from dataclasses import dataclass, field
from pathlib import Path

from sima_lmm.config.layer_id import LayerID
from sima_lmm.config.vlm_config import (
    GEMMA4_ASSISTANT_TARGETS, ModelFormat, SPECULATIVE_BUDGET, SpeculativeDecodingMethod, VisionArchType,
    UnifiedAudioConfig, VlmArchType, VlmConfig, model_file_type,
)
from sima_lmm.gguf.gguf_conversion import GgufModel
from sima_lmm.hf.hf_transformer import LocalHuggingFaceModel, find_file
from sima_lmm.model.base import BaseModel, EvalMode, FileGenMode, GenConfiguration
from sima_lmm.model.language_model import LanguageModel
from sima_lmm.model.vision_model import VisionModel
from sima_lmm.model.gemma4_audio_model import AudioModel
from sima_lmm.preproc.vlm_helper import Chat, VlmHelper
from sima_lmm.logging import sima_log_info


def _detect_speculative_method(model_config: dict) -> str:
    """Detect a draft model's speculative method from its loaded configuration."""
    if model_config.get("model_type") in GEMMA4_ASSISTANT_TARGETS:
        return SpeculativeDecodingMethod.GEMMA4_MTP

    architectures = model_config.get("architectures", [])
    if isinstance(architectures, str):
        architectures = [architectures]
    if "DFlashDraftModel" in architectures:
        return SpeculativeDecodingMethod.DFLASH
    if any("eagle3" in architecture.lower() for architecture in architectures):
        return SpeculativeDecodingMethod.EAGLE3

    raise ValueError(
        "Unsupported speculative draft configuration: "
        f"model_type={model_config.get('model_type')!r}, architectures={architectures!r}. "
        "Expected a Gemma4 MTP, EAGLE3, or DFlash draft model."
    )


@dataclass
class VisionLanguageModel(BaseModel):
    """Vision-language model implementation."""
    language_model: LanguageModel = field(init=False)

    def __post_init__(self):
        self.language_model = LanguageModel(
            self.cfg, self.language_model_name, sima_path=self.sima_path,
            hf_model=self.hf_model, vlm_helper=self.vlm_helper,
        )

    @staticmethod
    def from_hf_cache(
        model_name: str,
        hf_cache_path: Path | str,
        sima_path: Path | str,
        max_num_tokens: int,
        system_prompt: str | None = None,
        chat_template: str | None = None,
        override_language_group_size: int | None = None,
        override_language_future_token_mask_size: int = 1,
        return_logits: bool = False,
        quantize_embeddings: bool = False,
        quantize_kv_cache: bool = False,
        image_resolution: list[int] | None = None,
        target_model: "VisionLanguageModel | None" = None,
        speculative_block_size: int | None = None,
        max_audio_duration: int | None = None,
    ) -> "VisionLanguageModel":
        """Creates a VisionLanguageModel object from cached Hugging Face model.

        Args:
            model_name: File name prefix for the generated SiMa artifacts.
            hf_cache_path: Path to the cached Hugging Face model.
            sima_path: Path to the generated SiMa files.
            max_num_tokens: Maximum number of tokens, including both input and output tokens.
            system_prompt: System prompt.
            return_logits: Return logits at the last layer output instead of argmax token IDs.
            quantize_embeddings: True if embedding table is quantized.
            quantize_kv_cache: True if KV cache is quantized.
            target_model: Target VisionLanguageModel when constructing a draft model.
                Reuses its tokenizer when the draft has none. None for non-draft models.
            speculative_block_size: DFlash verification width (4, 8 or 16); defaults to 8.
            max_audio_duration: Maximum audio clip duration in seconds (1–30). Omit or use 0 to skip audio.
        Returns:
            A VisionLanguageModel object for file generation or evaluation.
        """
        model_format = model_file_type(Path(hf_cache_path))
        if model_format == ModelFormat.FORMAT_HF:
            hf_model = LocalHuggingFaceModel.create_from_directory(directory=hf_cache_path)
            model_config = hf_model.config
        else:
            assert model_format == ModelFormat.FORMAT_GGUF
            hf_model = GgufModel(hf_cache_path)
            model_config = hf_model.model_config

        if target_model is not None:
            speculative_method = _detect_speculative_method(model_config)

        vlm_cfg = VlmConfig.from_hf_config(
            model_format, hf_cache_path, model_config, image_resolution=image_resolution
        )
        if max_audio_duration is None or max_audio_duration == 0:
            vlm_cfg.audio_cfg = None
        else:
            if not 1 <= max_audio_duration <= 30:
                raise ValueError("max_audio_duration must be between 0 and 30 seconds")
            if vlm_cfg.audio_cfg is None:
                raise ValueError("max_audio_duration requires a model with an audio encoder")

        if vlm_cfg.lm_cfg.is_gemma4_unified_target:
            if override_language_group_size is None:
                override_language_group_size = 128
            # Keep the snapshot directory even when config.json links to the HF blob store.
            config_file = find_file(Path(hf_cache_path), "config.json", resolve=False)
            processor = json.loads(config_file.with_name("processor_config.json").read_text())
            image_budget = processor["image_processor"].get("max_soft_tokens", vlm_cfg.vm_cfg.max_soft_tokens)
            vlm_cfg.vm_cfg.max_soft_tokens = image_budget
            vlm_cfg.mm_cfg.mm_tokens_per_image = image_budget
            if isinstance(vlm_cfg.audio_cfg, UnifiedAudioConfig):
                vlm_cfg.audio_cfg.set_duration(max_audio_duration, processor)
        elif vlm_cfg.audio_cfg is not None:
            vlm_cfg.audio_cfg.max_tokens = max_audio_duration * 25

        # Set the token size and offsets for group processing.
        vlm_cfg.config_pipeline(
            system_prompt, chat_template, max_num_tokens, override_language_group_size,
            override_language_future_token_mask_size
        )

        vlm_cfg.pipeline_cfg.set_return_logits(return_logits)

        vlm_cfg.pipeline_cfg.set_quantize_embeddings(quantize_embeddings)
        vlm_cfg.pipeline_cfg.set_quantize_kv_cache(quantize_kv_cache)

        if target_model is not None:
            unified_target = target_model.cfg.lm_cfg.is_gemma4_unified_target
            if unified_target and speculative_method != SpeculativeDecodingMethod.GEMMA4_MTP:
                raise ValueError("Gemma 4 Unified requires a matching Unified MTP assistant")
            if speculative_method == SpeculativeDecodingMethod.GEMMA4_MTP:
                required_target = GEMMA4_ASSISTANT_TARGETS[model_config["model_type"]]
                if target_model.cfg.model_type != required_target:
                    raise ValueError(f"{model_config['model_type']} requires a {required_target} target")
                if unified_target and (
                    target_model.cfg.pipeline_cfg.input_token_group_size <= SPECULATIVE_BUDGET["gemma4_mtp_target"]
                ):
                    raise ValueError("Unified prefill group size must exceed the MTP verification width")
                if vlm_cfg.lm_cfg.speculative_decoding_cfg.backbone_hidden_size != target_model.cfg.lm_cfg.hidden_size:
                    raise ValueError(
                        "Gemma4 MTP assistant backbone hidden size does not match target hidden size: "
                        f"assistant={vlm_cfg.lm_cfg.speculative_decoding_cfg.backbone_hidden_size}, "
                        f"target={target_model.cfg.lm_cfg.hidden_size}"
                    )
                if vlm_cfg.lm_cfg.speculative_decoding_cfg.use_ordered_embeddings:
                    required_tensors = (
                        "masked_embedding.centroids.weight",
                        "masked_embedding.token_ordering",
                    )
                    missing_tensors = [
                        name for name in required_tensors if not hf_model.param_exists(name)
                    ]
                    if missing_tensors:
                        raise ValueError(
                            "Gemma4 ordered embeddings require checkpoint tensors: "
                            + ", ".join(missing_tensors)
                        )

            # Some draft models use target model's tokenization scheme.
            tokenizer_files = ("tokenizer_config.json", "tokenizer.json", "tokenizer.model")
            has_tokenizer = any(
                list(Path(hf_cache_path).rglob(f)) for f in tokenizer_files
            )
            if has_tokenizer:
                vlm_helper = VlmHelper(vlm_cfg, hf_cache_path)
            else:
                vlm_helper = target_model.vlm_helper

            if speculative_method == SpeculativeDecodingMethod.DFLASH:
                dflash_cfg = model_config["dflash_config"]
                budget = speculative_block_size or 8
                if target_model.cfg.pipeline_cfg.input_token_group_size <= budget:
                    raise ValueError(
                        "DFlash requires language_group_size > speculative_block_size"
                    )
                if (
                    target_model.cfg.pipeline_cfg.max_num_tokens
                    % target_model.cfg.pipeline_cfg.input_token_group_size
                ):
                    raise ValueError(
                        "DFlash requires max_num_tokens divisible by language_group_size"
                    )
                target_layer_ids = dflash_cfg["target_layer_ids"]
                mask_token_id = dflash_cfg["mask_token_id"]
                if not target_layer_ids or len(set(target_layer_ids)) != len(target_layer_ids) or any(
                    layer < 0 or layer >= target_model.cfg.lm_cfg.num_hidden_layers
                    for layer in target_layer_ids
                ):
                    raise ValueError("DFlash target_layer_ids must be nonempty, unique, and within the target layers")
                if not 0 <= mask_token_id < target_model.cfg.lm_cfg.token_cfg.vocab_size:
                    raise ValueError("DFlash mask_token_id must be within the target vocabulary")
                spec_cfg = dict(
                    method=speculative_method,
                    speculative_budget=budget,
                    target_layer_ids=target_layer_ids,
                    mask_token_id=mask_token_id,
                )
                target_model.cfg.lm_cfg.set_speculative_decoding_config(
                    dict(**spec_cfg, is_draft=False)
                )
                vlm_cfg.lm_cfg.set_speculative_decoding_config(
                    dict(**spec_cfg, is_draft=True)
                )
                for pipeline_cfg in (
                    target_model.cfg.pipeline_cfg,
                    vlm_cfg.pipeline_cfg,
                ):
                    if pipeline_cfg.future_token_mask_size == 1:
                        pipeline_cfg.set_future_token_mask_size(budget)
            else:
                if speculative_block_size is not None:
                    raise ValueError("--speculative_block_size is only valid for DFlash")
                target_model.configure_speculative_decoding(is_draft=False, method=speculative_method)
                budget_key = (
                    "gemma4_mtp_draft"
                    if speculative_method == SpeculativeDecodingMethod.GEMMA4_MTP else "draft"
                )
                vlm_cfg.lm_cfg.set_speculative_decoding_config(
                    dict(method=speculative_method, is_draft=True,
                         speculative_budget=SPECULATIVE_BUDGET[budget_key])
                )

        else:
            vlm_helper = VlmHelper(vlm_cfg, hf_cache_path)

        model = VisionLanguageModel(
            cfg=vlm_cfg,
            hf_model=hf_model,
            model_name=model_name,
            sima_path=Path(sima_path),
            vlm_helper=vlm_helper,
        )
        if target_model is not None and speculative_method == SpeculativeDecodingMethod.DFLASH:
            model.language_model.dflash_target_hf_model = target_model.hf_model
        return model

    def set_lora_adapter(self, lora_path: Path):
        lora_config = LocalHuggingFaceModel.load_lora_adapter(lora_path)
        self.cfg.lm_cfg.set_lora_adapter(lora_config)

    def configure_speculative_decoding(
        self,
        is_draft: bool = False,
        method: str = SpeculativeDecodingMethod.EAGLE3,
    ):
        if method == SpeculativeDecodingMethod.GEMMA4_MTP:
            budget_key = "gemma4_mtp_draft" if is_draft else "gemma4_mtp_target"
            # Every verification row needs a causal mask, even with exact-size cache buckets.
            if not is_draft and self.cfg.pipeline_cfg.future_token_mask_size == 1:
                self.cfg.pipeline_cfg.set_future_token_mask_size(SPECULATIVE_BUDGET[budget_key])
        else:
            budget_key = "draft" if is_draft else "target"
        speculative_budget = SPECULATIVE_BUDGET[budget_key]
        self.cfg.lm_cfg.set_speculative_decoding_config(
            dict(method=method, is_draft=is_draft, speculative_budget=speculative_budget)
        )

    def gen_files(
        self,
        gen_mode: FileGenMode = FileGenMode.ALL,
        *,
        gen_config: GenConfiguration,
        log_level: int = logging.NOTSET,
        num_processes: int = 1,
        resume: bool = False,
    ):
        """
        Generates files based on the provided file generation mode.

        Args:
            gen_mode: File generation mode.
            gen_config: Generation configuration of precision and lora for each layer.
                Layer IDs can be obtained using VlmConfig.get_layer_ids.
                The precision dict is a map from layer ID to precision for each layer to be
                processed. Unrecognized layer IDs will be ignored.  Layers that are not in the map
                will not be processed.
                The lora dict is a map from layer ID to lora graph mode for each layer.
            log_level: Logging level.
            resume: Generate the files only if it does not exist.
        """
        sima_log_info("Generating %s files...", gen_mode)

        precision = gen_config["precision"]

        config_path = self.sima_devkit_path / "vlm_config.json"
        if config_path.is_file():
            saved_audio = json.loads(config_path.read_text()).get("audio_cfg") or {}
            requested = self.cfg.audio_cfg.max_tokens if self.cfg.audio_cfg else None
            if saved_audio.get("max_tokens") != requested:
                raise ValueError(
                    f"Audio capacity differs from {config_path}. Use the original --max_audio_duration "
                    "or build in a fresh output directory."
                )

        if gen_mode == FileGenMode.DEVKIT:
            return self.gen_devkit_files(precision=precision, resume=resume)
        if not config_path.is_file():
            self.gen_devkit_files(precision=precision, resume=False)

        if self.cfg.vm_cfg is not None and self.cfg.is_supported_multimodal:
            # This model includes a vision model
            vision_model = VisionModel(
                self.cfg, self.vision_model_name,
                sima_path=self.sima_path, hf_model=self.hf_model
            )
            vision_model.gen_files(
                gen_mode, gen_config=gen_config, log_level=log_level,
                num_processes=num_processes, resume=resume
            )

        if self.cfg.audio_cfg is not None:
            AudioModel(self.cfg, self.model_name, sima_path=self.sima_path, hf_model=self.hf_model).gen_files(
                gen_mode, gen_config=gen_config, log_level=log_level,
                num_processes=num_processes, resume=resume,
            )

        self.language_model.gen_files(
            gen_mode, gen_config=gen_config, log_level=log_level,
            num_processes=num_processes, resume=resume
        )
        sima_log_info("%s files generation completed.", gen_mode)

    def evaluate(self, eval_mode: EvalMode, chat: Chat) -> str | np.ndarray:
        """Evaluates the model with the input query and the image in the specified mode.
        Args:
            eval_mode: Evaluation mode.
            query: User query.
            images: Paths to the images or preprocessed images in numpy array.
        Returns:
            Generated output text or output logits.
        """
        audio_inputs = None
        if chat.audios:
            if self.cfg.audio_cfg is None:
                raise ValueError("This model has no audio frontend")
            if not isinstance(self.cfg.audio_cfg, UnifiedAudioConfig):
                raise ValueError("Host audio evaluation requires a Gemma 4 Unified waveform projector")
            from sima_lmm.preproc.gemma4_unified import audio_frames
            audio_inputs = [audio_frames(path, self.cfg.audio_cfg) for path in chat.audios]
        audio_kwargs = {"audio_inputs": audio_inputs} if audio_inputs else {}
        prompt, input_idxs, images, positions = self.vlm_helper.preprocess(chat, **audio_kwargs)

        sima_log_info("prompt='%s'", prompt)
        sima_log_info("input_idxs=%s", input_idxs)

        # Run the model to generate output text.
        if eval_mode == EvalMode.HF:
            output_dict = self.hf_model.execute_hf(
                messages=chat.messages, images=chat.images,
                max_new_tokens=self.cfg.pipeline_cfg.max_num_tokens, device="cpu", **audio_kwargs
            )
            num_input_tokens = output_dict["input_ids"].shape[1]
            output_tokens = output_dict["output_tokens"]
            output_tokens = np.expand_dims(
                output_tokens[num_input_tokens:self.cfg.pipeline_cfg.max_num_tokens], axis=0
            )
            output_text = output_dict["generated_text"]
        else:
            ifms = [np.array([input_idxs])]
            if images is not None:
                if self.cfg.model_type == VlmArchType.VLM_GEMMA4_UNIFIED:
                    for image, xy in zip(images, positions, strict=True):
                        ifms.extend([image.astype(np.float32), xy])
                else:
                    ifms.extend(
                        [np.expand_dims(image, axis=0).astype(np.float32) for image in images]
                    )
            output_tokens = self.run_model(eval_mode, ifms, **audio_kwargs)
            if self.cfg.pipeline_cfg.return_logits:
                return output_tokens
            assert output_tokens.ndim == 2 and output_tokens.shape[0] == 1
            output_text = self.vlm_helper.decode(output_tokens[0].tolist())
        sima_log_info("output text=%s", output_text)
        return output_text

    def run_model(self, eval_mode: EvalMode, ifms: list[np.ndarray], *,
                  audio_inputs: list[np.ndarray] | None = None) -> list[np.ndarray]:
        embeddings_tensor, embeddings_scale = self.language_model.get_embeddings_tensor()
        if audio_inputs and self.cfg.audio_cfg is None:
            raise ValueError("This model has no audio frontend")
        if self.cfg.model_type == VlmArchType.VLM_GEMMA4_UNIFIED and (len(ifms) > 1 or audio_inputs):
            if len(ifms) % 2 != 1:
                raise ValueError("Unified image inputs require patches and positions for each image")
            projected = {self.vlm_helper.image_token_id: []}
            if self.cfg.audio_cfg is not None:
                projected[self.cfg.audio_cfg.token_id] = []
            if len(ifms) > 1:
                vision = VisionModel(self.cfg, self.vision_model_name, sima_path=self.sima_path, hf_model=self.hf_model)
                projected[self.vlm_helper.image_token_id] = [
                    vision.run_model(eval_mode, ifms[i:i + 2]) for i in range(1, len(ifms), 2)
                ]
            if audio_inputs:
                audio_model = AudioModel(self.cfg, self.model_name, sima_path=self.sima_path, hf_model=self.hf_model)
                projected[self.cfg.audio_cfg.token_id] = [
                    audio_model.run_model(eval_mode, [frames]) for frames in audio_inputs
                ]
            tokens = ifms[0][0].tolist()
            hidden = embeddings_tensor[tokens].copy()
            scales = embeddings_scale[tokens].copy() if embeddings_scale is not None else None
            counts = dict.fromkeys(projected, 0)
            spans = []
            at = 0
            while at < len(tokens):
                if tokens[at] in projected:
                    end = at + 1
                    while end < len(tokens) and tokens[end] == tokens[at]:
                        end += 1
                    kind = tokens[at]
                    if counts[kind] >= len(projected[kind]):
                        raise ValueError("Media placeholders exceed the supplied attachments")
                    outputs = projected[kind][counts[kind]]
                    rows = outputs[0].reshape(-1, hidden.shape[-1])
                    if len(rows) != end - at:
                        raise ValueError("Media placeholder count does not match projected rows")
                    hidden[at:end] = rows
                    if scales is not None:
                        scales[at:end] = outputs[1].reshape(-1, 1)
                    counts[kind] += 1
                    if kind == self.vlm_helper.image_token_id:
                        spans.append((at, end))
                    at = end
                else:
                    at += 1
            if any(counts[kind] != len(rows) for kind, rows in projected.items()):
                raise ValueError("Supplied attachment has no matching placeholder")
            inputs = [hidden[None, None]]
            if scales is not None:
                inputs.append(scales[None, None])
            return self.language_model.run_model(eval_mode, inputs,
                embeddings_tensor=embeddings_tensor, embedding_scales=embeddings_scale, image_spans=spans)
        if len(ifms) == 1:
            text_token_idxs = ifms[0]
            num_queries = text_token_idxs.shape[0]
            assert num_queries == 1, f"Only one query is supported. Got {num_queries}."

            input_embeds = np.array(
                [[[embeddings_tensor[x] for x in text_token_idxs[0]]]],
                dtype=embeddings_tensor.dtype
            )
            if embeddings_scale is not None:
                input_embedding_scales = embeddings_scale[text_token_idxs[0]][None, None]
        else:
            assert self.cfg.vm_cfg is not None
            assert len(ifms) == 2
            text_token_idxs, image_tensor = ifms
            num_queries = text_token_idxs.shape[0]
            assert num_queries == 1, f"Only one query is supported. Got {num_queries}."

            if not self.cfg.is_supported_multimodal:
                raise NotImplementedError(
                    f"Evaluating {self.cfg.model_type} with image is not supported."
                )

            vision_model = VisionModel(
                self.cfg, self.vision_model_name, sima_path=self.sima_path
            )
            vision_outputs = vision_model.run_model(eval_mode, [image_tensor])
            vision_proj = vision_outputs[0]
            input_embeds = self.vlm_helper.multimodal_concat(
                text_token_idxs[0], [vision_proj], embeddings_tensor
            )
            input_embeds = np.expand_dims(input_embeds, axis=(0, 1))
            if embeddings_scale is not None:
                vision_scale = vision_outputs[1]
                input_embedding_scales = self.vlm_helper.multimodal_concat(
                    text_token_idxs[0], [vision_scale], embeddings_scale
                )
                input_embedding_scales = np.expand_dims(
                    input_embedding_scales, axis=(0, 1)
                )

        language_ifms = [input_embeds]
        if embeddings_scale is not None:
            language_ifms.append(input_embedding_scales)
        return self.language_model.run_model(
            eval_mode,
            language_ifms,
            embeddings_tensor=embeddings_tensor,
            embedding_scales=embeddings_scale,
        )

    def get_language_embeddings_tensor(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        return self.language_model.get_input_embeddings_tensor()

    def get_language_per_layer_embeddings_tensor(self) -> tuple[np.ndarray, np.ndarray | None]:
        return self.language_model.get_per_layer_embeddings_tensor()
