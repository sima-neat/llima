"""Generate the native graph regression matrix for one installed LLiMa revision."""

import argparse
import gc
import hashlib
import importlib.metadata
import json
import logging
import os
from collections import defaultdict
from pathlib import Path

import sima_lmm

from sima_lmm.model import FileGenMode, FileGenPrecision, VisionLanguageModel
from sima_lmm.model.language_cache_model import LanguageCacheModel
from sima_lmm.model.language_conv_model import LanguageConvModel
from sima_lmm.model.language_draft_fc_model import LanguageDraftFCModel
from sima_lmm.model.language_per_layer_model import LanguagePerLayerModel
from sima_lmm.model.language_post_model import LanguagePostModel
from sima_lmm.model.language_pre_model import LanguagePreModel
from sima_lmm.model.vision_model import VisionModel
from tests.compilation.cases import GRAPH_REGRESSION_CASES, GraphRegressionCase
from tests.compilation.helpers.model_factory import (
    load_hf_model,
    load_speculative_draft_model,
)


LAYER_IDX = 0
TOKEN_IDX = 2
NUM_TOKENS = 1


def _standard_models(
    case: GraphRegressionCase, vlm_model: VisionLanguageModel
) -> tuple[list[object], FileGenPrecision]:
    cfg = vlm_model.cfg
    if case.component == "pre":
        model = LanguagePreModel(
            cfg,
            f"{vlm_model.model_name}_language_n{NUM_TOKENS}_pre_layer{case.layer_index}",
            sima_path=vlm_model.sima_path,
            hf_model=vlm_model.hf_model,
            num_tokens=NUM_TOKENS,
            layer_idx=case.layer_index,
        )
    elif case.component == "cache":
        model = LanguageCacheModel(
            cfg,
            f"{vlm_model.model_name}_language_n{NUM_TOKENS}_cache_token{LAYER_IDX}",
            sima_path=vlm_model.sima_path,
            hf_model=vlm_model.hf_model,
            num_tokens=NUM_TOKENS,
            token_idx=LAYER_IDX,
            logit_softcapping=cfg.lm_cfg.attn_logit_softcapping,
        )
    elif case.component == "post":
        model = LanguagePostModel(
            cfg,
            f"{vlm_model.model_name}_language_n{NUM_TOKENS}_post_layer{case.layer_index}",
            sima_path=vlm_model.sima_path,
            hf_model=vlm_model.hf_model,
            num_tokens=NUM_TOKENS,
            layer_idx=case.layer_index,
            final_softcapping=None,
        )
    elif case.component == "linear":
        from sima_lmm.model.language_linear_model import LanguageLinearModel

        model = LanguageLinearModel(
            cfg,
            f"{vlm_model.model_name}_language_n{NUM_TOKENS}_layer{case.layer_index}_linear",
            sima_path=vlm_model.sima_path,
            hf_model=vlm_model.hf_model,
            num_tokens=NUM_TOKENS,
            layer_idx=case.layer_index,
        )
    elif case.component == "per_layer":
        model = LanguagePerLayerModel(
            cfg,
            f"{vlm_model.model_name}_language_n{NUM_TOKENS}_per_layer",
            sima_path=vlm_model.sima_path,
            hf_model=vlm_model.hf_model,
            num_tokens=NUM_TOKENS,
        )
    elif case.component == "conv":
        model = LanguageConvModel(
            cfg,
            f"{vlm_model.model_name}_language_n{NUM_TOKENS}_layer{LAYER_IDX}_conv",
            sima_path=vlm_model.sima_path,
            hf_model=vlm_model.hf_model,
            num_tokens=NUM_TOKENS,
            layer_idx=LAYER_IDX,
            final_softcapping=cfg.lm_cfg.final_logit_softcapping,
        )
    elif case.component == "audio":
        from sima_lmm.model.gemma4_audio_model import AudioModel

        audio = AudioModel(cfg, vlm_model.model_name, sima_path=vlm_model.sima_path, hf_model=vlm_model.hf_model)
        num_parts = len(cfg.get_audio_model_names(vlm_model.model_name))
        indices = (0,) if num_parts == 1 else (0, num_parts // 2, num_parts - 1)
        return [audio._get_part_model(i) for i in indices], FileGenPrecision.BF16
    elif case.component == "vision":
        vision_model = VisionModel(
            cfg,
            vlm_model.vision_model_name,
            sima_path=vlm_model.sima_path,
            hf_model=vlm_model.hf_model,
        )
        num_layers = vision_model.cfg.num_vision_layers
        if num_layers == 1:
            return [vision_model._get_part_model(0)], FileGenPrecision.BF16
        if num_layers < 3:
            raise ValueError(f"{case.id}: vision regression needs at least three layers")
        digest = hashlib.sha256(case.id.encode("utf-8")).digest()
        seed = int.from_bytes(digest[:8], "big")
        middle_layer = 1 + seed % (num_layers - 2)
        indices = (0, middle_layer)
        if cfg.model_type == "vlm-smolvlm":
            indices += (num_layers - 1,)
        models = [vision_model._get_part_model(index) for index in indices]
        return models, FileGenPrecision.BF16
    else:
        raise ValueError(f"Unsupported standard native graph component: {case.component}")

    return [model], FileGenPrecision.BF16


def _speculative_model(
    case: GraphRegressionCase, draft_model: VisionLanguageModel
) -> tuple[object, FileGenPrecision]:
    cfg = draft_model.cfg
    num_tokens = cfg.lm_cfg.speculative_decoding_cfg.speculative_budget
    if case.component == "pre":
        model = LanguagePreModel(
            cfg,
            f"{draft_model.model_name}_language_n{num_tokens}_pre_layer{LAYER_IDX}",
            sima_path=draft_model.sima_path,
            hf_model=draft_model.hf_model,
            num_tokens=num_tokens,
            layer_idx=LAYER_IDX,
        )
    elif case.component == "cache":
        model = LanguageCacheModel(
            cfg,
            f"{draft_model.model_name}_language_n{num_tokens}_cache_token{TOKEN_IDX}",
            sima_path=draft_model.sima_path,
            hf_model=draft_model.hf_model,
            num_tokens=num_tokens,
            token_idx=TOKEN_IDX,
            logit_softcapping=cfg.lm_cfg.attn_logit_softcapping,
        )
    elif case.component == "post":
        model = LanguagePostModel(
            cfg,
            f"{draft_model.model_name}_language_n{num_tokens}_post_layer{LAYER_IDX}",
            sima_path=draft_model.sima_path,
            hf_model=draft_model.hf_model,
            num_tokens=num_tokens,
            layer_idx=LAYER_IDX,
            final_softcapping=cfg.lm_cfg.final_logit_softcapping,
        )
    elif case.component == "draft_fc":
        model = LanguageDraftFCModel(
            cfg,
            f"{draft_model.model_name}_language_n{num_tokens}_draft_fc",
            sima_path=draft_model.sima_path,
            hf_model=draft_model.hf_model,
            num_tokens=num_tokens,
        )
    else:
        raise ValueError(f"Unsupported speculative native graph component: {case.component}")

    return model, FileGenPrecision.BF16


def _record_models(
    manifest: dict,
    case: GraphRegressionCase,
    models: list[object],
    output_dir: Path,
) -> None:
    graph_paths = [Path(model.sdk_fp_file_name).resolve() for model in models]
    missing_paths = [path for path in graph_paths if not path.is_file()]
    if missing_paths:
        raise FileNotFoundError(
            f"native graph was not generated for {case.id}: {missing_paths}"
        )
    manifest["cases"][case.id] = {
        "component": case.component,
        "mode": case.mode,
        "status": "available",
        "graph_paths": [
            str(path.relative_to(output_dir.resolve())) for path in graph_paths
        ],
    }
    if case.component in ("vision", "audio"):
        manifest["cases"][case.id]["layer_indices"] = [model.layer_idx for model in models]
    print(f"Generated {case.id}: {len(graph_paths)} native graphs", flush=True)


def _record_unavailable(
    manifest: dict,
    cases: list[GraphRegressionCase],
    error: Exception,
) -> None:
    reason = f"{type(error).__name__}: {error}"
    for case in cases:
        manifest["cases"][case.id] = {
            "component": case.component,
            "mode": case.mode,
            "status": "unavailable",
            "reason": reason,
        }
        print(
            f"Informative baseline native graph unavailable for {case.id}: {reason}",
            flush=True,
        )


def _generate_standard_cases(
    cases: list[GraphRegressionCase],
    model_inputs_path: Path,
    output_dir: Path,
    manifest: dict,
    allow_informative_unavailable: bool,
) -> None:
    grouped: dict[tuple, list[GraphRegressionCase]] = defaultdict(list)
    for case in cases:
        grouped[(case.model_folder, case.image_resolution)].append(case)

    for group_index, ((model_folder, image_resolution), group_cases) in enumerate(
        grouped.items()
    ):
        model_output = output_dir / f"standard-{group_index}"
        try:
            vlm_model = load_hf_model(
                model_folder,
                model_output,
                model_inputs_path,
                image_resolution=image_resolution,
                max_audio_duration=30 if any(case.component == "audio" for case in group_cases) else None,
            )
        except Exception as error:
            if not allow_informative_unavailable or any(
                case.mode != "informative" for case in group_cases
            ):
                raise
            _record_unavailable(manifest, group_cases, error)
            continue

        for case in group_cases:
            try:
                models, precision = _standard_models(case, vlm_model)
                for model in models:
                    model.gen_files(
                        FileGenMode.SOURCE_TO_FP,
                        layer_cfg={"precision": precision},
                        log_level=logging.WARNING,
                        resume=False,
                    )
                _record_models(manifest, case, models, output_dir)
            except Exception as error:
                if (
                    not allow_informative_unavailable
                    or case.mode != "informative"
                ):
                    raise
                _record_unavailable(manifest, [case], error)
        del vlm_model
        gc.collect()


def _generate_speculative_cases(
    cases: list[GraphRegressionCase],
    model_inputs_path: Path,
    output_dir: Path,
    manifest: dict,
    allow_informative_unavailable: bool,
) -> None:
    grouped: dict[tuple[str, str], list[GraphRegressionCase]] = defaultdict(list)
    for case in cases:
        assert case.target_model_folder is not None
        grouped[(case.target_model_folder, case.model_folder)].append(case)

    for group_index, ((target_folder, draft_folder), group_cases) in enumerate(
        grouped.items()
    ):
        model_output = output_dir / f"speculative-{group_index}"
        try:
            draft_model = load_speculative_draft_model(
                target_folder,
                draft_folder,
                model_output,
                model_inputs_path,
            )
        except Exception as error:
            if not allow_informative_unavailable or any(
                case.mode != "informative" for case in group_cases
            ):
                raise
            _record_unavailable(manifest, group_cases, error)
            continue

        for case in group_cases:
            try:
                model, precision = _speculative_model(case, draft_model)
                model.gen_files(
                    FileGenMode.SOURCE_TO_FP,
                    layer_cfg={"precision": precision},
                    log_level=logging.WARNING,
                    resume=False,
                )
                _record_models(manifest, case, [model], output_dir)
            except Exception as error:
                if (
                    not allow_informative_unavailable
                    or case.mode != "informative"
                ):
                    raise
                _record_unavailable(manifest, [case], error)
        del draft_model
        gc.collect()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-inputs-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifest-output", type=Path, required=True)
    parser.add_argument("--expected-package-root", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--allow-informative-unavailable", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    module_path = Path(sima_lmm.__file__).resolve()
    expected_package_root = args.expected_package_root.resolve()
    if expected_package_root not in module_path.parents:
        raise RuntimeError(
            f"sima_lmm imported from {module_path}, outside {expected_package_root}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=False)
    enabled_cases = [
        case for case in GRAPH_REGRESSION_CASES if case.mode != "disabled"
    ]
    manifest = {
        "revision": args.revision,
        "package_version": importlib.metadata.version("sima-lmm"),
        "package_path": str(module_path),
        "allow_informative_unavailable": args.allow_informative_unavailable,
        "cases": {},
    }
    print(
        f"Generating native graph for revision {manifest['revision']} with "
        f"sima-lmm {manifest['package_version']} from {manifest['package_path']}",
        flush=True,
    )

    standard_cases = [
        case for case in enabled_cases if case.target_model_folder is None
    ]
    speculative_cases = [
        case for case in enabled_cases if case.target_model_folder is not None
    ]
    _generate_standard_cases(
        standard_cases,
        args.model_inputs_path,
        args.output_dir,
        manifest,
        args.allow_informative_unavailable,
    )
    _generate_speculative_cases(
        speculative_cases,
        args.model_inputs_path,
        args.output_dir,
        manifest,
        args.allow_informative_unavailable,
    )

    expected_ids = {case.id for case in enabled_cases}
    if set(manifest["cases"]) != expected_ids:
        raise RuntimeError("Generated native graph manifest does not match enabled case matrix")
    args.manifest_output.write_text(
        json.dumps(manifest, indent=2) + os.linesep,
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
