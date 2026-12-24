# Probe whether host environment is set up by importing one afe symbol
import sys
try:
    from afe.apis.error_handling_variables import enable_verbose_error_messages
except ImportError:
    print("Missing sima-frontend library.  "
          "Activate the Model Compiler environment before running llima-compile.", file=sys.stderr
    )
    sys.exit(-1)
import argparse
import logging
from pathlib import Path
import psutil
from time import monotonic

from sima_lmm.config.layer_id import LayerID
from sima_lmm.hf.hf_transformer import LocalHuggingFaceModel
from sima_lmm.host.configuration_helper import (
    _abort, default_configuration, read_configuration_file, read_episode_instruction
)
from sima_lmm.host.compile_lora_adapter import compile_lora_adapter
from sima_lmm.model import FileGenMode, FileGenPrecision, VisionLanguageModel
from sima_lmm.model.action.action_model import ActionModel
from sima_lmm.model.action.family import ActionCompileOptions, check_family_options, find_action_family

def _print_precisions(precision: dict[LayerID, FileGenPrecision], for_quantize: bool):
    """
    Print diagnostic message about layers and precisions that will be processed.

    Args:
        precision: Layers to be compiled and their precision.
        for_quantize: Whether quantization will be performed.  If False,
            then precision is irrelevant, so only layer IDs will be displayed.
    """
    messages = []
    for layer_id, layer_p in precision.items():
        layer_text = f"{layer_id.part}_{layer_id.part_idx}"
        if for_quantize:
            # Show the precision after each layer.  Add spaces for column alignment.
            layer_text = f"  {layer_text:17} {layer_p}\n"
        else:
            layer_text = f"  {layer_text}\n"
        messages.append(layer_text)

    action_text = "quantized" if for_quantize else "compiled"
    message = f"Layers that will be {action_text}:\n" + "".join(messages)
    print(message, flush=True)


def gen_files(
    num_processes: int, resume: bool, model_path: Path, lora_path: Path | None,
    output_path: Path, file_gen_mode: FileGenMode, configuration_path: Path | None,
    system_prompt: str | None, chat_template: str | None, max_num_tokens: int,
    language_group_size: int, future_token_mask_size: int,
    quantize_embeddings: bool, quantize_kv_cache: bool, return_logits: bool,
    log_level: int, image_resolution: list[int] | None, draft_model_path: Path | None,
    draft_output_path: Path | None, speculative_block_size: int | None = None,
    max_audio_duration: int | None = None,
    action_options: ActionCompileOptions | None = None,
):
    enable_verbose_error_messages()
    if model_path.is_dir() and find_action_family(model_path) is not None:
        # Action models derive their prefix width, context and caches from the checkpoint.
        not_applicable = [name for name, given in (
            ("max_num_tokens", max_num_tokens is not None),
            ("language_group_size", language_group_size is not None),
            ("future_token_mask_size", future_token_mask_size is not None),
            ("quantize_kv_cache", bool(quantize_kv_cache)),
            ("return_logits", bool(return_logits)),
            ("system_prompt", system_prompt is not None),
            ("chat_template", chat_template is not None),
            ("image_resolution", image_resolution is not None),
            ("draft_model_path", draft_model_path is not None),
            ("speculative_block_size", speculative_block_size is not None),
            ("lora_path", lora_path is not None),
        ) if given]
        if not_applicable:
            _abort(
                f"{', '.join(not_applicable)} do not apply to action-model checkpoints: the prefix, "
                "context and BF16 K/V cache come from the checkpoint"
            )
        model = ActionModel.from_checkpoint(
            model_path, output_path / "sima_files", action_options or ActionCompileOptions(),
            quantize_embeddings=bool(quantize_embeddings),
        )
        if configuration_path is None:
            configuration = default_configuration(model)
        else:
            configuration = read_configuration_file(model, configuration_path)
            if model.family.episode_recording() is not None:
                model.episode_instruction = read_episode_instruction(model, configuration_path)
                model.configuration_file = configuration_path
        configuration = model.resolve_precisions(configuration, from_hook=configuration_path is not None)
        _gen_model_files(
            model, configuration, file_gen_mode, configuration_path, num_processes, log_level, resume
        )
        return
    if action_options is not None:
        _abort(f"{model_path} is not an action-model checkpoint; action options do not apply")

    models = list()

    base_model = VisionLanguageModel.from_hf_cache(
        hf_cache_path=model_path,
        model_name=model_path.name,
        sima_path=Path(output_path / "sima_files"),
        max_num_tokens=max_num_tokens,
        system_prompt=system_prompt,
        chat_template=chat_template,
        override_language_group_size=language_group_size,
        override_language_future_token_mask_size=future_token_mask_size,
        return_logits=return_logits,
        quantize_embeddings=quantize_embeddings,
        quantize_kv_cache=quantize_kv_cache,
        image_resolution=image_resolution,
        max_audio_duration=max_audio_duration,
    )
    models.append(base_model)

    # Check if LoRA adapter is needed.
    if lora_path is not None:
        base_model.set_lora_adapter(lora_path)

    # Check if draft model is provided
    if draft_model_path is not None:
        draft_model = VisionLanguageModel.from_hf_cache(
            hf_cache_path=draft_model_path,
            model_name=draft_model_path.name,
            sima_path=Path(draft_output_path / "sima_files"),
            max_num_tokens=max_num_tokens,
            system_prompt=system_prompt,
            chat_template=chat_template,
            override_language_group_size=language_group_size,
            override_language_future_token_mask_size=future_token_mask_size,
            return_logits=return_logits,
            quantize_embeddings=quantize_embeddings,
            quantize_kv_cache=quantize_kv_cache,
            image_resolution=image_resolution,
            target_model=base_model,
            speculative_block_size=speculative_block_size,
        )
        models.append(draft_model)

    configurations = [
        default_configuration(model) if configuration_path is None
        else read_configuration_file(model, configuration_path)
        for model in models
    ]
    if file_gen_mode != FileGenMode.DEVKIT and not any(c["precision"] for c in configurations):
        _abort(
            f"Configuration {configuration_path or '(default)'} selects no components. "
            "Return {'compile': True} for at least one component."
        )

    for model, gen_config in zip(models, configurations):
        _gen_model_files(
            model, gen_config, file_gen_mode, configuration_path, num_processes, log_level, resume,
            check_selection=False,
        )


def _gen_model_files(
    model, gen_config, file_gen_mode: FileGenMode, configuration_path: Path | None,
    num_processes: int, log_level: int, resume: bool, check_selection: bool = True,
):
    """Run the compiler passes of one model."""
    if check_selection and file_gen_mode != FileGenMode.DEVKIT and not gen_config["precision"]:
        _abort(
            f"Configuration {configuration_path or '(default)'} selects no components. "
            "Return {'compile': True} for at least one component."
        )
    if file_gen_mode == FileGenMode.ALL:
        modes = [FileGenMode.DEVKIT]
        if (
            isinstance(model.hf_model, LocalHuggingFaceModel)
            and not model.hf_model.is_compressed_tensors_model()
        ):
            modes.extend([FileGenMode.SOURCE_TO_FP, FileGenMode.FP_TO_QUANT])
        else:
            modes.append(FileGenMode.SOURCE_TO_QUANT)
        modes.append(FileGenMode.MODEL_SDK_COMPILE)
    else:
        modes = [file_gen_mode]

    _print_precisions(gen_config["precision"], FileGenMode.SOURCE_TO_QUANT in modes or FileGenMode.FP_TO_QUANT in modes)

    for mode in modes:
        model.gen_files(
            mode, gen_config=gen_config, log_level=log_level, num_processes=num_processes,
            resume=resume
        )
        print(f"Generated mode={mode.name} files for {model.model_name}", flush=True)
    notice = model.package_notice() if FileGenMode.MODEL_SDK_COMPILE in modes else None
    if notice:
        print(notice, flush=True)

def _safe_resolve(p: Path) -> Path:
    """
    Resolve a path to an absolute path.
    """
    try:
        p = p.resolve(strict=False)
    except OSError:
        # This error is possible in Python 3.12 and earlier
        _abort(f"Too many levels of symbolic links in {p}")

    return p


def check_output_path_conflict(model_path: Path, output_path: Path):
    """
    Check if output_path is model_path or is a subdirectory thereof.
    If true, abort with a user error.
    """
    model_path = _safe_resolve(model_path)
    output_path = _safe_resolve(output_path)
    if output_path.is_relative_to(model_path):
        _abort(
            "Output path must not be input path or a subdirectory of it.\n"
            "Change directory or use -o to specify a different output path."
        )


# Association from command line argument names to FileGenMode enum values.
_FILE_GEN_MODE_OPTIONS: list[tuple[str, FileGenMode]] = [
    ("source_to_fp", FileGenMode.SOURCE_TO_FP),
    ("fp_to_quant", FileGenMode.FP_TO_QUANT),
    ("model_sdk", FileGenMode.SOURCE_TO_QUANT),
    ("compile", FileGenMode.MODEL_SDK_COMPILE),
    ("devkit", FileGenMode.DEVKIT)
]

# Association from command line logging levels to numbers used by the logging API.
_LOGGING_LEVELS: dict[str, int] = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL
}


def main():
    parser = argparse.ArgumentParser(description="Vision and Language Model compiler")
    parser.add_argument(
        "model_path", type=Path,
        help="Path of GGUF model file or HuggingFace model directory"
    )
    parser.add_argument(
        "-o", "--output", type=Path,
        help="Directory to write output files into (default: file name of model_path)"
    )
    parser.add_argument("-j", "--jobs", type=int, help="Number of concurrent compiler processes")
    parser.add_argument(
        "--log_level", metavar="LEVEL", default="WARNING",
        help="Set the logging verbosity level (default: WARNING)"
    )

    group = parser.add_argument_group("Options to run only one compiler pass")
    egroup = group.add_mutually_exclusive_group()
    egroup.add_argument(
        "--source_to_fp", action="store_true", help="Compile to floating-point Model SDK files"
    )
    egroup.add_argument(
        "--fp_to_quant", action="store_true", help="Quantize floating-point Model SDK files"
    )
    egroup.add_argument(
        "--model_sdk", action="store_true", help="Compile directly to Model SDK files"
    )
    egroup.add_argument(
        "--compile", action="store_true", help="Compile quantized Model SDK files to machine code"
    )
    egroup.add_argument(
        "--devkit", action="store_true",
        help="Produce additional files used for running model on devkit"
    )

    group = parser.add_argument_group("Model compilation parameters")
    group.add_argument(
        "--max_num_tokens", type=int, metavar="N", default=None,
        help="Maximum number of input tokens that the model will support; "
             "must be a multiple of 1024 (default: 4096)"
    )
    group.add_argument(
        "--language_group_size", type=int, metavar="N", default=None,
        help="Compile models for a multiple of this many tokens.  "
             "Reduces compiled code size at the cost of runtime overhead for padding tokens.  "
             "(default: 128)"
    )
    group.add_argument(
        "--future_token_mask_size", type=int, metavar="N", default=None,
        help="Size of token mask.  "
             "Token masks reduce compiled code size at the cost of redundant computation by "
             "reusing models for generating multiple tokens.  "
             "Full attention uses 1024 at context lengths of 2048 or greater; sliding attention "
             "continues to use this value.  "
             "(default: 128)"
    )
    group.add_argument(
        "--return_logits", action=argparse.BooleanOptionalAction, default=False,
        help=(
            "Return logits at the last layer output. Automatically enabled when compiling "
            "for speculative decoding."
        )
    )
    group.add_argument(
        "--enable_filter_sharing", "--no-enable_filter_sharing",
        action="store_true", help=argparse.SUPPRESS,
    )
    group.add_argument(
        "--quantize_embeddings", action=argparse.BooleanOptionalAction, default=None,
        help=(
            "Quantizes embedding tables for LLMs and VLMs to reduce memory "
            "consumption. This may result in a loss of accuracy. Enabled by default for LLMs and "
            "VLMs (disable with --no-quantize_embeddings); off by default for action models."
        )
    )
    group.add_argument(
        "--quantize_kv_cache", action=argparse.BooleanOptionalAction, default=None,
        help=(
            "Enables kv_cache quantization to reduce memory consumption. This may result in a loss"
            " of accuracy. Enabled by default; disable with --no-quantize_kv_cache. Action models"
            " always use a BF16 cache."
        )
    )
    egroup = group.add_mutually_exclusive_group()
    egroup.add_argument(
        "--system_prompt", type=str, help="System prompt that is passed to the model"
    )
    egroup.add_argument(
        "--system_prompt_file", type=Path,
        help="Path of file containing system prompt that is passed to the model"
    )
    egroup = group.add_mutually_exclusive_group()
    egroup.add_argument(
        "--chat_template", type=str,
        help="Chat template string to be used for conversation formatting"
    )
    egroup.add_argument(
        "--chat_template_file", type=Path,
        help="Path of the file containing the chat template string to be used "
        "for conversation formatting"
    )
    group.add_argument(
        "--input_height", type=int, metavar="N",
        help="The height of the input image (for Siglip2 based models)"
    )
    group.add_argument(
        "--input_width", type=int, metavar="N",
        help="The width of the input image (for Siglip2 based models)"
    )
    group.add_argument(
        "--max_audio_duration", type=int, choices=range(31), metavar="SECONDS",
        help="Set the maximum clip length (1–30 seconds) to compile the audio encoder. Omit or use 0 to skip it."
    )
    group.add_argument(
        "--draft_model_path", type=Path,
        help="Path of the speculative draft/assistant model for the base (target) model."
    )
    group.add_argument(
        "--speculative_block_size", type=int, choices=(4, 8, 16),
        help="DFlash verification width (default: 8)."
    )
    group = parser.add_argument_group("Options to compile LoRA")
    group.add_argument(
        "--lora_name", type=str, dest="lora_names", action="append",
        help="Names of the LoRA adapters."
    )
    group.add_argument(
        "--lora_path", type=Path, dest="lora_paths", action="append",
        help="Paths of LoRA adapter directories for the base model. "
             "If present, compile the model including LoRA adapter as parallel branches but with "
             "zero weights. The LoRA weights are applied or updated at run time."
    )
    group.add_argument(
        "--compile_lora", type=bool, action=argparse.BooleanOptionalAction, default=True,
        help="Set to compile LoRA weights."
    )

    group = parser.add_argument_group("Action models")
    group.add_argument(
        "--data", type=Path, metavar="DIR",
        help="LeRobot dataset (v3) whose frames are replayed through the float model to write "
             "fixtures and the policy contract's robot section"
    )
    group.add_argument(
        "--num_fixtures", type=int, metavar="N",
        help="Fixtures (requests) written from --data, spread over its episodes (default: 8); a "
             "policy with an episode memory records whole episodes from their first request, as many "
             "as N requests need"
    )
    group.add_argument(
        "--embodiment", metavar="NAME",
        help="Embodiment (or environment) to compile, for families trained on several. Families "
             "that record one take it when the option is absent; families that record none "
             "require it. Refused for families without embodiments"
    )
    group.add_argument(
        "--max_instruction_tokens", type=int, metavar="N",
        help="Prefix rows reserved for the instruction, at most the trained length (default: the "
             "trained length); a longer prompt is refused at run time, never cut"
    )
    group.add_argument(
        "--camera_size", metavar="HxW",
        help="Camera images' height x width, for families whose compiled image size follows the "
             "camera (default: read from --data; one of the two is then required). Refused for "
             "families with a fixed image size"
    )
    group.add_argument(
        "--tokenizer", type=Path, metavar="DIR",
        help="Folder holding the policy backbone's config.json and tokenizer files, as its Hugging Face "
             "repository publishes them (default: the local Hugging Face cache). Refused for families whose "
             "checkpoint holds its own tokenizer files"
    )

    group = parser.add_argument_group("Advanced options")
    group.add_argument(
        "--resume", action=argparse.BooleanOptionalAction, default=False,
        help="Only compile files that are missing"
    )
    group.add_argument(
        "-c", "--configuration_file", type=Path,
        help="Configuration file with layer-specific compilation options; for an action model that "
             "records episodes as fixtures it may also define get_episode_instruction(model_properties, "
             "episode), the instruction to record for an episode (default: the dataset's)"
    )

    args = parser.parse_args()

    if args.enable_filter_sharing:
        print(
            "Warning: filter-sharing flags are deprecated and ignored. "
            "Filter sharing is enabled automatically for decoder components.",
            file=sys.stderr,
        )

    if args.jobs is not None and args.jobs <= 0:
        parser.error("--jobs must be a positive integer")

    for label, path in (("Model", args.model_path), ("Draft model", args.draft_model_path)):
        if path is None:
            continue
        if not path.exists():
            parser.error(f"{label} path not found: {path}")
        if not (path.is_dir() or (path.is_file() and path.suffix == ".gguf")):
            parser.error(f"{label} path must be a Hugging Face directory or a .gguf file: {path}")
    if args.configuration_file is not None and not args.configuration_file.is_file():
        parser.error(f"Configuration file not found or not a regular file: {args.configuration_file}")

    family = find_action_family(args.model_path) if args.model_path.is_dir() else None
    action_options = None
    if family is not None:
        if args.num_fixtures is not None and args.data is None:
            parser.error("--num_fixtures needs --data: the requests are recorded from the dataset")
        try:
            camera_size = None
            if args.camera_size is not None:
                height, sep, width = args.camera_size.lower().partition("x")
                if not (sep and height.isdigit() and width.isdigit()):
                    raise ValueError(f"--camera_size must be HxW, got {args.camera_size!r}")
                camera_size = (int(height), int(width))
            fixtures = {} if args.num_fixtures is None else {"num_fixtures": args.num_fixtures}
            action_options = ActionCompileOptions(dataset=args.data, tokenizer=args.tokenizer,
                                                  embodiment=args.embodiment,
                                                  camera_size=camera_size,
                                                  max_instruction_tokens=args.max_instruction_tokens, **fixtures)
            check_family_options(family, action_options)
        except ValueError as exc:
            parser.error(str(exc))
    else:
        for option in ("data", "num_fixtures", "embodiment", "camera_size", "max_instruction_tokens",
                       "tokenizer"):
            if getattr(args, option) is not None:
                parser.error(f"--{option} applies to action-model checkpoints only")
        for name, default in (("max_num_tokens", 4096), ("language_group_size", 128),
                              ("future_token_mask_size", 128), ("quantize_embeddings", True),
                              ("quantize_kv_cache", True)):
            if getattr(args, name) is None:
                setattr(args, name, default)

    if args.jobs is None:
        print(
            "Warning: using all physical CPU cores may require substantial host memory. "
            "Use -j 2 or -j 4 on lower-memory systems; compilation will take longer.",
            file=sys.stderr,
        )
    num_processes = args.jobs
    if num_processes is None:
        num_processes = psutil.cpu_count(logical=False) or 1

    if args.output is None:
        if args.draft_model_path is not None:
            base_output_path = Path(f"{args.model_path.name}-speculative-decoding")
        else:
            base_output_path = Path(args.model_path.name)
    else:
        base_output_path = Path(args.output)

    if args.draft_model_path is not None:
        output_path = base_output_path / args.model_path.name
        draft_output_path = base_output_path / args.draft_model_path.name
    else:
        output_path = base_output_path
        draft_output_path = None

    if args.draft_model_path is None and args.speculative_block_size is not None:
        _abort("Speculative decoding options require --draft_model_path.")

    check_output_path_conflict(args.model_path, output_path)

    try:
        log_level = _LOGGING_LEVELS[args.log_level]
    except KeyError:
        _abort("Unrecognized logging level: " + args.log_level)

    if args.system_prompt:
        system_prompt = args.system_prompt
    elif args.system_prompt_file:
        try:
            system_prompt = args.system_prompt_file.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            parser.error(f"Cannot read system prompt file {args.system_prompt_file}: {exc}")
    else:
        system_prompt = None

    if args.chat_template:
        chat_template = args.chat_template
    elif args.chat_template_file:
        try:
            chat_template = args.chat_template_file.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            parser.error(f"Cannot read chat template file {args.chat_template_file}: {exc}")
    else:
        chat_template = None

    # Select a compile mode.  At most one of these flags can be used on the command line.
    for compile_mode_option, mode_flag in _FILE_GEN_MODE_OPTIONS:
        if getattr(args, compile_mode_option, None):
            # Use this mode
            break
    else:
        # No compile mode flag was used on the command line
        mode_flag = FileGenMode.ALL
    image_resolution = None
    if args.input_height is not None and args.input_width is not None:
        image_resolution = [args.input_height, args.input_width]
    elif args.input_height is not None or args.input_width is not None:
        _abort("Both --input_height and --input_width must be provided.")

    lora_path_for_base_model = None
    if args.lora_names is not None and args.lora_paths is not None:
        if len(args.lora_names) != len(args.lora_paths):
            _abort("Number of --lora_name do not match the number of --lora_path")
        lora_path_for_base_model = args.lora_paths[0]
    elif args.lora_names is not None or args.lora_paths is not None:
        _abort("Number of --lora_name do not match the number of --lora_path")

    return_logits = args.return_logits or args.draft_model_path is not None

    started = monotonic()
    try:
        gen_files(
            num_processes, args.resume, args.model_path, lora_path_for_base_model, output_path,
            mode_flag, args.configuration_file, system_prompt, chat_template, args.max_num_tokens,
            args.language_group_size, args.future_token_mask_size,
            args.quantize_embeddings,
            args.quantize_kv_cache, return_logits, log_level, image_resolution,
            args.draft_model_path, draft_output_path,
            args.speculative_block_size,
            args.max_audio_duration,
            action_options=action_options,
        )
    except (FileNotFoundError, NotADirectoryError, PermissionError) as exc:
        _abort(str(exc))

    # Compile LoRA weights if requested.
    if args.compile_lora and args.lora_paths:
        for lora_name, lora_path in zip(args.lora_names, args.lora_paths):
            lora_output_path = output_path / "sima_files/npy_files" / lora_name
            lora_weight_map_path = output_path / "sima_files/mpk"
            compile_lora_adapter(
                args.model_path, lora_path, args.configuration_file, lora_output_path,
                lora_weight_map_path
            )

    minutes, seconds = divmod(int(monotonic() - started), 60)
    action = "Compilation" if mode_flag in (FileGenMode.ALL, FileGenMode.MODEL_SDK_COMPILE) else "File generation"
    print(f"{action} finished in {minutes}m {seconds}s.", flush=True)
    print(f"Output: {base_output_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
