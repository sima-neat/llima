import argparse
import logging
import sys
import time
import subprocess

from enum import Enum
from pathlib import Path

from sima_lmm.devkit import model_manager
from sima_lmm.devkit.model_manager import ModelManager
from sima_lmm.devkit.utils import (
    CLI,
    WEB,
    ActionCheck,
    ZMQServer,
    connect,
    disconnect,
)
from sima_lmm.logging import (
    configure_runtime_logging,
    sima_log_exception,
    sima_log_info,
)


MODEL_MANAGER = ModelManager()


# Common codes for both CLI and WEB modes.
class DemoMode(str, Enum):
    CLI = "cli"
    WEB = "web"


def _init_logging(mode: DemoMode, log_level: str | None) -> None:
    configure_runtime_logging(
        log_level=log_level,
        console=mode == DemoMode.WEB,
    )


def _resolve_run_model_path(model: str) -> Path:
    resolved = MODEL_MANAGER.resolve(model)
    if resolved is None:
        print("Model not found.", flush=True)
        available = MODEL_MANAGER.list()
        if available:
            print("Available local models:", flush=True)
            for model_dir in available:
                print(f"  {model_dir}", flush=True)
        print(f"To download a model, run `llima pull {model}`.", flush=True)
        raise FileNotFoundError(model)
    return resolved


def _read_text_file(path: Path, label: str) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Cannot open the {label} file: {path}")
    return path.read_text()


def _kill_existing_llima_session() -> None:
    result = subprocess.run(
        [
            "pkill",
            "--older",
            "60",
            "-f",
            "[l]lima (run|benchmark-server)( |$)",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    ret_code = result.returncode
    if ret_code == 0:
        sima_log_info("Killed existing llima inference sessions.")
        time.sleep(5)
    elif ret_code in (2, 3):
        msg = f"pkill failed while killing llima sessions with return code {ret_code})."
        sima_log_exception(msg)
        raise RuntimeError("Failed to kill existing llima sessions.")


def run_model(args: argparse.Namespace) -> int:
    args.mode = DemoMode(args.mode)
    user_model_path = _resolve_run_model_path(args.model)
    try:
        model_path, draft_model_path = model_manager.resolve_target_and_draft_paths(
            user_model_path
        )
    except RuntimeError as e:
        print(str(e), flush=True)
        return 1
    if (model_path / "devkit" / "vla_config.json").is_file():
        return check_action_model(model_path, args)
    if args.repeat is not None:
        print("--repeat applies to action models only.", flush=True)
        return 1
    if not (model_path / "devkit").is_dir() or not (model_path / "elf_files").is_dir():
        print(
            "Model directory missing required 'devkit' or 'elf_files' directories.",
            flush=True,
        )
        return 1
    if not (model_path / "devkit" / "vlm_config.json").is_file():
        print(
            "Model directory missing required 'devkit/vlm_config.json' file.",
            flush=True,
        )
        return 1

    # Update logging config.
    _init_logging(args.mode, args.log_level)

    # Kill any previous llima processes that may still be running
    _kill_existing_llima_session()

    # Connect to cpp api.
    connect(logging.INFO if args.log_level is None else args.log_level)

    # Configure system message.
    if args.system_prompt:
        system_prompt = args.system_prompt
    elif args.system_prompt_file:
        system_prompt = _read_text_file(args.system_prompt_file, "system prompt")
    else:
        system_prompt = None

    if args.chat_template:
        chat_template = args.chat_template
    elif args.chat_template_file:
        chat_template = _read_text_file(args.chat_template_file, "chat template")
    else:
        chat_template = None

    print("Setting up environments and loading models", flush=True)
    try:
        if args.mode == DemoMode.CLI:
            demo = CLI(
                model_path,
                args.stt_model_path,
                draft_model_path,
                system_prompt,
                chat_template,
            )
        else:
            demo = WEB(
                model_path,
                args.stt_model_path,
                draft_model_path,
                system_prompt,
                chat_template,
            )
    except Exception:
        msg = "Failed to create VLM or STT model"
        print(msg, flush=True)
        sima_log_exception(msg)
        raise

    try:
        demo.run()
    except Exception:
        msg = (
            "\nEncountered error while running VLM or STT. "
            "Check run.log for more info. Exiting..."
        )
        print(msg, flush=True)
        sima_log_exception(msg)
        raise
    except KeyboardInterrupt:
        msg = "\nUser interrupt detected. Exiting..."
        print(msg, flush=True)
    except BaseException:
        msg = "\nSystem interrupt detected. Exiting..."
        print(msg, flush=True)
        sima_log_exception(msg)
        raise
    finally:
        sima_log_info("Finalize starting...")
        del demo
        disconnect()
        sima_log_info("Finalize done.")

    return 0


# Options of the chat front ends, which an action model does not take.
_CHAT_OPTIONS = {
    "stt_model_path": "--stt_model_path",
    "system_prompt": "--system_prompt",
    "system_prompt_file": "--system_prompt_file",
    "chat_template": "--chat_template",
    "chat_template_file": "--chat_template_file",
}
ACTION_CHECK_REPEAT = 20


def check_action_model(model_path: Path, args: argparse.Namespace) -> int:
    """Check an action model on the device against its recorded requests (exit 0 pass, 1 fail, 2 not run)."""
    if args.mode != DemoMode.CLI:
        print("An action model has no web mode; `llima run <model>` checks it.", flush=True)
        return 2
    given = [flag for name, flag in _CHAT_OPTIONS.items() if getattr(args, name)]
    if given:
        print(f"{', '.join(given)} applies to chat models; an action model takes only --repeat.", flush=True)
        return 2
    repeat = ACTION_CHECK_REPEAT if args.repeat is None else args.repeat
    if repeat < 1:
        print("--repeat must be at least 1.", flush=True)
        return 2

    _init_logging(args.mode, args.log_level)
    _kill_existing_llima_session()
    connect(logging.INFO if args.log_level is None else args.log_level)
    try:
        return ActionCheck(model_path).run(repeat)
    finally:
        disconnect()


def search_models(args: argparse.Namespace) -> int:
    results = MODEL_MANAGER.search(args.term)
    if not results:
        print("No models found.", flush=True)
    else:
        for info in results:
            print(info.model_id)
    return 0


def pull_model(args: argparse.Namespace) -> int:
    model_dir = MODEL_MANAGER.pull(args.model)
    print(f"Downloaded to {model_dir}", flush=True)
    return 0


def list_models(args: argparse.Namespace) -> int:
    del args
    models = MODEL_MANAGER.list()
    if not models:
        print("No models found.", flush=True)
    else:
        for model_dir in models:
            print(model_dir.name)
    return 0


def rm_model(args: argparse.Namespace) -> int:
    removed = MODEL_MANAGER.remove(args.model)
    if not removed:
        print(f"Model not found: {args.model}", flush=True)
        return 1
    print(f"Removed {args.model}", flush=True)
    return 0


def benchmark_model(args: argparse.Namespace) -> int:
    user_model_path = _resolve_run_model_path(args.model)
    model_path, draft_model_path = model_manager.resolve_target_and_draft_paths(user_model_path)
    connect(logging.INFO)

    # Create a ZMQServer.
    try:
        server = ZMQServer(model_path, args.port, draft_model_path)
    except Exception:
        msg = "Failed to create server"
        print(msg, flush=True)
        sima_log_exception(msg)
        raise

    # Start the server.
    try:
        server.run()
    except KeyboardInterrupt:
        msg = "\nUser interrupt detected. Exiting..."
        print(msg, flush=True)
    except BaseException:
        msg = "\nSystem interrupt detected. Exiting..."
        print(msg, flush=True)
        sima_log_exception(msg)
        raise
    finally:
        sima_log_info("Finalize starting...")
        del server
        disconnect()
        sima_log_info("Finalize done.")


def _add_run_parser(subparsers: argparse._SubParsersAction) -> None:
    run_parser = subparsers.add_parser("run", help="Run a model")
    run_parser.add_argument("model", type=str, help="Model path or model ID")
    run_parser.add_argument(
        "--mode",
        type=str,
        choices=["cli", "web"],
        default="cli",
    )
    run_parser.add_argument(
        "--stt_model_path",
        type=Path,
        default=None,
        help="Path to the elf files for speech-to-text model.",
    )

    group = run_parser.add_mutually_exclusive_group()
    group.add_argument("--system_prompt", type=str, default="", help="Use system prompt.")
    group.add_argument(
        "--system_prompt_file",
        type=Path,
        default=None,
        help="Path to the file with system prompt.",
    )
    group.add_argument("--chat_template", type=str, default="", help="Use chat template.")
    group.add_argument(
        "--chat_template_file",
        type=Path,
        default=None,
        help="Path to the file with chat template.",
    )
    run_parser.add_argument(
        "--repeat",
        type=int,
        default=None,
        help=f"Action models: requests timed for the latency (default {ACTION_CHECK_REPEAT}).",
    )
    run_parser.add_argument("--log_level", type=str, default=None, help="Logging level")
    run_parser.set_defaults(func=run_model)


def _add_search_parser(subparsers: argparse._SubParsersAction) -> None:
    search_parser = subparsers.add_parser("search", help="Search remote models")
    search_parser.add_argument("term", nargs="?", default="", help="Search term (optional)")
    search_parser.set_defaults(func=search_models)


def _add_pull_parser(subparsers: argparse._SubParsersAction) -> None:
    pull_parser = subparsers.add_parser("pull", help="Download a model")
    pull_parser.add_argument("model", type=str, help="Model ID")
    pull_parser.set_defaults(func=pull_model)


def _add_list_parser(subparsers: argparse._SubParsersAction) -> None:
    list_parser = subparsers.add_parser("list", help="List local models")
    list_parser.set_defaults(func=list_models)


def _add_rm_parser(subparsers: argparse._SubParsersAction) -> None:
    rm_parser = subparsers.add_parser("rm", help="Remove a local model")
    rm_parser.add_argument("model", type=str, help="Model ID or path")
    rm_parser.set_defaults(func=rm_model)


def _add_benchmark_parser(subparsers: argparse._SubParsersAction) -> None:
    bm_parser = subparsers.add_parser(
        "benchmark-server", help="Start a server for benchmarking a model"
    )
    bm_parser.add_argument("model", type=str, help="Model ID or path")
    bm_parser.add_argument("--port", type=int, help="Listening port")
    bm_parser.set_defaults(func=benchmark_model)


def main() -> None:
    parser = argparse.ArgumentParser(description="Llima unified CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)
    _add_run_parser(subparsers)
    _add_search_parser(subparsers)
    _add_pull_parser(subparsers)
    _add_list_parser(subparsers)
    _add_rm_parser(subparsers)
    _add_benchmark_parser(subparsers)

    args = parser.parse_args()

    try:
        exit_code = args.func(args)
    except FileNotFoundError:
        sys.exit(1)
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
