# LLiMa CLI

Use the `llima` CLI on Modalix to manage precompiled models and do simple
runtime testing. It is useful for checking that a model loads, accepts prompts,
and produces output before you integrate it with Neat Framework direct APIs or
the Neat GenAI server endpoints.

## Model Manager

LLiMa includes a model manager through the `llima` CLI. It lets you search,
download, list, remove, and run precompiled models directly from the command
line. Models are stored under `/media/nvme/llima/models` by default. Set
`LLIMA_MODELS_PATH` to use a different models directory.

Browse available models:

``` console
modalix:~$ llima search
modalix:~$ llima search qwen
```

Download a model by name, without the `simaai/` organization prefix:

``` console
modalix:~$ llima pull Qwen3-VL-4B-Instruct-GPTQ-a16w4
```

Model artifacts download concurrently, with the largest artifacts scheduled
first. Transient HTTP failures are retried automatically. Pulls for the same
model are serialized, and cancelling a pull retains every artifact that was
already downloaded and verified.

List and remove locally installed models:

``` console
modalix:~$ llima list
modalix:~$ llima rm Qwen3-VL-4B-Instruct-GPTQ-a16w4
```

## Running LLiMa

Use `llima run` as a simple runtime for initial model validation on Modalix.

In CLI mode, chat history is enabled by default. Each prompt and response is
kept as context for the next turn until you clear it with `clear history`. Images
submitted with a prompt are also retained as part of that history. `clear history`
removes the submitted prompts, responses, and all images. The configured system
prompt remains active until you use `clear system` or replace it with `set system`.

``` console
modalix:~$ llima run <model> [options]
```

| Argument | Description |
|----|----|
| `model` | Model ID or path (e.g., `Qwen3-VL-8B-Instruct-a16w4`). |
| `--stt_model_path` | Path to the elf files for a Speech-to-Text model (optional). |

For all available options, run `llima run -h`.

Embedding tables are offloaded by default (`auto`) when raw `.bin` files are
available in the model's `devkit/` directory; otherwise they remain in DRAM.
Non-NVMe storage produces a warning because slower reads may reduce performance.
Use `SIMA_LLIMA_RUN_EMBEDDING_OFFLOAD=off llima run <model>` to keep the tables in
DRAM, or `SIMA_LLIMA_RUN_EMBEDDING_OFFLOAD=on llima run <model>` to require
offloading and fail if the raw files are missing or invalid.

**Examples**

``` console
modalix:~$ llima run Qwen3-VL-4B-Instruct-GPTQ-a16w4
```

## Interactive Commands

Once `llima run` starts in CLI mode, use these commands at the prompt:

| Command | Description |
|----|----|
| `add image <file>` | Add an image to the current prompt context. |
| `set system <prompt>` | Set the system prompt. |
| `clear system` | Clear the system prompt, chat history, and images. |
| `clear history` | Clear submitted prompts, responses, and all images while preserving the system prompt. |
| `print history` | Print chat history. |
| `set audio <file>` | Set the audio file to transcribe as the query. |
| `set language <lang>` | Set the language string used for transcription. |
| `set lora <name>` | Use LoRA weights from a `npy_files` folder. |
| `unset lora` | Revert the LoRA model to the baseline model. |
| `enable-thinking` | Enable thinking mode and clear chat history. |
| `disable-thinking` | Disable thinking mode and clear chat history. |
| `quit` | Quit. |
| `help` | Print available commands. |


## Action Experts

Models compiled with an action expert (see Model Compilation) expose it in the
C++ runtime. After `VisionLanguageModel::run_model` generates a chain of thought
that stops at the expert's anchor token, `run_action_expert(noise, num_steps)`
caches the anchor and integrates the action flow in `num_steps` Euler steps
(default: `action_cfg.num_inference_steps`). `noise` is the row-major
(`num_waypoints`, `action_dim`) state at t=0; the call returns the actions at
t=1 in the same layout. It throws if the last generation did not stop at the
anchor. Decoding actions into a trajectory is left to the application;
`vlm_config.json` carries the constants under `action_cfg.action_space`.

## Image Embedding Cache

`VisionLanguageModel::set_image_cache_size(n)` keeps the vision embeddings of
the last `n` image files a chat showed (0, the default, disables it). A later
chat that shows the same file (same path, size and modification time) skips its
preprocessing and vision encoder. `encode_images(files)` fills the cache ahead
of a chat, for example with camera frames as they arrive while the MLA is idle.
Images given as data URLs are not cached. Without the cache, a chat's images
are still preprocessed in parallel, on all CPU cores.

## Build an Application with Neat

After validating your model with `llima run`, see
[GenAI Model](/develop-apps/development-workflow/genai-model/) to serve it
through common API endpoints or use it directly from a C++ or Python
application.
