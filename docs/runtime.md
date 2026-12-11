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
kept as context for the next turn until you clear it with `clear history`. images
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


## Build an Application with Neat

After validating your model with `llima run`, see
[GenAI Model](/develop-apps/development-workflow/genai-model/) to serve it
through common API endpoints or use it directly from a C++ or Python
application.

## C++ API names since LLiMa 0.7

LLiMa 0.7 follows the [C++ naming conventions](contributing.md). Headers,
types, and enum values use `PascalCase`. Functions and fields use `snake_case`,
for example `model.generate(chat, options)` and `ModelOptions::max_cache_slots`.
Include `<sima_lmm/VisionLanguageModel.hpp>` and use `FinishReason` for the
result's finish reason. The CLI, Python API, and compiled model formats are unchanged.

## Reuse independent prompt contexts

Standalone LLiMa CLI, web mode, and ZMQ use the unnamed context.

C++ applications can load a bounded pool with `ModelOptions.max_cache_slots`
(default one) and select a context with `GenerationOptions.cache_id`:

```cpp
#include <sima_lmm/VisionLanguageModel.hpp>

simaai::llima::VisionLanguageModel model(model_dir, {.max_cache_slots = 4});
auto chat = model.create_chat();
chat.add_query("Hello");
simaai::llima::GenerationOptions options;
options.cache_id = "assistant";
auto result = model.generate(chat, options);
model.remove_cache("assistant");
```

Send the complete prompt/history every time. IDs select reusable prefix state;
they do not store application messages. The unnamed context also consumes
a slot. Device cache storage is allocated on first use; weights and execution
workspace are shared. `get_cache_bytes_per_slot()` reports device bytes per slot
and `get_cache_count()` counts assigned IDs, including the unnamed context.
`remove_cache()` releases a named association, and `clear_caches()` releases
all associations while retaining physical allocations. New IDs at capacity raise
`CacheCapacityError`; there is no automatic eviction. `get_cache_count()` is available
during generation. Removing or clearing caches requires an idle model. Cancellation invalidates
the selected context; changing LoRA invalidates all contexts. Only the speculative
target needs a slot limit. A draft allocates its corresponding slots on demand
and retains them for reuse, including when it is shared by targets with different
limits. The draft's allocated slots add to the target's cache memory. Rebuild consumers against matching
LLiMa headers and library; the added options and metrics change value-type layouts.

Chat and raw-token generation accept a cache ID. Scoring and timing use the
unnamed context, discard its reusable state, and need a slot available to it.
Chat and Whisper report cancellation as `FinishReason::Cancelled`. Raw-token
generation, scoring, and timing throw `RequestCancelledError`. Chat output and
performance summaries are opt-in. Pass fresh and encoded images in placeholder
order through `GenerationOptions.images`.

A stop requested from the final callback still cancels the request. Cancelled
chat results have empty text and token IDs. Text already sent to callbacks
stays delivered. Whisper can return the transcript produced so far.

## ZONOS3-Mini speech

Start the speech server on a Modalix devkit with the deployed ZONOS model directory
(containing `devkit/zonos_parts.json` and `elf_files/`).

```bash
llima run /path/to/zonos --mode web
```

To serve speech and chat in the same process, use
`llima run /path/to/chat --mode web --tts-model-path /path/to/zonos`.
Send a request from a second shell. Replace `localhost` with the devkit hostname
when using a remote client.

```bash
curl --fail-with-body http://localhost:9998/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"zonos3-mini","input":"Good morning. Shall I open the blinds?","voice":"Liesel","response_format":"wav","seed":42,"zonos":{"speaking_rate":14,"loudness":-20,"fmax":16000}}' \
  -o morning.wav
```

Each request selects a preset from `devkit/voices.json`. The optional `zonos`
object accepts `speaking_rate` (UTF-8 bytes per second), `loudness` (LUFS) and
`fmax` (Hz). Omitted controls use the model's unspecified buckets. The optional
`language` and `seed` default to `en_us` and `0`. These fields and `zonos` are
LLiMa extensions. The default response is a complete 44.1 kHz mono PCM16 WAV.
For immediate playback select `"response_format":"pcm"`. The server streams
headerless 24 kHz mono signed little-endian PCM16 as HTTP chunks.
`POST /stop` interrupts active synthesis. Invalid requests return HTTP 400.
If the speech exceeds the model context, the server returns HTTP 400 for WAV or
closes an active PCM stream early. Split longer text into shorter requests.
A server without a speech model returns HTTP 503 for speech requests.

C++ applications can retain a `ZonosModel` across requests and consume its
native 44.1 kHz chunks through the synthesis callback. By default, each callback
finishes before decoding continues. To overlap waveform reconstruction with
decoding, use `synthesize_with_mode(ZonosWaveformMode::Pipelined, ...)`.
Callbacks still run in order on the calling thread.
The first request loads programs as it encounters them. Each utterance starts
with fresh speech, attention and codec state.

For packages with `backbone_abi=2`, the CPU reads each router's scores and
selects two experts per valid row. N128 prefill runs the union of those experts
once each over the block. N1 decode binds the two selected experts to compact
slots. Expert outputs, the Full AttnRes bank, GDN state and attention KV cache
stay in device memory. The runtime queues the weighted combine and subsequent
mixer with the next router, then flushes to read its scores. The final prefill
router and audio head consume only the last valid row. The head flushes for
sampling. The vocoder waits for four complete codec frames, including the first
chunk. At the end of speech it pads any remaining frames and discards the padded
spectra before generating PCM. New packages use one fused N4 ELF. Earlier packages
use their separate N4 decoder stages.

Earlier WP8 packages use host expert weighting and the original compact KV
updates. Runner supports immediate execution through `SIMA_LLIMA_RUN_DISABLE_QUEUE=1`.

To compare queue modes on the devkit, set `SIMA_TEST_ZONOS_MODEL` to the
deployed model directory and run
`python -m pytest -s tests/runtime/test_zonos_queue.py` with the matching
runtime and CLI installed. The test compares every output sample across queue
modes and reports time to first audio for the first and second request on the
same model object in each mode.
