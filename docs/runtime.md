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
and audio submitted with a prompt are retained as part of that history. `clear history`
removes the submitted prompts, responses, and attachments. The configured system
prompt remains active until you use `clear system` or replace it with `set system`.

``` console
modalix:~$ llima run <model> [options]
```

| Argument | Description |
|----|----|
| `model` | Model ID or path (e.g., `Qwen3-VL-8B-Instruct-a16w4`). |
| `--stt_model_path` | Path to the elf files for a Speech-to-Text model (optional). |
| `--image_token_merge` | Merge this fraction (at most 0.5) of each image's tokens after the vision encoder. See the token merging section below. |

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

## Shorten image prompts with token merging

`--image_token_merge FRACTION`, or `VisionLanguageModel::set_image_token_merge(fraction)` in C++, merges that
fraction of each image's tokens after the vision encoder. This is ToMe (Bolya et al., 2023): an image's tokens
split into two alternating sets, and the most similar pairs across them are averaged into one token. Prompts
become shorter, and kept tokens keep their positions in the image grid.

- Qwen2.5-VL, Qwen3-VL and multimodal Qwen3.5 support merging. Other models are rejected.
- **Fraction:** at most 0.5. 0, the default, turns merging off.
- **Speed:** prefill runs in fixed groups of tokens (128 for the published Qwen models), so time drops only when
  merging removes a whole group, and the merge itself adds 10–20 ms per image. On Modalix at 0.25, single-image
  questions were about 18 % faster on Qwen2.5-VL-3B and about 7 % slower on Qwen3-VL-2B, whose images are 196
  tokens. Prompts with several images gain the most, and so do multi-turn chats, which prefill their images again
  on every turn.
- Only Qwen3.5 DFlash supports merging with speculative decoding. Pass the bundle directory to
  `llima run`. In C++, set the merge fraction on the target. The draft uses the shorter sequence.
- **Accuracy:** merging changes the model's input, so answers can change. Check your task at the fraction you
  choose; 0.25 is a common starting point.
- **Reused images:** an `EncodedImage` from `encode_images()` keeps the fraction it was encoded with. Using it
  at another fraction raises `std::invalid_argument`.

``` console
modalix:~$ llima run Qwen3-VL-4B-Instruct-GPTQ-a16w4 --image_token_merge 0.25
modalix:~$ llima run Qwen3.5-4B-Autoround-a16w4 --image_token_merge 0.25
modalix:~$ llima run Qwen3.5-4B-Autoround-DFlash-a16w4 --image_token_merge 0.25
```

## Interactive Commands

Once `llima run` starts in CLI mode, use these commands at the prompt:

| Command | Description |
|----|----|
| `add image <file>` | Add an image to the current prompt context. |
| `add audio <file>` | Attach audio to an audio-capable chat model. |
| `set system <prompt>` | Set the system prompt. |
| `clear system` | Clear the system prompt, chat history, and attachments. |
| `clear history` | Clear submitted prompts, responses, and attachments while preserving the system prompt. |
| `print history` | Print chat history. |
| `set audio <file>` | Set the audio file to transcribe as the query. |
| `set language <lang>` | Set the language string used for transcription. |
| `set lora <name>` | Use LoRA weights from a `npy_files` folder. |
| `unset lora` | Revert the LoRA model to the baseline model. |
| `enable-thinking` | Enable thinking mode and clear chat history. |
| `disable-thinking` | Disable thinking mode and clear chat history. |
| `quit` | Quit. |
| `help` | Print available commands. |

Audio-capable chat models accept `add audio <file>` followed by a question or
transcription request. `clear history` removes attachments. Clips must fit the
compiled audio duration (`--max_audio_duration`) and context limits. `set audio`
uses the separately configured speech-to-text model instead.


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

To validate and preprocess chat media before opening a response stream, call
`auto prepared = model.prepare_chat(chat, images)`. Omit `images` for media
embedded in the chat. Call `model.generate(*prepared, options)` once on the same
model, with callbacks in `options`.

A stop requested from the final callback still cancels the request. Cancelled
chat results have empty text and token IDs. Text already sent to callbacks
stays delivered. Whisper can return the transcript produced so far.

## Streamed MoE experiments on Modalix

For streamed MoE experiments, `SIMA_LLIMA_EXPERT_PREFILL_RETAIN_PREFIX=1`
retains a fixed prefix of expert records in the prefill cache, reserving
`SIMA_LLIMA_EXPERT_PREFILL_SCRATCH_RECORDS` entries (default 512) for other
experts. This avoids evicting every record during cyclic layer scans when the
cache cannot hold the full bank. The scratch pool must fit all concurrently
pinned batches. Decode keeps ordinary LRU eviction. The option defaults off.
`SIMA_LLIMA_EXPERT_BUFFERED_IO=1` allows filesystem caching of expert reads;
the default remains direct I/O. Both options preserve expert selection and
record contents. Benchmark their memory use and latency on the intended bank.

### Experimental packed prefill expert candidate

The isolated Coupang candidate accepts `SIMA_LLIMA_EXPERT_PREFILL_PACK_TOKENS`
values 0 (off), 4, 8, or 16. The validated performance choice is **16**; 8 is
not hardware-qualified, and 4 was slower on the complete six-image request.
It requires the matching four-input expert ELF: normalized hidden states, full-row
routing weights, accumulator, and a 16-by-prefill-width BF16 selector matrix.
Do not enable it for an ordinary three-input expert template. The default is off.

The host uses the existing router readback to group each expert's selected rows.
MLA gathers those rows, evaluates the expert, scatters the results back, and applies
the original routing weights. Experts with more than 16 selected rows use multiple
jobs. No selected expert is dropped; no routing weight is renormalized. Padding
rows use zero selectors. The final layer and single-token decode keep their
original paths. This scheduling change is independent of the candidate's INT4
weight quantization.

Two trained experts with relocated filters produced bit-identical selected-row
outputs to the corresponding unpacked INT4 template on Modalix, with exact zeros
on unselected rows. A complete six-image request also ran successfully, including
partial prefill chunks and experts spanning multiple packed jobs. Broader model
quality and workload validation remain necessary. Increasing
`SIMA_LLIMA_EXPERT_PREFILL_SLOTS` can reduce repeated relocation, at the cost of
more loaded template instances and longer startup; report startup separately.

With INT4 prefill, INT8 decode, 8,192 persistent templates, and a 16-token
output limit, the 16-row candidate took 36.92 s for the first request and
32.49/32.84 s for repeated/original and reversed-order requests. All three
produced the expected ordered six labels. The four-row candidate increased
prefill jobs from 72,255 to 126,134 and took 50.11 s despite faster individual
expert kernels. Keep the matching 16-row ELF and runtime together. These
fixture checks do not establish broad VLM quality or dense-3B performance.

### Shared, transformed expert banks (experimental)

`SIMA_LLIMA_EXPERT_SHARED_CACHE_BYTES` enables one prefill/decode expert cache.
Both indices must describe the same records, transforms, and underlying source
files. `SIMA_LLIMA_EXPERT_FUSED_GROUP=8` requires the matching eight-expert ELF;
the merged gate/up INT4 graph reduces the number of relocation ports to 48.
All eight router-selected experts remain active. Filter sharing is also enabled
at compilation; it does not replace the runtime cache.

New transformed indices use `sima-llima-expert-records/2`. This runtime also
accepts version 1 for the original bank and earlier isolated experiments.
Version 2 makes older runtimes reject a transformed bank instead of interpreting
its source files with the destination stride. Always deploy the index, packing
maps, matching expert ELFs, and this runtime together. Do not edit the installed
runtime globally.

`source_record_size` specifies the immutable source stride. `record_copies`
describes checked, byte-preserving layout conversion. Alternatively,
`requantize_config` selects the validated INT8-to-block-INT4 conversion and its
packing maps. Requantization changes weights; it is not an accuracy-preserving
layout transformation. Bounds and destination overlaps are checked. The source
bank is never modified, and no second full bank is written to storage.

`SIMA_LLIMA_EXPERT_PRELOAD_ALL=1` requires a shared cache large enough for every
expert. For the tested 40-layer/256-expert coarse INT4 bank this is approximately
15.12 GiB. Initialization converts and loads the bank once; report that startup
separately. On-demand conversion can be much slower when misses occur and is
not the measured performance configuration. Keep a loaded model alive across
requests. Inspect accelerator/CMA capacity as well as total system DRAM.

`SIMA_LLIMA_SKIP_UNUSED_LAST_DECODE=1` avoids an unused forward pass when the
output limit is reached. The last emitted token is retained in the response but
is not marked as present in the KV/recurrent cache until computed. The public
decode API is unchanged. Output caps of 1, 2, and 32 tokens and subsequent
requests were checked on the complete model. EOS handling is unchanged.

Measure application TTFT and aggregate decode speed independently of per-unit
diagnostics. Use `(generated_tokens - 1) / (request_seconds - TTFT)` for aggregate
TPS. A last-token instantaneous TPS counter is a different measurement. Keep
profiling enabled for diagnosis and disable it for a separately identified
production-style measurement. Fixture correctness is not broad model-quality
validation, especially for the coarser quantization candidate.

### Qwen3.5 spatial pooling experiment

The private runtime accepts `COUPANG_VISUAL_GRID` for standard Qwen3.5 generation
with 448-pixel images, a 14 by 14 projected grid, BF16 embeddings of width 2048,
and no deepstack. The default and 14 retain the original graph. A value from
1 through 13 averages non-overlapping rectangular regions of the projected
grid into that many rows and columns per image. All source cells contribute.
The host reads and writes the shared embedding buffer, accumulates in FP32,
and stores BF16 results. The vision model still processes each image at full
compiled size. Pooling is lossy and can hide small objects.

The ordinary generation path compacts image placeholder spans and recomputes
multimodal rotary positions for the resulting grid. It resets prior token
history and retains the output allowance. The input must fit the original
context before merging. Use a fixed setting in a serving process. The isolated
sequential benchmark changes it between calls with no concurrent requests.
This option is for the regular NEAT generation path only. Leave it unset for
speculative decoding, evaluation and unrelated models.
