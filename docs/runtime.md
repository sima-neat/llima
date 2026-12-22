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


## Build an Application with Neat

For streamed MoE experiments, `SIMA_LLIMA_EXPERT_PREFILL_RETAIN_PREFIX=1`
retains a fixed prefix of expert records in the prefill cache, reserving
`SIMA_LLIMA_EXPERT_PREFILL_SCRATCH_RECORDS` entries (default 512) for other
experts. This avoids evicting every record during cyclic layer scans when the
cache cannot hold the full bank. The scratch pool must fit all concurrently
pinned batches. Decode keeps ordinary LRU eviction. The option defaults off.
`SIMA_LLIMA_EXPERT_BUFFERED_IO=1` allows filesystem caching of expert reads;
the default remains direct I/O. Both options preserve expert selection and
record contents. Benchmark their memory use and latency on the intended bank.

After validating your model with `llima run`, see
[GenAI Model](/develop-apps/development-workflow/genai-model/) to serve it
through common API endpoints or use it directly from a C++ or Python
application.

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

### Grouped Qwen3.5 experts

The following settings apply to the Qwen3.5-35B-A3B merged INT4 bank with
n1/n128 graphs, host top-8 routing and the original fused eight-expert ELF.
Set `KERNEL_DIR` on Modalix to the directory of
[additional kernels](qwen35-moe-modalix-experiment.md#compile-optional-grouped-expert-kernels).
Keep the existing expert directory, assets and library paths. Start a new
model process for each configuration.

```bash
unset SIMA_LLIMA_EXPERT_MIN_WEIGHT
export SIMA_LLIMA_EXPERT_GROUPED_DIR="${KERNEL_DIR:?Set the board kernel directory}"
export SIMA_LLIMA_EXPERT_PREFILL_PACK_TOKENS=16
export SIMA_LLIMA_EXPERT_PREFILL_SLOTS=128
export SIMA_LLIMA_EXPERT_SLOTS=8
export SIMA_LLIMA_EXPERT_FUSED=1
export SIMA_LLIMA_EXPERT_FUSED_GROUP=8
export SIMA_LLIMA_BATCHED_DISPATCH=0
export SIMA_LLIMA_EXPERT_SHARED_CACHE_BYTES=17179869184
export SIMA_LLIMA_EXPERT_PRELOAD_ALL=1
export SIMA_LLIMA_EXPERT_BUFFERED_IO=1
export SIMA_LLIMA_EXPERT_LOAD_PROGRESS=1
export SIMA_LLIMA_EXPERT_DECODE_POLICY=full
```

- **Prefill** groups eight jobs of 16 rows per submission. All selected
  experts contribute. Grouping changes BF16 accumulation order, so check
  output quality even when using full decode.
- **Decode** uses the original eight experts by default (`full`). Setting
  `SIMA_LLIMA_EXPERT_DECODE_POLICY=4-2-4` opts into approximate decoding.
  Zero-based layers 0–3 and 32–39 retain the top four experts and layers
  4–31 retain two. The runtime divides each retained weight by the retained
  mass raised to 0.65. This can change generated text and image labels.
- **Startup** with `SIMA_LLIMA_EXPERT_LOAD_PROGRESS=1` writes shared cache
  allocation time and cumulative preload time per layer to stderr. Allocation
  precedes loading and converting the 10,240 records. A wrapper that captures
  stderr must forward those lines. Measure warm-up separately.
- To restore the original dispatch path, unset both
  `SIMA_LLIMA_EXPERT_GROUPED_DIR` and `SIMA_LLIMA_EXPERT_DECODE_POLICY`.

### Prepack the shared Qwen3.5 expert bank

For repeated starts, run [the offline packer](../tools/pack_qwen35_experts.cpp)
once on the machine holding the exported model. Build it from this checkout
with C++20, pthreads and the nlohmann/json headers. The source must be the
shared Qwen3.5-35B-A3B v2 INT8 bank for the merged INT4 kernels above.

```bash
g++ -std=c++20 -O3 -pthread -Isima_lmm/devkit/cpp \
    tools/pack_qwen35_experts.cpp -o /tmp/pack_qwen35_experts
# Set MODEL to the 448px deployment. Use a fresh destination.
bank="$MODEL/expert_files-int4"
/tmp/pack_qwen35_experts "$MODEL/expert_files" "$bank" &&
    export SIMA_LLIMA_EXPERT_DIR="$bank"
export SIMA_LLIMA_EXPERT_SLAB_BYTES=50724864
```

The tool validates n1 and n128, then runs the same `ExpertRequantizer` as
preload for all 40 × 256 records. Allow 15.12 GiB plus 6 GiB of free space.
The two v1 indexes address the same packed files directly, with a stride
of 1,585,152 bytes and no conversion maps. Keep the original 16 GiB shared
cache and grouped kernels. The slab setting requests 32 records per allocation
to reduce contiguous allocation pressure. Restore `SIMA_LLIMA_EXPERT_DIR` to
`$MODEL/expert_files` to use the original bank. For a portable deployment,
place only the new bank at `expert_files/` in a fresh model directory and
regenerate the checksums. The change saves startup work and disk space.
Routing and the arithmetic used for generation stay the same.

### Qwen3.5 spatial pooling experiment

The private runtime accepts `COUPANG_VISUAL_GRID` for standard Qwen3.5 generation
with 448-pixel (14 × 14) or 128-pixel (4 × 4) image encoders, BF16 embeddings
of width 2048 and no deepstack. Leave it unset for the original projection.
Use an integer for a square grid or columns × rows, for example `4x3` for
12 tokens per image. Neither dimension can exceed the projected side. The
runtime averages non-overlapping regions that cover the full projected grid.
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

### Six-image Qwen3.5 experiment

The companion NEAT patch in the Coupang workload calls
`VlmHelper::preprocess(chat, true)` only when NEAT supplies the image tensors.
It prepares six direct images in parallel and calls `VisionModel::run_six`
for the 27-layer 128px encoder. All 162 jobs share one ordered queue with
distinct input and output buffers. This reduces host synchronization. The
accelerator still runs each image separately. Other image counts and cached
images use the ordinary path. Set `SIMA_LLIMA_QWEN_FAST=1` only in this
isolated worker. It also streams printable ASCII fragments before word
boundaries with tool calls disabled. Leave it unset for normal text serving.

Grouped prefill writes active selector rows directly into the mapped buffer.
Keep `SIMA_LLIMA_EXPERT_PREFILL_PACK_TOKENS=16` for the deployed
`prefill8x16.elf`. For an 8-row comparison, pass `--packed-rows 8` to
`python -m sima_lmm.host.compile_qwen35_experts` with the same template
inputs, install `prefill8x8.elf` alongside the original and set the variable
to 8. This changes packing only. The prompt group remains 128 tokens.
