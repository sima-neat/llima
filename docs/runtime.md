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

### Debugging: save the inputs and outputs of the MLA programs

With `SIMA_LLIMA_RUN_SAVE_INOUTS=1` the engine writes every input and output of each MLA program it
runs to `debug/model_io/<program>/ifm<i>/<n>.bin` and `.../ofm<i>/<n>.bin`, one file per run
(`SIMA_LLIMA_RUN_SAVE_INOUT_DIR` sets another directory). `SIMA_LLIMA_RUN_SAVE_INOUT_FILTER` limits
this to some programs: a comma-separated list of parts of program names (the ELF file name without
its extension); a program is saved when one part occurs in its name, case-sensitive. For example,
to save only the first layer's programs and the memory encoder:

``` console
modalix:~$ SIMA_LLIMA_RUN_SAVE_INOUTS=1 SIMA_LLIMA_RUN_SAVE_INOUT_FILTER=layer0_,memory_encoder llima run <model>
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


## Check a robot policy on your DevKit

For a robot policy (an action model compiled with `llima-compile --data`), `llima run` checks
the build instead of opening a chat. It runs every request recorded at compile time on the
DevKit, compares the actions with those of the floating-point policy, and times the requests.

``` console
modalix:~$ llima run <model> [--repeat N]
```

| Argument | Description |
|----|----|
| `model` | Model ID or path of the deployed policy, with its `fixtures/` directory. |
| `--repeat` | Requests timed for the latency (default 20), after one warm-up request. |

The check passes when the mean over the recorded requests reaches the accuracy bar that the
compile stored with the policy (`fixtures/fixtures.json`, set by the precision of the build).
Actions are compared in normalized action units; the robot-unit line repeats the comparison with
the instruction text and state as a robot sends them.

``` console
modalix:~$ llima run pi05_out
Loading the policy
DevKit actions against the floating-point policy on 8 recorded requests
Precision A_BF16_W_INT8, compared in normalized action units
request       cosine   mean error
s00          0.99981      0.01071
s01          0.99992      0.01249
s02          0.99989      0.01128
s03          0.99990      0.01670
s04          0.98095      0.02396
s05          0.99515      0.02914
s06          0.99992      0.00835
s07          0.99998      0.01303
mean         0.99694      0.01571
bar         >= 0.995      <= 0.03
Robot action units (instruction text and state as sent by a robot): mean error 0.00517
Latency p50 310.7 ms, p90 310.8 ms (20 requests after 1 warm-up)
PASS
```

A build outside the bar ends with:

``` console
FAIL: mean cosine 0.98950 is below the bar 0.995
Raise the precision of a part of the policy and compile again (see "Quantizing a VLA for LLiMa").
```

See [Quantizing a VLA for LLiMa](quantizing_vla.md). A policy whose precision has no bar ends
with `REPORT ONLY` instead.

A policy with a memory of the episode records whole episodes: `llima run` replays each one in
order, every step with the actions the robot executed before it, and prints one row per episode.
A policy that also makes discrete decisions (it stops, or starts each answer from one of a few
template trajectories) has them checked on the robot-unit answers:

``` console
2 episodes, every step in order with its recorded history
episode    steps    cosine   mean error  worst step  events   stop  template  end point
e00            4   0.99871      0.01012         s02   1.000    4/4       3/4      0.081
e01            4   0.99902      0.00987         s05   1.000    4/4       4/4      0.064
mean         0.99886      0.01000
bar         >= 0.995      <= 0.03
Robot action units (instruction text and state as sent by a robot): mean error 0.01130
Decisions of the robot-unit answers against the floating-point policy (the reference)
stop       8 of 8 requests stop where the reference does (lane 3 above 0.7, ties within 0.02 agree); report only
template   7 of 8 requests start from the reference's template; report only
           s01: template 2, the reference's 0 (recorded margin at the request frames 0.114)
end point  8 of 8 requests end within 0.5 robot units of the reference (mean 0.052, max 0.081 at s02); report only
Latency p50 58.5 ms, p90 60.3 ms (20 requests after 1 warm-up)
PASS
```

| Report item | Meaning |
|----|----|
| `events` | Per episode, the fraction of steps whose memory events, as the engine cuts them from the executed actions, equal the recorded ones. |
| `stop` | Requests whose answer stops at the same waypoints as the reference: the stop lane above the policy's threshold. A value within the tie band of the threshold agrees either way. |
| `template` | Requests that start from the same template trajectory as the reference. Each disagreement is listed with the reference's margin between its two best templates: a small margin means the reference itself was close to a tie. |
| `end point` | Distance between the last waypoint of the answer and the reference's, over the position lanes, in robot units. The episode column is the largest distance in the episode. |
| `report only` or `bar N of M` | Whether the decision check can fail the run: `report only` checks are printed but do not change the exit status. |

Columns and lines appear only for the decisions the compile recorded for the policy. A decision
check with a bar that falls short adds a `FAIL:` line, for example
`FAIL: 7 of 8 requests stop where the reference does, the bar is 8`, and the exit status is `1`.

| Exit status | Meaning |
|----|----|
| `0` | The mean is within the bar, or the policy has no bar, and every decision check with a bar meets it. |
| `1` | The mean is outside the bar, or a decision check with a bar falls short. |
| `2` | The check could not run: no recorded requests, an option an action model does not take, or a load error. |

`llima run` first stops a running `llima run` session. `--mode web` and the chat options are
refused for a policy. Without `fixtures/`, compile the policy with `--data` and deploy it again.
To see where the time goes, run `SIMA_LLIMA_RUN_PROFILE=1 llima run <model>`: the engine writes one
`action-timing` line per request to `run.cpp.log` in the current directory.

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

## Run an action model

A vision-language-action package (a model directory with `devkit/vla_config.json`) runs through
`simaai::llima::ActionModel`. One request takes the camera images in the compiled order, the
robot state and the instruction, and returns an action chunk of the compiled horizon:

```cpp
#include <sima_lmm/ActionModel.hpp>

simaai::llima::ActionModel model(model_dir);
std::vector<cv::Mat> images = {base_rgb, wrist_rgb};  // uint8 RGB, compiled camera order
simaai::llima::ActionRequest request;
request.images = images;
request.state = state;                               // state keys concatenated
request.instruction = "pick up the cube";
auto result = model.run(request);                    // result.actions: [horizon, action_dim]
```

The engine normalizes the state, builds and tokenizes the prompt, encodes the images, runs the
prefix language model once, then integrates the action head for the compiled number of steps
with an FP32 Euler update, and finally unnormalizes the actions. With
`model_coordinates = true`, `state` is already normalized, `tokens` may carry the prompt token
IDs, and the actions are returned normalized. `noise` fixes the flow-matching sample
`[horizon, action_lanes]`; when empty the engine draws it.

The step count and horizon are fixed when the model is compiled. A package compiled for another
LLiMa or platform release is refused at load. A request whose images, state, tokens or noise do
not match the compiled model raises `std::invalid_argument`, and a non-finite velocity or action
raises `NonFiniteActionError`, so no such action reaches a robot. Load a VLA package with
`ActionModel`; `VisionLanguageModel` refuses it.

Instruction cleaning that lowercases text or keeps only letters, digits, spaces and underscores
supports ASCII instructions only: other characters raise `std::invalid_argument` naming the
contract field. With multimodal RoPE (Qwen-VL backbones) every camera image is required.
A prompt longer than the compiled instruction length is cut on the side the contract names,
keeping the BOS token; a model compiled with `truncation: "none"` refuses it with
`std::invalid_argument` instead.

### Policies with a memory of the episode

Some policies remember the episode: each decision after the first one also reads what the robot
executed since the episode began, cut into events and anchored at the camera frames of earlier
requests. For such a policy, pass in `ActionRequest::history` the action of each step executed
since the previous request, in order, `[executed steps, action_dim]`, in robot units (normalized
with `model_coordinates = true`):

```cpp
std::vector<float> executed;                         // the steps executed since the last request
// ... append each executed action (action_dim values) ...
request.history = executed;
auto result = model.run(request);
```

When `history` is empty, the engine counts every action of the previous answer as executed. That
equals the true memory only when the robot executes the whole chunk before the next request. A
loop that executes fewer actions, because it plans again every few steps or stops early, must pass
the executed actions.

Call `clear_caches()` before the first request of a new episode. Each request continues the
episode of the previous one: a dropped, repeated or out-of-order request changes the memory and
every later answer. A request that fails or is cancelled leaves the memory as it was, so it can be
sent again. A policy without a memory refuses a non-empty `history` with `std::invalid_argument`.

### Prepared camera inputs

A caller that prepares a camera's encoder input itself, for example on an accelerator, passes it
in `ActionRequest::prepared` instead of the frame: one `PreparedCamera` per camera, a region of a
dma-buf (`dmabuf_fd`, `offset`, `bytes`) holding the encoder input in BF16. `dmabuf_fd = -1`
leaves that camera to `images`. The caller chooses per camera; the engine never falls back from
one form to the other.

The engine checks each request: per camera at most one of an image and a prepared input, a
required camera has one, `bytes` equals `get_info().camera_inputs[k].bytes`, and `offset` is a
multiple of 16 bytes (the MLA's DMA alignment). It does not read the prepared values. It imports
the dma-buf into the MLA run time and keeps up to eight imports per camera, so a buffer reused on
later requests is imported once; those imports hold a reference to their dma-buf until they are
evicted or the model is destroyed. Keep a prepared buffer unchanged until `run()` returns.

`camera_recipe(camera, height, width)` describes how to prepare an input from a frame of that
size: one to three steps (sampler, source and destination rectangles, padding, rescale divisor,
mean and divisor, output type, patch order) whose result is byte for byte the engine's own camera
transform.

`get_info().camera_inputs[k]` also gives the frame size camera `k` accepts, `source_height` x
`source_width` (0 x 0: any size). `camera_recipe` is always defined for that size, or, when any size
is accepted, for the encoder input size.

With `SIMA_LLIMA_RUN_PROFILE=1` the engine logs one `action-timing` line per request, with fixed
keys: host preparation, then for vision, the prefix, the request units and the steps the wall time,
the MLA queue time, the MLA active (tile) time and the job count, plus the host time of the steps,
postprocessing and the total. In this mode each phase waits for its own queue, so the total is
slightly above the default path, which runs the images, the prefix and the first step as one queue.
