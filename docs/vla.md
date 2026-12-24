# Robot Policies (VLA)

LLiMa compiles vision-language-action (VLA) robot policies for Modalix. A policy
takes camera images, the robot's state and an instruction such as "pick up the
cube", and returns a chunk of actions for the robot to execute.

1. [Compile the policy](#compile-a-policy) from its checkpoint.
2. [Deploy](deployment.md) the output directory to the DevKit, like any LLiMa model.
3. [Run it](/develop-apps/development-workflow/genai-model/direct-api#run-a-robot-policy)
   from your C++ or Python application with Neat; the
   [Run a Robot Policy](/tutorials/run-a-robot-policy) tutorial walks through one request.

## Supported policies

| Policy | Checkpoint | Cameras | Denoising steps | Actions per request | Weights | Time per request | Accuracy (cosine / mean error) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SmolVLA | LeRobot `type: smolvla`, fine-tuned on LIBERO | 2 × 256 × 256 | 10 | 50 × 7 | INT8 ([layer configuration](quantizing_vla.md#choosing-precisions-with-a-configuration-file), first example) | 134.9 ms | 0.9995 / 0.0213 |
| π0.5 | LeRobot `type: pi05`, fine-tuned on LIBERO | 2 × 256 × 256 | 10 | 50 × 7 | INT8 ([layer configuration](quantizing_vla.md#choosing-precisions-with-a-configuration-file), first example) | about 309 ms | 0.9969 / 0.0157 |
| GR00T N1.6 | Isaac-GR00T `Gr00tN1d6`, RoboCasa | 3 × 256 × 256 | 4 | 16 × 12 | INT8, INT4 DiT blocks ([layer configuration](quantizing_vla.md#choosing-precisions-with-a-configuration-file), GR00T example) | 227.8 ms | 0.9986 / 0.0124 |
| GR00T N1.7 | Isaac-GR00T `Gr00tN1d7`, fine-tuned on SO-101 | 2 × 480 × 640 | 4 | 16 × 6 | INT8, INT4 DiT blocks ([layer configuration](quantizing_vla.md#choosing-precisions-with-a-configuration-file), GR00T example) | 188.1 ms | 0.9980 / 0.0095 |
| OpenFly | OpenFlyV2, one environment | 1 × camera height × width (compile-time size, for example 1080 × 1920) | 1 | 12 × 4 | INT8 weights, BF16 activations | —[^openfly] | —[^openfly] |

Measured on a Modalix DevKit, platform release 3.0.0. Cameras gives the number of
cameras and the frame size (height × width) sent in each request. Time per request is
the median time from camera frames in to actions out, camera preprocessing included.

Accuracy compares the DevKit's actions with the floating-point policy on eight
requests recorded from the policy's dataset: the mean cosine similarity (1 is
identical) and the mean absolute error, both in the policy's normalized action units.
OpenFly is compared on the build's recorded requests when it was compiled with `--data`,
and otherwise against its reference implementation.
A build with INT8 or INT4 weights in any graph passes at a cosine of 0.995 or more and
an error of 0.03 or less; a build whose graphs all stay BF16 is held to 0.999 and 0.01.

[^openfly]: Validated on internal hardware against the reference implementation.

## Compile a policy

Compile from a local checkpoint directory. LLiMa recognizes the policy family from
the checkpoint's `config.json`, so the command is the same for every family:

``` console
llima-compile -c layers.py -o pi05_out ./pi05_checkpoint --data ./libero_dataset
```

- `-c layers.py` chooses the precision of each part of the policy; see
  [Quantizing a VLA for LLiMa](quantizing_vla.md). Without it, every graph is BF16.
- `--data` points at the LeRobot dataset the policy was trained on. LLiMa writes
  eight recorded requests (fixtures) with their expected actions, used to check the
  build. `--num_fixtures` changes the count.
- `--tokenizer` points at a folder holding the files LLiMa reads from the policy
  backbone's Hugging Face repository: its `config.json`, `preprocessor_config.json`
  (GR00T) and tokenizer files (π0.5 reads only the tokenizer). LLiMa then reads them
  from that folder only; without it, from the local Hugging Face cache. A resumed
  build must be given a folder with the same files. OpenFly checkpoints hold their own
  tokenizer files, so OpenFly refuses the flag.

SmolVLA needs two more things:

- a fine-tuned policy whose LeRobot processor files hold `observation.state` and
  `action` statistics. The pretraining checkpoint `lerobot/smolvla_base` has none and
  is refused;
- the SmolVLM backbone's configuration and tokenizer, named by the checkpoint's
  `vlm_model_name`. Download them once, into the local Hugging Face cache, or into a
  folder (`--local-dir smolvlm2`) that you pass with `--tokenizer smolvlm2`:

``` console
hf download HuggingFaceTB/SmolVLM2-500M-Video-Instruct config.json tokenizer.json tokenizer_config.json special_tokens_map.json added_tokens.json vocab.json merges.txt
```

GR00T checkpoints (Isaac-GR00T) compile with the same command. Two differences:

- The image transform keeps the camera's aspect ratio, so the compiled image size
  depends on your camera size: pass `--data`, or `--camera_size HxW` (height x width).
- A checkpoint trained on several embodiments compiles the one it records; choose another
  with `--embodiment <tag>`.
- For a checkpoint with relative actions, pass `--data`: it writes the dataset's action
  names into the policy's processor files, which a LeRobot rollout needs.

INT4 weights on the DiT blocks are the recommended choice; see the GR00T example in
[Quantizing a VLA for LLiMa](quantizing_vla.md#choosing-precisions-with-a-configuration-file).

OpenFly checkpoints also compile with the same command; they need the environment and the
camera size, see [Drone navigation (OpenFly)](#drone-navigation-openfly).

`--embodiment`, `--camera_size` and `--max_instruction_tokens` apply to policies only, and
`--embodiment` and `--camera_size` only to the families that use them (GR00T and OpenFly); any
other use is refused.

The prefix width, context and K/V cache come from the checkpoint, so
`--max_num_tokens`, `--language_group_size`, `--future_token_mask_size` and
`--quantize_kv_cache` do not apply. The token embedding table stays BF16 unless
`--quantize_embeddings` is given. SmolVLA refuses `--quantize_embeddings`: the state row of its
prefix has no INT8 scale, so compile it without the option.

The output directory holds the compiled graphs, the policy's LeRobot configuration
and processor files, and the fixtures.

A policy accepts instructions as long as it was trained for. To make every request
faster, compile it for fewer instruction tokens with `max_instruction_tokens`; see
[Action models (VLA)](compilation_genai.md#action-models-vla) in the compilation guide.

## Drone navigation (OpenFly)

OpenFly is a vision-language navigation policy for drones. From the drone's front camera, its
position and heading, and an instruction such as "fly to the red building and land on its
roof", it returns the next waypoints: x, y and z, and a stop value that ends the flight when it
is above the policy's threshold (the waypoint's x, y and z are then 0). Its language model mixes
Gated DeltaNet and attention layers; an action expert reads the language model's keys and
values, and a motion prior trained for each environment picks a flight template that the
expert refines. The policy remembers the flight: see [Episode memory](#episode-memory).

### Compile for one environment and one camera size

``` console
llima-compile -o openfly_out ./openfly_checkpoint --embodiment <environment> --camera_size 1080x1920
```

- `--embodiment` names the environment the policy flies in, one of the environments the
  checkpoint was trained on; the motion prior and the normalization of positions and actions
  are those of that environment. The checkpoint has no default: a compile without
  `--embodiment` is refused with the list of its environments.
- `--camera_size HxW` is the size of the frames your camera sends (height x width). The
  compiled image size follows it. With `--data`, the size is read from the dataset instead.
- `--max_instruction_tokens N` sets the rows reserved for the instruction, see below.

A package is compiled for one environment and one camera size. To fly in another
environment or with another camera, compile again; requests for another environment are not
detected, and a frame of another size is refused.

### Short and long instructions

By default the policy holds instructions of up to 349 tokens with the text around them; every
request then runs the full prefix. When your instructions are short, compile with fewer
instruction rows: every request gets faster, and a longer instruction is refused, never cut.

``` console
llima-compile -o openfly_short ./openfly_checkpoint --embodiment <environment> --camera_size 1080x1920 \
    --max_instruction_tokens 64
```

`--max_instruction_tokens` counts the instruction's tokens and the fixed text around it
(about eight tokens), so choose a value that holds your longest instruction plus eight.

With a 1920 × 1080 camera, the two builds compile these prefixes; the time of every request
grows with the prefix rows, so the short build is faster:

| Build | Prefix rows | Instructions up to |
| --- | --- | --- |
| Default | 512 | 349 tokens |
| `--max_instruction_tokens 64` | 224 | about 56 tokens |

### Episode memory

Each request after the first one of a flight also reads what the drone did since the flight
began: the executed waypoints are cut into events, each anchored at the camera frames of the
requests around it, and an encoder compiled with the policy turns them into rows of the prompt.
Pass the waypoints executed since the previous request in `history`, and call
`clear_caches()` before the first request of a new flight; see
[Policies with a memory of the episode](runtime.md#policies-with-a-memory-of-the-episode).

The rule that cuts events is the policy's own (`memory` in `devkit/policy_contract.json`): it
looks at the last `window` executed steps and closes an event when the step differs from the
previous one by more than `tau_action`, at least `min_gap` steps after the last close, or
`max_segment` steps after it; with `live_tail` the last executed step closes one too. The newest
`max_events` events are kept.

### Recorded episodes and the on-device check

With `--data`, the compile records episodes: each one is four consecutive requests of one
flight from its first frame, twelve executed waypoints (one action chunk) apart, each with the
waypoints executed since the previous request and the actions of the floating-point policy.
`--num_fixtures N` counts requests, so `--num_fixtures 8` records two flights; flights too short
for four requests are skipped, and the compile prints how many. The instruction of a flight is
the dataset's `caption`. To record another one, define
`get_episode_instruction(model_properties, episode)` next to `get_layer_configuration` in the
configuration file you pass with `-c`: `episode` holds the flight's `index`, `environment`,
`dataset`, `instruction` (the dataset's) and `length`, and the function returns the instruction
to record, or `None` to keep the dataset's.

``` console
llima-compile -c layers.py -o openfly_out ./openfly_checkpoint --embodiment <environment> \
    --data ./flights_dataset --num_fixtures 8
```

The dataset is a LeRobot dataset (v3, or v2.1 with one file per episode). An instruction that
does not fit the compiled instruction rows is refused before anything is recorded, naming the
flight: compile with a larger `--max_instruction_tokens`, or return a shorter instruction for
that flight from `get_episode_instruction`. On a package with recorded episodes, `llima run`
([Check a robot policy on your DevKit](runtime.md#check-a-robot-policy-on-your-devkit))
replays every episode in order, from a cleared memory, and prints one line per episode: its
steps, the mean cosine and mean error of its actions, its worst step, and `events`, the share of
its steps whose memory events are those recorded at compile time.

Each recorded request also holds the policy's decisions: the flight template the motion prior
chose, the stop value of each waypoint against the threshold, and the last waypoint's position.
They are recorded to compare a build with the floating-point policy and do not decide PASS or
FAIL. Each recorded request also carries the floating-point policy's template margin, the gap
between its two best template scores, which the on-device check prints next to a template
disagreement.

### Precision

The parts of an OpenFly package in the layer configuration are the vision tower (`VISION`),
the language model's Gated DeltaNet layers (`LINEAR`) and attention layers (`PRE`, `CACHE`,
`POST`), the action expert (`ACTION_EXPERT`), the motion prior (`SOURCE_PRIOR`) and the memory
encoder (`MEMORY_ENCODER`). A layer can keep single projections at a higher precision with
`node_precision`; see [Quantizing a VLA for LLiMa](quantizing_vla.md#choosing-precisions-with-a-configuration-file).

## What a compiled policy expects

`devkit/policy_contract.json` in the model directory describes a request. You need
the fields below; the rest of the file is for the runtime.

``` json
{
  "cameras": [
    {"key": "observation.images.image", "order": 0, "source_height": 256, "source_width": 256, "optional": true},
    {"key": "observation.images.image2", "order": 1, "source_height": 256, "source_width": 256, "optional": true}
  ],
  "state": {"key": "observation.state", "size": 8},
  "actions": {"key": "action", "size": 7, "horizon": 50},
  "robot": {"fps": 10.0}
}
```

- `cameras`: send one frame per camera, in `order`. `key` is the camera's name in the
  training dataset. An `optional` camera may be left out of a request.
- `state.size`: the number of state values, concatenated in the dataset's
  `observation.state` order.
- `actions.horizon` × `actions.size`: the shape of the action chunk a request returns.
- `robot.fps`: the control rate the policy was trained at.

An OpenFly contract also has:

- `environment`: the environment the package was compiled for.
- `actions.stop`: the stop rule, `{"lane", "threshold", "zero_lanes"}`: a waypoint whose
  `lane` value is above `threshold`, in robot units, has its `zero_lanes` set to 0.
- `memory`: the episode memory, `{"mode", "window", "tau_action", "min_gap", "max_segment",
  "live_tail", "max_events", "tokens_per_event", "max_age", "prompt"}`. `mode` is always
  stated; `"causal"` is the only rule.

## Cameras

Send each camera frame as it comes from the camera, as `uint8` RGB. The policy resizes,
pads, crops and normalizes it exactly as in training, so do not resize or normalize
frames yourself.

- π0.5 and SmolVLA accept frames of any size: they resize with padding.
- GR00T and OpenFly crop and resize for one frame size, `source_height` × `source_width` in the
  contract, set when the policy is compiled. A frame of another size is refused with
  `Camera <key> frames must be <height> x <width> (height x width), got <height> x <width>`.

## Errors you can hit

| Message | Cause | What to do |
| --- | --- | --- |
| `<checkpoint> has no config.json` | The directory is not a saved policy. | Point `llima-compile` at the directory LeRobot saved the policy to. |
| `<checkpoint> has no <file>; LeRobot saves it with the policy` | The processor or statistics files are missing. | Copy the whole policy directory, not only the weights. |
| `Unknown action-model family '<name>'; known: ...` | The checkpoint's policy type is not supported. | Use one of the policies listed above. |
| `The SmolVLA backbone <repository> is not in the local Hugging Face cache; ...` | The SmolVLM backbone files were not downloaded. | Run the `hf download` command the message prints, or pass a folder holding the files with `--tokenizer`. |
| `<family>: the --tokenizer folder <dir> has no <files>; ...` | The folder given with `--tokenizer` lacks files the policy reads. | Download the named files from the backbone's Hugging Face repository into the folder. |
| `<dir> is not a LeRobot dataset (no meta/info.json)` | `--data` does not point at a LeRobot dataset. | Pass the dataset's root directory. |
| `<option> does not apply to <family> checkpoints (llima-compile --<option>)` | `--embodiment`, `--camera_size` or `--tokenizer` was given for a family that does not use it. | Leave the option out. |
| `--<option> applies to action-model checkpoints only` | A policy option was given for a model that is not a policy. | Leave the option out. |
| `memory.mode ... only the causal rule is supported`, or `... has no mode (memory.mode)` | The policy contract's memory block states another event rule, or none. | Compile the package again with this LLiMa. |
| `episode <n> (environment <name>): its instruction needs about <k> prompt tokens; the model is compiled for <m> ...` | A recorded flight's instruction is longer than the compiled instruction rows. | Compile with a larger `--max_instruction_tokens`, or return a shorter instruction for that flight from `get_episode_instruction` in the `-c` file. |
| `resume would change the package written from other inputs: ...` | `--resume` was given with other options, checkpoint files or tool versions than the build it resumes. | Pass the same ones, or rebuild without `--resume`. |
| `fixture <id> (episode <e>, frame <f>) was recorded from another dataset: ...` | `--resume` was given a dataset whose samples differ from those the kept fixtures were recorded from. | Pass the dataset the fixtures were recorded from, or rebuild without `--resume`. |
| `resume would rewrite <file> with another <key>: ...` | `--resume` would write a contract file of the engine (`policy_contract.json`, `vla_config.json`) with other contents than the build it resumes, for example a robot rest pose changed by a dataset episode that no kept fixture records. | Pass the same checkpoint, options and dataset, or rebuild without `--resume`. |
| `... the group size must divide the input channels` | A pre-quantized checkpoint uses a group size LLiMa cannot read. | Quantize with groups of 128 or 256 input channels. |

## Next steps

- [Quantizing a VLA for LLiMa](quantizing_vla.md): precisions per part and
  pre-quantized checkpoints.
- [Run a robot policy](/develop-apps/development-workflow/genai-model/direct-api#run-a-robot-policy)
  from a C++ or Python application with Neat.
- [Examples](https://developer.sima.ai/examples): drive an SO-101 arm with a policy.
