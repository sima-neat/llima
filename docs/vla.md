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

Measured on a Modalix DevKit, platform release 3.0.0. Cameras gives the number of
cameras and the frame size (height × width) sent in each request. Time per request is
the median time from camera frames in to actions out, camera preprocessing included.

Accuracy compares the DevKit's actions with the floating-point policy on eight
requests recorded from the policy's dataset: the mean cosine similarity (1 is
identical) and the mean absolute error, both in the policy's normalized action units.
A build with INT8 or INT4 weights in any graph passes at a cosine of 0.995 or more and
an error of 0.03 or less; a build whose graphs all stay BF16 is held to 0.999 and 0.01.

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
  build must be given a folder with the same files.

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
  depends on your camera size: pass `--data`, or set `camera_size=(height, width)` in
  `ActionCompileOptions`.
- For a checkpoint with relative actions, pass `--data`: it writes the dataset's action
  names into the policy's processor files, which a LeRobot rollout needs.

INT4 weights on the DiT blocks are the recommended choice; see the GR00T example in
[Quantizing a VLA for LLiMa](quantizing_vla.md#choosing-precisions-with-a-configuration-file).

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

## Cameras

Send each camera frame as it comes from the camera, as `uint8` RGB. The policy resizes,
pads, crops and normalizes it exactly as in training, so do not resize or normalize
frames yourself.

- π0.5 and SmolVLA accept frames of any size: they resize with padding.
- GR00T crops and resizes for one frame size, `source_height` × `source_width` in the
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
