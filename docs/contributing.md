# Contributing to LLiMa

LLiMa contains a host-side GenAI compiler and a C++ runtime for Modalix. The
runtime exposes packaged CLI, HTTP, and ZMQ entry points. Python orchestrates
the CLI. Keep compiler and runtime environments and dependencies separate.

## Coding-Agent Skills

Use the contributor skills from an LLiMa checkout. `AGENTS.md` maps tasks to
`agents/skills/`. Codex discovers the links in `.agents/skills/` and Claude Code
uses `.claude/skills/`.

Use `llima-contribute` to locate repository guidance and `llima-add-model-support`
for architecture or checkpoint work. The `sima-llima-compile-run` playbook covers
compiling and running a supported checkpoint.

If you installed `sima-contribute-to-llima` or `sima-add-llima-model-support`,
run `sima-cli playbooks remove <id>` for each old ID before updating your
playbooks.

## Repository Map

| Area | Paths | Responsibility |
| --- | --- | --- |
| Configuration | `sima_lmm/config/` | LLM, VLM, and ASR configuration contracts |
| Ingestion | `sima_lmm/hf/`, `sima_lmm/gguf/` | Hugging Face and GGUF loading and conversion |
| Compilation | `sima_lmm/model/`, `sima_lmm/preproc/` | Model parts, quantization, graphs, and preprocessing |
| Host tools | `sima_lmm/host/` | Compile, deploy, LoRA, and benchmark entry points |
| Evaluation | `sima_lmm/mole/` | MoLE workflows |
| Runtime CLI | `runtime/devkit/` | Python CLI orchestration and model management |
| C++ runtime | `runtime/src/`, `runtime/include/sima_lmm/`, `runtime/devkit/Binding.cpp` | Models, tokenizer, MLA, CLI/HTTP/ZMQ implementations, and the internal CLI binding |
| Tests | `tests/` | Compiler and Modalix runtime tests |
| Packaging | `CMakeLists.txt`, `cmake/`, `build*.sh`, `tools/install_*.sh` | Debian, wheel, and artifact assembly |
| CI/caches | `.github/workflows/`, `tools/ci/`, `tools/hf-safetensors/` | Builds, tests, and model caches |
| Docs/skills | `README.md`, `docs/`, `agents/skills/`, `skills/` | User, contributor, and Playbooks guidance |

Compiler-only dependencies must not enter `runtime/` or the Modalix
runtime packages.

## Runtime Architecture

Suppose `model` is a loaded `VisionLanguageModel` with a free cache slot. This
request asks for up to 16 new tokens and selects the `geography` context.

```cpp
auto chat = model.create_chat();
chat.add_query("Where is Paris?");
auto result = model.generate(chat, {
    .max_new_tokens = 16,
    .cache_id = "geography",
});
```

1. **`Chat` and `VisionLanguageModel` start the request.** `Chat` holds the conversation. Inside `generate()`, `ModelLock` keeps the target and any attached draft alive and prevents other requests from using them during this call.
2. **`VlmHelper` and `Tokenizer` prepare the prompt.** The helper applies the model's chat template, and the tokenizer converts the formatted text to token IDs. The facade validates the prepared prompt before claiming a cache slot.
3. **`RequestScope` selects a `SequenceCache`.** The call activates the slot for `geography`. A later request with the same ID and a matching prompt prefix can reuse the saved calculations. A different ID selects its own saved state.
4. **`LanguageModel` generates tokens.** During prefill, it processes prompt tokens whose state it cannot reuse. During decoding, it generates the answer. With a draft attached, it selects the model's speculative decoding method.
5. **`LayerExecutor` and `MlaModelWithBuffer` run the compiled programs.** The executor connects each stage to its inputs and outputs. `MlaModelWithBuffer` queues the programs through the Runner MLA backend, which runs them on the Modalix accelerator.
6. **`TextStreamer` delivers callbacks and `ChatResult` carries the final answer.** With a text callback, the caller can receive chunks during generation. The request finishes its callbacks before `generate()` returns the decoded text, token IDs, metrics, and finish reason.

| Owner | What it holds | Lifetime |
| --- | --- | --- |
| `LanguageAssets` | Loaded model data, such as embeddings and position tables | Shared by compatible loaded models |
| `SequenceCache` | Saved prompt tokens, attention KV data, and recurrent state | One per allocated cache slot |
| `LanguageWorkspace` | Working buffers and compiled program bindings | Reused across requests on one model |
| `RequestScope` | Active request state, cancellation checks, and callback completion | One call |

Start at prompt preparation if the input tokens look wrong, at cache selection
if the problem appears when switching IDs, or at layer execution if a compiled
program fails.

## Development Environments

### Runtime and packaging

Use the Palette SDK to build all runtime packages and packaged tests.

```bash
./build.sh --all --clean
```

The normal build handles its required setup, including submodules; do not run a
separate dependency-bootstrap step for the standard workflow.

Useful narrower builds:

```bash
./build.sh --clean --core
./build.sh --clean --core --dev
./build.sh --clean --cli
./build.sh --no-dist
```

Build-cohort tags such as `v1.0.0_B3120` keep that Git and artifact identity.
Their Debian and Python package version is `1.0.0+b3120`; CMake uses the numeric
release version `1.0.0`. Plain release tags such as `v1.0.0` keep version `1.0.0`.

Outputs are generated under `build-deb/` and staged under `dist/`. Modalix is
required for MLA execution and real `llima run` validation.

### Compiler development

Use the Python 3.12 environment installed by Model Compiler. Search in order:

1. `/sdk-extensions/model-compiler`
2. `/sdk-add-on/model-compiler`
3. `$HOME/sdk-extensions/model-compiler`

```bash
source <model-compiler-venv>/bin/activate
python -m pip install -e '.[sdk_ext,tests]'
llima-compile --help
```

Do not create another environment that shadows the installed compiler
packages. Build publication profiles with:

```bash
./build_compiler_wheel.sh
./build_mole_package.sh
```

They use wheel tooling under `build/` and stage outputs under `dist/compiler/`
and `dist/mole/`.

### Whisper and ASR development

The public `llima-compile` workflow covers LLMs and VLMs. Existing Whisper
compilation instead uses the contributor utility
`scripts/gen_models--openai--whisper.py`:

```bash
python scripts/gen_models--openai--whisper.py \
  --model_path /path/to/openai/whisper-small \
  --output /path/to/whisper-output \
  --part all
```

Run it in the Model Compiler environment with an explicit model path.
`--part` accepts `all`, `encoder`, `language_detect`, `init`, `single_pre`,
`single_post`, and `single_cache`. Add `--enable_log_probe` to compile
log-probe-enabled decoder outputs; use `--part all --enable_log_probe` for a
complete log-probe build.

Whisper model repositories contain one ELF per encoder layer. The runtime does
not support legacy repositories with a monolithic encoder ELF; download a
layered model or recompile the checkpoint with the current LLiMa version.

Compiler changes normally touch `sima_lmm/config/whisper_config.py`,
`sima_lmm/model/whisper_*.py`, and the script; runtime changes touch
`runtime/src/whisper/`. Validate with the packaged C++ ASR runtime
test documented in `tests/README.md` and representative audio on Modalix. This
is a Whisper-specific path, not a general ASR architecture framework.

### Native graph components

Use `ModelGraph` from `sima_lmm/model/model_graph.py`. It binds the component's
source weights, precision and output path once. Graph-node construction lives
in the class; independent array-layout and naming utilities remain module
functions. Model components use the graph methods. A component's implementation can then focus on its topology:

```python
from sima_lmm.model.model_graph import ModelGraph

def generate_graph(self, layer_cfg, quantizable):
    graph = ModelGraph(self, {"hidden": (1, 1, self.num_tokens, self.cfg.d_model)}, quantizable)
    hidden = graph.layer_norm("model.norm", graph.inputs["hidden"])
    output = graph.mlp("model.mlp", hidden, "gelu", residual=graph.inputs["hidden"])
    graph.save([output])
```

Define a standalone component's inputs, top-level topology and `graph.save()`
inside `generate_graph()`. Keep `_build_nodes(graph, inputs)` for shared graph
construction, such as Whisper's pre/cache/post parts used by its combined
decoder graphs.

Logging is scoped by `BaseModel.gen_files()`; graph construction does not need a
separate logging argument.

Shapes infer FP32 inputs for `quantizable=True` (a floating graph to quantize
later), or BF16 for `False` (a direct graph using the source weight precision).
Use `input_dtypes={"cache": np.int8}` for integer inputs such as caches; names must
match the input specifications. Existing explicit AFE tensor specifications remain
supported for low-level callers. Input and output
order follows the supplied specifications; shapes and output types come from
AFE's inference. `constant()` casts floating data to the activation precision;
use `dtype=np.int32`, for example, when integer constants require a specific
width. Node names follow AFE's deterministic creation counter.

Import `Node` from `model_graph.py` for graph-node annotations. Helpers receive
the graph rather than a separate `quantizable` flag. `graph.constant()` selects
floating precision automatically; use the NumPy `graph.dtype` when host-side
array calculations need that precision. The stage flag stays at `generate_graph()`
and graph construction.

`save()` finishes the MLA subnet and creates outer-graph output tuples, preserves integer
outputs, casts BF16 outputs to FP32 on EV, and writes the standard artifact name
(`.fp32` for a floating graph). Use `finish()` instead to obtain the completed
network. Both accept `transform_subnet` for model-specific rewrites before the
outer outputs are extracted. Pass the graph itself to component helpers; inputs,
precision and source weights remain bound to the same object.

Run a finished graph with named NumPy inputs:

```python
graph.finish([output])
outputs = graph.run(hidden=x)
outputs_jax = graph.run(hidden=x, use_jax=True)
graph.save()
```

Input names, shapes and dtypes must match the declared inputs; no implicit casts
are applied. Outputs follow the order supplied to `finish()`. NumPy execution
uses AFE fast mode, which may differ from MLA reference arithmetic. `use_jax=True`
selects JAX reference execution, where fast mode has no effect. JAX operations
use its configured backend and can use a GPU with a compatible JAX installation.
This API does not
quantize, compile or run on Modalix. Finish once, then reuse `run()` and `save()`;
`save(outputs)` remains available to finish and save a graph in one step.

Common operations include `add`, `sub`, `mul`, `matmul`, `concat`, `slice`,
`transpose`, `reshape`, `softmax`, `topk`, `sum_channels`, `argmax`, `linear`, `conv`, `layer_norm`, `rms_norm`,
`activation`, `softcap`, `mlp`, `rope`, `rope2d`, `split_heads`, `merge_heads`, `split_concat`,
`clip`, `avgpool2d`, `space_to_depth`, `quant`, and `dequant`. A gated MLP uses
`projections=("gate_proj", "up_proj", "down_proj")`; the default is
`("fc1", "fc2")`. `rms_norm("model.norm", input)` uses the language configuration's
epsilon and weight offset. An explicit `epsilon` keeps zero weight offset unless
`weight_offset` is also supplied, for vision and GDN norms.
`rms_norm(None, input, epsilon=...)` infers weightless channels.
RoPE supports full, partial and proportional split-half rotation.
`rope2d(input, cos_x, sin_x, cos_y, sin_y)` rotates channel quarters in
`[x-real, x-imag, y-real, y-imag]` order. `split_heads(input, heads, repeat=...)`
repeats each head for grouped-query patterns. `split_concat()` exposes AFE's
regrouping operation for spatial/token layouts that need more than a reshape.
`space_to_depth(input, blocksize)` merges complete spatial blocks into channels.
`quant(input)` returns `(int8_values, scale)`; `dequant(int8_values, scale)`
restores the graph's activation precision. `argmax(input)` returns INT32 channel indices.
`slice(input, begin, end, stride, axis)` automatically uses selector convolutions
for unaligned, contiguous, single-axis channel slices of rank-four FP32/BF16 tensors; other
slices retain AFE's native behavior.

`linear("model.proj", input)` resolves `model.proj.weight` and its optional bias,
converts OI source weights to SiMa's layout, and retains packed weight values,
scales, nonaligned group sizes and relocation metadata. `conv()` infers OIW or
OIHW source layouts; an explicit transform can convert other source layouts,
such as Qwen's five-dimensional patch weights. `WeightOptions` documents source-name, layout,
weight/scale/bias transform and relocation overrides. When slicing grouped
weights, supply the corresponding `scale_process_func`; groups must retain the
checkpoint's actual size. LoRA rank and merged-adapter behavior are explicit
arguments to `linear()` and `mlp()`.

Build attention from projections and head layout operations. Fold query scaling
into `linear()` to retain the existing projection rounding:

```python
queries = graph.split_heads(graph.linear("attn.q_proj", hidden, scale=head_dim ** -0.5), heads)
keys = graph.split_heads(graph.linear("attn.k_proj", hidden), heads)
values = graph.split_heads(graph.linear("attn.v_proj", hidden), heads)
context = graph.attention(queries, keys, values)
output = graph.linear("attn.out_proj", graph.merge_heads(context))
```

`split_heads()` handles unaligned head channels through selector convolutions.
Standard vision attention pads projection weights for unaligned heads to avoid these
convolutions; grouped output weights retain their original layout.
`attention()` uses query/key lengths to select separate head branches for large
attention tensors, including cross-attention. It accepts an additive `mask` and
assumes queries are already scaled unless `score_scale` is supplied. That scale is applied after
Q×K and before the mask, preserving models such as Qwen vision's BF16 order.
Masks must be rank-four, vectors or scalars and broadcast to `[N,H,T_query,T_key]`;
unsupported shapes raise `ValueError`.

`graph.matmul(lhs, rhs)` creates an MLA batch matmul. Both transpose flags default
to `False`; use `transpose_a=True` for Kᵀ×V or `transpose_b=True` for Q×Kᵀ.
Inputs must be rank-four FP32/BF16 tensors with matching batches and contraction
dimensions. Divisible head counts use implicit repetition for grouped-query
attention; invalid shapes or types raise `ValueError`.

`graph.softmax(x)` defaults to the last axis; an explicit `axis` is supported.
Use `graph.slice(x, start=0, stop=128, axis=-1)` for a contiguous single-axis slice,
or the existing `begin`/`end`/`stride`/`axis` lists for multi-axis slicing. The
single-axis form defaults to start zero, requires an explicit axis and in-range
nonempty bounds, and retains unaligned-channel handling. Do not mix the two forms.

`ModelGraph` extends AFE's `SimaBuilder`, so native operations are available
on the same object as the common helpers:

```python
projected = graph.linear("model.proj", graph.inputs["hidden"])
output = graph.add(projected, graph.inputs["hidden"])
graph.save([output])
```

Concise primitive operations are direct aliases of AFE methods, retaining their
signatures, type inference and deterministic naming. For uncommon operations,
inherited `create_*` methods remain available on the same graph. Graphs requiring
a custom multi-subnet lifecycle can still use AFE's `SimaBuilder` directly with
the low-level operation helpers.

Tessellation is inferred centrally in `sima_analysis.get_tessellate_parameters()`:
HWC16 layout, automatic tile sizes and deterministic persistent buffer names.
Ordinary components inherit empty overrides from `BaseModel`. Exceptional
layouts, such as strided KV caches, override the existing
`get_mla_input_tessellate_params()` / `get_mla_output_tessellate_params()` methods;
keys are tensor indices (negative indices count from the end).

Whisper components, all native language graph parts and the standard vision tower
show this API in use; their attention, MLP and rotary helpers share the same
implementations. DFlash context fusion, K/V projection and state resolver components
also use `generate_graph()` and `ModelGraph`. Its final draft graph keeps the paired
target's packed output-head weights and scales; verification retains the S1 and
solved-intermediate outputs expected by the runtime resolver.

## Testing

Use the [test guide](https://github.com/sima-neat/llima/blob/develop/tests/README.md)
to choose coverage for the affected behavior. Reuse existing tests and add
focused coverage where needed. Verify that required cases ran and passed.

### Hermetic tests

Keep pure configuration, mapping, serialization, validation, and numerical
logic independent of model downloads:

```bash
pytest -q <targeted-test-path>
```

### Model-backed compiler tests

Select the affected group in the
[compiler test commands](https://github.com/sima-neat/llima/blob/develop/tests/README.md#running-compiler-tests-locally)
and prepare its required model inputs. Generate native SDK graphs and numerical
comparison artifacts during the test run.

### Runtime validation

Build the candidate runtime packages and test extras. Follow the
[DevKit test commands](https://github.com/sima-neat/llima/blob/develop/tests/README.md#running-runtime-tests-on-a-devkit)
on Modalix for changes to model loading, inference, tokenization, multimodal
preprocessing, speculative decoding, CLI/HTTP/ZMQ, or resource lifecycle.
Add a representative smoke test when needed.

```bash
llima run <model_dir> --mode cli
```

For VLM changes, include an image-grounded prompt.

For changes to the installed C++ API, runtime packages, or behavior exposed
through Neat Core's GenAI API, build Core against the candidate
`sima-lmm-core` and `sima-lmm-dev` packages. Run the affected Core GenAI C++
tests on Modalix.

### Packaging validation

Build each affected profile using the commands under Development Environments.
Verify package names, file ownership, install manifests, dependencies, checksums,
and metadata.

## Coding Standards

### C++ style

First-party C++ (`runtime/`, `tests/`) follows one style. `.clang-format` defines the layout and
`.clang-tidy` checks the naming rules below; both run with clang-format and clang-tidy 18 in the
Code Hygiene CI job. `third_party/` keeps its upstream style.

| What | Convention | Example |
| --- | --- | --- |
| Types (class, struct, enum class, aliases) | `PascalCase` | `VisionLanguageModel`, `MlaBuffer` |
| Methods and free functions | `snake_case`, usually starting with a verb | `generate()`, `get_tool_call_format()` |
| Public data fields | `snake_case` | `ChatResult::token_ids` |
| Private and protected members | `snake_case` with a trailing underscore | `workspace_` |
| Static members and other static or global variables | `s_snake_case` | `s_instances` |
| `static const` / `constexpr` configuration values | `PascalCase` | `SampleRate` |
| Parameters and local variables | `snake_case` | `input_token_ids` |
| Template parameters | `T_PascalCase` | `T_Value` |
| Enum values | `PascalCase` | `FinishReason::Stop` |
| Files | `PascalCase.cpp` / `PascalCase.hpp` | `LanguageModel.cpp` |
| Macros | `UPPER_CASE` | |
| Namespaces and folders | lower case | `simaai::llima`, `runtime/src/language/` |

Acronyms are written as words: `MlaBuffer`, `KvCache`, `RopeConfig`, `VlmConfig`.

Function names usually start with a verb, or read as a question when they return a boolean. The
table is a guide to what reads well, not a rule: a clearer name wins (`ends_with_chinese_char`,
`supports_image`).

| Prefix | Meaning |
| --- | --- |
| `Get` / `Set` | Read or write a property; `Get` may return `std::optional` when the value can be missing |
| `Is` / `Has` / `Contains` / `Should` | Boolean query without side effects |
| verb / past participle | The verb changes the object in place; the participle returns a changed copy and is `const` |
| `Create` / `Destroy` | Make or release an object that owns a resource (buffers, programs, contexts) |
| `Make` | Static factory for a plain value type with nothing to release |
| `Allocate` / `Free` | Take or return a slot or memory from a pool or allocator |
| `From` / `To` / `As` | Construct from, convert into, or reinterpret as another representation |
| `Find` | Search that may find nothing; returns `std::optional` or `std::expected` |
| `Try` | Attempt that may not happen; failing is a normal outcome and the result says which |
| `Compute` | Derive a result that takes real work, unlike a cheap `Get` |
| `Queue` | Record work to run later |
| `Begin` / `End` | Open and close a scope that must be paired |
| `On` | Callback invoked by the runtime, not called directly |
| `Load` | Read data from a file or other source |

Language conventions:

- Headers start with `#pragma once`; nested namespaces are written `namespace simaai::llima`.
- Helpers local to a source file go in an anonymous namespace, not `static`.
- Overriding methods say `override`; single-argument constructors are `explicit`; getters are
  `[[nodiscard]]`.
- Every `if`, `else`, `for`, `while` and `do` body has braces, also a single statement.
- A condition starts on the line of its `if (`, `while (`, `for (` or `switch (`; continuation lines
  start with their operator, and clang-format aligns them under the first operand.
- Prefer explicit types to `auto` where the type can be named without noise
  (`const float scale = static_cast<float>(value);`). `auto` stays fine for iterators, lambdas,
  structured bindings and long template types.
- Prefer a blank line before and after a control block (`if`/`else`, `for`, `while`, `switch`) and
  between groups of statements that belong together, so a function reads in steps. A
  recommendation, not checked by a tool.

Exceptions:

- Data members of serialized structs keep their key as their name: the JSON configuration
  (`VlmConfig.hpp`, `WhisperConfig.hpp`) with `// NOLINT(readability-identifier-naming): JSON key`,
  and the ZMQ metadata (`ZmqServer.hpp`) with `// NOLINT(readability-identifier-naming): MessagePack key`.
- Names that C++ or a library requires keep their spelling: `to_json` and `from_json` (nlohmann),
  `sink_it_` and `flush_` (spdlog sinks), `main`, and the names nanobind's `NB_MODULE` and msgpack's
  `MSGPACK_DEFINE` generate. A range type would keep `begin`/`end`; llima has none today.
- Names registered for Python in `runtime/devkit/Binding.cpp` follow Python conventions.

Check a change locally from the SDK container: `--changed-only` checks the files changed since the
merge base with `origin/develop` (`--base <ref>` for another), `--all` checks every file. The SDK
image doesn't ship the clang tools, and clang-tidy reads the compile database of an SDK configure:

```bash
sudo apt-get install clang-format-18 clang-tidy-18 libomp-18-dev
./build.sh --configure-only -- -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
tools/ci/run_code_hygiene.sh --changed-only
```

### Compatibility and boundaries

Treat installed C++ headers, CLI commands, serialized configuration, package
metadata, and generated artifact layouts as
compatibility surfaces. Prefer additive changes. For a break, document
affected consumers, migration, and release intent; update callers, tests,
examples, and user docs.

Keep compiler, runtime, and MoLE dependencies separate. Runtime state must not
be an input to host compilation. Changes to runtime package boundaries must
preserve the roles of `sima-lmm-core`, `sima-lmm-dev`, and `sima-lmm-cli` and
include appropriate API/ABI validation.

### Implementation quality

- Target C++20 and Python versions declared in `pyproject.toml`.
- Follow surrounding formatting, naming, and include grouping; avoid broad
  mechanical reformatting.
- Keep installed interfaces minimal and implementation details private.
- Add Python type annotations where practical.
- Keep code comments short. Explain constraints such as ownership, numerical
  assumptions, and hardware requirements. Put design rationale in the PR.
- Reuse nearby helpers and tie guards and fallbacks to reachable failures.
- Preserve deterministic model selection, graph structure, serialization, and
  artifact names. Record seeds and avoid filesystem/process ordering.
- Reject unsupported or invalid input with context; preserve original causes
  across layers and never silently select another execution path.
- Bound worker coordination and teardown. Make buffer, handle, thread, and
  temporary-file ownership explicit; clean partial work safely.
- Avoid unnecessary allocation, copies, and synchronization in hot paths.

### Models, artifacts, dependencies, and secrets

Allowed persistent test material:

- reviewed JSON configuration contracts;
- source-controlled cases, seeds, tolerances, and comparison policy; and
- manifests for approved immutable Hugging Face/GGUF revisions.

Do not commit downloaded weights, customer data, or generated ONNX, NumPy,
quantized, MPK, ELF, or runtime model trees. Keep generated outputs in ignored
or temporary directories.

Use `deps/manifest.json` for package/platform versions. Treat `third_party/` as
vendored code; isolate and document intentional submodule updates. Do not add
compiler dependencies to runtime Debian packages.

Never commit or log tokens, SSH credentials, private repositories, signed
URLs, or personal paths. Keep gated-model authorization outside source control
and use public model IDs, immutable revisions, and redacted logs in reports.

## Documentation, Skills, and Pull Requests

When readers need new instructions, update the relevant guide for
[setup](setup.md), [compilation](compilation_genai.md),
[deployment](deployment.md), [runtime](runtime.md), or [MoLE](mole.md).
Follow the [localization guide](https://github.com/sima-neat/llima/blob/develop/docs/i18n/README.md)
for translated pages.

Check skill metadata and discovery from a clean checkout. To validate playbook
installation, run these commands from the repository root in a disposable
Palette SDK. The third command replaces the SDK's preinstalled compile/run
playbook.

```bash
sima-cli playbooks install ./agents/skills/llima-contribute
sima-cli playbooks install ./agents/skills/llima-add-model-support
sima-cli playbooks install --force ./skills/sima-llima-compile-run
```

Each install should report `detected: 1`, `valid: 1`, and `discarded: 0`.
The `sima-cli` version must satisfy `min_cli_version` in each `playbook.yml`.

For issue and PR preparation, follow [CONTRIBUTING.md](https://github.com/sima-neat/llima/blob/develop/CONTRIBUTING.md).

## SDK package lock handling

CI SDK host package operations use the shared helper from
`sima-neat/.github@main`. It retries only recognized dpkg/APT lock contention for up
to 120 seconds per operation, with owner/process diagnostics on contention.
Unrelated errors fail immediately; lock files and lock owners are left intact.
The helper does not manage the target sysroot or DevKit package database.
For local CI setup scripts, set `SDK_PACKAGE_HELPER` to the absolute path of
`scripts/sdk-package.sh` in the reviewed shared checkout. See the
[shared helper contract](https://github.com/sima-neat/.github/tree/main/actions/setup-sdk-package-helper).
