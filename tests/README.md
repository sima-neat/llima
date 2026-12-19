# LLiMa test suite

## Overview

LLiMa has two CI test paths with different artifacts and execution
environments. Vulcan CI orchestrates both paths: compiler tests are delegated
to a reusable workflow, while runtime tests run in a dedicated DevKit job.

| Area | CI entry point | Runner | Tested artifact | Hardware |
|------|----------------|--------|-----------------|----------|
| Model compiler | `.github/workflows/model-compiler-tests.yml`, called by `test-model-compiler` in `vulcan-ci.yml` | Host test runner | Exact compiler wheel for the candidate commit | No DevKit |
| Runtime | `test-devkit` in `.github/workflows/vulcan-ci.yml` | ARM64 Modalix runner | Exact LLiMa DEBs plus the runtime-test extras archive | Real DevKit and MLA hardware |

Compiler tests live under `tests/compilation/`. Runtime tests live under
`tests/runtime/`. Runtime coverage never falls back to host-only execution or
mock hardware services.

The attention-cache binding tests also run on a development host with a C++20
compiler and the Eigen, nlohmann-json, fmt and spdlog development headers.

```bash
cmake -S tests/runtime/host -B /tmp/llima-host-tests
cmake --build /tmp/llima-host-tests
ctest --test-dir /tmp/llima-host-tests --output-on-failure
```

### CI test scope selection

Vulcan CI compares feature branches with `develop` and independently decides
whether to run the Model Compiler and DevKit runtime suites. Compiler-only and
runtime-only changes run their respective suite, shared package or workflow
changes run both, and documentation-only changes run neither. Unclassified
paths fail safe by running both suites. Manual dispatches, tags, protected or
release branches, and branch-comparison failures also force both suites.

Package builds and publication remain unconditional. The scope decision only
controls the two expensive test jobs. Latest-tag promotion requires successful
artifact publication and accepts an intentional test skip only when the
corresponding resolver output is false.

After a successful latest-tag promotion on `develop` in the production Vulcan
environment, the `refresh-core` job dispatches Core's `vulcan-ci.yml` on
`develop` with a GitHub App token scoped to Core, so Core is rebuilt with the
LLiMa build that was just promoted. A rejected dispatch fails the job; Core
tests and promotion remain separate. `tests/ci/test_core_refresh.py` checks the
job condition, token scope and dispatch command.

## MoLE evaluator checks

Run `tests/mole/` in the candidate MoLE environment with network access disabled
through Hugging Face's offline settings. This exercises
upstream RealWorldQA, DocVQA and ChartQA protocols/scoring against prepared tiny
datasets and the actual ZMQ client in both host and DevKit-local modes. It does
not validate MLA execution or measured model accuracy.

```bash
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
  python -P -m pytest -o addopts='' tests/mole -q
```

The runtime suite's `test_zmq_black_box.py` also checks image/text generation,
multiple images, malformed request recovery and runtime identity against the
installed candidate packages on Modalix. Set `SIMA_TEST_LLIMA_VLM_MODEL` to the
packaged Qwen3.5-2B model directory for the initial model validation. Run the
full dataset evaluation in both modes following
[MoLE image-plus-text accuracy](../docs/mole.md#image-plus-text-accuracy) before publishing support
or accuracy results. Those hardware checks are required even if hermetic tests
and the package build pass.

## Model compiler CI

### Purpose

The compiler workflow validates the exact LLiMa compiler wheel produced for
the candidate commit. It covers configuration, model ingestion, generated
native SDK graphs, quantization, and a bounded full compilation pipeline.

Model inputs are downloaded from the internal Vulcan cache. After preparation,
Hugging Face and Transformers run in offline mode so test groups cannot
silently fetch additional inputs.

### Test inputs and model cache

The workflow downloads every active source from the Hugging Face,
configuration-only, and GGUF manifests into a runner-local model directory.

The preparation step:

- Validates cache manifests and selection fingerprints.
- Downloads files concurrently.
- Verifies file sizes and SHA-256 digests.
- Produces model-input provenance.
- Exports `LLIMA_HF_MODELS_PATH`.
- Enables `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.

All model-backed compiler groups use these prepared files. For local runs,
point `LLIMA_HF_MODELS_PATH` at a directory with the same layout:

```bash
export LLIMA_HF_MODELS_PATH=/path/to/llima-model-inputs
```

### Test groups

Use one representative model case per architecture in each applicable suite.
Reuse the same checkpoint for configuration, ingestion, graph, and integration
coverage. Do not add separate model cases for parameter sizes, fine-tunes, or
revisions of the same architecture. Component and precision checks reuse that
representative; cover configuration variants with small hermetic tests.

#### Fast compiler unit tests

- Location: `tests/compilation/unit/`
- Marker: `compiler_unit`
- Expected cases: 566

Fast, hermetic tests that run before model inputs are downloaded:

- Configuration parsing and validation.
- Per-layer vision partitioning, tensor shapes, and deepstack routing.
- Quantization configuration and precision selection.
- Weight-name mapping.
- Small pure-Python compiler checks.

The fixtures remove model-cache environment variables, enable Hugging Face
offline mode, and reject network connections.

#### Configuration contract regression

- Location: `tests/compilation/configuration/`
- Marker: `compiler_config`
- Expected cases: 27

Generates `VlmConfig` objects from cached Hugging Face and GGUF sources and
compares them with the checked-in JSON contracts under
`tests/compilation/configuration/references/`.

This protects:

- Model and architecture detection.
- Language, vision, and multimodal configuration.
- Tensor dimensions and attention configuration.
- Tokenizer and context configuration.
- Hugging Face and GGUF configuration compatibility.

#### Model-source ingestion

- Location: `tests/compilation/source_ingestion/`
- Marker: `compiler_source`
- Expected cases: 5

This group validates:

- GGUF parser detection for Q8_0 and Q4_0 inputs.
- Two exhaustive dequantization cases: Q8_0 and Q4_0.
- Numerical comparison with the BF16 GGUF reference and GGUF library.
- Resolution of Hugging Face weight names to GGUF weights.
- Shape agreement between Hugging Face and BF16 GGUF weights.

The two numerical comparisons are exhaustive across model tensors and share
the BF16 reference weights. Weight-name and shape checks use BF16 once because
the mapping is independent of quantization format. Fast unit tests retain
coverage of the other GGUF quantization formats.

#### Native graph generation and validation

- Location: `tests/compilation/graph_regression/`
- Marker: `compiler_graph_regression`
- Expected cases: 42

28 cases are required. The 4 SmolVLM2 component checks use one
representative checkpoint, SmolVLM2-256M, and are informative
until the published develop compiler includes that architecture. The 9 language
`pre` cases are informative while the published develop wheel builds them with
half-width `freq_real` / `freq_imag` inputs; they return to required once a
develop wheel that computes RoPE as a channel permutation (#371) is published
(`_ROPE_TABLE_TRANSITION` in `tests/compilation/cases.py`).
The Gemma 4 audio case checks the first, middle and final encoder layers on
the E2B checkpoint. It is informative until a develop compiler with audio
support is published.

Every case:

1. Generates a floating-point native SDK graph (`.fp32.sima`) through the model component.
2. Loads the graph and validates its input/output types and fixed shapes.
3. Creates deterministic inputs.
4. Executes the graph with AFE's reference executor.
5. Validates output count, dtype, shape and finite values.

Vision cases cover layer 0, including patch and position embeddings, plus one
intermediate layer selected deterministically from the case ID. The same
layers are generated for both revisions and executed independently.
SmolVLM2 also generates the last vision layer to cover its connector.

Feature branches, except `release*`, also generate the same components with
the latest published `develop` compiler wheel. `develop`, `main`, `release*`,
and tag builds validate the candidate only because those refs do not have a
separate baseline artifact.

Baseline generation uses develop's existing native SDK path; it does not
require the new `ModelGraph` wrapper. The test model factory supplies the
legacy constructor path only when the published baseline API requires it;
no ONNX graph is generated or executed.

Each case declares one regression mode in `tests/compilation/cases.py`:

- `required`: candidate and baseline generation must succeed; interface or
  numerical differences fail.
- `informative`: candidate generation and execution must succeed. Missing
  baseline support or differences emit warnings.
- `disabled`: neither revision generates or executes the case.

Use `informative` for new model support that is not yet available from the
published `develop` compiler. Change it to `required` once baseline support is
available.

Generated SDK graphs and NumPy payloads are deleted after the workflow. They
are not stored in the repository or artifact cache.

#### Generated-graph and quantization integration

- Location: `tests/compilation/graph_integration/`
- Marker: `compiler_graph_integration`
- Expected cases: 58 standard and 6 high-memory

This group validates:

- Embedding quantization and dequantization wiring.
- Staged native FP32 graph quantization versus direct quantized generation.
- Whisper SiMa graph numerical and output-contract comparisons against Hugging Face, including
  BF16/INT8 quantization, using deterministic synthetic weights.
- One Q4_0 GGUF pre-layer graph smoke case against a Hugging Face BF16 graph.
- Speculative pre, cache, post, and draft-FC graph generation.

SmolVLM2 cases compare real final-encoder-layer and connector outputs against
Transformers using the 256M representative, in floating and direct BF16 graph paths.
They also check aspect-preserving preprocessing, frame order, and one visual
token block per image.

The speculative-decoding cases are serial and high-memory. CI runs the 34
standard cases first and the 6 high-memory cases separately.

#### Selected-model full compilation E2E

- Location: `tests/compilation/e2e/`
- Marker: `compiler_e2e`
- Expected cases: 1

This bounded end-to-end case:

1. Selects an eligible model deterministically from the candidate commit SHA.
2. Resolves and validates cached source provenance.
3. Generates a floating-point Model SDK graph directly from the source model.
4. Quantizes the Model SDK graph.
5. Invokes Model Compiler.
6. Validates the resulting MPK archive and MLA ELF.

The test selects layer 0 and INT4 quantization to cover the complete pipeline
without compiling an entire generative model. The staged commands follow the
default direct Model SDK compilation path while preserving per-stage timings
and diagnostics. It is serial and high-memory.

### Compiler test definitions and helpers

- `tests/compilation/cases.py` contains the model and component matrices.
- `tests/compilation/conftest.py` resolves the prepared model-input directory.
- `tests/compilation/helpers/` contains model-loading, path-validation, and
  output-comparison helpers.
- The root `pytest.ini` declares compiler markers and makes the compiler
  premerge suite the safe repository default. Its `testpaths` excludes the
  DevKit runtime suite.

The workflow audits expected case counts and rejects unexpected skips. Update
both the centralized matrix and the expected count in
`.github/workflows/model-compiler-tests.yml` when adding or removing cases.

### Running compiler tests locally

Activate a Model Compiler environment and install the LLiMa compiler wheel
with its test dependencies.

Fast hermetic tests:

```bash
python -P -m pytest \
  -c pytest.ini \
  tests/compilation/unit \
  -m compiler_unit \
  --strict-markers \
  -vv -ra
```

Cached-model groups:

```bash
export LLIMA_HF_MODELS_PATH=/path/to/llima-model-inputs

python -P -m pytest \
  -c pytest.ini \
  tests/compilation/configuration \
  -m compiler_config \
  --strict-markers \
  -vv -ra

python -P -m pytest \
  -c pytest.ini \
  tests/compilation/source_ingestion \
  -m compiler_source \
  --strict-markers \
  -vv -ra

python -P -m pytest \
  -c pytest.ini \
  tests/compilation/graph_integration \
  -m "compiler_graph_integration and not high_memory" \
  --strict-markers \
  -vv -ra
```

Native graph regression additionally requires separately generated candidate
and baseline roots and manifests. The authoritative invocation is maintained in
`.github/workflows/model-compiler-tests.yml`.

### Compiler reference-artifact policy

- Checked-in JSON configuration contracts are allowed.
- Reference SDK graphs and NumPy output files are not checked in or stored
  externally.
- Numerical regression compares candidate and baseline artifacts generated
  during the same workflow run.
- Generated graphs, quantization, and compilation payloads are temporary.

## DevKit runtime CI

### Purpose and requirements

Runtime CI validates installed artifacts through the same public entry points
used on a Modalix DevKit. It requires:

- ARM64 Modalix hardware.
- MLA hardware initialized by the platform service.
- Exact LLiMa packages from the candidate build.

Missing models, packages, services, or the wrong architecture are failures,
not skips or host-side fallbacks.

### Runtime artifacts

`./build.sh --all` cross-compiles the C++ tests and creates:

```text
dist/sima-lmm-<version>-Linux-extras.tar.gz
```

The extras archive contains:

- Relocatable test executables and CTest metadata under
  `lib/sima-lmm/tests/`.
- Pytest sources and runtime helpers under
  `share/sima-lmm/tests/runtime/`.

The archive does not duplicate runtime libraries or media. Tests link against
the installed runtime and use the image and audio assets installed by
`sima-lmm-core`.

### GenAI model preparation

The dedicated `Prepare GenAI models` step keeps the shared text and VLM runtime
fixtures aligned with Core. It also prepares audio, reasoning, and LoRA fixtures:

- `Qwen2.5-0.5B-Instruct-Autoround-a16w4`
- `LFM2.5-VL-450M-Autoround-a16w4`
- `simaai/whisper-small-a16w8`
- `Qwen3-0.6B-Autoround-a16w4`
- `florianvoss/Gemma-4-E2B-it-GPTQ-Multimodal-a16w4` (Python text protocols, Gemma reasoning, embedding offload, and audio)
- `simaai/Qwen2.5-0.5B-Instruct-LoRA-CI-a16w4`

The shared environment contract is:

- `LLIMA_MODELS_PATH`
- `SIMA_TEST_LLIMA_TEXT_MODEL`
- `SIMA_TEST_LLIMA_VLM_MODEL`
- `SIMA_TEST_LLIMA_ASR_MODEL`
- `SIMA_TEST_LLIMA_ASR_REPO`
- `SIMA_TEST_LLIMA_REASONING_QWEN_MODEL`
- `SIMA_TEST_LLIMA_REASONING_GEMMA_MODEL`
- `SIMA_TEST_LLIMA_AUDIO_MODEL`, `SIMA_TEST_LLIMA_AUDIO_REPO`, `SIMA_TEST_LLIMA_AUDIO_REVISION`
- `SIMA_TEST_LLIMA_LORA_MODEL`

Models are retained on the runner between CI runs.

The `runtime.cache_slots` unit test checks bounded named and legacy slot assignment
without a model. `runtime.cache_contexts` uses the selected text model to
alternate two independent contexts, compare cold and warm outputs and metrics,
reject over-capacity requests, remove and reuse slots, clear assignments, and
verify that cancellation leaves the other context reusable. Both are included
in the runtime extras package.

The `runtime.relocation_layout` unit test packs synthetic LoRA section lengths
into relocation slabs without a model. It checks that sections are aligned,
ordered and non-overlapping, that only an oversized section exceeds the slab
size, and that the slab count follows the adapter's bytes rather than its
section or program count. With an injected allocation limit, it checks that
smaller slabs are tried, down to one section per slab. It also checks that
synthetic ELFs whose relocatable sections need more than 4096-byte alignment
are rejected, and that a failed relocation update is issued again on the next
activation. It is also included in the runtime extras package.

The `runtime.rope_tables` unit test checks the RoPE frequency tables without a
model: a `vlm_config.json` without `rope_full_width` selects the half-width
tables, and the full-width tables are the signed expansion of the half-width
ones for full, partial, proportional, LongRoPE and mRoPE rotation. It also runs
on a development host with the host tests above.

### C++ runtime tests

CTest executes serially with a dispatcher resource lock:

| Test | Coverage |
|------|----------|
| `runtime.dispatcher_lifecycle` | Connect and disconnect through the installed dispatcher stack |
| `runtime.text_generation` | Qwen text generation on MLA |
| `runtime.vision_generation` | LFM2 image-conditioned generation using the installed sample image |
| `runtime.asr_transcription` | Whisper transcription using the installed sample audio |
| `runtime.tool_call_parser` | Tool-call parsing safety and streaming provenance without model inference |
| `runtime.reasoning_parser` | Qwen/Gemma reasoning boundary parsing and streaming provenance without model inference |
| `runtime.embedding_offload` | Exact row gathers, duplicate IDs, padded destinations, truncated files, invalid modes, and NVMe backing-device detection with synthetic fixtures |
| `runtime.embedding_offload_generation` | Resident/automatic-offload token equivalence, DRAM savings, n128 boundaries, cancellation/recovery, image prompts and logits when supported |
| `runtime.gemma4_audio_preprocessing` | Gemma audio mel features, frame masks and token counts against a Transformers reference |
| `runtime.outstanding_mla_jobs` | During text generation, LLiMa's outstanding MLA jobs (submitted to MLA-RT and not yet reaped) reach but never exceed `MaxOutstandingJobs` |
| `runtime.lora_adapter` | Malformed adapters with a wrong relocation count, an unknown graph width or an unknown graph are rejected and leave base generation unchanged |
| `runtime.lora_adapter.switching` | The same rejections on the LoRA fixture, then the two-adapter checks described below |
| `runtime.gemma4_mtp_helpers` | Packed causal masks at compiled context widths, sliding-window offsets, ordered-embedding selection, shared-KV/query position alignment, and verification bonus-token handling without model inference |

CI runs `runtime.lora_adapter` without arguments, and
`runtime.lora_adapter.switching` with `adapter_a adapter_b` on the LoRA fixture
named by `SIMA_TEST_LLIMA_LORA_MODEL`. The other modes need a text model with
two deployed adapters under `npy_files/`, and are run manually:

```bash
./lib/sima-lmm/tests/sima_lmm_lora_adapter_test <model> <adapter_a> <adapter_b>
./lib/sima-lmm/tests/sima_lmm_lora_adapter_test --queue-elf <elf> [<idle_model>]
./lib/sima-lmm/tests/sima_lmm_lora_adapter_test --graph-widths <model>
```

With two adapters, the test also checks that switching adapters changes the
output and restores it, that the base model still runs after the first
relocation update fails, that loading an adapter needs a fixed number of file
descriptors rather than one per program, that ten switches leak no descriptors,
that sections packed into shared slabs and aliased zero relocations match
separate buffers for every relocatable program, and that a queue mixing both
adapters matches direct runs. `--queue-elf` runs the slab and mixed-queue checks
on one compiled program. `--graph-widths` checks adapter rejection with group
prefill disabled.

The embedding generation test requires raw embedding tables on accessible storage
and defaults to `Gemma-4-E2B-it-GPTQ-Multimodal-a16w4`; override it with
`SIMA_TEST_LLIMA_EMBEDDING_MODEL` under `LLIMA_MODELS_PATH`. It compares `off`
and `auto`, verifies that automatic offloading saves DRAM, and checks allocation
cleanup after teardown. The executable also accepts an explicit model directory
and optionally a speculative draft model directory. With a draft, it also checks
that repeating a prompt after speculative decoding returns the same response:

```bash
./lib/sima-lmm/tests/sima_lmm_embedding_offload_generation_test \
  /media/nvme/llima/models/Gemma-4-E4B-it-GPTQ-a16w4
```

The executables link directly against the in-tree runtime while building, then
use install RPATHs to load the installed runtime and dispatcher libraries on
the DevKit.

Gemma4 MTP draft parameters in `vlm_config.json` live under
`lm_cfg.speculative_decoding_cfg`, using the HF names `backbone_hidden_size`,
`use_ordered_embeddings`, `num_centroids`, and `centroid_intermediate_top_k`.
Other speculative models serialize these fields with defaults; normal models
have a null speculative-decoding configuration. The former
flat `assistant_*` keys are unsupported: migrate the model JSONs when updating
the runtime; reuse the compiled model binaries. Rebuild C++ consumers against
the matching development package because the configuration layout changes.

The Gemma4 MTP prefix-cache test takes a deployed target and assistant directory.
It checks exact generated-token parity for cold/warm
requests, prefill group boundaries, partial prefixes, continuation through the
committed KV boundary, cancellation recovery, and long-context reuse (4,097
tokens for an 8K model). Public token-ID requests are checked against direct
MTP output, including token limits, stop-token overrides, timing dispatch, and
restoring chat streaming after an error. It also
asserts prefill dispatch positions from runtime logs and prints TTFT for
comparison. The command below runs the test directly.

```bash
./lib/sima-lmm/tests/sima_lmm_gemma4_mtp_cache_test \
  /path/to/deployed-mtp/target /path/to/deployed-mtp/assistant
```

This test needs a target with at least three prefill groups. Vulcan runs
`runtime.gemma4_mtp_cache` against the pinned pair from `prepare_genai_models.sh`.
TTFT is reported without a timing threshold; dispatch counts establish that
cached prefill work was skipped even when device timing varies.

### Python and black-box tests

Pytest validates the installed package and external interfaces:

| Test | Coverage |
|------|----------|
| Installed Python lifecycle | Imports the installed extension and connects to and disconnects from MLA-RT through Runner |
| CLI black box | Starts `llima`, submits a real Qwen query, validates the answer, sends `quit`, and verifies teardown |
| Model manager | Hermetically validates concurrent downloads, transient retries, cancellation, largest-first scheduling, locking, and file-granular resume without accessing the network or dispatcher |
| OpenAI/Ollama HTTP | Existing recovery and cancellation coverage plus real Qwen3/Gemma4 reasoning separation for streaming, non-streaming, thinking-disabled, and structured tool-call requests |
| Audio HTTP | Gemma multipart JSON/text/SSE, explicit Whisper precedence and translation, upload validation, cancellation and chat recovery |
| ZMQ black box | CURVE-secured MessagePack request, generated tensor response, and remote server shutdown |

`tests/runtime/pytest.ini` is packaged with these tests and prevents compiler
marker defaults from affecting runtime test selection.

Speculative-decoding runtime coverage is intentionally deferred until a
compiled target/draft model pair is published.

### Lifecycle and teardown assertions

The CLI lifecycle test establishes a steady-state baseline and checks that
subsequent execution:

- Keeps the `mlashmcomplex` daemon PID stable.
- Does not grow daemon thread or file-descriptor counts.
- Reaps the `llima` process.
- Returns CMA memory within the configured tolerance.

### Cancellation and test isolation

CTest and pytest run in dedicated process groups. Cancellation sends only
`SIGINT` to active inference and waits for graceful shutdown; it never
escalates to `SIGTERM` or `SIGKILL`.

Runtime cases run serially against the same MLA hardware. They do not reset the
platform between cases, so retained MLA state is visible to subsequent tests.

### Cleanup and retained state

An `if: always()` workflow step removes:

- `_work/llima-install`
- `_work/runtime-tests`
- `_work/runtime-test-venv`

Runtime test dependency installation uses `pip --no-cache-dir`.

The runner deliberately retains:

- Installed LLiMa Debian packages, which the next run overwrites.
- Downloaded Qwen, LFM2, and Whisper models.
- Platform-managed MLA runtime state.

Runtime tests do not upload reports or generated outputs after execution.

### Running runtime tests on a DevKit

Build and install the candidate LLiMa packages, then extract the extras
archive:

```bash
mkdir -p _work/runtime-tests
tar -C _work/runtime-tests \
  -xzf dist/sima-lmm-<version>-Linux-extras.tar.gz
```

Prepare models:

```bash
bash _work/runtime-tests/share/sima-lmm/tests/runtime/prepare_genai_models.sh
```

Before CTest, also prepare the [required full LFM audio fixtures](#full-lfm-audio-runtime-regression).
Use the authorized read session and separate preparation environment described there; the
`prepare_genai_models.sh` script does not prepare these fixtures.


Run C++ tests serially:

```bash
_work/runtime-tests/share/sima-lmm/tests/runtime/run_with_cancellation_cleanup.sh \
  ctest \
    --test-dir _work/runtime-tests/lib/sima-lmm/tests \
    --output-on-failure \
    --no-tests=error \
    --timeout 900 \
    -j 1 \
    -L devkit
```

Run Python tests from a system-site-packages venv:

```bash
python3 -m venv --system-site-packages _work/runtime-test-venv
_work/runtime-test-venv/bin/python -m pip install --no-cache-dir \
  'msgpack>=1.1,<2' \
  'pyzmq>=27.1,<28' \
  'pytest>=8,<9'

(
  cd _work/runtime-tests
  share/sima-lmm/tests/runtime/run_with_cancellation_cleanup.sh \
    ../runtime-test-venv/bin/python \
      -m pytest \
        -c share/sima-lmm/tests/runtime/pytest.ini \
        -q \
        share/sima-lmm/tests/runtime
)
```

### Adding a runtime test

When adding runtime coverage:

1. Use a real DevKit, installed packages, and the dispatcher path.
2. Register C++ cases and install their binaries in the extras using
   [CMakeLists.txt](runtime/CMakeLists.txt). Add cases meant for the DevKit job to
   the [packaged CTest manifest](runtime/CTestTestfile.cmake) with the `devkit`
   label. Add Python test files to the extras install list in the same CMake file.
3. Keep model names and environment variables aligned with Core.
4. Add a bounded timeout and dispatcher serialization.
5. Assert observable behavior and teardown, not only process startup.
6. Update the extras archive validation in `vulcan-ci.yml`.
7. Do not add post-test uploads.

## Shared CI rules

### Failure and skip policy

- Required dependencies and fixtures fail loudly when missing.
- Runtime tests do not skip because a DevKit, service, or model is absent.
- Compiler case counts are audited and unexpected skips fail the workflow.
- New compiler support may use informative native graph comparison until it
  exists in the published `develop` baseline.

### Provenance

- Compiler tests install the exact candidate wheel.
- Runtime tests install the exact candidate LLiMa packages.
- Build metadata and manifests tie packages and test extras to the candidate
  commit.

### Execution policy

- Runtime tests execute serially against MLA hardware.
- High-memory compiler cases execute separately from the standard matrix.
- Generated compiler payloads and extracted runtime-test workspaces are
  temporary.

### Full LFM audio runtime regression

DevKit CI prepares pinned INT8-weight/BF16-activation, 15-second LFM fixtures
before CTest. `tests/runtime/lfm_audio_models.json` records checkpoint revisions,
compiled profiles, complete ELF counts and SHA-256 manifest pins. Preparation
reads the approved private production Vulcan model cache and checks every archive part and
extracted file. Models remain on NVMe, outside Git. Missing or corrupt fixtures
fail the job; these cases never skip.

The bootstrap job uses the existing OIDC publisher role. It copies verified
assets from an unpublished GitHub draft release only when the immutable cache
manifest is absent. Draft access is confined to that job; the DevKit job uses a scoped OIDC session limited to S3 reads and KMS decryption.
Only the isolated preparation environment needs `boto3`; CTest needs no SDK Python. A replacement fixture needs
a new manifest digest and a reviewed index update.

`runtime.lfm_audio.lfm25` loads all 104 LFM2.5 ELF units;
`runtime.lfm_audio.lfm3` loads all 120 LFM3 ELF units. Both exercise ASR, TTS and
speech-to-speech through the installed public `AudioModel` API. The LibriSpeech
input and transcript are pinned, with CC BY 4.0 attribution in the fixture.
Checks cover natural EOS, exact normalized ASR text, finite audible PCM, no
internal quiet interval or silent tail of two seconds, repeatable speech after cancellation or
callback failures, concurrent-call rejection and invalid input. This functional
gate does not measure human naturalness or replace paired WER. CI checks the local
CTest JUnit report for every required audio case and prints the verdict, speech-input
duration, first-text/first-PCM timings and independent TTS transcript before cleanup.
The report and generated outputs are not uploaded.

On Modalix, use an authorized AWS read session for the private production model
cache and install `boto3` in the preparation environment (separate from CTest):

```bash
python3 /path/to/extras/lib/sima-lmm/tests/prepare_lfm_audio_models.py \
  --s3-bucket "$ARTIFACT_BUCKET"
ctest --test-dir /path/to/extras/lib/sima-lmm/tests \
  -R '^runtime.lfm_audio\.' --output-on-failure --no-tests=error -j 1
```

`SIMA_TEST_LLIMA_LFM_AUDIO_ROOT` changes the default fixture root
(`/media/nvme/llima/lfm-audio`) for preparation and execution. Build-tree CTest
uses the same fixtures. The binary also accepts an optional ASR transcript. When supplied, it checks TTS
with the independently prepared Whisper model and standard warm-up audio asset from
`prepare_genai_models.sh`. Set `SIMA_TEST_LLIMA_ASR_MODEL` and
`SIMA_LMM_TEST_ASSETS_PATH` when those use non-default locations. The native audio
model is released before the verifier is loaded. The server itself does not require
this verification model:

```bash
sima_lmm_audio_model_test BUNDLE INPUT_16K_F32 "EXPECTED TRANSCRIPT"
```
