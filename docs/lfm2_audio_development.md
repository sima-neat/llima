# LFM2.5 Audio contributor workflow

This experimental workflow compiles and runs `LiquidAI/LFM2.5-Audio-1.5B`
with speech input and output. It provides an explicit component compiler,
a native audio API, and an optional browser microphone/speaker server.
The ordinary `llima-compile`, `llima run`, and Neat GenAIServer interfaces do
not register this audio architecture.

## Model and precision

Use the unquantized checkpoint at revision
`95d7e5a0ca706151aa7b7989275a902007a04cbe`. Required files are the root
`config.json`, `model.safetensors`, tokenizer JSON files, `chat_template.jinja`,
and `audio_detokenizer/{config.json,model.safetensors}`. Sharded checkpoints,
pre-quantized audio checkpoints, GGUF and the optional older Mimi decoder are
outside this workflow. The reference implementation is
[liquid-audio at the pinned commit](https://github.com/Liquid4All/liquid-audio/tree/19e65845923a7f136442c95137884ec61eb386aa).

MLA compute uses BF16 activations and INT8 quantizable weights
(`A_BF16_W_INT8`); KV state is BF16. CPU embedding tables retain checkpoint
dtypes, and CPU signal processing retains its documented floating precision.
This does not mean every stored tensor is INT8 or that activations are IEEE FP16.

Tokenizer files are included in the compile manifest fingerprints. Packaging rejects a changed tokenizer or a manifest without those fingerprints; rebuild from the pinned checkpoint. Set runtime environment flags before the first model is loaded: they are initialized once per process. The backend validates lookup shapes and supplies prompts, task settings and the saved interleaving schedule.

## Compile a 15-second streaming profile

Use the compiler and runtime dependencies selected for the current LLiMa branch.
Older Model SDK builds without channel-permutation support cannot compile the
current rotary graphs.

Run in the Python 3.12 Model Compiler environment:

```bash
source /sdk-extensions/model-compiler/bin/activate
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
python scripts/gen_models--liquidai--lfm2_audio.py /path/to/snapshot \
  -o /path/to/audio-build --audio-frames 1501 --group-size 64 --decoder-frames 1
python -m sima_lmm.host.prepare_lfm2_audio_runtime \
  /path/to/snapshot /path/to/audio-build
```

The complete plan contains **104 units**: 49 backbone, 19 encoder, 22 depth,
and 14 detokenizer units. The build writes SDK graphs, MPK archives and
`audio_compile_manifest.json`; packaging creates `runtime/` with extracted
MLA ELF files, host tables, tokenizer assets and `audio_runtime.json`.

Packaging checks checkpoint identity, source signatures, graph parameters,
recorded tensor interfaces, native configuration and archive hashes. Each unit
must contain one MLA segment and no A65 neural fallback. Changed or missing
recorded interfaces are rejected; rebuild that unit before packaging or resume.
Compilation does not establish numerical parity or speech quality.

Use a fresh output directory when changing shapes. `--resume` reuses matching
completed archives after validation. `--keep-fp32` retains floating SDK
intermediates; otherwise successful compilation removes them. Diagnostics include
`--component encoder`, `--unit 'encoder_n188_layer*'`, `--list` and
`--stage export|quantize|compile|all`. Partial builds remain partial and cannot
be packaged as complete models.

Defaults remain 256 mel frames (about 2.55 seconds), 16-token prefill, a
1,024-token language context and 12 output frames per decoder chunk. Exactly
15 seconds requires 1,501 mel frames. The one-frame decoder emits PCM after
each code frame; the default twelve-frame decoder buffers up to 960 ms of
speech before waveform decoding.

The encoder executes its entire compiled bucket even for shorter clips.
Increasing the input bucket can therefore increase encoding time for short
clips. Longer actual speech also adds prompt tokens and prefill work; it does
not change the depth or detokenizer shapes. Splitting the bidirectional input
encoder into independent chunks is not equivalent. Input duration and language
context are separate limits.

The optimized 64-token prefill evaluates MLP activations in 32-token regions
to preserve device rounding. Partial groups advance KV/convolution state only
through real tokens; the last real row supplies the returned hidden state.
Near context capacity the runtime uses single-token calls when a physical group
would not fit. Decoder state and its inverse-FFT overlap persist between frames.

## Build the runtime and tests

Use the Palette SDK and repository build workflow:

```bash
./build.sh --all --no-dist -- -DSIMA_LMM_BUILD_AUDIO_SERVER=ON
```

The build resolves and pins Runner using the dependency contract in
[the repository README](https://github.com/sima-neat/llima/blob/develop/README.md#build-llima). Runtime tests must use that
same Runner build.

The installed `<sima_lmm/AudioModel.hpp>` API owns prompt preparation, encoding,
generation and PCM decoding. Use `AudioModel::get_info()` for the compiled input
limit and sample rates, then `generate()` with an `AudioRequest` and synchronous
text/PCM callbacks. Input PCM is mono float32 at 16 kHz with finite samples in
[-1, 1]; output is mono float32 at 24 kHz. Text callbacks contain cumulative text.
PCM spans remain valid only during each callback. A callback returning false
ends generation; a request's `std::stop_token` also supports cancellation from
another thread or a callback. Concurrent calls on one model are rejected.
Requests reset session state and the sampling seed while retaining loaded weights.

The facade is in `runtime/src/vlm/`; its private compute backend is in
`runtime/src/language/`. The HTTP server consumes only the installed audio API.
This does not add a Neat GenAI task or standard `llima run` support. Core contains
the native implementation, dev installs its public header, and extras contains
test executables and the optional server/web assets.

For example, stage extras from the build tree:

```bash
cmake --install build-deb --component extras --prefix /tmp/lfm-audio-extras
```

With candidate core/dev packages, the public API can also be tested using
`sima_lmm_audio_model_test BUNDLE INPUT_16K_F32` from extras. This model-backed
check covers natural EOS, repeatable PCM, cancellation, callback failures and
recovery on the same loaded model.

Install or isolate the matching candidate core library and its resolved Runner
dependency packages on Modalix. For isolation, extract them into the same prefix
and preserve Runner's `neat/runtime/` subdirectory beside the core library.
Do not run compiler Python or install compiler dependencies on the DevKit.
With the libraries staged in `/path/to/candidate-lib`, run:

```bash
LD_LIBRARY_PATH=/path/to/candidate-lib:$LD_LIBRARY_PATH \
  /tmp/lfm-audio-extras/lib/sima-lmm/tests/sima_lmm_lfm2_audio_smoke \
  /path/to/audio-build/runtime "Say hello." /tmp/reply.f32 128
```

Output is raw mono float32 PCM at 24 kHz. Optional arguments after the generation
limit are a raw mono float32 16 kHz input file (or `-`), task
`interleaved|asr|tts`, and repeat count. ASR writes text and no PCM. TTS uses the
reference UK male voice. Generation limits count model steps, not audio seconds.

Interleaved speech uses audio temperature 1.0/top-k 4; TTS uses 0.8/64. Text and
ASR are greedy. Each independent request resets state and sampling seed zero.
Temporal, per-frame depth and waveform-decoder state remain separate.

## Browser microphone and speaker server

Start the optional server on Modalix:

```bash
LD_LIBRARY_PATH=/path/to/candidate-lib:$LD_LIBRARY_PATH \
  /tmp/lfm-audio-extras/bin/sima_lmm_lfm2_audio_server \
  /path/to/audio-build/runtime \
  /tmp/lfm-audio-extras/share/sima-lmm/lfm2_audio 8096 127.0.0.1
```

On the laptop with the microphone and speakers, keep this SSH tunnel running:

```bash
ssh -N -L 8096:127.0.0.1:8096 USER@DEVKIT_IP
```

Open **http://localhost:8096**, allow microphone access, record a question and
send it. The browser resamples microphone input to mono 16 kHz and plays replies
at 24 kHz. A headset or the laptop's built-in devices work; Modalix does not need
USB audio. Browser microphone access requires a
[secure context](https://developer.mozilla.org/en-US/docs/Web/API/MediaDevices/getUserMedia),
which localhost provides. Plain HTTP at the DevKit's LAN address does not.

The page obtains its recording limit from `/api/health`, so the 15-second
profile permits 15 seconds instead of retaining the default 2.5-second cap.
Weights stay loaded, while conversation state resets per request. Only one
request runs at a time. **Stop reply** cancels generation and playback.
This is a single-user experimental server without authentication or TLS.

HTTP endpoints:

- `GET /api/health`: model identity, input limit, sample rates and busy state.
- `POST /api/speech?id=ID`: raw little-endian float32 mono 16 kHz PCM with
  `Content-Type: application/octet-stream`; optional `task=asr` transcribes.
- `POST /api/text?id=ID`: JSON `text`, optional `task` (`interleaved` or `tts`),
  and `max_steps` (1–512, default 320).
- `POST /api/stop?id=ID`: cancel the matching request.

Generation streams newline-delimited JSON `start`, cumulative `text`,
`audio` (base64 PCM16, 24 kHz mono), and `done` events. `done.stop_reason`
distinguishes `eos`, `max_steps`, `cancelled` and `callback_stopped`. Reaching
`max_steps` is shown as an incomplete answer. Concurrent requests receive 409;
invalid or oversized audio is rejected rather than truncated.

## Validate the candidate

Compiler checks require the pinned checkpoint in the prepared model cache:

```bash
python -P -m pytest -c pytest.ini tests/compilation/unit \
  -m compiler_unit --strict-markers -q
python -P -m pytest -c pytest.ini \
  tests/compilation/graph_integration/test_lfm2_audio_paths.py \
  --model-inputs-path=/path/to/model-inputs --strict-markers -q
```

On Modalix, run the packaged sampling/frontend/waveform regression and server
protocol checks against the candidate library:

```bash
ctest --test-dir /tmp/lfm-audio-extras/lib/sima-lmm/tests \
  -L devkit -R '^runtime.audio_generation$' --output-on-failure
python3 examples/lfm2_audio/validate_server.py http://localhost:8096 \
  /path/to/question-16k.f32 --output /tmp/audio-check --max-silence-seconds 2
```

The validator covers invalid input, contention, cancellation, disconnect cleanup,
repeatability, natural EOS, generation-limit status and optional near-silence
runs. Silence is measured in 10 ms windows below -50 dBFS. A selected fixture's
silence bound is not proof of word-level speech/text alignment.

The prefill helper compares deterministic prefix and continuation states:

```bash
sima_lmm_lfm2_audio_prefill_test BUNDLE /tmp/hidden.f32
```

`metrics_json` and server `done` report first visible text, first audio codes,
first PCM, completion, frontend/encoder, prefill, depth, decoder and CPU inverse
FFT/overlap timings. Recording, input-file reads, upload/network and playback
are excluded from server request timings. First PCM includes quiet chunks and
is not the first audible word. The first request includes lazy loading.
The smoke runner buffers all audio codes before waveform decoding; use the
HTTP server to measure streamed first-PCM latency.

## Speech fix and current limits

The previous greedy interleaved audio policy reproduced long quiet tails,
missing spoken sentences and failure to produce end-of-audio, even though text
looked correct. Decoding the captured codes with the FP32 reference waveform
decoder reproduced the silence. Using the pinned reference sampling recipe
corrected the selected short and 15-second-input fixtures. Natural ending and
silence checks are now part of validation; trimming silence or increasing the
generation cap is not the fix.

Prior SDK 3.0.0 warm measurements with the optimized 15-second profile were
about 101 ms first text /366 ms first PCM for a 1.58-second question, and 268/534 ms
for a full 15-second input. These selected measurements exclude capture,
network and playback and precede the latest-develop runtime migration. They
are not p99 results, first-audible-word times or a real-time guarantee.

The under 200 ms first-audio target, bounded 80 ms generation deadlines, broader
speech quality, word-perfect alignment and long-session/resource behavior remain
unvalidated. The 30-second development profile has unresolved full-length ASR
and numerical behavior and is not a validated customer configuration. The
available build/device evidence uses SDK 3.0.0; the branch requires 3.0.1, and
matching-release validation remains open. Existing text/VLM interfaces and
artifact formats are retained; the audio bundle is experimental.

DevKit CI runs the full model through ASR, TTS and speech-to-speech. Pinned fixtures are prepared before CTest; missing or corrupt fixtures fail the job. See [the test guide](https://github.com/sima-neat/llima/blob/develop/tests/README.md#full-lfm-audio-runtime-regression) for preparation, provenance and the required `runtime.lfm_audio.lfm25` case.
