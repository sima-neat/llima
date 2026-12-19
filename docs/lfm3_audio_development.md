# LFM3 Audio contributor workflow

This experimental workflow compiles `LiquidAI/LFM3-Audio-2B` for Modalix and
runs speech input, transcription, text-to-speech and interleaved text/speech
through `<sima_lmm/AudioModel.hpp>`. The standard `llima-compile`, `llima run`
and Neat GenAIServer do not register this audio architecture.

## Checkpoint and architecture

Use the floating safetensors checkpoint at revision
`58b8831d765fdb2e68e67595b0ff638616c7f8ce`. Required compiler inputs are
`config.json`, `generation_config.json`, `model.safetensors`, tokenizer JSON
files and `audio_tokenizer/{config.json,model.safetensors}`. Numerical reference
tests also require the pinned checkpoint's custom Python files. Compiler
loading inspects configuration and tensor headers without executing those files.
Reference tests deliberately execute that reviewed, pinned source.

Compared with LFM2.5 Audio, the 24-layer language backbone adds scalar per-head
sigmoid gates, sandwich norms, kernel-7 convolutions and different global/local
rotary widths. Its input encoder uses LFM2 blocks with a causal 32-token window.
The depth decoder predicts 12 codebooks in three bidirectional masked passes,
revealing four slots per pass. LiquidCodec uses finite scalar quantization
and an LFM3 decoder. These require new graphs and runtime handling.

Compute weights use INT8 and activations/KV use BF16 (`A_BF16_W_INT8`). Host
embedding tables retain checkpoint dtypes. CPU signal processing handles
log-mel extraction and inverse FFT/overlap-add. BF16 is not IEEE FP16.

Native encoder profiles require `--audio-frames >= 9`. Packaging checks tokenizer fingerprints, and the runtime checks lookup shapes, including `fsq_codes` with shape `[2016, 4]`. The backend supplies model metadata, prompts, task settings and generation rules. The full-model test prints first visible text and first PCM times with the input duration; its timer starts in `AudioModel::generate` before encoding. New on-device timings and speech verification must be collected after runtime changes.

## Compile and prepare a 15-second model

Use the compiler and runtime dependencies selected for the current LLiMa branch.
Older Model SDK builds without channel-permutation support cannot compile the
current rotary graphs.

Run from the repository root in the Model Compiler environment:

```bash
source /sdk-extensions/model-compiler/bin/activate
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
python scripts/gen_models--liquidai--lfm3_audio.py /path/to/snapshot \
  -o /path/to/lfm3-build --audio-frames 1501 --group-size 64 --decoder-frames 1
python -m sima_lmm.host.prepare_lfm3_audio_runtime \
  /path/to/snapshot /path/to/lfm3-build
```

These are the LFM3 defaults, with a 1,024-token language context. The plan has
**120 units**: 76 backbone, 27 encoder, 2 depth and 15 detokenizer units.
The build writes SDK graphs, MPK archives and `audio_compile_manifest.json`.
Packaging creates `runtime/` with 120 MLA ELF files, host tables, tokenizer
assets, the audio processor's BOS-prefixed ChatML template and
`audio_runtime.json`. The root text template is not the format-version-1
audio prompt.

Packaging verifies checkpoint hashes, graph signatures and parameters,
native configurations, compiled interfaces and archive hashes. Every archive
must contain one MLA segment without A65 neural fallback. The native frontend,
rotary, depth schedule and sampling contracts reject unsupported variants.
Compilation alone does not establish numerical parity or speech quality.

Use `--list`, `--component encoder` or `--unit 'backbone_n1_layer*'` to inspect
or select units. Partial builds cannot be packaged as complete models.
`--resume` reuses matching completed units. Changed inputs, options or versions
require a fresh build directory; changed graph source requires recompilation.

At 16 kHz, this profile accepts up to 240,400 samples (15.025 s). The browser
rounds its recording control down to 15 s. The encoder executes the compiled
bucket even for shorter clips. Longer actual speech also adds language prefill
work. It does not change the depth or waveform decoder shapes.

## Build and start the server

Use the Palette SDK and repository-pinned Runner dependency:

```bash
./build.sh --all --no-dist -- -DSIMA_LMM_BUILD_AUDIO_SERVER=ON
cmake --install build-deb --component extras --prefix /tmp/lfm-audio-extras
```

On Modalix, install or privately stage matching candidate core and Runner
libraries. Preserve Runner's `neat/runtime/` layout beside the core library.
Compiler Python and checkpoint custom code are not device dependencies.

```bash
LD_LIBRARY_PATH=/path/to/candidate-lib:$LD_LIBRARY_PATH \
  /tmp/lfm-audio-extras/bin/sima_lmm_audio_server \
  /path/to/lfm3-build/runtime \
  /tmp/lfm-audio-extras/share/sima-lmm/audio 8096 127.0.0.1
```

The older `sima_lmm_lfm2_audio_server` name and web asset location remain
available. The page obtains the model name and recording limit from health.
On the laptop, keep this tunnel running and open **http://localhost:8096**:

```bash
ssh -N -L 8096:127.0.0.1:8096 USER@DEVKIT_IP
```

Allow browser microphone access and use the laptop's microphone and speakers
or headset. No USB audio device is needed on Modalix. Localhost provides the
secure browser context needed for microphone capture. The server supports one
request at a time and has no authentication or TLS.

The HTTP contracts, cancellation and installed C++ API are shared with the
[LFM2.5 Audio workflow](lfm2_audio_development.md).
LFM3 text is greedy; audio uses the pinned generation settings: temperature
1.0, top-k 128, repetition penalty 1.1 over 4,096 prior frames. Each request
resets state and sampling seed while retaining loaded weights.

Input is encoded after the recorded request arrives. Output PCM streams as
each codec frame is decoded: the first callback contains 60 ms, subsequent
frames 80 ms, and finalization emits the remaining 20 ms. Those are playback
durations, not guaranteed computation times. Incremental microphone prefill
and full-duplex conversation are outside this API.

## Validate

Use the pinned checkpoint in the prepared model cache:

```bash
python -P -m pytest -c pytest.ini tests/compilation/unit \
  -m compiler_unit --strict-markers -q
python -P -m pytest -c pytest.ini \
  tests/compilation/graph_integration/test_lfm3_audio_paths.py \
  --model-inputs-path=/path/to/model-inputs --strict-markers -q
```

Graph checks compare backbone convolutions, gated attention/rotary paths,
the fused depth decoder, subsampling and codec projection against the pinned
reference. Prompt checks verify the audio processor's template.

On Modalix, test the candidate packages and running server:

```bash
sima_lmm_audio_model_test /path/to/lfm3-build/runtime /path/to/question-16k.f32
python3 examples/lfm2_audio/validate_server.py http://localhost:8096 \
  /path/to/question-16k.f32 --output /tmp/lfm3-check --max-silence-seconds 2
```

The private `sima_lmm_lfm2_audio_prefill_test BUNDLE OUTPUT_F32 --long-window`
also works with LFM3. It captures prefix/continuation states across the
256-token local-attention boundary and through the 1,024-token context edge.
Add `--serial` to evaluate those prefixes one token at a time, or
`--check-serial` to require identical grouped and serial hidden states.

LFM3 backbone prefill keeps full 64-token projections while evaluating MLP
activations in 32-token regions, using the same safeguard as LFM2.5. The
unblocked 64-token MLA feed-forward path diverged from its quantized SDK
reference and serial execution. Convolution, gated attention post-block and
final-FFN component checks reproduce the discrepancy and verify the rewrite.
Encoder, depth and codec graph policies retain their original behavior.

Backbone RMS norms with one independent row evaluate two identical rows and
return the first. Multi-head query/key normalization retains its original shape.
The singleton MLA norm rounded differently from the quantized SDK for an isolated
long-prefix input. The two-row form preserves SDK math, weights, epsilon and the
public shape while selecting the consistent batched kernel.

Measure first visible text, first audio codes, first PCM and completion
separately. Server timings exclude recording, upload, networking and playback.
First PCM may be quiet; also check audible onset, sentence coverage, natural
EOS, long quiet runs and sustained output rate with real speech. Component
timings and synthetic comparisons do not establish real-time performance.

DevKit CI also runs the required `runtime.lfm_audio.lfm3` case on all 120 compiled ELF units. It checks ASR, TTS, speech-to-speech, natural EOS and recovery through the installed public API. See [the test guide](https://github.com/sima-neat/llima/blob/develop/tests/README.md#full-lfm-audio-runtime-regression) for pinned fixtures and preparation.
