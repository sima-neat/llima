# Qwen3.5-35B-A3B on Modalix

The experiment and timings below predate the move to Runner and the integration
of image token merging. They describe the original build and do not predict
performance on the integrated branch. For the new runtime, build against the
matching Runner development package, rebuild Neat with the new LLiMa headers
and follow the [ToMe instructions](../../docs/qwen35-moe-modalix-experiment.md).

The experimental branch `feature/qwen35-moe` starts at `moe-nvme-streaming` commit
`ab255bd4348d2d71498d061120d4c4b83b6f2dbf`. It includes the LLiMa Python
compiler changes and matching C++ runtime. The companion Qwen workload supplies
the build recipe and NEAT example. Keep weights and compiled assets outside Git.

## Check the compiler checkout

From the repository root in the SiMa Model SDK 3.0.0 Python 3.12 environment,
run the following commands. The first Python command should print a path inside
this checkout.

```bash
git submodule update --init --recursive
export LLIMA_ROOT="$PWD"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -c 'import sima_lmm.config.vlm_config as v; print(v.__file__)'
python -P -m pytest -q tests/compilation/unit/test_qwen35_moe_vlm_family.py
llima-compile --help
```

The vision encoder uses the Qwen3.5 vision family. The language model keeps
its hybrid attention, gated shared expert and eight routed experts per token.
The test checks that mapping without loading weights.

## Build and deploy

1. Set `LLIMA_ROOT` to this checkout before entering the companion Qwen
   workload. Its default is `$COUPANG_ROOT/llima-repo/llima`.
   `compilation/Graph_surgery.py` should report 222 units for
   448 × 448 images, 2,048 context tokens and groups of 128. Its
   `compilation/compile.py` calls the same backend as `llima-compile` and adds
   custom template generation. Keep the context identical across the attention
   and cache builds because the compiled DRAM strides depend on it.
2. The baseline uses BF16 activations and INT8 language weights. The tested SDK
   lacks `ConvAttrs.reloc_block_quantize`. The optimized run used separately
   packed INT4 projections, a version 2 bank with all 40 × 256 trained expert
   records, and matching packing maps and expert ELFs. The small compilation
   bundle contains only template experts. It cannot supply the trained bank.
3. Build the private C++ runtime and NEAT core against matching headers. Use
   process-local `LD_LIBRARY_PATH` and `SIMA_LMM_ASSETS_DIR` settings. Keep the
   installed system runtime intact. See [runtime options](#streamed-moe-experiments-on-modalix) for
   shared caching, preloading and the optional lossy 7 × 7 visual grid.
4. Use the companion workload's `Runtime/run.py` with the staged NEAT runner
   and assets. Report initialization, warm first-token latency and aggregate
   decode throughput separately. Six 448 × 448 inputs have less detail than
   the original high-resolution images.

## Build the private runtime for NEAT

For a prepared NEAT SDK container, set `LLIMA_ROOT` to this checkout and
`SYSROOT` to the Modalix sysroot with the LLiMa development dependencies.
The Rust tokenizer build needs the ARM64 target, its crates and a host C
linker. Use a fresh build directory outside the checkout.

```bash
export PKG_CONFIG_SYSROOT_DIR="${SYSROOT:?Set SYSROOT to the Modalix sysroot}"
export PKG_CONFIG_LIBDIR="$SYSROOT/usr/lib/aarch64-linux-gnu/pkgconfig:$SYSROOT/usr/lib/pkgconfig:$SYSROOT/usr/share/pkgconfig"
build=$(mktemp -d)
cmake -S "$LLIMA_ROOT" -B "$build/llima" \
  -DCMAKE_TOOLCHAIN_FILE="$LLIMA_ROOT/toolchain-sima.cmake" \
  -DSIMA_LMM_BUILD_PYTHON=OFF -DSIMA_LMM_BUILD_TESTS=OFF \
  -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF
cmake --build "$build/llima" --target sima_lmm_runtime -j 4
for component in core dev; do
  cmake --install "$build/llima" --prefix "$build/install" --component "$component"
done
cmake -S /neat-resources/core-src -B "$build/neat" \
  -DCMAKE_TOOLCHAIN_FILE="$LLIMA_ROOT/toolchain-sima.cmake" \
  -DSimaLMM_DIR="$build/install/lib/cmake/SimaLMM" \
  -DSIMANEAT_BUILD_TUTORIALS=OFF -DSIMANEAT_BUILD_TESTS=OFF \
  -DSIMANEAT_BUILD_PYTHON=OFF -DSIMA_WITH_OPENCV=ON -DCMAKE_BUILD_TYPE=Release
cmake --build "$build/neat" --target sima_neat -j 4
```

Check the NEAT configure output for the private `SimaLMM` path and a successful
`SIMANEAT_LLIMA_CLIENT_LINKS` test. Deploy both libraries together with the
matching assets and runner. These commands leave the installed SDK unchanged.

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
