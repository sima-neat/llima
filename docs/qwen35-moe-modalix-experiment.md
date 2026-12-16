# Qwen3.5-35B-A3B on Modalix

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
   installed system runtime intact. See [runtime options](runtime.md) for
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
