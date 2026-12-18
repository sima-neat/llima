# Qwen3.5-35B-A3B on Modalix

This experiment extends the Qwen3.5 MoE compiler and runtime at `ac3a3f9`.
The companion workload supplies the base build recipe and NEAT example.
Keep weights and compiled assets outside Git.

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

## Compile optional grouped expert kernels

Start with the model and merged INT4 expert bank described above. The extra
compiler step reuses the bank and the original fused eight-expert decode kernel.
Run it in the same SDK environment after compiling the base templates.

- Set `EXPERT_DIR` to the directory containing one expert's little-endian BF16
  matrices `gate_up_proj.bin` (1024 × 2048) and `down_proj.bin` (2048 × 512).
- Set `REFERENCE_RELOC` to the original single-expert merged INT4
  `*_mla_reloc.json` used for the bank. Gate/up uses blocks of 1024 input
  channels and down uses blocks of 512.
- Set `KERNEL_DIR` to an output directory outside the checkout.

```bash
python -m sima_lmm.host.compile_qwen35_experts \
  --expert-dir "$EXPERT_DIR" --reference-reloc "$REFERENCE_RELOC" \
  --output "$KERNEL_DIR"
python -P -m pytest -q tests/compilation/unit/test_qwen35_grouped_experts.py
```

The compiler checks every slot's relocation map against the reference before
publishing `prefill8x16.elf`, `decode2.elf` and `decode4.elf`. Copy the directory
to the board alongside the model. The supplemental step is separate from
`llima-compile`. See [runtime settings](runtime.md#grouped-qwen35-experts)
for the opt-in configuration and accuracy tradeoff.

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
