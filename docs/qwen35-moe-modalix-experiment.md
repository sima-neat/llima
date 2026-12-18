# Test image token merging on Qwen3.5-35B-A3B

This integration is experimental. Use ordinary decoding on Modalix. The full
35B model still needs end-to-end validation. DFlash is unsupported for streamed experts.

Set `MODEL_DIR` to the compiled bundle with the matching expert ELFs and trained
expert records in `expert_files`. For an external bank, set `SIMA_LLIMA_EXPERT_DIR`
to its root. A bundle with only template experts cannot run the model.

Run each command with the same image and prompt in a new session.

```bash
unset COUPANG_VISUAL_GRID
llima run "$MODEL_DIR" --image_token_merge 0
llima run "$MODEL_DIR" --image_token_merge 0.25
llima run "$MODEL_DIR" --image_token_merge 0.5
```

For a 448 × 448 image these settings retain 196, 147 and 98 tokens respectively.
Check the answers and time to first token. The vision encoder still processes
the full image. Prefill saves a group only when the shorter prompt crosses a
group boundary. See `tests/runtime/qwen35-moe-modalix-experiment.md` for the
original model preparation and cache settings.

## Optional grouped experts

Start with the merged INT4 bank, n1/n128 graphs, host top-8 routing and the
fused eight-expert decode kernel. After compiling the base templates, run the
following command in the same SDK environment.

- Set `EXPERT_DIR` to one expert's little-endian BF16 files
  `gate_up_proj.bin` (1024 × 2048) and `down_proj.bin` (2048 × 512).
- Set `REFERENCE_RELOC` to the bank's single-expert INT4 `*_mla_reloc.json`.
  Gate/up and down use blocks of 1024 and 512 input channels respectively.
- Set `KERNEL_DIR` to an output directory outside the checkout.

```bash
python -m sima_lmm.host.compile_qwen35_experts \
  --expert-dir "$EXPERT_DIR" --reference-reloc "$REFERENCE_RELOC" \
  --output "$KERNEL_DIR"
```

The compiler checks every slot's relocation map before publishing
`prefill8x16.elf`, `decode2.elf` and `decode4.elf`. Copy the directory to
Modalix and set `KERNEL_DIR` to its path on the board. The following settings
reserve a 16 GiB shared cache and preload 10,240 records. Monitor progress on
stderr and measure startup separately.

```bash
unset COUPANG_VISUAL_GRID
unset SIMA_LLIMA_EXPERT_MIN_WEIGHT
export SIMA_LLIMA_EXPERT_GROUPED_DIR="$KERNEL_DIR"
export SIMA_LLIMA_EXPERT_PREFILL_PACK_TOKENS=16
export SIMA_LLIMA_EXPERT_PREFILL_SLOTS=128
export SIMA_LLIMA_EXPERT_SLOTS=8
export SIMA_LLIMA_EXPERT_FUSED=1
export SIMA_LLIMA_EXPERT_FUSED_GROUP=8
export SIMA_LLIMA_BATCHED_DISPATCH=0
export SIMA_LLIMA_EXPERT_SHARED_CACHE_BYTES=17179869184
export SIMA_LLIMA_EXPERT_PRELOAD_ALL=1
export SIMA_LLIMA_EXPERT_BUFFERED_IO=1
export SIMA_LLIMA_EXPERT_LOAD_PROGRESS=1
export SIMA_LLIMA_EXPERT_DECODE_POLICY=full
llima run "$MODEL_DIR" --image_token_merge 0.25
```

Each prefill submission groups eight jobs of 16 rows. All selected experts
contribute, though the BF16 accumulation order can change. Compare outputs
with the same merge fraction and prompt.

Decode uses all eight experts by default (`full`). To test approximate decode,
set `SIMA_LLIMA_EXPERT_DECODE_POLICY=4-2-4` and restart the model. Layers
0–3 and 32–39 retain four experts and layers 4–31 retain two. The runtime
divides each retained weight by the retained mass raised to 0.65. This can
change answers. Unset `SIMA_LLIMA_EXPERT_GROUPED_DIR` and
`SIMA_LLIMA_EXPERT_DECODE_POLICY` to restore the original dispatch path.

To compare eight rows per slot, add `--packed-rows 8` to the compiler command,
copy `prefill8x8.elf` to the board and set `SIMA_LLIMA_EXPERT_PREFILL_PACK_TOKENS=8`
before starting the model. The prompt group still contains 128 tokens.

## Prepack the expert bank

For repeated starts, convert the shared v2 INT8 bank once on the machine
holding the model. Run this from the checkout with C++20 and the nlohmann/json
headers. Use a new destination with 15.12 GiB free plus 6 GiB in reserve.

```bash
g++ -std=c++20 -O3 -pthread -Iruntime/src tools/pack_qwen35_experts.cpp -o /tmp/pack_qwen35_experts
bank="$MODEL_DIR/expert_files-int4"
/tmp/pack_qwen35_experts "$MODEL_DIR/expert_files" "$bank" &&
    export SIMA_LLIMA_EXPERT_DIR="$bank"
export SIMA_LLIMA_EXPERT_SLAB_BYTES=50724864
```

The n1 and n128 indexes share the same packed INT4 records. Keep the 16 GiB
cache and matching kernels. If you transfer the bank to Modalix, set
`SIMA_LLIMA_EXPERT_DIR` to its path there. Unset it to use the original bank.

## Optional vision experiments

With ToMe and speculative decoding off, `COUPANG_VISUAL_GRID=4x3` pools
each image into four columns and three rows. Use a 128px or 448px encoder.
For six direct images on the 27-layer 128px encoder, `SIMA_LLIMA_QWEN_FAST=1`
enables one ordered vision queue. Cached or merged images use the usual path.
The flag can also stream ASCII fragments before word boundaries. Leave it
unset for ordinary serving.
