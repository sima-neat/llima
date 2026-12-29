# Streamed Mixture-of-Experts

LLiMa runs MoE models whose experts do not fit the card's MLA memory with streamed experts.
Supported models: Qwen3.5-35B-A3B and Gemma 4 26B-A4B. The compiler rejects other checkpoints of
these model types.

- The routed experts' weights stay in an expert source outside MLA memory: the PCIe host, or
  record files on the card's NVMe (`expert_streaming.source`).
- The card keeps a cache of recently used experts in MLA memory, filled before the first prompt
  from a hot list shipped for each model.
- Records are read from the expert source when a layer routes to them.
- The next layers' experts are predicted and read ahead while the current layer runs.

Everything else is ordinary LLiMa: attention, Gated DeltaNet, the routers, the shared or dense
MLP, the KV cache and the lm_head.

## How a layer runs

| Unit | Runs | Does |
| --- | --- | --- |
| `router` | every layer | attention projection and residual, the norm, the expert logits (decode selects the top-k on the host), and the expert accumulator seed |
| `moe_dense` | decode, after the router | Qwen3.5: the gated shared expert. Gemma 4: the dense MLP. Queued right after the router, so the MLA runs it while the host routes. |
| `moe_expert_template` | once per selected expert | `acc + w * expert(x)`, with relocatable weights bound to the expert's record in the cache |
| `moe_combine` | Gemma 4 | the dense MLP output plus the normalized expert sum, plus the residual |
| `final_head` | last layer | the output norm and the lm_head |

One expert template per token width serves every layer and expert. A cache entry stays bound to
its own template instance, so a hit costs no rebind.

## Compile

1. For text-only Qwen3.5-35B-A3B, create a text view of the VLM checkpoint.
   For images, follow [Qwen3.5 multimodal and grouped experts](#qwen35-multimodal-and-grouped-experts).

   ```bash
   llima-text-only-checkpoint Qwen3.5-35B-A3B Qwen3.5-35B-A3B-text
   ```

   Gemma 4 26B-A4B needs no view: compile its checkpoint directly.

2. Compile with the model's configuration file (see
   [compilation_genai.md](compilation_genai.md)):

   ```bash
   llima-compile Qwen3.5-35B-A3B-text -o out -c qwen3_5_35b_a3b_config.py
   llima-compile gemma-4-26B-A4B-it -o out -c gemma4_26b_a4b_config.py --input_height 240 --input_width 240
   ```

   For Gemma 4, the configuration file skips the vision and audio
   parts, and the package runs with vision off (`SIMA_LLIMA_RUN_DISABLE_VISION=1`). Gemma 4
   checkpoints still need `--input_height` and `--input_width`; their value does not change the
   text-only package, but must be a multiple of 48, such as 240.

   Streamed-MoE models compile with a `--language_group_size` of 256 by default: prefill reads and
   binds every routed expert once per group, so a larger group streams fewer experts per prompt.
   Prompts are padded to a multiple of the group, so a smaller group (`--language_group_size 128`)
   suits short prompts.

   The streamed-MoE units are configured with `part` `EXPERT` (the expert template), `ROUTER`,
   `POST` (the dense branch and Gemma 4's combine unit) and `WEIGHTEDSUM` (the final head).
   Block-quantized INT4 experts, with the units whose inputs have activation outliers kept BF16:

   ```python
   # qwen3_5_35b_a3b_config.py
   _BF16_UNITS = {
       ("LINEAR", 0), ("LINEAR", 2), ("LINEAR", 33), ("LINEAR", 36), ("LINEAR", 37),
       ("PRE", 3), ("PRE", 7), ("ROUTER", 7), ("ROUTER", 11), ("ROUTER", 35),
   }
   # Layers whose router applies the Gated DeltaNet out_proj (moe_cfg.linear_out_proj_in_router).
   _OUT_PROJ_IN_ROUTER = {2, 33, 36, 37}

   def get_layer_configuration(model_properties, layer):
       part, index = layer["part"], layer["index"]
       if part == "VISION":
           return {"compile": False}
       if not layer["is_group"] and index in _OUT_PROJ_IN_ROUTER and part in ("LINEAR", "ROUTER"):
           return {"precision": "BF16" if part == "ROUTER" else "A_BF16_W_INT4"}
       if part == "CACHE" or (part, index) in _BF16_UNITS:
           return {"precision": "BF16"}
       if part in ("ROUTER", "POST"):
           return {"precision": "A_BF16_W_INT8"}
       return {"precision": "A_BF16_W_INT4"}
   ```

   ```python
   # gemma4_26b_a4b_config.py
   def get_layer_configuration(model_properties, layer):
       part = layer["part"]
       if part in ("VISION", "AUDIO"):
           return {"compile": False}
       if part == "CACHE":
           return {"precision": "BF16"}
       if part == "ROUTER" and layer["is_group"]:
           return {"precision": "A_BF16_W_INT8"}
       return {"precision": "A_BF16_W_INT4"}
   ```

   How the streamed-MoE units are built is set by fields of `lm_cfg.moe_cfg`
   (`MixtureOfExpertsConfig`) and `lm_cfg.linear_attn_cfg` (`LinearAttentionConfig`), in
   `sima_lmm/config/vlm_config.py`, with these defaults:

   - Qwen3.5: `moe_cfg` `fused_expert_gate_up`, `dense_split` and
     `linear_out_proj_in_router = [2, 33, 36, 37]`; `linear_attn_cfg` `decode_state_late`,
     `decode_head_transpose` and `masked_chunk_inverse`.
   - Gemma 4: `moe_cfg` `pad_mlp_projections` and `dense_split`.

   To override them or the runtime settings, define `get_model_configuration()` in the
   configuration file and return
   `{"moe_cfg": {...}, "linear_attn_cfg": {...}, "expert_streaming": {...}}`.

3. Write the records, the record indexes, the hot list and the router gates:

   ```bash
   llima-expert-records Qwen3.5-35B-A3B-text out --host-out /var/lib/llima/experts/Qwen3.5-35B-A3B -j 8
   llima-expert-gates extract Qwen3.5-35B-A3B-text out/sima_files/expert_files/router_gates.bin
   ```

   `llima-expert-records` writes:

   - The package's `expert_files/n<N>/index.json` record indexes and the `record_crc32.bin`
     record checksums.
   - The package's `expert_files/expert_hotlist.txt`: the experts the cache is filled with
     before the first prompt. Each supported model ships a fixed hot list, counted from a fixed
     corpus of general prompts; it does not depend on the user's prompts and needs no
     calibration.
   - With `--host-out <dir>`, the host record tree `<dir>/<layer>/<expert>.bin` for the PCIe
     expert server.
   - With `--card-records <dir>`, the card record files for the NVMe source:
     `<dir>/layer_<L>.bin`, the records of layer L back to back in expert order (the same bytes
     as the host tree).

   Give one or both, for the expert sources the package is deployed with.

   `llima-deploy` copies `expert_files/` with the package. The records are not part of the
   package: they stay on the host, or are copied to the card's NVMe (see below).

4. Optional: fit the predictor gates to the model's routing. Run a few prompts with
   `SIMA_LLIMA_EXPERT_DEBUG=route_dump=/data/route_<n>.txt`, then, with the model's layers and
   experts (Qwen3.5-35B-A3B: 40 and 256, Gemma 4 26B-A4B: 30 and 128):

   ```bash
   G=out/sima_files/expert_files
   llima-expert-gates extract Qwen3.5-35B-A3B-text gates.bin
   llima-expert-gates fit gates.bin $G/router_gates.bin route_*.txt --num-layers 40 --num-experts 256
   llima-expert-gates fit gates.bin $G/router_gates_far.bin route_*.txt --num-layers 40 --num-experts 256 --step 2
   ```

   The fit changes only which records are read ahead, never the output. Gemma 4 reads two layers
   ahead only with `expert_streaming.prefetch_far_topk` set (for example 8).

## Qwen3.5 multimodal and grouped experts

The standard streaming path stays enabled unless explicitly overridden. The optional
Qwen3.5-35B-A3B path uses the original floating-point Hugging Face checkpoint. It
retains the router, shared expert and Gated DeltaNet units. Use a fresh output
directory for each layout, image size and routing policy.

### Compile and pack

Use [the 128 px configuration](../tools/qwen35_streaming_config.py) from the repository root.
Set `records_dir` to the directory that will contain the per-layer files on the card. This
configuration keeps the first and last vision units in BF16, the intermediate vision weights
in INT8, and the upstream INT8/BF16 router policy.

```bash
model=Qwen3.5-35B-A3B
out=out-qwen35-128
llima-compile "$model" -o "$out" -c tools/qwen35_streaming_config.py \
  --input_height 128 --input_width 128 --language_group_size 128 \
  --max_num_tokens 2048 --no-quantize_embeddings --no-quantize_kv_cache
llima-expert-records "$model" "$out" --card-records ./qwen35-records -j 4
llima-deploy "$out" ./qwen35-package
```

Transfer the package and the separate `qwen35-records` directory together. Run
with the matching runtime. The example uses local deployment. The compiled vision
shape, prompt placeholders and preprocessing settings must agree. For the 448 px
baseline use 448 for both dimensions and BF16 for all vision layers.

### Choosing the execution path

- **Standard streaming** uses the existing native INT4 G256 compiler and the
  normal cache, hot list and read-ahead. Omit both new options to retain it.
- **Split INT4** uses two 1024-channel gate/up chunks and one 512-channel down
  chunk with BF16 activations. This avoids the compiler requirement for
  `ConvAttrs.reloc_block_quantize`. Set both `EXPERT` widths to `A_BF16_W_INT4`.
  This path reads the original floating-point weights during quantization. With
  `qwen35_grouped` omitted it can use ordinary streaming and a smaller cache.
- **Grouped full routing** requires split INT4 and width 128. The compiler builds
  the grouped MPKs and validates every slot against the single-expert template.
  The runtime loads all 10,240 records before inference, bypassing hot-list limits
  and read-ahead. Allow 15.12 GiB for the bank plus memory for the remaining model
  and runtime. Each decode layer runs eight selected experts in one job. Prefill
  packs eight slots of 16 rows per job and splits popular experts across slots.
- **Experimental reduced routing** uses `"qwen35_grouped": "4-2-4"`. Decode keeps
  four experts in layers 0–3 and 32–39 and two elsewhere. It rescales retained
  weights by their mass raised to −0.65. Prefill keeps all eight. This can change
  generated answers. Compare it separately against full routing.

The split record writer packs weights offline directly from the checkpoint. It
checks filter and scale layouts across widths before sharing one 1,585,152-byte
record per expert. Regenerate indexes and records for a new build. An older bank
with the same stride alone does not establish compatibility.

### Optional reduced expert bank

For the grouped Qwen3.5-35B-A3B package above, build the 4- and 8-expert kernels with
the existing configuration. Keep `qwen35_grouped` set to `"full"`, use the NVMe
source and copy [the example mask](../tools/qwen35_experts.txt) to the device. Set
this variable in the runtime process before loading the model.

```bash
export SIMA_LLIMA_QWEN_EXPERT_MASK=/media/nvme/qwen35_experts.txt
```

This is an **approximate** policy. Unset the variable and reload to restore full
routing. The mask has 40 lines of 64 lowercase hexadecimal digits each, with
expert 0 in the most significant bit. Each of the first 39 layers retains 160
experts. The last retains all 256. The example ranks experts by accumulated
normalized routing weight in text and image calibration prompts, using the
prefill share plus 0.65 times the decode share. Recheck quality on your inputs.

The mask limits the expert allocation to 6,496 resident records plus 128 scratch
records (10,500,046,848 bytes). The configuration's cache limit must still allow
full routing when the override is absent. Keep the entire original bank on NVMe.
For prefill the runtime ranks groups of up to 16 rows, targeting 88 slots for
text or 40 for images, plus 16 on layers 0–2 and 36–38. It keeps at least one
route per row. A row without a resident match reads its strongest expert into
scratch. Decode ranks only resident experts. Layers 4–33 retain four when their
normalized mass reaches 0.56, otherwise eight. Other layers keep eight.

The example mask was evaluated using a compatibility worker with a paired
128 px encoder and 3×3 pooled image features. Native end-to-end timing requires
a compatible Runner and a separate benchmark. The expert allocation excludes
vision, language, operating system and other device memory.

### Optional image optimizations

With the matching C++ runtime, `SIMA_LLIMA_QWEN_FAST=1` parallelizes preprocessing
of multiple external RGB inputs. The image encoder still executes each image.
`COUPANG_VISUAL_GRID=3` or `COUPANG_VISUAL_GRID=4x3` pools projected BF16 features
before prefill. The rectangular format is columns by rows. Six 128 px images
contribute 96 visual tokens without pooling, 54 at 3×3 or 72 at 4×3. Pooling
discards detail and disables prompt reuse for that request. Leave both variables
unset for the baseline.

## Expert sources

### PCIe

`source` `pcie` (the default). On the PCIe host, build and start the expert server once and keep
it running. See [tools/pcie_expert_server/README.md](../tools/pcie_expert_server/README.md):

```bash
sudo systemctl enable --now llima-pcie-expert-server@4
```

Records land by the card's eDMA straight into the cache. The card-to-host protocol is documented
in `runtime/src/language/streamed_moe/PcieProtocol.hpp`; the card runtime and the server both
include it.

### NVMe

`source` `nvme`: the card reads the records from its local storage; no host is needed.

1. Write the card record files with `llima-expert-records ... --card-records <dir>` (step 3 of
   the compile).
2. Copy `<dir>/layer_*.bin` to the card's NVMe, for example to `/media/nvme/expert_records`.
3. In the package's `devkit/vlm_config.json` (or the configuration file's `expert_streaming`),
   set `expert_streaming.source` to `"nvme"` and `expert_streaming.nvme.records_dir` to that
   directory (absolute, or relative to the package).

Each layer file must hold `num_experts` records of the index's record size. Keep the files on a
file system with `O_DIRECT` (not tmpfs or NFS), or reads go through the page cache.

## Runtime settings

The package's `devkit/vlm_config.json` has an `expert_streaming` section. The compiler writes the
defaults of the model (Qwen3.5 / Gemma 4 where they differ):

| Setting | Default | Meaning |
| --- | --- | --- |
| `source` | `pcie` | expert source: `pcie` (host expert server) or `nvme` (card record files) |
| `pcie.queue` | 4 | data queue of the host expert server |
| `nvme.records_dir` | (none) | directory of the card record files `layer_<L>.bin`; required with `source` `nvme` |
| `cache_bytes` | 8000000000 | expert cache budget in MLA memory |
| `preload.keep_free` | 1500 | cache entries the hot-list preload leaves free for the first prompt |
| `fixed_order` | false | accumulate experts in routing order: outputs then do not depend on cache contents or read timing (reproducible, slower) |
| `prefetch_topk` | 10 / 5 | next-layer experts read ahead per decode layer |
| `prefetch_far_topk` | 8 / 0 | experts of the layer after next read ahead |
| `prefill_slots` | 72 / 64 | prefill expert template instances |

The last three are tuned per model; the other tuning is fixed in the runtime.

Diagnostics are off by default. Set them in `expert_streaming.debug`, or without editing the
package through `SIMA_LLIMA_EXPERT_DEBUG`, a comma list of these options:

- `stats`: per-phase counters after each prefill and decode
- `route_dump=<file>`: routed and predicted experts of every decode layer (input of
  `llima-expert-gates fit`)
- `usage_file=<file>`: expert use counts after each answer
- `verify_crc`: check landed records against `record_crc32.bin`

## Limits

- Speculative decoding and LoRA are not supported with streamed experts.
- The expert source serves one record set, so every token width must share records.
