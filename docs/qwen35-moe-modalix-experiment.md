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
