---
name: sima-llima-compile-run
description: Quantize and compile LLMs and VLMs for SiMa Modalix with LLiMa, including compile-only requests and fine-tuned models such as Llama or Qwen. Use for Hugging Face checkpoints, GGUF LLMs, or deploying and testing compiled models. Route ordinary ONNX and PyTorch models to `sima-model-quantize-compile`.
---

# Compile and Test LLiMa Models

Use the requested model, source format, revision, and precision. If checkpoint
compatibility is uncertain, use `llima-add-model-support` from a matching
LLiMa checkout. In that checkout, use `llima-fix-bug` for regressions and
`llima-contribute` for repository guidance, including Whisper maintenance.

LLiMa compiles Hugging Face model directories and GGUF files. For an ONNX
export of an LLM or VLM, ask for the source checkpoint. Use
`sima-model-quantize-compile` for other ONNX or PyTorch models. For application
code around a deployed model, use
`neat-application-builder` when available.

## Load Only the Needed Guidance

| Task | Reference |
| --- | --- |
| Select a source, verify its format/assets, or compile a target/draft pair | [Model inputs](references/model-inputs.md) |
| Quantize a custom fine-tune using its exact matching recipe | [Pre-quantized models](references/prequantized-models.md) |
| Set up or diagnose a quantization, compiler, or device environment | Relevant section of [environments](references/environments.md) |
| Select compiler units or configure original FP/BF16 precision | [Configuration files](references/configuration-files.md) |
| Check compiled artifacts, deploy, or smoke-test on Modalix | Relevant section of [validation](references/validation.md) |

Follow the [public LLiMa guides](https://developer.sima.ai/software/genai-llima/)
for workflows. Use the installed LLiMa command's `--help` for flags in the
requested stage. Report any discrepancy between the guide and the installed tools.

## Input and Execution Contracts

Honor explicit source or fidelity requirements. Otherwise prefer an exact
compatible SiMa.ai pre-quantized checkpoint, checking the
[collection](https://huggingface.co/collections/simaai/pre-quantized-models)
when choosing a source. For default pre-quantization of a custom fine-tune, use
the exact matching repository's `quantize.py`, `recipe.yaml`, and `versions.txt`;
there is no generic collection recipe. Report a missing match rather than
silently substituting another model, recipe, precision, or format.

Keep GPU quantization separate from the Python 3.12 Model Compiler environment.
For pre-quantized inputs, preserve the encoded base weights and scales. Follow
the [configuration reference](references/configuration-files.md#pre-quantized-inputs)
when selecting units or compiling a LoRA adapter.
Prefer local inputs or approved immutable caches, and keep credentials,
private data, and artifacts out of reports and unauthorized destinations.

## Completion

Complete the requested stage: quantization ends with a validated checkpoint;
compilation ends with verified artifacts;
selective debugging ends with the requested units and an explicit partial-build
label. Deployment/runtime requests continue through `llima-deploy` and a
`llima run` smoke test, including an image-grounded prompt for VLMs. Preserve
separate target/draft trees for supported speculative models and validate both.
Compilation or CPU inference alone is not Modalix validation.

Report exact provenance, non-secret options, versions, paths, results, and
unavailable checks. Do not extend a compile-only request into device installation
or application development.
