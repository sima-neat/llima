# Agent Guidance

Use the relevant sections of the [Contributor Guide](docs/contributing.md) for
setup, graph development, validation commands, and contribution policy.

## Issues and Pull Requests

- Use the [bug report template](.github/ISSUE_TEMPLATE/bug_report.md) for defects
  and the [feature request template](.github/ISSUE_TEMPLATE/feature_request.md)
  for proposed improvements. Complete the relevant sections and redact secrets
  from logs and reproduction details.
- Use the [pull request template](.github/PULL_REQUEST_TEMPLATE.md) for PRs,
  target `develop`, and link completed issues with `Fixes #<issue>`.

## Choose a contributor skill

| Task | Skill |
| --- | --- |
| Find repository ownership and contribution rules | [llima-contribute](agents/skills/llima-contribute/SKILL.md) |
| Assess or add LLM or VLM architecture and checkpoint support | [llima-add-model-support](agents/skills/llima-add-model-support/SKILL.md) |
| Fix a defect and verify its regression | [llima-fix-bug](agents/skills/llima-fix-bug/SKILL.md) |
| Update docs or examples | [llima-update-docs](agents/skills/llima-update-docs/SKILL.md) |
| Change tests, model fixtures, or CI test selection | [llima-update-tests](agents/skills/llima-update-tests/SKILL.md) |
| Review a PR or branch, including author self-review | [llima-review-pr](agents/skills/llima-review-pr/SKILL.md) |

Use the linked skill file when your agent does not discover it.

## Before Editing

1. Classify the primary surface:
   - compiler: `sima_lmm/config`, `hf`, `gguf`, `host`, `model`, `preproc`;
   - runtime: `runtime/`;
   - evaluation: `sima_lmm/mole`;
   - packaging: `CMakeLists.txt`, `build*.sh`, `cmake`, `deps`, installers;
   - CI/tests: `.github/workflows`, `tools/ci`, `tests`; or
   - documentation/skills: `README.md`, `docs`, `agents/skills`, `skills`.
2. Search for nearby implementations, tests, CLI definitions, and docs.
3. Preserve unrelated working-tree changes.

Keep host-side model preparation separate from Modalix execution. Runtime code
must not depend on compiler-only Python packages; compiler code must not depend
on DevKit runtime state.

## Sources of Truth

- Dependencies and platform versions: `deps/manifest.json`
- Public CLI entry points: `pyproject.toml`
- User workflows: `docs/setup.md`, `docs/compilation_genai.md`,
  `docs/deployment.md`, `docs/runtime.md`
- Development and validation: `CONTRIBUTING.md`, `docs/contributing.md`,
  `tests/README.md`

Treat `third_party/` as vendored code. Change it only for an intentional vendor
update or required integration fix, and document submodule revisions.

## Implementation Rules

- Target C++20 and the Python versions declared in `pyproject.toml`.
- Follow local formatting and naming; avoid unrelated reformatting.
- Treat installed C++ headers, CLI commands, serialized configuration, package
  metadata, and artifact layouts as compatibility surfaces.
- Keep public interfaces minimal and prefer backward-compatible additions.
  Document migrations and update callers for intentional breaks.
- Reuse existing validation and helpers. Add guards or fallbacks for failures
  reachable through supported inputs or runtime states. Keep implementation
  comments short and put design rationale in the PR.
- Preserve the roles of `sima-lmm-core`, `sima-lmm-dev`, `sima-lmm-cli`, and
  the compiler/MoLE publication profiles.
- Keep compilation, serialization, model selection, and artifact naming
  deterministic for identical inputs.
- Reject invalid or unsupported input with actionable errors; never silently
  switch architecture, model, revision, precision, format, or execution path.
- Bound teardown and worker coordination, protect shared state, and avoid
  unnecessary allocation or synchronization on runtime hot paths.

## Models, Artifacts, and Secrets

- Keep downloaded weights, customer data, and generated ONNX, NumPy,
  quantized, MPK, ELF, or runtime model trees out of Git.
- Reviewed JSON configuration references are allowed when they are the
  human-readable contract under test.
- Use immutable model revisions and approved Hugging Face/GGUF caches in CI.
- Never expose tokens, SSH credentials, private or signed URLs, or proprietary
  model contents. Use public identifiers, redacted logs, and minimal
  reproductions; do not ask users to paste credentials or proprietary assets.

## Validation

Reuse existing coverage first. Add or extend tests only when changed behavior
or a meaningful regression risk is not already covered. Do not add tests solely
for formatting, renames, log messages, or to mirror the implementation. Choose
validation by behavioral risk, not the number of changed lines.

- Pure logic: hermetic tests without network or model downloads.
- Model-backed compiler changes: configure required cached inputs; unintended
  skips fail validation.
- Native graph/numerical regression: generate comparison artifacts during the run.
- MLA/runtime behavior: run affected packaged tests on Modalix.
- Packaging: build every affected Debian or wheel profile.
- Skills: validate metadata and discovery links. For installable playbooks,
  follow the validation in the contributor guide.

Use exact commands from [Contributor Guide](docs/contributing.md) and
[Test Suites](tests/README.md). Run targeted checks before broader tiers.

## Documentation and Completion

Update the closest official guide for user-visible behavior, `README.md` for
top-level workflows, and contributor policy only where it is authoritative.
Keep skills procedural and move conditional detail into direct references.

A change is ready when affected tests pass, compatibility and documentation
impact are addressed, unavailable model/hardware checks are explicit, and the
final summary reports validation and residual risk.

## Runtime component boundaries

- Group implementations under `runtime/src/{vlm,language,action,whisper,text,mla,package,frontends}`.
- Keep installed headers in `runtime/include/sima_lmm`; include private headers from
  the `runtime/src` root, for example `"language/LanguageModel.hpp"`.
- Run `python3 tools/ci/check_runtime_includes.py` after changing runtime includes.
  Its explicit exceptions cover startup wiring and deferred ELF file access; its
  private frontend utilities are the entry points a CLI tool may call directly.
- CLI and HTTP use the public model API. ZMQ's private benchmark access is
  documented beside its friend declaration in `VisionLanguageModel.hpp`.
