---
name: llima-update-docs
description: Update LLiMa user guides, command examples, and contributor docs. Verify installation, compilation, deployment, and runtime instructions with the relevant environment and translations.
---

# Update LLiMa docs

1. **Find the owning guide.** Use [setup](../../../docs/setup.md) for installing,
   [compilation](../../../docs/compilation_genai.md) for model inputs and
   compiler commands, [deployment](../../../docs/deployment.md) for artifact
   delivery, and [runtime](../../../docs/runtime.md) for installed entry
   points. Use [the contributor guide](../../../docs/contributing.md) for
   development workflow. Update the smallest relevant section.
2. **Verify the workflow.** Check command names and options against
   [pyproject.toml](../../../pyproject.toml) and the CLI implementation. Match
   compiler commands to the Model Compiler environment and device commands
   to the installed LLiMa packages. Check supported checkpoints, artifact
   paths, and expected output. Put implementation rationale in the PR.
3. **Update translations and hashes.** Follow the [localization guide](../../../docs/i18n/README.md)
   and [config](../../../sima-i18n.config.json) for the required pages. Use AI to assist translation
   when useful. Verify meaning and preserve commands, API symbols, links,
   and protected markup before updating the English source hashes in
   [translation-sources.json](../../../docs/i18n/translation-sources.json).
4. **Validate and hand back.** Install `sima-i18n` with
   `sima-cli neat install i18n` if needed. Run
   `sima-i18n check --config sima-i18n.config.json --require-complete` for
   localized changes. Check changed links and run relevant commands in their
   documented environment. Ask the contributor to read and verify the
   affected instructions before marking the PR ready. Record the results.
