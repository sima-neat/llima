---
name: llima-review-pr
description: Review an LLiMa PR or branch for supported compiler and runtime behavior, compatible artifacts and packages, focused tests, simple code, and clear docs. Use for author self-review and maintainer review.
---

# Review an LLiMa PR

For author self-review, use a fresh session or subagent. Provide the issue,
target branch, full diff, validation evidence, and any agreed design.

1. **Trace the contract.** Read [AGENTS.md](../../../AGENTS.md) and review the
   entire diff from the PR's merge base. State the target and revision.
   Check supported CLI, installed C++, HTTP, and ZMQ callers where relevant.
   Treat Python runtime bindings as CLI implementation unless the change
   exposes a supported interface. Check config and generated artifact
   compatibility and compiler, runtime, and MoLE dependency boundaries.
2. **Check the affected path.** For model changes, check checkpoint format
   and revision, tensor layout and precision, tokenizer and prompt contracts,
   and compiler output consumed by the runtime. Use
   [llima-add-model-support](../llima-add-model-support/SKILL.md) for new
   architectures or checkpoints. For runtime, trace buffer and worker lifetime
   through failures and teardown. Check installed package boundaries and Core
   GenAI consumers when public C++ behavior or symbols change.
3. **Check simplicity and docs.** Identify the supported caller or failure
   behind new fallback paths, flags, and guards. Look for an existing helper
   that covers the case. Keep new or changed implementation comments to two
   lines at most. Use comments for constraints and the PR for design rationale.
   Check that docs help readers complete a task, with required translations
   and hashes. Check code and evidence for secrets and private artifacts.
4. **Check evidence.** Match the reported failure with the regression result.
   Confirm compiler cases ran with their required pinned inputs and runtime
   evidence used candidate packages on Modalix where needed. For test or CI
   changes follow [llima-update-tests](../llima-update-tests/SKILL.md). State
   what the evidence verifies and which checks remain open.

Give the verdict and findings in impact order. For each finding, give a code
location, a triggering case, and its consequence. Keep optional cleanup
distinct from defects. After addressing applicable self-review findings, write
one sentence under **Review outcome** in the PR description, or write
**No findings**.
