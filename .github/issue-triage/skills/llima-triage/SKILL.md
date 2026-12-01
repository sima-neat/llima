---
name: llima-triage
description: Classify LLiMa issue reports, identify missing evidence, and recommend Priority for compiler, model, runtime, deployment, and packaging work.
---

# LLiMa issue triage

Choose one category for Priority and include relevant allowed labels. A previously supported checkpoint that now fails is a bug. First-time support for an architecture or checkpoint is a feature. Use enhancement for improving existing behavior, documentation for guides, and ci for build or test automation. A CI regression can carry both bug and ci when evidence supports both.

## Evidence and routing

- **Compilation** requires the failing command, checkpoint revision and format, and relevant compiler or SDK version. Check the first failing stage.
- **Deployment or runtime** requires the failing command or API, compiled artifact, LLiMa package, and target environment where relevant. Identify DevKit or PCIe and capture the failure output.
- **Model support** needs a public checkpoint and the workflow the reporter wants to run.
- **Packaging and CI** need the affected package or job and its failure evidence.

Ask one focused question when a missing fact changes the investigation. Use unknown if classification is unclear. Consult Model Compiler for compiler tooling, SDK for environment setup, and Core for the integration API when the evidence points there. Flag sensitive reports for maintainer review and request redacted or public evidence.

## Priority

- **Urgent** covers a critical failure requiring immediate action, such as a broken release with no supported workaround.
- **High** covers a blocked supported workflow, silent incorrect results, or a concrete delivery blocker with no practical workaround.
- **Medium** covers meaningful impact with limited scope or a practical workaround.
- **Low** covers minor friction or polish.

Recommend High or Urgent only with high confidence and concrete evidence. Quote that evidence in `priority_evidence`. Automatic High is limited to evidenced bugs ready for assignment. Maintainers assign Urgent and High outside bugs. Set `needs_human_review` for those recommendations. Leave Priority empty when key evidence is missing. Keep the public reply short and actionable.
