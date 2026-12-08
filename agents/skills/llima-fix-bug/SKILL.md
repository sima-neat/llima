---
name: llima-fix-bug
description: Reproduce and fix LLiMa compilation, deployment, runtime, packaging, or CI defects with focused regression evidence.
---

# Fix an LLiMa bug

1. **Reproduce.** Start with the failing CLI command, HTTP or ZMQ request,
   C++ call, or CI case. Record the LLiMa package or commit and environment.
   For model failures, pin the checkpoint revision, format, precision, and
   input shape or the compiled model artifact. Capture the expected result and
   the first useful error. Reduce the case while preserving the failure.
2. **Trace the boundary.** Use the [repository map](../llima-contribute/references/repository-map.md)
   to locate the first stage that diverges. Check ingestion and configuration
   before changing graph logic. For numerical failures, compare the affected
   stage with the pinned reference and align tensor layout, dtype, and shape.
   Trace runtime faults through the installed entry point and
   [runtime contracts](../llima-contribute/references/runtime-changes.md).
   Identify whether LLiMa, Core, Model Compiler, or the SDK owns the fix.
3. **Prove the regression.** Exercise the closest supported entry point.
   Reuse an existing case when it exposes the failure. Run the focused case
   before editing and confirm the reported failure. Use the
   [test guide](../../../tests/README.md) to select host, compiler, or packaged
   Modalix validation. Record the missing evidence if reproduction is blocked.
4. **Fix and rerun.** Make the smallest change at the owning boundary and
   preserve existing model and artifact contracts. Add guards for reachable
   states. If viable fixes differ in compatibility or ownership, explain the
   options and confirm the direction with the contributor and code owner.
   Rerun the same regression and the original reproducer where practical.
5. **Report.** Give the cause, commands and before/after results, and any
   outstanding model or device check. Update the closest user guide when
   callers need new instructions. Follow [llima-update-docs](../llima-update-docs/SKILL.md).
