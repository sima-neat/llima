---
name: llima-update-tests
description: Add or change LLiMa tests, model fixtures, packaged test contents, or CI selection. Use llima-fix-bug for a defect and its regression together.
---

# Update LLiMa tests

1. **Trace selection.** Identify the behavior and test ID. Check
   [branch scope](../../../tools/ci/resolve_test_scope.py), the pytest markers in
   [pytest.ini](../../../pytest.ini), and the selectors in
   [Model Compiler Tests](../../../.github/workflows/model-compiler-tests.yml)
   or [Vulcan CI](../../../.github/workflows/vulcan-ci.yml). For C++ DevKit
   cases, check the build-tree registration and extras install in
   [CMakeLists.txt](../../../tests/runtime/CMakeLists.txt). Register them with the
   `devkit` label in the [packaged CTest manifest](../../../tests/runtime/CTestTestfile.cmake).
   Add Python test files to the CMake extras install list.
2. **Prepare the fixture in the job.** Reuse approved, pinned model inputs.
   Pin new compiler fixtures by Hugging Face commit in the matching
   [cache manifest](../../../tools/hf-safetensors/), using
   [manifest.txt](../../../tools/hf-safetensors/manifest.txt) for safetensors weights.
   Manually run [Cache Hugging Face Model Inputs](https://github.com/sima-neat/llima/actions/workflows/cache-hf-safetensors.yml)
   on that branch with `vulcan_env=production`, `dry_run=false`, and an empty
   `repo_id` before rerunning compiler CI.
   Compiler jobs use [prepare_model_inputs.py](../../../tools/ci/prepare_model_inputs.py).
   DevKit CI uses **Prepare GenAI models** and consumes installed packages and
   the extras archive. Keep model preparation outside individual tests.
   Preserve the assertions, artifact provenance, and dispatcher serialization.
3. **Run the matching lane.** Follow the [test guide](../../../tests/README.md)
   for hermetic, model-backed compiler, and packaged Modalix commands. Reuse
   existing checks for model variants. Check pins and package versions.
4. **Verify execution.** For compiler jobs, use the JUnit output and
   [pytest report audit](../../../tools/ci/audit_pytest_report.py). For runtime,
   check the packaged CTest or pytest results for the named case on Modalix.
   Treat missing cases and unintended skips as incomplete validation. For a
   removed case, verify selection changed and remaining tests pass. Report
   the job, test ID, package, model revision, and any outstanding checks.
