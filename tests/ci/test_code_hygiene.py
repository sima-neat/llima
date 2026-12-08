"""Code Hygiene: the script on fixture trees, and which files the CI job checks."""

from pathlib import Path
import json
import os
import re
import shutil
import subprocess
import tempfile
import textwrap
import unittest

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ("clang-format-18", "clang-tidy-18", "run-clang-tidy-18")
COPIED = (".clang-format", ".clang-format-ignore", ".clang-tidy", "tools/ci/run_code_hygiene.sh",
          "tools/ci/clang_compile_db.py", "tools/ci/check_runtime_includes.py")

CLEAN = """\
namespace fixture
{
    struct TokenCounts
    {
        int prompt_tokens;
    };

    int count_tokens(TokenCounts counts)
    {
        return counts.prompt_tokens + 1;
    }
} // namespace fixture
"""
UNFORMATTED = CLEAN.replace("prompt_tokens + 1", "prompt_tokens+1")
MISNAMED = CLEAN.replace("count_tokens", "CountTokens").replace("prompt_tokens", "PromptTokens")


@unittest.skipUnless(all(shutil.which(tool) for tool in TOOLS),
                     "needs clang-format-18 and clang-tidy-18, as in the Palette SDK container")
class CodeHygieneScriptTest(unittest.TestCase):
    def run_hygiene(self, source, *, has_compile_entry=True):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in COPIED:
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(ROOT / name, root / name)
            (root / "runtime").mkdir()
            fixture = root / "tests/runtime/Fixture.cpp"
            fixture.parent.mkdir(parents=True)
            fixture.write_text(source, encoding="utf-8")
            build = root / "build-deb"
            build.mkdir()
            entries = [{
                "directory": str(build),
                "file": str(fixture),
                "command": f"/usr/bin/aarch64-linux-gnu-g++ -mabi=lp64 -std=gnu++20 -o Fixture.o -c {fixture}",
            }] if has_compile_entry else []
            (build / "compile_commands.json").write_text(json.dumps(entries), encoding="utf-8")
            env = {key: value for key, value in os.environ.items() if key != "LLIMA_DEB_BUILD_DIR"}
            return subprocess.run(["bash", str(root / "tools/ci/run_code_hygiene.sh"), "--all"],
                                  env=env, text=True, capture_output=True)

    def test_clean_fixture_passes(self):
        result = self.run_hygiene(CLEAN)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_formatting_violation_fails(self):
        result = self.run_hygiene(UNFORMATTED)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Fixture.cpp", result.stderr)
        self.assertIn("FAILED: format\n", result.stderr)

    def test_naming_violation_fails(self):
        result = self.run_hygiene(MISNAMED)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("invalid case style for function 'CountTokens'", result.stdout)
        self.assertIn("invalid case style for public member 'PromptTokens'", result.stdout)
        self.assertIn("FAILED: clang-tidy\n", result.stderr)

    def test_missing_compile_entry_fails(self):
        result = self.run_hygiene(CLEAN, has_compile_entry=False)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Source missing from compile database:", result.stderr)
        self.assertIn("Fixture.cpp", result.stderr)


class CodeHygieneJobTest(unittest.TestCase):
    """Feature branches check the files changed since develop; other refs check all files."""

    def hygiene_arguments(self, ref_type, ref_name, merge_base_status=0):
        workflow = (ROOT / ".github/workflows/vulcan-ci.yml").read_text(encoding="utf-8")
        job = workflow.split("\n  code-hygiene:\n", 1)[1].split("\n  publish-vulcan-artifacts:\n", 1)[0]
        script = re.sub(r"\$\{\{.*?\}\}", "fixture", textwrap.dedent(job.split("      build_command: |\n", 1)[1]))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            stubs = {
                "docker": "import json, os, sys\n"
                          "with open(os.environ['CALLS'], 'a') as f: f.write(json.dumps(sys.argv[1:]) + '\\n')\n"
                          "if sys.argv[1] == 'ps': print('sdk')\n",
                "git": "import os, sys\n"
                       "if sys.argv[3] == 'merge-base':\n"
                       "    print('base')\n"
                       "    sys.exit(int(os.environ['MERGE_BASE_STATUS']))\n"
                       "print('runtime/src/Changed.cpp')\n",
                "helper": "",
            }
            for name, body in stubs.items():
                (root / name).write_text(f"#!/usr/bin/env python3\n{body}")
                (root / name).chmod(0o755)
            env = dict(os.environ, PATH=str(root) + os.pathsep + os.environ["PATH"], CALLS=str(root / "calls"),
                       SDK_PACKAGE_HELPER=str(root / "helper"), GITHUB_WORKSPACE=str(root),
                       GITHUB_REF_TYPE=ref_type, GITHUB_REF_NAME=ref_name,
                       MERGE_BASE_STATUS=str(merge_base_status))
            result = subprocess.run(["bash", "-c", script], cwd=root, env=env, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            calls = [json.loads(line) for line in (root / "calls").read_text().splitlines()]
            arguments = calls[-1][calls[-1].index("code-hygiene") + 1:]
            if arguments[0] == "--files":
                return arguments, (root / arguments[1]).read_text()
            return arguments, None

    def test_feature_branch_checks_the_changed_files(self):
        self.assertEqual(self.hygiene_arguments("branch", "feature/x"),
                         (["--files", "code-hygiene-files.txt"], "runtime/src/Changed.cpp\n"))

    def test_protected_branches_and_tags_check_all_files(self):
        for ref_type, ref_name in (("branch", "develop"), ("branch", "main"), ("branch", "release-1"),
                                   ("tag", "v1.0.0")):
            with self.subTest(ref=ref_name):
                self.assertEqual(self.hygiene_arguments(ref_type, ref_name), (["--all"], None))

    def test_branch_without_a_merge_base_checks_all_files(self):
        self.assertEqual(self.hygiene_arguments("branch", "feature/x", merge_base_status=1), (["--all"], None))


if __name__ == "__main__":
    unittest.main()
