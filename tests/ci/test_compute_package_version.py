import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SHA = "0123456789ab" + "c" * 28


class ComputePackageVersionTests(unittest.TestCase):
    """Runs the script outside Git so only the given CI fields select the version."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        (self.directory / "tools").mkdir()
        (self.directory / "deps").mkdir()
        shutil.copy(ROOT / "tools/compute_package_version.sh", self.directory / "tools")
        # The script asks release_version.py, and through it package_version.py, about release tags.
        for name in ("release_version.py", "package_version.py"):
            shutil.copy(ROOT / "tools" / name, self.directory / "tools")
        (self.directory / "deps/manifest.json").write_text('{"package-version": "0.7.0"}')

    def lock(self, runner_version):
        path = self.directory / f"lock-{runner_version}.json"
        path.write_text(json.dumps({
            "schema_version": 1,
            "runner": {"selector": "local"},
            "packages": {"simaai-runner": {"file": "simaai-runner.deb", "version": runner_version}},
        }))
        return path

    def version(self, *args, **ci):
        env = {key: value for key, value in os.environ.items() if not key.startswith("GITHUB_")}
        env.update({"GITHUB_HEAD_REF": "feat/1564-shared-mla-context", "GITHUB_SHA": SHA,
                    "GIT_CEILING_DIRECTORIES": str(self.directory.parent), **ci})
        return subprocess.run(
            ["bash", str(self.directory / "tools/compute_package_version.sh"), *map(str, args)],
            check=True, capture_output=True, text=True, env=env,
        ).stdout.strip()

    def test_branch_build_names_its_runner_build(self):
        lock = self.lock("0.7.0+local.0a1b2c3d4e5f60718293")
        self.assertEqual(self.version(lock),
                         "0.7.0+feat-1564-shared-mla-context.0123456789ab.r0a1b2c3d4e5f")
        self.assertEqual(self.version(lock), self.version(lock))

    def test_same_commit_on_another_runner_build_differs(self):
        first = self.version(self.lock("0.7.0+local.0a1b2c3d4e5f60718293"))
        second = self.version(self.lock("0.7.0+local.f0e1d2c3b4a5968778"))
        released = self.version(self.lock("0.7.0"))
        self.assertEqual(len({first, second, released}), 3)
        self.assertTrue(released.endswith(".r0.7.0"))

    def test_without_a_lock_the_version_names_the_commit(self):
        self.assertEqual(self.version(), "0.7.0+feat-1564-shared-mla-context.0123456789ab")

    def test_release_tag_is_unchanged(self):
        lock = self.lock("0.7.0+local.0a1b2c3d4e5f60718293")
        self.assertEqual(self.version(lock, GITHUB_REF_TYPE="tag", GITHUB_REF_NAME="v0.7.0"), "0.7.0")

    def test_versions_order_after_the_release_and_the_commit_only_version(self):
        branch = self.version(self.lock("0.7.0+local.0a1b2c3d4e5f60718293"))
        for older in ("0.7.0", self.version(), "0.6.2"):
            subprocess.run(["dpkg", "--compare-versions", older, "lt", branch], check=True)


if __name__ == "__main__":
    unittest.main()
