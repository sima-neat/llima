import hashlib
import io
import json
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tools import resolve_dependencies as resolver

ROOT = Path(__file__).resolve().parents[2]
BASE = "https://{host}/runner/{branch}/0123456789ab/"
COMMIT = "0123456789ab" + "c" * 28


def build_deb(directory, package, version, depends=""):
    root = directory / f"{package}-root"
    (root / "DEBIAN").mkdir(parents=True)
    fields = [f"Package: {package}", f"Version: {version}", "Architecture: arm64",
              "Maintainer: test <test@example.com>", f"Description: {package}"]
    if depends:
        fields.append(f"Depends: {depends}")
    (root / "DEBIAN/control").write_text("\n".join(fields) + "\n")
    deb = directory / f"{package}_{version}_arm64.deb"
    subprocess.run(["dpkg-deb", "--build", str(root), str(deb)], check=True, capture_output=True)
    return deb


def runner_debs(directory):
    """A Runner set in the published shape: Runner, the Kernels it pins and firmware."""
    return [
        build_deb(directory, "simaai-runner", "0.7.0+local.1",
                  "libc6, simaai-kernels-dev (= 0.7.0+local.2), simaai-heap, tvm"),
        build_deb(directory, "simaai-kernels-dev", "0.7.0+local.2"),
        build_deb(directory, "simaai-kernels-firmware", "0.7.0+local.3", "python3"),
    ]


def tarball(*paths):
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w:gz") as tar:
        for path in paths:
            tar.add(path, arcname=path.name)
    return data.getvalue()


class Publication:
    """Serves one published Runner artifact the way the artifact service lays it out."""

    def __init__(self, directory, branch, host="artifacts.neat.sima.ai"):
        runner, kernels, firmware = runner_debs(directory)
        self.base = BASE.format(host=host, branch=branch)
        self.files = {"runner-package.tar.gz": tarball(runner),
                      "runner-dependencies.tar.gz": tarball(kernels, firmware)}
        checksums = {name: hashlib.sha256(data).hexdigest() for name, data in self.files.items()}
        self.files["metadata.json"] = json.dumps({"resources": sorted(checksums),
                                                  "resources-checksum": checksums}).encode()
        self.files["manifest.json"] = json.dumps({
            "repository": "sima-neat/runner", "branch": branch, "commit": COMMIT,
            "artifacts": [{"path": name, "sha256": hashlib.sha256(data).hexdigest()}
                          for name, data in self.files.items()],
        }).encode()
        self.spec = {"repository": "runner", "ref": branch, "resolved_spec": COMMIT[:12],
                     "metadata_url": self.base + "metadata.json"}

    def fetch(self, url, environment=None):
        return self.files[url.removeprefix(self.base)]


class Response(io.BytesIO):
    """An artifact service response whose final URL may differ after redirects."""

    def __init__(self, data, url):
        super().__init__(data)
        self.url = url

    def geturl(self):
        return self.url


def unpublished(branch):
    return subprocess.CalledProcessError(
        1, "sima-cli", stderr=f"Error: GET .../runner/{branch}/latest.tag failed: 404 Client Error\n")


class ResolveDependenciesTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "fixtures").mkdir()

    def resolve(self, publication=None, specs=None, runner_dir=None, branch="feature/x",
                fallback_branch="develop"):
        args = mock.Mock(branch=branch, output=self.root / "out", runner_dir=runner_dir,
                         cli="sima-cli", env="production", fallback_branch=fallback_branch)
        calls = []

        def resolve_spec(cli, requested, environment):
            calls.append(requested)
            result = specs[requested]
            if isinstance(result, Exception):
                raise result
            return result

        with mock.patch.object(resolver, "resolve_spec", side_effect=resolve_spec), \
                mock.patch.object(resolver, "fetch", side_effect=publication.fetch if publication else None):
            resolver.resolve(args)
        lock = json.loads((self.root / "out" / resolver.LOCK).read_text())
        return lock, calls

    def test_manifest_selects_runner_by_snap_policy(self):
        manifest = json.loads((ROOT / "deps/manifest.json").read_text())
        resolver.check_policy(manifest)
        for runner in (None, {"policy": "latest"}, {"branch": "develop"}, "0.7.0"):
            with self.subTest(runner=runner), self.assertRaisesRegex(ValueError, "policy"):
                resolver.check_policy({} if runner is None else {"runner": runner})

    def test_snap_prefers_the_branch_artifact(self):
        publication = Publication(self.root / "fixtures", "feature/x")
        lock, calls = self.resolve(publication, {"feature/x": publication.spec})

        self.assertEqual(calls, ["feature/x"])
        self.assertEqual(lock["runner"]["selector"], "runner@feature/x:0123456789ab")
        self.assertEqual(lock["runner"]["commit"], COMMIT)
        self.assertEqual(lock["runner"]["publication_sha256"],
                         hashlib.sha256(publication.files["manifest.json"]).hexdigest())
        # Runner and the Kernels package it pins are bundled; the firmware is not.
        self.assertEqual(sorted(lock["packages"]), ["simaai-kernels-dev", "simaai-runner"])
        self.assertEqual(lock["packages"]["simaai-runner"]["version"], "0.7.0+local.1")
        for item in lock["packages"].values():
            data = (self.root / "out/debs" / item["file"]).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), item["sha256"])

    def test_snap_falls_back_to_develop_when_the_branch_is_unpublished(self):
        publication = Publication(self.root / "fixtures", "develop")
        lock, calls = self.resolve(publication, {"feature/x": unpublished("feature/x"),
                                                 "develop": publication.spec})

        self.assertEqual(calls, ["feature/x", "develop"])
        self.assertEqual(lock["runner"]["requested"], "runner@feature/x:latest")
        self.assertEqual(lock["runner"]["selector"], "runner@develop:0123456789ab")

    def test_snap_falls_back_to_the_pr_base_when_the_branch_is_unpublished(self):
        publication = Publication(self.root / "fixtures", "3.1.0-prep")
        lock, calls = self.resolve(publication, {"elxr-bump/x": unpublished("elxr-bump/x"),
                                                 "3.1.0-prep": publication.spec},
                                   branch="elxr-bump/x", fallback_branch="3.1.0-prep")

        self.assertEqual(calls, ["elxr-bump/x", "3.1.0-prep"])
        self.assertEqual(lock["runner"]["requested"], "runner@elxr-bump/x:latest")
        self.assertEqual(lock["runner"]["selector"], "runner@3.1.0-prep:0123456789ab")

    def test_other_resolution_failures_do_not_fall_back(self):
        failure = subprocess.CalledProcessError(1, "sima-cli", stderr="Error: connection refused\n")
        with mock.patch("sys.stderr"), self.assertRaises(subprocess.CalledProcessError):
            self.resolve(None, {"feature/x": failure, "develop": {}})

    def test_checksum_mismatch_fails(self):
        publication = Publication(self.root / "fixtures", "develop")
        publication.files["runner-package.tar.gz"] += b"\0"
        with self.assertRaisesRegex(ValueError, "runner-package.tar.gz checksum mismatch"):
            self.resolve(publication, {"develop": publication.spec}, branch="develop")
        self.assertFalse((self.root / "out" / resolver.LOCK).exists())

    def test_local_runner_packages_replace_the_published_artifact(self):
        local = self.root / "local"
        local.mkdir()
        runner_debs(local)
        lock, calls = self.resolve(runner_dir=local)

        self.assertEqual(calls, [])
        self.assertEqual(lock["runner"], {"selector": "local", "path": str(local)})
        self.assertEqual(sorted(lock["packages"]), ["simaai-kernels-dev", "simaai-runner"])

    def test_published_selection_is_reused_while_its_files_match(self):
        publication = Publication(self.root / "fixtures", "feature/x")
        first, _ = self.resolve(publication, {"feature/x": publication.spec})
        again, calls = self.resolve(publication, {})
        self.assertEqual((again, calls), (first, []))

        (self.root / "out/debs/simaai-runner.deb").write_bytes(b"changed")
        repaired, calls = self.resolve(publication, {"feature/x": publication.spec})
        self.assertEqual((repaired, calls), (first, ["feature/x"]))

    def test_output_with_other_files_is_not_replaced(self):
        (self.root / "out").mkdir()
        (self.root / "out/notes.txt").write_text("keep")
        publication = Publication(self.root / "fixtures", "feature/x")
        with self.assertRaisesRegex(ValueError, "holds other files"):
            self.resolve(publication, {"feature/x": publication.spec})
        self.assertTrue((self.root / "out/notes.txt").exists())

    def test_invalid_branch_names_are_rejected(self):
        for branch in ("", "HEAD", "-x", "a..b", "a b", "a:b", "x.lock", "x/", "x@{1}"):
            with self.subTest(branch=branch), self.assertRaisesRegex(ValueError, "Invalid branch"):
                self.resolve(None, {}, branch=branch)

    def test_incomplete_service_response_is_an_error_not_a_traceback(self):
        publication = Publication(self.root / "fixtures", "develop")
        del publication.spec["metadata_url"]
        with mock.patch.object(resolver, "resolve_spec", return_value=publication.spec), \
                self.assertRaisesRegex(SystemExit, "incomplete: KeyError\\('metadata_url'\\)"):
            resolver.main(["--branch", "develop", "--output", str(self.root / "out")])

    def resolve_from(self, variables, publication, name):
        """Run the CLI entry point with sima-cli and the artifact service replaced by publication."""
        requested = []

        def resolve_spec(cli, branch, environment):
            requested.append(environment)
            return publication.spec

        def urlopen(url, timeout):
            return Response(publication.fetch(url), url)

        with mock.patch.dict(resolver.os.environ, variables, clear=True), \
                mock.patch.object(resolver, "resolve_spec", side_effect=resolve_spec), \
                mock.patch.object(resolver.urllib.request, "urlopen", side_effect=urlopen) as opened:
            resolver.main(["--branch", "develop", "--output", str(self.root / name)])
        return requested, opened.call_count

    def test_artifact_host_follows_the_selected_environment(self):
        for variables, environment, host in (
                ({}, "production", "artifacts.neat.sima.ai"),
                ({"NEAT_VULCAN_ENV": "stg"}, "staging", "artifacts.stg.neat.sima.ai"),
                ({"NEAT_VULCAN_ENV": "dev"}, "dev", "artifacts.neat.paconsultings.com")):
            with self.subTest(environment=environment):
                publication = Publication(self.root / "fixtures" / environment, "develop", host)
                requested, opened = self.resolve_from(variables, publication, environment)
                self.assertEqual((requested, opened), ([environment], 4))
                self.assertTrue((self.root / environment / resolver.LOCK).exists())

    def test_reuse_requires_the_same_environment(self):
        production = Publication(self.root / "fixtures/production", "develop")
        staging = Publication(self.root / "fixtures/staging", "develop", "artifacts.stg.neat.sima.ai")
        self.assertEqual(self.resolve_from({}, production, "out"), (["production"], 4))
        self.assertEqual(self.resolve_from({"NEAT_VULCAN_ENV": "staging"}, staging, "out"), (["staging"], 4))
        self.assertEqual(self.resolve_from({"NEAT_VULCAN_ENV": "staging"}, staging, "out"), ([], 0))

        lock_path = self.root / "out" / resolver.LOCK
        lock = json.loads(lock_path.read_text())
        self.assertEqual(lock["runner"]["environment"], "staging")
        del lock["runner"]["environment"]
        lock_path.write_text(json.dumps(lock))
        self.assertEqual(self.resolve_from({"NEAT_VULCAN_ENV": "staging"}, staging, "out"), (["staging"], 4))

    def test_fetch_refuses_urls_and_redirects_off_the_environment_host(self):
        url = "https://artifacts.neat.sima.ai/runner/develop/0123456789ab/metadata.json"
        for requested, final in (
                ("https://artifacts.neat.sima.ai@evil.example/metadata.json", None),
                ("http://artifacts.neat.sima.ai/metadata.json", None),
                (url, "https://evil.example/metadata.json"),
                (url, "http://artifacts.neat.sima.ai/runner/develop/0123456789ab/metadata.json")):
            with self.subTest(requested=requested, final=final), \
                    mock.patch.object(resolver.urllib.request, "urlopen",
                                      return_value=Response(b"{}", final or requested)) as urlopen, \
                    self.assertRaisesRegex(ValueError, "outside https://artifacts.neat.sima.ai/"):
                resolver.fetch(requested, "production")
            self.assertEqual(urlopen.called, final is not None)
        with mock.patch.object(resolver.urllib.request, "urlopen", return_value=Response(b"{}", url)):
            self.assertEqual(resolver.fetch(url, "production"), b"{}")
        with mock.patch.object(resolver.urllib.request, "urlopen", return_value=Response(b"12345", url)), \
                mock.patch.object(resolver, "MAX_ARTIFACT_BYTES", 4), self.assertRaisesRegex(ValueError, "exceeds 4 bytes"):
            resolver.fetch(url, "production")

    def test_artifact_urls_outside_the_environment_host_are_refused(self):
        for variables, host in (({}, "artifacts.stg.neat.sima.ai"),
                                ({"NEAT_VULCAN_ENV": "staging"}, "artifacts.neat.sima.ai"),
                                ({"NEAT_VULCAN_ENV": "staging"}, "artifacts.example.com")):
            with self.subTest(variables=variables, host=host):
                publication = Publication(self.root / "fixtures" / host, "develop", host)
                with self.assertRaisesRegex(SystemExit, "Runner artifact URL is outside https://"):
                    self.resolve_from(variables, publication, host)
                self.assertFalse((self.root / host / resolver.LOCK).exists())

    def test_unknown_environment_is_refused(self):
        with mock.patch.dict(resolver.os.environ, {"NEAT_VULCAN_ENV": "qa"}, clear=True), \
                self.assertRaisesRegex(SystemExit, "Unknown artifact environment 'qa'"):
            resolver.main(["--branch", "develop", "--output", str(self.root / "out")])

    def test_local_runner_without_its_pinned_dependency_fails(self):
        local = self.root / "local"
        local.mkdir()
        runner_debs(local)[1].unlink()
        with self.assertRaisesRegex(ValueError, r"requires simaai-kernels-dev \(= 0.7.0\+local.2\)"):
            self.resolve(runner_dir=local)


if __name__ == "__main__":
    unittest.main()
