"""Integrity, extraction safety and mandatory selection for native audio CI."""

import hashlib
import importlib.util
import io
import json
import re
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
path = ROOT / "tests/runtime/prepare_lfm_audio_models.py"
spec = importlib.util.spec_from_file_location("lfm_fixtures", path)
fixtures = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixtures)


class LfmAudioFixturesTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.files = {"model/audio_runtime.json": json.dumps({"precision": "A_BF16_W_INT8", "options": {},
                                                            "units": ["test"]}).encode(),
                      "model/test.elf": b"ELF fixture", "input.f32": b"\0\0\0\0"}
        self.manifest = {"schema_version": 1, "model": "lfm25", "checkpoint": "test/model", "revision": "a" * 40,
                         "precision": "A_BF16_W_INT8", "elf_count": 1, "options": {},
                         "input": {"file": "input.f32", "samples": 1, "transcript": "hello",
                                   "sha256": hashlib.sha256(self.files["input.f32"]).hexdigest()},
                         "files": {name: {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                                   for name, data in self.files.items()},
                         "chunks": [{"file": "part", "size": 1, "sha256": "a" * 64}]}
        self.data = json.dumps(self.manifest).encode()
        self.spec = {key: self.manifest[key] for key in
                     ("model", "checkpoint", "revision", "precision", "elf_count", "options")}
        self.spec["manifest_sha256"] = hashlib.sha256(self.data).hexdigest()

    def archive(self, extra=None):
        target = self.root / "fixture.tar.gz"
        with tarfile.open(target, "w:gz") as archive:
            for name, data in self.files.items():
                entry = tarfile.TarInfo(name)
                entry.size = len(data)
                archive.addfile(entry, io.BytesIO(data))
            if extra:
                archive.addfile(extra)
        return target

    def test_empty_or_mutable_fixture_index_fails(self):
        path = self.root / "index.json"
        for models in ([], [dict(self.spec, manifest_asset_id=1, manifest_sha256="latest")],
                       [dict(self.spec, model="../escape", manifest_asset_id=1)]):
            with self.subTest(models=models):
                path.write_text(json.dumps({"schema_version": 1, "models": models}))
                with self.assertRaises(ValueError):
                    fixtures.load_index(path)

    def test_verified_extract_and_tamper_detection(self):
        destination = self.root / "payload"
        destination.mkdir()
        fixtures.extract(self.archive(), destination, self.manifest)
        fixtures.verify_tree(destination, self.manifest)
        (destination / "model/test.elf").write_bytes(b"bad payload")
        with self.assertRaisesRegex(ValueError, "Fixture file mismatch"):
            fixtures.verify_tree(destination, self.manifest)

    def test_manifest_digest_and_checkpoint_pin(self):
        fixtures.read_manifest(self.data, self.spec)
        with self.assertRaisesRegex(ValueError, "digest"):
            fixtures.read_manifest(self.data + b" ", self.spec)
        self.spec["revision"] = "b" * 40
        with self.assertRaisesRegex(ValueError, "revision"):
            fixtures.read_manifest(self.data, self.spec)

    def test_unsafe_archive_members(self):
        for name, kind in (("../escape", tarfile.REGTYPE), ("/escape", tarfile.REGTYPE),
                           ("link", tarfile.SYMTYPE), ("device", tarfile.CHRTYPE),
                           ("input.f32", tarfile.REGTYPE)):
            with self.subTest(name=name), tempfile.TemporaryDirectory(dir=self.root) as temporary:
                member = tarfile.TarInfo(name)
                member.type = kind
                with self.assertRaises(ValueError):
                    fixtures.extract(self.archive(member), Path(temporary), self.manifest)
        self.assertFalse((self.root / "escape").exists())

    def test_corrupt_download_never_commits_fixture(self):
        with patch.object(fixtures, "open_cache", side_effect=[io.BytesIO(self.data), io.BytesIO(b"bad")]):
            with self.assertRaisesRegex(ValueError, "Oversized fixture part"):
                fixtures.prepare(self.root, self.spec, "test-cache")
        target = self.root / self.spec["model"] / self.spec["manifest_sha256"]
        self.assertFalse(target.exists())
        self.assertEqual(list(target.parent.iterdir()), [])

    def test_missing_prepared_fixture_is_an_error(self):
        with self.assertRaises(FileNotFoundError):
            fixtures.prepared(self.root, self.spec)

    def test_elf_inventory_and_config_are_required(self):
        destination = self.root / "payload"
        destination.mkdir()
        fixtures.extract(self.archive(), destination, self.manifest)
        self.manifest["elf_count"] = 2
        with self.assertRaisesRegex(ValueError, "Compiled model contract"):
            fixtures.verify_tree(destination, self.manifest)

    def test_fixture_cache_is_private_and_devkit_session_is_read_only(self):
        self.assertTrue(fixtures.cache_key(self.spec).startswith("llima-safetensors/_runtime-fixtures/"))
        workflow = (ROOT / ".github/workflows/vulcan-ci.yml").read_text()
        policy = workflow.split("inline-session-policy: >-", 1)[1].split("\n\n", 1)[0]
        statements = json.loads(policy)["Statement"]
        self.assertEqual({s["Action"] for s in statements}, {"s3:GetObject", "kms:Decrypt"})
        self.assertIn("/llima-safetensors/_runtime-fixtures/*", statements[0]["Resource"])
        preparation = workflow.split("      - name: Prepare full LFM audio models", 1)[1].split("      - name:", 1)[0]
        self.assertIn("--s3-bucket", preparation)
        self.assertNotIn("--base-url", preparation)

    def test_each_reviewed_model_is_required_in_both_ctest_manifests(self):
        models = json.loads((ROOT / "tests/runtime/lfm_audio_models.json").read_text())["models"]
        self.assertTrue(models)
        for name in ("CMakeLists.txt", "CTestTestfile.cmake"):
            text = (ROOT / "tests/runtime" / name).read_text()
            for model in models:
                test = "runtime.lfm_audio." + model["model"]
                self.assertIn(test, text)
                properties = re.search(r"set_tests_properties\(\s*" + re.escape(test) + r"\s+PROPERTIES([^)]*)\)", text)
                self.assertIsNotNone(properties)
                self.assertIn("devkit", properties[1])
                self.assertIn("RESOURCE_LOCK mla", properties[1])
                self.assertNotIn("SKIP_RETURN_CODE", properties[1])
        workflow = (ROOT / ".github/workflows/vulcan-ci.yml").read_text()
        self.assertIn("- cache-lfm-audio-fixtures", workflow.split("  test-devkit:", 1)[1])
        self.assertIn("Prepare full LFM audio models", workflow)
        self.assertIn("--output-junit", workflow)


if __name__ == "__main__":
    unittest.main()
