"""Prepare pinned native LFM fixtures before CTest; no compiler packages required."""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile

DEFAULT_ROOT = "/media/nvme/llima/lfm-audio"
INDEX = Path(__file__).with_name("lfm_audio_models.json")


def load_index(path=INDEX):
    index = json.loads(path.read_text())
    if index["schema_version"] != 1 or not index["models"]:
        raise ValueError("A nonempty version-1 fixture index is required")
    seen = set()
    for spec in index["models"]:
        name = spec["model"]
        if name not in ("lfm25", "lfm3") or name in seen:
            raise ValueError("Unknown or duplicate audio fixture")
        seen.add(name)
        if (not re.fullmatch(r"[0-9a-f]{64}", spec["manifest_sha256"])
                or not re.fullmatch(r"[0-9a-f]{40}", spec["revision"])
                or not isinstance(spec["manifest_asset_id"], int) or spec["manifest_asset_id"] <= 0):
            raise ValueError("An immutable manifest and checkpoint pin are required")
    return index["models"]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def relative(name):
    path = PurePosixPath(name)
    if not name or path.is_absolute() or ".." in path.parts or str(path) != name:
        raise ValueError(f"Unsafe fixture path: {name!r}")
    return path


def read_manifest(data, spec):
    if hashlib.sha256(data).hexdigest() != spec["manifest_sha256"]:
        raise ValueError("Fixture manifest digest mismatch")
    manifest = json.loads(data)
    for key in ("model", "checkpoint", "revision", "precision", "elf_count", "options"):
        if manifest[key] != spec[key]:
            raise ValueError(f"Fixture contract mismatch: {key}")
    if manifest["schema_version"] != 1 or not manifest["chunks"] or not manifest["files"]:
        raise ValueError("Invalid fixture inventory")
    for name in manifest["files"]:
        relative(name)
    names = [item["file"] for item in manifest["chunks"]]
    if len(set(names)) != len(names) or any(len(relative(name).parts) != 1 for name in names):
        raise ValueError("Invalid archive part names")
    return manifest


def verify_tree(root, manifest):
    actual = set()
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"Fixture symlink: {path}")
        if path.is_file():
            actual.add(path.relative_to(root).as_posix())
    if actual != set(manifest["files"]):
        raise ValueError("Fixture file inventory mismatch")
    for name, entry in manifest["files"].items():
        path = root / relative(name)
        if path.stat().st_size != entry["size"] or digest(path) != entry["sha256"]:
            raise ValueError(f"Fixture file mismatch: {name}")
    config = json.loads((root / "model/audio_runtime.json").read_text())
    if (config["precision"] != manifest["precision"] or config["options"] != manifest["options"]
            or len(config["units"]) != manifest["elf_count"]
            or len(list((root / "model").rglob("*.elf"))) != manifest["elf_count"]):
        raise ValueError("Compiled model contract mismatch")
    pcm = manifest["input"]
    if (root / relative(pcm["file"])).stat().st_size != pcm["samples"] * 4:
        raise ValueError("PCM size mismatch")
    if manifest["files"][pcm["file"]]["sha256"] != pcm["sha256"]:
        raise ValueError("PCM provenance mismatch")


def extract(archive, destination, manifest):
    with tarfile.open(archive, "r:gz") as source:
        seen = set()
        for member in source:
            name = str(relative(member.name))
            if (not member.isfile() or name in seen or name not in manifest["files"]
                    or member.size != manifest["files"][name]["size"]):
                raise ValueError(f"Unexpected archive member: {name}")
            seen.add(name)
            path = destination / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with source.extractfile(member) as stream, path.open("xb") as target:
                shutil.copyfileobj(stream, target)
        if seen != set(manifest["files"]):
            raise ValueError("Incomplete fixture archive")
    verify_tree(destination, manifest)


def cache_key(spec):
    return f'llima-safetensors/_runtime-fixtures/{spec["model"]}/{spec["manifest_sha256"]}'


def prepared(root, spec):
    target = root / spec["model"] / spec["manifest_sha256"]
    manifest = read_manifest((target / "manifest.json").read_bytes(), spec)
    verify_tree(target / "payload", manifest)
    return target / "payload", manifest


def open_cache(bucket, key):
    import boto3
    return boto3.client("s3").get_object(Bucket=bucket, Key=key)["Body"]


def prepare(root, spec, bucket):
    if not re.fullmatch(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]", bucket):
        raise ValueError("A valid private model-cache bucket is required")
    target = root / spec["model"] / spec["manifest_sha256"]
    if target.exists():
        payload, _ = prepared(root, spec)
        print(f'Verified {spec["model"]}: {spec["elf_count"]} ELF units at {payload}', flush=True)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    prefix = cache_key(spec)
    with open_cache(bucket, prefix + "/manifest.json") as response:
        data = response.read(1_000_001)
    if len(data) > 1_000_000:
        raise ValueError("Fixture manifest is too large")
    manifest = read_manifest(data, spec)
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=target.parent) as temporary:
        work = Path(temporary)
        archive = work / "fixture.tar.gz"
        with archive.open("wb") as output:
            for part in manifest["chunks"]:
                size, checksum = 0, hashlib.sha256()
                with open_cache(bucket, prefix + "/" + part["file"]) as response:
                    while block := response.read(1024 * 1024):
                        size += len(block)
                        if size > part["size"]:
                            raise ValueError("Oversized fixture part")
                        checksum.update(block)
                        output.write(block)
                if size != part["size"] or checksum.hexdigest() != part["sha256"]:
                    raise ValueError(f'Fixture part mismatch: {part["file"]}')
        stage = work / "stage"
        (stage / "payload").mkdir(parents=True)
        extract(archive, stage / "payload", manifest)
        (stage / "manifest.json").write_bytes(data)
        stage.rename(target)
    print(f'Prepared {spec["model"]}: {spec["elf_count"]} ELF units', flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s3-bucket", required=True)
    parser.add_argument("--index", type=Path, default=INDEX)
    parser.add_argument("--root", type=Path, default=Path(os.environ.get("SIMA_TEST_LLIMA_LFM_AUDIO_ROOT", DEFAULT_ROOT)))
    args = parser.parse_args()
    for fixture in load_index(args.index):
        prepare(args.root, fixture, args.s3_bucket)
