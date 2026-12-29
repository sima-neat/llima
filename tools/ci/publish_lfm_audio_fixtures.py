"""Bootstrap reviewed native model fixtures into the approved Vulcan cache."""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests/runtime"))
from prepare_lfm_audio_models import cache_key, load_index, read_manifest


class SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, new_url):
        redirected = super().redirect_request(request, fp, code, message, headers, new_url)
        if urllib.parse.urlsplit(new_url).hostname != "api.github.com":
            redirected.remove_header("Authorization")
        return redirected


def asset(asset_id):
    repository = os.environ["GITHUB_REPOSITORY"]
    request = urllib.request.Request(
        f"https://api.github.com/repos/{repository}/releases/assets/{int(asset_id)}",
        headers={"Authorization": "Bearer " + os.environ["GH_TOKEN"],
                 "Accept": "application/octet-stream", "X-GitHub-Api-Version": "2022-11-28"})
    return urllib.request.build_opener(SafeRedirect()).open(request, timeout=300)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=Path("tests/runtime/lfm_audio_models.json"))
    args = parser.parse_args()
    bucket = os.environ["ARTIFACT_BUCKET"]
    kms = os.environ["ARTIFACT_KMS_KEY_ID"]
    for spec in load_index(args.index):
        prefix = f"s3://{bucket}/{cache_key(spec)}/"
        existing = subprocess.run(["aws", "s3", "cp", prefix + "manifest.json", "-"], capture_output=True)
        if existing.returncode == 0:
            read_manifest(existing.stdout, spec)
            print(f'Already cached: {spec["model"]}', flush=True)
            continue
        with asset(spec["manifest_asset_id"]) as response:
            data = response.read(1_000_001)
        manifest = read_manifest(data, spec)
        with tempfile.TemporaryDirectory(prefix="lfm-fixture-") as temporary:
            for part in manifest["chunks"]:
                path = Path(temporary) / part["file"]
                size, checksum = 0, hashlib.sha256()
                with asset(part["asset_id"]) as response, path.open("wb") as output:
                    while block := response.read(1024 * 1024):
                        size += len(block)
                        if size > part["size"]:
                            raise ValueError("Oversized bootstrap asset")
                        checksum.update(block)
                        output.write(block)
                if size != part["size"] or checksum.hexdigest() != part["sha256"]:
                    raise ValueError(f'Bootstrap asset mismatch: {part["file"]}')
                subprocess.run(["aws", "s3", "cp", str(path), prefix + part["file"],
                                "--sse", "aws:kms", "--sse-kms-key-id", kms, "--only-show-errors"], check=True)
                path.unlink()
            path = Path(temporary) / "manifest.json"
            path.write_bytes(data)
            subprocess.run(["aws", "s3", "cp", str(path), prefix + "manifest.json",
                            "--content-type", "application/json", "--sse", "aws:kms",
                            "--sse-kms-key-id", kms, "--only-show-errors"], check=True)
        print(f'Published immutable fixture: {spec["model"]}', flush=True)


if __name__ == "__main__":
    main()
