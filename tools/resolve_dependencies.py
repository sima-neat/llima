#!/usr/bin/env python3
"""Resolve the Runner packages that LLiMa builds against and bundles.

deps/manifest.json selects Runner with the snap policy: the latest published
Runner artifact on LLiMa's branch, else on the fallback branch (a pull
request's base, else develop), so a PR into a prep line never builds against
another platform line's Runner. A local folder of
Runner Debian packages replaces the published artifact. The output folder
receives the bundled packages under debs/ and resolved-dependencies.lock.json.
A published selection already in the output folder is reused while its files
match the lock; remove the folder to resolve again.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
# Artifact service host per environment, as sima-cli and Core's published_artifact.py map them.
ENVIRONMENT_HOSTS = {"dev": "artifacts.neat.paconsultings.com",
                     "staging": "artifacts.stg.neat.sima.ai",
                     "production": "artifacts.neat.sima.ai"}
ENVIRONMENT_ALIASES = {"prd": "production", "prod": "production", "stg": "staging"}
MAX_ARTIFACT_BYTES = 1024**3
LOCK = "resolved-dependencies.lock.json"
RESOURCES = ("runner-package.tar.gz", "runner-dependencies.tar.gz")
RUNNER = "simaai-runner"
# sima-cli reports a branch without a published artifact this way.
UNPUBLISHED = re.compile(r"latest[.]tag failed: (?:403|404)\b")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def valid_branch(branch):
    """Accept a literal Git branch name, as Scheduler's resolver does."""
    if (not branch or branch == "HEAD" or branch.startswith("-") or branch.endswith(".")
            or ".." in branch or "@{" in branch
            or any(ord(char) <= 32 or ord(char) == 127 or char in "~^:?*[\\" for char in branch)):
        return False
    return all(part and not part.startswith(".") and not part.endswith(".lock")
               for part in branch.split("/"))


def check_policy(manifest):
    if manifest.get("runner") != {"policy": "snap"}:
        raise ValueError('deps/manifest.json must declare "runner": {"policy": "snap"}')


def resolve_spec(cli, branch, environment):
    """Ask sima-cli which publication runner@<branch>:latest names; never installs."""
    result = subprocess.run(
        [cli, "neat", "download", "--env", environment, f"runner@{branch}:latest", "--json"],
        check=True, capture_output=True, text=True,
        env={**os.environ, "SIMA_CLI_CHECK_FOR_UPDATE": "0"},
    )
    return json.loads(result.stdout[result.stdout.index("{"):])


def fetch(url, environment):
    host = ENVIRONMENT_HOSTS[environment]
    parts = urlparse(url)
    if parts.scheme != "https" or parts.hostname != host:
        raise ValueError(f"Runner artifact URL is outside https://{host}/: {url}")
    with urllib.request.urlopen(url, timeout=300) as response:
        # urllib follows redirects; accept only a final URL on the same host.
        final = urlparse(response.geturl())
        if final.scheme != "https" or final.hostname != host:
            raise ValueError(f"Runner artifact {url} redirected outside https://{host}/")
        data = response.read(MAX_ARTIFACT_BYTES + 1)
    if len(data) > MAX_ARTIFACT_BYTES:
        raise ValueError(f"Runner artifact {url} exceeds {MAX_ARTIFACT_BYTES} bytes")
    return data


def select(cli, branch, environment, fallback_branch="develop"):
    branches = [branch] if branch == fallback_branch else [branch, fallback_branch]
    for candidate in branches:
        try:
            return candidate, resolve_spec(cli, candidate, environment)
        except subprocess.CalledProcessError as error:
            if candidate == branches[-1] or not UNPUBLISHED.search(error.stderr or ""):
                sys.stderr.write(error.stderr or "")
                raise
            print(f"[runner] No Runner artifact is published for {candidate}; using {branches[-1]}.",
                  file=sys.stderr)


def download(cli, branch, environment, directory, fallback_branch="develop"):
    """Download the selected publication's package archives and verify their checksums."""
    selected, spec = select(cli, branch, environment, fallback_branch)
    short = str(spec.get("resolved_spec", ""))
    if (spec.get("repository") != "runner" or spec.get("ref") != selected
            or not re.fullmatch(r"[0-9a-f]{12,40}", short)):
        raise ValueError(f"sima-cli resolved a different Runner artifact: {spec}")
    base = spec["metadata_url"].rsplit("/", 1)[0] + "/"
    publication_bytes = fetch(base + "manifest.json", environment)
    publication = json.loads(publication_bytes)
    commit = str(publication.get("commit", ""))
    if (publication.get("repository") != "sima-neat/runner" or publication.get("branch") != selected
            or not re.fullmatch(r"[0-9a-f]{40}", commit) or not commit.startswith(short)):
        raise ValueError("Runner publication identity differs from the selected artifact")
    published = {Path(entry["path"]).name: entry["sha256"] for entry in publication["artifacts"]}
    metadata = fetch(base + "metadata.json", environment)
    if sha256(metadata) != published.get("metadata.json"):
        raise ValueError("Runner metadata.json differs from its publication")
    checksums = json.loads(metadata).get("resources-checksum", {})
    for name in RESOURCES:
        expected = checksums.get(name)
        if not expected or expected != published.get(name):
            raise ValueError(f"Runner publication does not list {name} with a checksum")
        data = fetch(base + name, environment)
        if sha256(data) != expected:
            raise ValueError(f"{name} checksum mismatch: expected {expected}, got {sha256(data)}")
        (directory / name).write_bytes(data)
    return {
        "selector": f"runner@{selected}:{short}",
        "requested": f"runner@{branch}:latest",
        "environment": environment,
        "commit": commit,
        "publication_sha256": sha256(publication_bytes),
    }


def unpack(archive, directory):
    with tarfile.open(archive) as tar:
        for member in tar:
            if not member.isfile() or "/" in member.name or member.name.startswith("."):
                raise ValueError(f"Unexpected member {member.name} in {archive.name}")
            if member.name.endswith(".deb"):
                with tar.extractfile(member) as source, (directory / member.name).open("xb") as target:
                    shutil.copyfileobj(source, target)


def deb_fields(path):
    output = subprocess.check_output(
        ["dpkg-deb", "-f", str(path), "Package", "Version", "Depends"], text=True)
    return dict(line.split(": ", 1) for line in output.splitlines() if ": " in line)


def bundle(debs, output):
    """Copy simaai-runner and the packages it pins exactly; other packages stay out."""
    found = {}
    for deb in debs:
        fields = deb_fields(deb)
        if fields["Package"] in found:
            raise ValueError(f"More than one {fields['Package']} package")
        found[fields["Package"]] = (deb, fields)
    if RUNNER not in found:
        raise ValueError(f"No {RUNNER} package among {sorted(path.name for path in debs)}")
    pins = dict(re.findall(r"([a-z0-9][a-z0-9+.-]*) \(= ([^)\s]+)\)",
                           found[RUNNER][1].get("Depends", "")))
    (output / "debs").mkdir()
    packages = {}
    for name in [RUNNER, *sorted(pins)]:
        if name not in found or (name in pins and found[name][1]["Version"] != pins[name]):
            raise ValueError(f"{RUNNER} requires {name} (= {pins[name]}), which is not provided")
        deb, fields = found[name]
        target = output / "debs" / f"{name}.deb"
        shutil.copyfile(deb, target)
        packages[name] = {"file": target.name, "version": fields["Version"],
                          "sha256": sha256(target.read_bytes())}
    return packages


def reusable(output, requested, environment):
    """True when output holds this request's selection from this environment, matching its lock."""
    try:
        lock = json.loads((output / LOCK).read_text(encoding="utf-8"))
        if (lock["runner"]["requested"] != requested or lock["runner"]["environment"] != environment
                or RUNNER not in lock["packages"]):
            return False
        return all(sha256((output / "debs" / item["file"]).read_bytes()) == item["sha256"]
                   for item in lock["packages"].values())
    except (OSError, ValueError, KeyError, TypeError):
        return False


def prepare_output(output):
    if output.exists():
        if not {path.name for path in output.iterdir()} <= {LOCK, "debs"}:
            raise ValueError(f"{output} holds other files; choose an empty or new folder")
        shutil.rmtree(output)
    output.mkdir(parents=True)


def resolve(args):
    check_policy(json.loads((ROOT / "deps/manifest.json").read_text(encoding="utf-8")))
    if not valid_branch(args.branch):
        raise ValueError(f"Invalid branch name: {args.branch!r}")
    if not valid_branch(args.fallback_branch):
        raise ValueError(f"Invalid fallback branch name: {args.fallback_branch!r}")
    args.env = ENVIRONMENT_ALIASES.get(args.env, args.env)
    if args.env not in ENVIRONMENT_HOSTS:
        raise ValueError(f"Unknown artifact environment {args.env!r}; use one of {sorted(ENVIRONMENT_HOSTS)}")
    output = args.output.resolve()
    requested = f"runner@{args.branch}:latest"
    if not args.runner_dir and reusable(output, requested, args.env):
        lock = json.loads((output / LOCK).read_text(encoding="utf-8"))
        print(f"[runner] Reusing {lock['runner']['selector']}: {RUNNER} "
              f"{lock['packages'][RUNNER]['version']}")
        return
    prepare_output(output)
    if args.runner_dir:
        source = args.runner_dir.resolve()
        identity = {"selector": "local", "path": str(source)}
        packages = bundle(sorted(source.glob("*.deb")), output)
    else:
        with tempfile.TemporaryDirectory(prefix="llima-runner-") as temporary:
            directory = Path(temporary)
            identity = download(args.cli, args.branch, args.env, directory, args.fallback_branch)
            for name in RESOURCES:
                unpack(directory / name, directory)
            packages = bundle(sorted(directory.glob("*.deb")), output)
    lock = {"schema_version": 1, "runner": identity, "packages": packages}
    (output / LOCK).write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    print(f"[runner] {identity['selector']}: {RUNNER} {packages[RUNNER]['version']}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branch", default="develop", help="LLiMa branch whose Runner artifact is preferred")
    parser.add_argument("--fallback-branch", default="develop",
                        help="Branch whose Runner artifact is used when --branch has none (a PR base)")
    parser.add_argument("--output", type=Path, required=True, help="Folder for the packages and lock")
    parser.add_argument("--runner-dir", type=Path, help="Folder of Runner Debian packages to use instead")
    parser.add_argument("--cli", default="sima-cli")
    parser.add_argument("--env", default=os.environ.get("NEAT_VULCAN_ENV") or "production",
                        help="Artifact service environment (env: NEAT_VULCAN_ENV)")
    try:
        resolve(parser.parse_args(argv))
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(f"ERROR: {error}")
    except (KeyError, TypeError, AttributeError) as error:
        sys.exit(f"ERROR: The Runner publication or package metadata is incomplete: {error!r}")


if __name__ == "__main__":
    main()
