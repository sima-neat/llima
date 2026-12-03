import os
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.premerge
BASH_MAJOR = int(
    re.search(
        r"version (\d+)",
        subprocess.run(
            ["bash", "--version"], check=True, capture_output=True, text=True
        ).stdout,
    ).group(1)
)
requires_associative_arrays = pytest.mark.skipif(
    BASH_MAJOR < 4, reason="installer requires Bash 4 associative arrays"
)
# The bundled Runner and the package it pins exactly, as build.sh stages them.
RUNNER_PACKAGES = {
    "simaai-runner": ("0.7.0+local.1", "libc6, simaai-kernels-dev (= 0.7.0+local.2), simaai-heap, tvm"),
    "simaai-kernels-dev": ("0.7.0+local.2", ""),
}
CORE_DEPENDS = "simaai-runner (= 0.7.0+local.1), simaai-heap (>= 3.0~)"


def build_deb(
    directory: Path,
    package: str,
    version: str,
    *,
    provides: str = "",
    replaces: str = "",
    conflicts: str = "",
    depends: str = "",
) -> Path:
    package_root = directory / f"{package}-root"
    control_dir = package_root / "DEBIAN"
    control_dir.mkdir(parents=True)
    fields = [
        f"Package: {package}",
        f"Version: {version}",
        "Architecture: arm64",
        "Maintainer: test <test@example.com>",
        f"Description: test package {package}",
    ]
    for name, value in (
        ("Depends", depends),
        ("Provides", provides),
        ("Replaces", replaces),
        ("Conflicts", conflicts),
    ):
        if value:
            fields.append(f"{name}: {value}")
    (control_dir / "control").write_text("\n".join(fields) + "\n")
    deb = directory / f"{package}_{version}_arm64.deb"
    subprocess.run(
        ["dpkg-deb", "--build", str(package_root), str(deb)],
        check=True,
        capture_output=True,
        text=True,
    )
    return deb


def write_command(path: Path, body: str) -> None:
    path.write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + body)
    path.chmod(0o755)


def run_installer(
    tmp_path: Path,
    *removed_packages: str,
    extra_package: str = "",
    additional_removal: str = "",
    runner_packages: dict[str, tuple[str, str]] = RUNNER_PACKAGES,
    installed: tuple[tuple[str, str, str, str], ...] = (),
    runtime_only: bool = False,
) -> subprocess.CompletedProcess:
    bundle = tmp_path / "bundle"
    commands = tmp_path / "commands"
    bundle.mkdir()
    commands.mkdir()

    debs = [
        build_deb(bundle, package, "0.4.0", depends=CORE_DEPENDS if package == "sima-lmm-core" else "")
        for package in ("sima-lmm-core", "sima-lmm-cli", "sima-lmm-dev")
    ]
    debs += [
        build_deb(bundle, package, version, depends=depends)
        for package, (version, depends) in runner_packages.items()
    ]
    if extra_package:
        debs.append(build_deb(bundle, extra_package, "0.4.0"))
    (bundle / "llima-install-manifest.txt").write_text(
        "".join(f"{deb.name}\n" for deb in debs)
    )

    write_command(
        commands / "apt-get",
        """
if [[ " $* " == *" --simulate "* ]]; then
  touch "$TEST_APT_SIMULATED"
  cat "$TEST_APT_PLAN"
else
  printf '%s\\n' "$@" > "$TEST_APT_ARGS"
  for option in "$@"; do
    if [[ "$option" == DPkg::Pre-Install-Pkgs::* ]]; then
      bash -c "${option#*=}" < "$TEST_APT_ACTIONS"
    fi
  done
fi
""",
    )
    write_command(
        commands / "dpkg-query",
        """
package="${!#}"
if [[ "${package}" == -f=* ]]; then
  cat "$TEST_INSTALLED"
  exit 0
fi
version="$(awk -v package="${package}" '$1 == package {print $2}' "$TEST_VERSIONS")"
[[ -n "${version}" ]] || exit 1
echo "${version}"
""",
    )
    write_command(
        commands / "sudo",
        """
if [[ "${1:-}" == "-n" ]]; then
  exit 0
fi
exec "$@"
""",
    )
    write_command(commands / "llima", "exit 0\n")
    installer = bundle / "install_llima.sh"
    installer.write_bytes((ROOT / "tools/install_llima.sh").read_bytes())
    installer.chmod(0o755)
    plan = tmp_path / "apt-plan"
    plan.write_text("".join(f"Remv {package} [3.0.0]\n" for package in removed_packages))
    actions = tmp_path / "apt-actions"
    actual_removals = list(removed_packages)
    if additional_removal:
        actual_removals.append(additional_removal)
    actions.write_text(
        "VERSION 2\n\n"
        + "".join(f"{package.split(':')[0]} 3.0.0 > - **REMOVE**\n" for package in actual_removals)
    )
    env = os.environ.copy()
    env["TEST_APT_ACTIONS"] = str(actions)
    env["TEST_APT_PLAN"] = str(plan)
    env["TEST_APT_ARGS"] = str(tmp_path / "apt-args")
    versions = tmp_path / "installed-versions"
    versions.write_text(
        "".join(f"{package} 0.4.0\n" for package in ("sima-lmm-core", "sima-lmm-cli", "sima-lmm-dev"))
        + "".join(f"{package} {version}\n" for package, (version, _) in runner_packages.items())
    )
    env["TEST_VERSIONS"] = str(versions)
    database = tmp_path / "installed-packages"
    database.write_text("".join("\t".join(row) + "\n" for row in installed))
    env["TEST_INSTALLED"] = str(database)
    env["TEST_APT_SIMULATED"] = str(tmp_path / "apt-simulated")
    env["PATH"] = f"{commands}:{env['PATH']}"
    env["LLIMA_INSTALLER_SKIP_PLATFORM_CHECK"] = "ON"
    env["LLIMA_INSTALLER_RUNTIME_ONLY"] = "ON" if runtime_only else "OFF"
    return subprocess.run(
        [str(installer)],
        cwd=bundle,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )


@requires_associative_arrays
def test_installer_accepts_the_llima_packages_with_their_runner(tmp_path: Path) -> None:
    result = run_installer(tmp_path)

    assert result.returncode == 0, result.stdout + result.stderr
    apt_args = (tmp_path / "apt-args").read_text().splitlines()
    assert "--no-remove" in apt_args
    assert any(arg.endswith("simaai-runner_0.7.0+local.1_arm64.deb") for arg in apt_args)
    assert "Validated 5 Debian package(s)" in result.stdout
    assert "simaai-runner 0.7.0+local.1" in result.stdout
    assert "LLiMa 0.4.0 installed successfully" in result.stdout
    assert any(arg.endswith("sima-lmm-dev_0.4.0_arm64.deb") for arg in apt_args)


@requires_associative_arrays
@pytest.mark.parametrize(
    ("runner_packages", "message"),
    [
        (
            {"simaai-kernels-dev": RUNNER_PACKAGES["simaai-kernels-dev"]},
            "Install bundle is missing simaai-runner",
        ),
        (
            {"simaai-runner": RUNNER_PACKAGES["simaai-runner"]},
            "it needs simaai-kernels-dev (= 0.7.0+local.2), but contains no such package",
        ),
        (
            {**RUNNER_PACKAGES, "simaai-runner": ("0.7.0+local.9", RUNNER_PACKAGES["simaai-runner"][1])},
            "it needs simaai-runner (= 0.7.0+local.1), but contains 0.7.0+local.9",
        ),
        (
            {**RUNNER_PACKAGES, "simaai-kernels-firmware": ("0.7.0+local.3", "")},
            "Install bundle contains unexpected package simaai-kernels-firmware",
        ),
    ],
)
def test_installer_rejects_an_incomplete_runner_bundle(
    tmp_path: Path, runner_packages: dict[str, tuple[str, str]], message: str
) -> None:
    result = run_installer(tmp_path, runner_packages=runner_packages)

    assert result.returncode != 0
    assert message in result.stderr
    assert not (tmp_path / "apt-args").exists()


@requires_associative_arrays
@pytest.mark.parametrize(
    ("installed", "message"),
    [
        (
            ("installed", "example-vision-app", "1.0", "libc6, simaai-runner (= 0.7.0+local.8)"),
            "example-vision-app 1.0 requires simaai-runner (= 0.7.0+local.8); "
            "this bundle contains simaai-runner 0.7.0+local.1",
        ),
        (
            ("installed", "example-kernel-tool", "2.0", "simaai-kernels-dev (= 0.7.0+local.7), tvm"),
            "example-kernel-tool 2.0 requires simaai-kernels-dev (= 0.7.0+local.7); "
            "this bundle contains simaai-kernels-dev 0.7.0+local.2",
        ),
    ],
)
def test_installer_refuses_installed_packages_pinning_another_runner(
    tmp_path: Path, installed: tuple[str, str, str, str], message: str
) -> None:
    result = run_installer(tmp_path, installed=(installed,))

    assert result.returncode != 0
    assert message in result.stderr
    assert "sima-cli neat install core" in result.stderr
    assert not (tmp_path / "apt-simulated").exists()
    assert not (tmp_path / "apt-args").exists()


# Core's NEAT cohort as released: Scheduler and Runtime pin their Runner build exactly,
# and the client test package and Core pin that Scheduler.
NEAT_COHORT = (
    ("installed", "simaai-runner", "0.6.2+local.1", "simaai-kernels-dev (= 0.6.2+local.2), tvm"),
    ("installed", "simaai-kernels-dev", "0.6.2+local.2", ""),
    ("installed", "simaai-scheduler", "0.6.2+local.3",
     "simaai-kernels-dev (= 0.6.2+local.2), neat-codecs (= 0.6.2+git.4), simaai-runner (= 0.6.2+local.1)"),
    ("installed", "simaai-scheduler-client-test-dev", "0.6.2+local.3", "simaai-scheduler (= 0.6.2+local.3)"),
    ("installed", "simaai-runtime", "0.6.2+local.5",
     "simaai-runner (= 0.6.2+local.1), simaai-scheduler (= 0.6.2+local.3)"),
    ("installed", "neat-codecs", "0.6.2+git.4", "libc6"),
    ("installed", "sima-neat", "0.6.2+main.6", "simaai-scheduler (= 0.6.2+local.3), sima-lmm-core"),
    ("installed", "sima-neat-dev", "0.6.2+main.6", "simaai-scheduler (= 0.6.2+local.3), sima-neat (= 0.6.2+main.6)"),
)
NEAT_REMOVALS = ("sima-neat-dev", "sima-neat", "simaai-runtime", "simaai-scheduler-client-test-dev", "simaai-scheduler")


@requires_associative_arrays
def test_installer_removes_the_neat_cohort_pinning_another_runner(tmp_path: Path) -> None:
    result = run_installer(tmp_path, *NEAT_REMOVALS, installed=NEAT_COHORT)

    assert result.returncode == 0, result.stdout + result.stderr
    assert f"APT plans to remove Core packages: {' '.join(NEAT_REMOVALS)}." in result.stdout
    for package in NEAT_REMOVALS:
        assert f"[install_llima] Removing {package} 3.0.0" in result.stdout
    # The loss and the restore command are stated before APT runs and again at the end.
    notice = "NEAT vision pipelines and the NEAT Python and C++ API are unavailable"
    restore = "Restore NEAT with 'sima-cli neat install core'"
    assert result.stdout.count(notice) == 2 and result.stdout.count(restore) == 2
    assert result.stdout.index(notice) < result.stdout.index("Installing LLiMa packages.")
    assert result.stdout.rindex(restore) > result.stdout.index("Removed Core packages:")
    assert "--no-remove" not in (tmp_path / "apt-args").read_text().splitlines()


@requires_associative_arrays
def test_installer_accepts_installed_packages_pinning_the_bundled_runner(tmp_path: Path) -> None:
    result = run_installer(
        tmp_path,
        installed=(
            ("installed", "simaai-scheduler", "0.7.0+local.5", "simaai-runner (= 0.7.0+local.1)"),
            ("installed", "simaai-runner", "0.6.0", "simaai-kernels-dev (= 0.6.0)"),
            ("installed", "sima-lmm-core", "0.3.0", "simaai-runner (= 0.6.0)"),
            ("installed", "sima-neat", "3.0.0", "simaai-runner (= 0.6.0)"),
            ("config-files", "simaai-codecs", "0.6.0", "simaai-runner (= 0.6.0)"),
        ),
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "LLiMa 0.4.0 installed successfully" in result.stdout


@requires_associative_arrays
def test_runtime_only_installer_passes_only_core_and_cli_to_apt(tmp_path: Path) -> None:
    result = run_installer(tmp_path, runtime_only=True)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Validated 5 Debian package(s)" in result.stdout
    apt_arguments = (tmp_path / "apt-args").read_text()
    assert "sima-lmm-core_0.4.0_arm64.deb" in apt_arguments
    assert "sima-lmm-cli_0.4.0_arm64.deb" in apt_arguments
    assert "simaai-runner_0.7.0+local.1_arm64.deb" in apt_arguments
    assert "simaai-kernels-dev_0.7.0+local.2_arm64.deb" in apt_arguments
    assert "sima-lmm-dev_0.4.0_arm64.deb" not in apt_arguments


@requires_associative_arrays
@pytest.mark.parametrize("packages", [("sima-neat",), ("sima-neat:arm64", "sima-neat-dev")])
def test_installer_allows_core_removal(tmp_path: Path, packages: tuple[str, ...]) -> None:
    result = run_installer(tmp_path, *packages)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "LLiMa 0.4.0 installed successfully" in result.stdout
    names = [package.split(":")[0] for package in packages]
    plan = f"APT plans to remove Core packages: {' '.join(names)}."
    assert result.stdout.index(plan) < result.stdout.index("Installing LLiMa packages.")
    removed = " ".join(f"{name} 3.0.0" for name in names)
    assert f"Removed Core packages: {removed}." in result.stdout
    assert "Restore NEAT with 'sima-cli neat install core'" in result.stdout
    assert "--no-remove" not in (tmp_path / "apt-args").read_text().splitlines()


@requires_associative_arrays
@pytest.mark.parametrize(
    "packages", [("simaai-common",), ("sima-neat", "simaai-common"), ("simaai-scheduler", "neat-codecs")]
)
def test_installer_rejects_removing_unrelated_platform_package(
    tmp_path: Path, packages: tuple[str, ...]
) -> None:
    result = run_installer(tmp_path, *packages)

    assert result.returncode != 0
    assert not (tmp_path / "apt-args").exists()
    assert f"Refusing to install because APT would remove {packages[-1]}" in result.stderr


@requires_associative_arrays
@pytest.mark.parametrize(("planned", "unplanned"), [("sima-neat", "simaai-common"), ("simaai-scheduler", "neat-codecs")])
def test_installer_rejects_unplanned_removal_before_dpkg(tmp_path: Path, planned: str, unplanned: str) -> None:
    result = run_installer(tmp_path, planned, additional_removal=unplanned)

    assert result.returncode != 0
    assert f"Refusing to remove {unplanned}" in result.stderr
    assert "LLiMa 0.4.0 installed successfully" not in result.stdout


@requires_associative_arrays
def test_installer_rejects_non_llima_packages(tmp_path: Path) -> None:
    result = run_installer(tmp_path, extra_package="neat-runtime")

    assert result.returncode != 0
    assert "Install bundle contains unexpected package neat-runtime" in result.stderr
