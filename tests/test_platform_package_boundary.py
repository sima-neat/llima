"""Tests for LLiMa's direct platform runtime dependency boundary."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


class PlatformPackageBoundaryTest(unittest.TestCase):
    def test_cpack_scratch_stays_outside_published_dist(self):
        source = read('build.sh')
        block = source[source.index('CPACK_OUTPUT_DIR='):source.index('echo "[build] Generated packages:')]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'dist/_CPack_Packages/stale').mkdir(parents=True)
            (root / 'dist/_CPack_Packages/stale/empty.py').touch()
            (root / 'build').mkdir()
            (root / 'bin').mkdir()
            cpack = root / 'bin/cpack'
            cpack.write_text('#!/bin/bash\nset -eu\n'
                'for argument in "$@"; do\n'
                '  case "$argument" in CPACK_PACKAGE_DIRECTORY=*) output="${argument#*=}";; esac\n'
                'done\n'
                'mkdir -p "$output/_CPack_Packages/staging"\n'
                ': > "$output/_CPack_Packages/staging/empty.py"\n'
                'for component in core dev cli; do printf "fixture package" > "$output/sima-lmm-0.6.0-Linux-$component.deb"; done\n')
            cpack.chmod(0o755)
            script = 'set -euo pipefail\nCOMPONENTS=()\n' + block
            result = subprocess.run(['bash', '-c', script], text=True, capture_output=True,
                env={**os.environ, 'ROOT_DIR': str(root), 'BUILD_DIR': str(root / 'build'),
                     'PATH': str(root / 'bin') + ':' + os.environ['PATH']})
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(sorted(p.name for p in (root / 'dist').iterdir()),
                ['sima-lmm-0.6.0-Linux-cli.deb', 'sima-lmm-0.6.0-Linux-core.deb', 'sima-lmm-0.6.0-Linux-dev.deb'])
            self.assertTrue((root / 'build/packages/_CPack_Packages/staging/empty.py').is_file())

    def test_runtime_uses_platform_libraries_without_neat_internals(self) -> None:
        cmake = read("CMakeLists.txt")
        build = read("build.sh")
        installer = read("tools/install_llima.sh")
        manifest = json.loads(read("deps/manifest.json"))

        self.assertNotIn("find_package(NeatInternals", cmake)
        self.assertNotIn("NeatInternals::", cmake)
        self.assertIn("find_package(SimaRunner CONFIG REQUIRED COMPONENTS mla)", cmake)
        self.assertIn("SimaRunner::mla", cmake)
        self.assertIn("simaai-runner (= ${SIMA_LMM_RUNNER_PACKAGE_VERSION}), ", cmake)
        self.assertNotIn("MLArt", cmake)
        self.assertNotIn("simaai-mlart-modalix", cmake)
        self.assertIn("simaai-heap (>= 3.0~), ", cmake)
        self.assertIn('-DSIMA_LMM_RUNNER_PACKAGE_VERSION="$RUNNER_PACKAGE_VERSION"', build)
        self.assertNotIn("NEAT_INTERNALS", build)
        self.assertNotIn("neat-runtime", installer)
        self.assertNotIn("neat-gst-plugins", installer)
        self.assertNotIn("neat-ev74-firmware", installer)
        self.assertNotIn("internals", manifest)

    def test_build_checks_direct_platform_development_files(self) -> None:
        build = read("build.sh")

        # Runner is extracted into the build directory, never into the shared SDK sysroot.
        self.assertIn('dpkg-deb -x "${BUILD_DIR}/runner/debs/simaai-runner.deb" "${RUNNER_ROOT}"', build)
        self.assertIn('RUNNER_CMAKE_DIR="${RUNNER_ROOT}/usr/lib/aarch64-linux-gnu/cmake/SimaRunner"', build)
        self.assertIn('-DSimaRunner_DIR="$RUNNER_CMAKE_DIR"', build)
        self.assertIn("simaai-heap-dev:arm64", build)
        self.assertIn('"${RUNNER_ROOT}/usr/include/simaai/runtime/backends/mla.h"', build)
        self.assertIn('"${RUNNER_CMAKE_DIR}/SimaRunnerConfig.cmake"', build)
        self.assertIn("/usr/include/simaai/simaai_heap.h", build)
        self.assertIn("/usr/lib/aarch64-linux-gnu/libsimaai_heap.so", build)
        self.assertNotIn("simaai-mlart-modalix-dev", build)
        self.assertNotIn("gst-api.h", build)
        self.assertNotIn("libMLArt.so", build)

    def test_build_bootstrap_uses_modalix_3_library_abis(self) -> None:
        build = read("build.sh")

        for package in (
            "libopencv-flann410:arm64",
            "libopencv-dnn410:arm64",
            "libopencv-features2d410:arm64",
            "libopencv-objdetect410:arm64",
            "libopencv-video410:arm64",
            "libfmt10:arm64",
            "libspdlog1.15:arm64",
            "libcpp-httplib0.18:arm64",
        ):
            self.assertIn(package, build)

        for stale_abi in (
            "406:arm64",
            "libfmt9:arm64",
            "libspdlog1.10:arm64",
            "libcpp-httplib0.11:arm64",
        ):
            self.assertNotIn(stale_abi, build)

    def test_installer_keeps_modalix_3_platform_check(self) -> None:
        installer = read("tools/install_llima.sh")
        manifest = json.loads(read("deps/manifest.json"))
        workflow = read(".github/workflows/vulcan-ci.yml")

        self.assertRegex(manifest["platform-version"], r"^3[.][0-9]+[.][0-9]+$")
        self.assertNotIn("sysroot-version", manifest)
        self.assertRegex(
            manifest["elxr_version"],
            "^" + manifest["platform-version"].replace(".", "[.]") + r"_(?:master|develop)_B[1-9][0-9]*$",
        )
        self.assertIn("needs.resolve-sysroot.outputs.sysroot_version", workflow)
        # secrets.DEVKIT_PASSWORD does not exist for this repository; the org
        # secret reaches DevKits without passwordless sudo.
        self.assertNotIn("secrets.DEVKIT_PASSWORD }}", workflow)
        self.assertIn("DEVKIT_PASSWORD: ${{ secrets.DEVKIT_DEFAULT_PASSWORD_SIMA }}", workflow)
        self.assertIn('/workspace/scripts/ci/prepare_sysroot.sh "${sysroot_version}"', workflow)
        self.assertNotIn('SDK_APT_CHANNEL=daily', workflow)
        self.assertIn("MACHINE=modalix", installer)
        self.assertIn('actual="$(read_devkit_platform_version', installer)
        self.assertIn('if [[ "${actual}" != "${expected}" ]]', installer)
        self.assertIn("Refusing to install before modifying apt packages", installer)

    def test_modalix_3_runtime_checks_do_not_require_legacy_appcomplex(self) -> None:
        for path in (
            ".github/workflows/vulcan-ci.yml",
            "tests/runtime/test_python_runtime_lifecycle.py",
            "tests/runtime/test_zmq_black_box.py",
            "tests/runtime/test_http_black_box.py",
        ):
            self.assertNotIn("simaai-appcomplex.service", read(path), path)

    def test_devkit_runtime_uses_16_gib_modalix_som_runner(self) -> None:
        workflow = read(".github/workflows/vulcan-ci.yml")

        resolver = workflow.split("  resolve-test-runner:", 1)[1].split("  build:", 1)[0]
        runtime = workflow.split("  test-devkit:", 1)[1]
        self.assertIn('"modalix-som-16gig"', resolver)
        self.assertIn("allow-version-fallback: false", resolver)
        self.assertIn("fromJSON(needs.resolve-test-runner.outputs.runner_labels)", runtime)
        self.assertIn("needs.resolve-test-runner.outputs.modalix_runner_group", runtime)
        self.assertLess(runtime.index("Verify selected DevKit firmware"), runtime.index("Install exact root artifact"))
        self.assertIn("scripts/ci/platform_policy.py firmware", runtime)
        self.assertIn("LLIMA_DISPOSABLE_CI=1", workflow)
