"""Check that the built runtime reaches MLA-RT only through Runner."""

import os
import re
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIBRARY = Path(os.environ.get("SIMA_LMM_RUNTIME_LIBRARY")
               or Path(os.environ.get("LLIMA_DEB_BUILD_DIR", ROOT / "build-deb")) / "libsima_lmm_runtime.so")


# CI names the library explicitly, so a missing build fails there instead of skipping.
@unittest.skipUnless(LIBRARY.is_file() or "SIMA_LMM_RUNTIME_LIBRARY" in os.environ,
                     f"{LIBRARY} is not built; run ./build.sh or set SIMA_LMM_RUNTIME_LIBRARY")
class RuntimeSymbolsTest(unittest.TestCase):
    def readelf(self, *arguments: str) -> str:
        self.assertTrue(LIBRARY.is_file(), f"{LIBRARY} does not exist")
        readelf = shutil.which("readelf")
        self.assertIsNotNone(readelf, "readelf is required; install binutils")
        return subprocess.run([readelf, "-W", *arguments, str(LIBRARY)],
                              check=True, capture_output=True, text=True).stdout

    def test_runtime_imports_no_mla_rt_symbol(self):
        undefined = re.findall(r"^\s*\d+:\s+\S+\s+\d+\s+\S+\s+\S+\s+\S+\s+UND\s+(.+)$",
                               self.readelf("--dyn-syms", "-C"), re.MULTILINE)
        self.assertTrue(undefined)
        self.assertEqual([name for name in undefined if name.startswith("mla_")], [])

    def test_runtime_links_runner_instead_of_mla_rt(self):
        needed = re.findall(r"\(NEEDED\)\s+Shared library: \[([^\]]+)\]", self.readelf("-d"))
        self.assertFalse([name for name in needed if name.startswith("libMLArt.so")], needed)
        self.assertTrue([name for name in needed if name.startswith("libsimaai_runner_mla.so")], needed)


if __name__ == "__main__":
    unittest.main()
