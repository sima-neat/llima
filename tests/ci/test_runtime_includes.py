"""Exercise allowed and forbidden runtime include edges without a compiler."""

from pathlib import Path
import tempfile
import unittest

from tools.ci.check_runtime_includes import INCLUDE, check

ROOT = Path(__file__).resolve().parents[2]


class RuntimeIncludesTest(unittest.TestCase):
    def errors(self, files):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name, contents in files.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(contents, encoding="utf-8")
            return check(root)

    def test_language_can_use_shared_backend_and_package_headers(self):
        self.assertEqual(self.errors({
            "runtime/src/language/model.cpp": '#include "mla/RuntimeContext.hpp"\n#include "VlmConfig.hpp"',
            "runtime/src/mla/RuntimeContext.hpp": "",
            "runtime/include/sima_lmm/VlmConfig.hpp": "",
        }), [])

    def test_reverse_edges_and_private_model_headers_are_rejected(self):
        for source, header in [
            ("runtime/src/text/parser.cpp", "runtime/src/mla/RuntimeContext.hpp"),
            ("runtime/src/mla/loader.cpp", "runtime/include/sima_lmm/VisionLanguageModel.hpp"),
            ("runtime/include/sima_lmm/Chat.hpp", "runtime/src/language/state.hpp"),
            ("runtime/src/frontends/ZmqServer.cpp", "runtime/src/vlm/helper.hpp"),
        ]:
            with self.subTest(source=source, header=header):
                include = header.removeprefix("runtime/src/").removeprefix("runtime/include/sima_lmm/")
                self.assertTrue(self.errors({source: f'#include "{include}"', header: ""}))

    def test_startup_exception_is_limited_to_its_file_and_target(self):
        header = "runtime/include/sima_lmm/ImageProcessor.hpp"
        self.assertEqual(self.errors({"runtime/src/Setup.cpp": '#include "ImageProcessor.hpp"', header: ""}), [])
        self.assertTrue(self.errors({"runtime/src/Utils.cpp": '#include "ImageProcessor.hpp"', header: ""}))
        self.assertTrue(self.errors({"runtime/src/Setup.cpp": '#include "VisionLanguageModel.hpp"',
                                     "runtime/include/sima_lmm/VisionLanguageModel.hpp": ""}))

    def test_backend_exception_only_allows_generic_file_provider(self):
        source = "runtime/src/mla/MlaModel.cpp"
        self.assertEqual(self.errors({source: '#include "FileProvider.hpp"',
                                     "runtime/include/sima_lmm/FileProvider.hpp": ""}), [])
        self.assertTrue(self.errors({source: '#include "package/ModelResources.hpp"',
                                    "runtime/src/package/ModelResources.hpp": ""}))

    def test_new_public_headers_require_an_explicit_component(self):
        self.assertTrue(self.errors({"runtime/src/Utils.cpp": '#include "new_api.hpp"',
                                    "runtime/include/sima_lmm/new_api.hpp": ""}))

    def test_example_http_server_must_use_the_public_model_api(self):
        source = "examples/lfm2_audio/Server.cpp"
        self.assertTrue(self.errors({source: '#include "language/Lfm2AudioModel.hpp"',
                                    "runtime/src/language/Lfm2AudioModel.hpp": ""}))
        self.assertEqual(self.errors({source: '#include <sima_lmm/AudioModel.hpp>',
                                     "runtime/include/sima_lmm/AudioModel.hpp": ""}), [])

    def test_unregistered_audio_component_is_rejected(self):
        self.assertTrue(self.errors({"runtime/src/audio/Lfm2AudioModel.cpp": ""}))

    def test_private_includes_must_use_the_src_root(self):
        self.assertTrue(self.errors({"runtime/src/language/model.cpp": '#include "state.hpp"',
                                    "runtime/src/language/state.hpp": ""}))

    def test_runtime_reaches_mla_rt_only_through_runner(self):
        sources = [path for path in (ROOT / "runtime").rglob("*")
                   if path.suffix in {".c", ".cc", ".cpp", ".h", ".hpp"}]
        self.assertTrue(sources)
        offenders = [str(path.relative_to(ROOT)) for path in sources
                     if any(name.rsplit("/", 1)[-1] == "gst-api.h"
                            for name in INCLUDE.findall(path.read_text(encoding="utf-8")))]
        self.assertEqual(offenders, [])


if __name__ == "__main__":
    unittest.main()
