"""The post-CTest gate fails missing, skipped, failed and duplicate full-model cases."""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("ctest_audit", ROOT / "tools/ci/audit_ctest_report.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class CTestReportTest(unittest.TestCase):
    def test_required_cases_must_run_once_and_pass(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            index = root / "index.json"
            report = root / "ctest.xml"
            index.write_text(json.dumps({"models": [{"model": "lfm25"}]}))
            passed = '<testcase name="runtime.lfm_audio.lfm25" status="run" time="1"/>'
            report.write_text('<testsuite>' + passed + '</testsuite>')
            with contextlib.redirect_stdout(io.StringIO()):
                module.audit(report, index)
            invalid = ['', passed + passed, passed.replace('status="run"', 'status="notrun"')]
            invalid += [passed.replace('/>', f'><{tag}/></testcase>') for tag in ['failure', 'error', 'skipped']]
            for result in invalid:
                with self.subTest(result=result):
                    report.write_text('<testsuite>' + result + '</testsuite>')
                    with self.assertRaises(ValueError):
                        module.audit(report, index)


if __name__ == "__main__":
    unittest.main()
