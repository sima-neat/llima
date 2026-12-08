"""Build-cohort tags must work for native and Python package consumers."""

import json
from pathlib import Path
import shutil
import subprocess

import pytest

import pyproject_metadata

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.premerge


@pytest.mark.parametrize('tag,expected', [
    ('v1.0.0', '1.0.0'),
    ('v1.0.0_B3120', '1.0.0+b3120'),
    ('1.0.0_B3120', '1.0.0+b3120'),
    ('v2.4.3_B42', '2.4.3+b42'),
])
def test_ci_tag_versions_match_native_and_python_packages(tag, expected, monkeypatch, tmp_path):
    monkeypatch.setenv('GITHUB_REF_TYPE', 'tag')
    monkeypatch.setenv('GITHUB_REF_NAME', tag)
    monkeypatch.setenv('GIT_HASH', '0123456789ab')
    result = subprocess.run(['bash', str(ROOT / 'tools/compute_package_version.sh')],
                            check=True, capture_output=True, text=True)
    assert result.stdout.strip() == expected
    package_dir = tmp_path / 'sima_lmm'
    assert pyproject_metadata.get_version(str(package_dir)) == expected
    assert 'major: ' in (package_dir / 'VERSION').read_text()


def test_local_exact_cohort_tag_uses_the_same_package_version(tmp_path, monkeypatch):
    repo = tmp_path / 'repo'
    (repo / 'tools').mkdir(parents=True)
    (repo / 'deps').mkdir()
    shutil.copyfile(ROOT / 'tools/compute_package_version.sh', repo / 'tools/compute_package_version.sh')
    (repo / 'deps/manifest.json').write_text(json.dumps({'package-version': '1.0.0'}))
    for args in [ ['init', '-q'], ['add', '.'],
                  ['-c','user.name=Version Test','-c','user.email=version@example.invalid',
                   'commit','-qm','Version fixture'], ['tag','v1.0.0_B3120'] ]:
        subprocess.run(['git', *args], cwd=repo, check=True)
    monkeypatch.delenv('GITHUB_REF_TYPE', raising=False)
    monkeypatch.delenv('GITHUB_REF_NAME', raising=False)
    result = subprocess.run(['bash', str(repo / 'tools/compute_package_version.sh')],
                            check=True, capture_output=True, text=True)
    assert result.stdout.strip() == '1.0.0+b3120'
    monkeypatch.chdir(repo)
    monkeypatch.setenv('GIT_HASH', '0123456789ab')
    assert pyproject_metadata._tag_version_override() == '1.0.0+b3120'
