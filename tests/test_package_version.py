"""Release tags must agree with the manifest for native and Python packages."""

import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.premerge

DAILY = {'package-version': '1.0.0', 'elxr_version': '3.1.0_develop_B3393', 'sdk': {'channel': 'develop'}}
PRERELEASE = {'package-version': '1.0.0', 'elxr_version': '3.0.1_master_B2722', 'sdk': {'channel': 'develop'}}
OFFICIAL = {'package-version': '1.0.0', 'elxr_version': '3.0.1_master_B2796',
            'sdk': {'channel': 'develop', 'sysroot-version': '3.0.1'}}
ACCEPTED = [('v1.0.0_B3393', DAILY, '1.0.0+b3393'), ('v1.0.0_B2722', PRERELEASE, '1.0.0+b2722'),
            ('v1.0.0', OFFICIAL, '1.0.0')]
REFUSED = [('v1.0.0_B3120', DAILY), ('v1.1.0_B3393', DAILY), ('v1.0.0', DAILY),
           ('v1.0.0_B2796', OFFICIAL), ('v1.1.0', OFFICIAL), ('v1.0.0-rc1', DAILY)]


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    """A repository whose shell and Python version providers read its manifest."""
    for name in ('GITHUB_REF_TYPE', 'GITHUB_REF_NAME', 'GITHUB_HEAD_REF', 'GITHUB_SHA',
                 'LLIMA_WHEEL_VERSION', 'LLIMA_MANIFEST'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('GIT_HASH', '0123456789ab')
    repo = tmp_path / 'repo'
    for name in ('tools/compute_package_version.sh', 'tools/package_version.py',
                 'tools/release_version.py', 'pyproject_metadata.py'):
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, repo / name)
    (repo / 'deps').mkdir()
    return repo


def commit(repo, manifest, *tags):
    (repo / 'deps/manifest.json').write_text(json.dumps(manifest))
    for args in (['init', '-q', '-b', 'topic'], ['add', '.'],
                 ['-c', 'user.name=Version Test', '-c', 'user.email=version@example.invalid',
                  '-c', 'commit.gpgsign=false', 'commit', '-qm', 'Version fixture'],
                 *(['-c', 'tag.gpgsign=false', 'tag', tag] for tag in tags)):
        subprocess.run(['git', *args], cwd=repo, check=True)


def native(repo):
    return subprocess.run(['bash', str(repo / 'tools/compute_package_version.sh')],
                          capture_output=True, text=True)


def python_version(repo):
    spec = importlib.util.spec_from_file_location('fixture_metadata', repo / 'pyproject_metadata.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.get_version(str(repo / 'sima_lmm'))


@pytest.mark.parametrize('tag,manifest,expected', ACCEPTED)
def test_ci_tag_versions_match_native_and_python_packages(tag, manifest, expected, checkout, monkeypatch):
    # Vulcan stages the source without .git, so only the event names the tag.
    (checkout / 'deps/manifest.json').write_text(json.dumps(manifest))
    monkeypatch.setenv('GITHUB_REF_TYPE', 'tag')
    monkeypatch.setenv('GITHUB_REF_NAME', tag)
    result = native(checkout)
    assert (result.returncode, result.stdout.strip()) == (0, expected), result.stderr
    assert python_version(checkout) == expected
    assert 'major: ' in (checkout / 'sima_lmm/VERSION').read_text()


@pytest.mark.parametrize('tag,manifest', REFUSED)
def test_ci_tag_that_disagrees_with_the_manifest_is_refused(tag, manifest, checkout, monkeypatch):
    (checkout / 'deps/manifest.json').write_text(json.dumps(manifest))
    monkeypatch.setenv('GITHUB_REF_TYPE', 'tag')
    monkeypatch.setenv('GITHUB_REF_NAME', tag)
    result = native(checkout)
    assert result.returncode != 0 and result.stdout == ''
    assert f'tag {tag}' in result.stderr
    with pytest.raises(ValueError, match='tag ' + tag):
        python_version(checkout)


def test_local_checkout_uses_only_a_tag_that_agrees(checkout):
    commit(checkout, DAILY, 'v1.0.0', 'v1.0.0_B3120', 'elxr_3.0.0_B2038')
    version = native(checkout).stdout.strip()
    assert version.startswith('1.0.0+topic.')
    assert python_version(checkout) == '1.0.0'
    subprocess.run(['git', '-c', 'tag.gpgsign=false', 'tag', 'v1.0.0_B3393'], cwd=checkout, check=True)
    assert native(checkout).stdout.strip() == '1.0.0+b3393'
    assert python_version(checkout) == '1.0.0+b3393'


def test_built_tag_wins_over_other_tags_on_the_commit(checkout, monkeypatch):
    commit(checkout, DAILY, 'v1.0.0_B3393')
    monkeypatch.setenv('GITHUB_REF_TYPE', 'tag')
    monkeypatch.setenv('GITHUB_REF_NAME', 'v1.0.0_B3120')
    assert native(checkout).returncode != 0


def test_source_tree_builds_where_git_is_not_installed(checkout, tmp_path, monkeypatch):
    (checkout / 'deps/manifest.json').write_text(json.dumps(DAILY))
    path = tmp_path / 'bin'
    path.mkdir()
    for name in ('bash', 'dirname', 'python3', 'sed', 'tr'):
        (path / name).symlink_to(shutil.which(name))
    monkeypatch.setenv('PATH', str(path))
    assert shutil.which('git') is None
    result = native(checkout)
    assert (result.returncode, result.stdout.strip()) == (0, '1.0.0+branch.unknown'), result.stderr
    assert python_version(checkout) == '1.0.0'


def test_shared_version_rule_is_the_unmodified_github_helper():
    # scripts/package_version.py in sima-neat/.github at 056e60bdbe8e15fff7c2a1c34dd046c53099b60f.
    digest = hashlib.sha256((ROOT / 'tools/package_version.py').read_bytes()).hexdigest()
    assert digest == 'd13a619e231389b1bb4c6e89ec41d125752e7ddbaab2be9d9afbd685379bed97'
