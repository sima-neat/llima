"""Exercise the real post-promotion condition and dispatch command without tokens."""
import itertools
import os
from pathlib import Path
import re
import subprocess
import tempfile
import textwrap
import unittest


ROOT = Path(__file__).resolve().parents[2]


class CoreRefresh(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        workflow = (ROOT / '.github/workflows/vulcan-ci.yml').read_text()
        cls.job = re.search(
            r'^  refresh-core:\n(.*?)(?=^  [a-z][a-z0-9-]*:|\Z)',
            workflow, re.MULTILINE | re.DOTALL).group(1)
        cls.condition = re.search(
            r'^    if: >-\n(.*?)(?=^    [a-z])',
            cls.job, re.MULTILINE | re.DOTALL).group(1)
        cls.script = textwrap.dedent(cls.job.split('        run: |\n', 1)[1])

    def test_only_successful_production_develop_promotion_dispatches(self):
        self.assertIn('    needs: promote-latest-tag\n', self.job)
        self.assertIn('always()', self.condition)
        for result, ref, repository, environment, cancelled in itertools.product(
                ('success', 'failure', 'cancelled', 'skipped'),
                ('refs/heads/develop', 'refs/heads/feature', 'refs/heads/main', 'refs/tags/v1'),
                ('sima-neat/llima', 'fork/llima'),
                ('production', 'prod', 'staging', 'dev'), (False, True)):
            with self.subTest(result=result, ref=ref, repository=repository,
                              environment=environment, cancelled=cancelled):
                condition = self.condition
                replacements = {
                    'always()': 'True', 'cancelled()': str(cancelled),
                    'github.ref': repr(ref), 'github.repository': repr(repository),
                    'vars.VULCAN_ENV': repr(environment),
                    'needs.promote-latest-tag.result': repr(result),
                    '&&': ' and ', '||': ' or ', '!': ' not ',
                }
                for before, after in replacements.items():
                    condition = condition.replace(before, after)
                actual = eval(' '.join(condition.split()), {'__builtins__': {}})
                expected = (result == 'success' and ref == 'refs/heads/develop'
                            and repository == 'sima-neat/llima'
                            and environment in ('production', 'prod') and not cancelled)
                self.assertEqual(actual, expected)

    def test_scoped_app_authentication_without_checkout_or_failure_suppression(self):
        self.assertIn('    permissions: {}\n', self.job)
        self.assertRegex(self.job, r'actions/create-github-app-token@[0-9a-f]{40}')
        self.assertIn('app-id: ${{ secrets.NEAT_RELEASES_APP_ID }}', self.job)
        self.assertIn('private-key: ${{ secrets.NEAT_RELEASES_APP_PRIVATE_KEY }}', self.job)
        self.assertIn('          owner: sima-neat\n', self.job)
        self.assertIn('          repositories: core\n', self.job)
        self.assertIn('          permission-actions: write\n', self.job)
        self.assertIn('GH_TOKEN: ${{ steps.token.outputs.token }}', self.job)
        self.assertNotIn('actions/checkout', self.job)
        self.assertNotIn('continue-on-error', self.job)
        self.assertNotIn('contents: write', self.job)

    def invoke_dispatch(self, returncode):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            # Execute the workflow's shell, substituting only the external gh API.
            gh = directory / 'gh'
            gh.write_text('#!/bin/sh\nprintf "%s\\n" "$@" >> "$ARGUMENTS"\n'
                          'exit "$GH_EXIT"\n')
            gh.chmod(0o755)
            arguments = directory / 'arguments'
            summary = directory / 'summary'
            result = subprocess.run(['bash', '-c', self.script], text=True,
                                    capture_output=True, timeout=5, env={
                **os.environ, 'PATH': str(directory) + os.pathsep + os.environ['PATH'],
                'ARGUMENTS': str(arguments), 'GH_EXIT': str(returncode),
                'GITHUB_STEP_SUMMARY': str(summary), 'GH_TOKEN': 'test-only-placeholder',
            })
            self.assertEqual(arguments.read_text().splitlines(),
                             ['workflow', 'run', 'vulcan-ci.yml', '--repo',
                              'sima-neat/core', '--ref', 'develop'])
            return result, summary.read_text() if summary.exists() else ''

    def test_dispatches_normal_core_develop_ci(self):
        result, summary = self.invoke_dispatch(0)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('Core develop CI requested', summary)
        self.assertIn('tests and promotion remain separate', summary)

    def test_dispatch_denial_is_not_reported_as_success(self):
        result, summary = self.invoke_dispatch(1)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(summary, '')


if __name__ == '__main__':
    unittest.main()
