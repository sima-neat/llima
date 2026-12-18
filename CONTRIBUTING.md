# Contributing to LLiMa

LLiMa combines host-side GenAI compilation with a Modalix runtime. See the
[Contributor Guide](docs/contributing.md) for the repository map, coding
standards, and development commands.

## Set Up

- Use the [Palette SDK](docs/contributing.md#runtime-and-packaging) to build runtime packages and tests.
- Follow [compiler setup and wheel build instructions](docs/contributing.md#compiler-development) for compiler or MoLE work.
- Follow the [Whisper workflow](docs/contributing.md#whisper-and-asr-development) for ASR changes.
- Use [contributor skills](docs/contributing.md#coding-agent-skills) from your LLiMa checkout.

## Validate

Choose focused coverage in the [test guide](tests/README.md). For packaging
changes or changes that affect Core on Modalix, follow the
[validation requirements](docs/contributing.md#testing). For docs changes,
check the affected commands, links, and [translations](docs/i18n/README.md).

## Issues

Use the [bug report template](.github/ISSUE_TEMPLATE/bug_report.md) for defects
and the [feature request template](.github/ISSUE_TEMPLATE/feature_request.md)
for proposed improvements. Complete the relevant sections and redact secrets
from logs and reproduction details.

## Pull Requests

Base your branch and PR on current `develop`. Use the
[PR template](.github/PULL_REQUEST_TEMPLATE.md) and link completed issues with
`Fixes #<issue>`. Keep commits focused and use imperative subjects.

Before requesting review, run [llima-review-pr](agents/skills/llima-review-pr/SKILL.md)
in a fresh session or subagent against the full PR diff. Address applicable
findings and give a one-line review outcome in the PR.
