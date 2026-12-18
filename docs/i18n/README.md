# Documentation localization

English source pages remain in `docs/`. Localized mirrors use the same relative
paths below `docs/i18n/<locale>/`.

Supported locales are Korean (`ko`), Japanese (`ja`), Traditional Chinese for
Taiwan (`zh-Hant` / `zh-Hant-TW`), and Ukrainian for Ukraine (`uk` / `uk-UA`).
Product and model names, commands, options, API symbols, paths, links, code,
and literal output remain unchanged. Generated translations are drafts until
reviewed by a native technical reviewer.

Install `sima-i18n` with `sima-cli neat install i18n`. The translation command
uses the local Ollama endpoint by default. Use `--ssh-host` if Ollama runs on
your translation host. From the repository root, refresh a changed page for
each required locale. This command updates the Japanese contributor guide.

```bash
sima-i18n translate --locale ja --source docs/contributing.md --overwrite --write
```

The CLI replaces the translation and updates its source hash in
`translation-sources.json`. Review the draft against the English page and
retain accurate wording from the existing translation. Use
`sima-i18n translate --locale <locale> --all --write` to add missing pages.
Run `sima-i18n check --require-complete` to verify coverage, protected Markdown
structure, and source freshness.
