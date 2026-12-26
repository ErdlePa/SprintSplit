# Development

- [Architecture](ARCHITECTURE.md): modules, rules, stored data
- [Analysis](ANALYSIS.md): how the results come about
- [Test videos](TEST_VIDEOS.md): checking a change
- [Glossary](GLOSSARY.md): the words of the app in English and German

## Running

```sh
uv sync                                            # Python 3.13 and dependencies in .venv
uv run sprintsplit                                 # the app
uv run sprintsplit analyze VIDEO --out FOLDER      # an analysis without the user interface
uv run sprintsplit --help                          # all commands
```

## Checks

```sh
uv run ruff format --check .              # format (to format: uv run ruff format .)
uv run ruff check .                       # lint
uv run mypy                               # types (strict)
uv run lint-imports                       # module boundaries
QT_QPA_PLATFORM=offscreen uv run pytest   # tests
```

The CI runs the same on Linux, macOS and Windows.

## Principles

- **Same input, same result:** analysis stages are pure functions, on all platforms.
- **Automatic results and the user's corrections are separate.** A correction survives every recalculation of the same
  athlete.
- **Uncertainty is a result:** every event carries a confidence, every metric an uncertainty.
- **Small units:** one topic per file, widgets without domain logic.

## Code

- Code, comments and documentation are in English. Everything the program shows, prints or exports is in English and
  German, side by side in the code, see [Languages](ARCHITECTURE.md#cross-cutting-topics).
- [Where new code belongs](ARCHITECTURE.md#where-does-new-code-belong) is in the architecture.
- Rules of the checks are in `pyproject.toml`; `# noqa` and `# type: ignore` only with a reason in the same comment.
- Dependencies only through `uv add` (or `uv add --dev`). A heavy one is forbidden in the import-linter contracts for the
  modules that must not use it.
- Everything runs on Linux, macOS and Windows: paths through `pathlib`, files with `encoding="utf-8"`, no shell calls in
  production code.

## Tests

- As few as possible: only what really secures the behaviour, nothing trivial, no duplicate cases. At most 30 tests of at
  most 120 lines each.
- `tests/` is structured like `src/sprintsplit/`: `core` with synthetic data, `video` against videos the test creates
  itself, the app with pytest-qt.
- If a change alters analysis results on purpose, rewrite the expected values with
  `UPDATE_GOLDEN=1 uv run pytest tests/golden` and cross-check the [test videos](TEST_VIDEOS.md).
