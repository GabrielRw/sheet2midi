# Contributing to `sheet2midi`

This repository follows a focused engineering workflow designed to keep `main` reliable, experiments reproducible, and releases verifiable.

## 1. Protected `main` Branch

Never push directly to `main` or force push to `main`. Every change lands through a pull request with passing CI checks (`Lint & Type Check`, `Test (3.9)`, `Test (3.11)`, `Test (3.12)`, and `Build Package`).

## 2. Feature and Fix Branches

Create one branch per feature, fix, experiment, or documentation update:

* `feat/short-topic`
* `fix/short-topic`
* `exp/model-or-dataset-name`
* `docs/short-topic`
* `chore/short-topic`

## 3. Conventional Commits

Keep commits small, focused, and descriptive using Conventional Commits:

* `feat: add structured experiment registry`
* `fix: guard optional deps in OMR tests`
* `docs: add ADR 0001 for OMR backend selection`
* `ci: add lint, type check, and release workflows`
* `exp: record smt_monophonic_vintage_v1 metrics`

## 4. Pull Requests

Even when working solo, open a pull request using `.github/pull_request_template.md` and document:

1. Problem and linked issue
2. Solution and design rationale
3. Tests and exact verification commands
4. Results (metrics, test counts, benchmarks)
5. Trade offs and known risks

PR titles are validated automatically by the `PR Title Check` CI workflow.

## 5. Continuous Integration

Every pull request and push to `main` runs:

* `ruff check src tests`
* `mypy src/sheet2midi`
* `unittest` and CLI smoke checks on Python `3.9`, `3.11`, and `3.12`
* Package build (`sdist` and wheel) plus clean install smoke test

Run the same checks locally before pushing:

```bash
ruff check src tests
mypy src/sheet2midi
PYTHONPATH=src python3 -m unittest discover -s tests -v
python3 -m build
```

## 6. Versioned Releases

Keep `version` in `pyproject.toml`, `__version__` in `src/sheet2midi/__init__.py`, and the top entry in `CHANGELOG.md` synchronized. Tagging `vX.Y.Z` triggers `.github/workflows/release.yml`, which verifies the version match, runs lint/type/tests, builds the wheel and source archive with `SHA256SUMS.txt`, and publishes a GitHub Release with notes extracted from `CHANGELOG.md`.

## 7. Issues and Architecture Decision Records

* Use GitHub Issues for genuine bugs, planned features, and technical decisions (templates live in `.github/ISSUE_TEMPLATE/`).
* Record durable technical decisions as numbered ADRs inside `docs/decisions/`.

## 8. Reproducible Experiments

Track every modeling or OMR evaluation run in `experiments/` using `experiments/schema.json` and append an entry to `experiments/registry.jsonl`. Record model version, base model, dataset and split, integer random seed, hyperparameters, metrics, and the exact reproduction command. Never commit raw model weights (`*.safetensors`, `*.pth`, `*.ckpt`, `*.onnx`).
