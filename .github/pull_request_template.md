## Problem

Describe the bug, gap, or goal this pull request addresses. Link any related issue (`Fixes #...` or `Refs #...`).

## Solution

Summarize the change and key architectural choices.

## Tests and Verification

List the exact checks executed and their outcomes:

* `ruff check src tests`
* `mypy src/sheet2midi`
* `pytest -q` or `PYTHONPATH=src python3 -m unittest discover -s tests -v`
* Package build or experiment reproduction command, when applicable

## Results

Report measurable outputs (test counts, validation metrics, latency, before and after comparisons).

## Trade offs and Risks

Note known limitations, deferred follow ups, compatibility concerns, or rollback steps.

## Checklist

* [ ] Branch contains one focused feature, fix, or refactor.
* [ ] Commits are small, focused, and follow Conventional Commits.
* [ ] Relevant docs, `CHANGELOG.md`, ADRs, or `experiments/` manifests are updated.
* [ ] Zero model weights or scratch artifacts are staged.
* [ ] CI checks pass on this pull request.
