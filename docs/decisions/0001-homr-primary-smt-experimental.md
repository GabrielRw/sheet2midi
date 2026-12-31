# ADR 0001: Keep `homr --solo` as Primary OMR Backend While `smt` Matures

* Status: Accepted
* Date: 2026-12-31
* Deciders: GabrielRw

## Context

We trained a dedicated single staff Sheet Music Transformer checkpoint (`smt_monophonic_vintage_v1`) and wired it into `sheet2midi` as `--backend smt` alongside the existing Phase 1 instrumented `homr` backend (`--backend homr --solo`).

On clean, pre cropped single staff plates (such as the 1910 Zimmermann Brandt Op. 12 opening strips), `smt_monophonic_vintage_v1` produced zero phantom second spines and accurate `**ekern_1.0` transcriptions (`14.58%` SER on classical `PRAIG/SMB` Mono, down from `751.33%` for out of the box `PRAIG/smt-grandstaff`).

However, on the full dense 5 page 1903 Wilhelm Hansen scan of Thorvald Hansen's Cornet Sonata Op. 18 (pages 14 to 18), head to head evaluation showed a decisive gap:

* `--backend homr --solo`: `381` measures, `1,111` notes, `3` `BEAT_SUM` errors (`0` in solo voice 1), `160` slurs, `76` dynamics.
* `--backend smt` (local MPS): `256` measures, `484` notes, `220` `BEAT_SUM` errors, and `page-016` collapsed to a single `2721 x 3571` uncropped blob yielding `0` notes.

## Decision

Keep `--backend homr --solo` (Phase 1 instrumented with logit confidence extraction) as the default production OMR backend for full page scans and library ingestion. Maintain `--backend smt` as an experimental optional backend behind its explicit flag and optional `[smt]` extra.

## Alternatives Considered

1. **Replace `homr` with `smt` immediately:** rejected because `smt` fails on noisy full page scans due to raw horizontal projection cropping and insufficient classical training diversity.
2. **Delete `--backend smt`:** rejected because it runs fast on Apple Silicon MPS and already reads clean cropped single staff plates reliably, making it a strong research platform.

## Consequences

* Production sheet ingestion remains reliable and keeps zero stdlib dependency bloat in the base package.
* Future OMR research stays cleanly isolated behind `--backend smt` and tracked in `experiments/`.
* Two follow up investments are required: SegNet based staff cropping for `smt` and a much larger classical single staff training corpus.

## Revisit Criteria

Revisit promoting `smt` once:

1. Staff cropping uses deskew, despeckle, and SegNet segmentation instead of raw horizontal projection (fixing Hansen `page-016`).
2. `smt` matches or beats `homr --solo` on held out full page IMSLP concerto benchmarks in solo `BEAT_SUM` error rate and note F1.
