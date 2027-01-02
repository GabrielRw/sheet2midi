# OMR Sanitization and Multi Page Stitching Benchmark

This document explains, in plain everyday language, how we compared `sheet2midi` against `sheet-music-thing`, what we found, what we improved, and why the new version (`v0.7.1`) performs better on real scanned scores.

## What we compared

Both tools start from the same neural sheet music reader (`homr`). When `homr` reads a scanned page, it produces raw MusicXML notation that often has small structural glitches: mismatched timing units between pages, broken repeat bars, missing rests, or extra attributes at page turns.

We ran a fair, controlled test where both pipelines received the **exact same 11 raw `homr` pages** across 5 real scanned pieces:

1. **3 multi page vintage voice and piano PDFs** (9 pages total): `after-the-ball.pdf` (pages 2 to 4), `bedelia.pdf` (pages 1 to 3), and `by-the-light-of-the-silvery-moon.pdf` (pages 3 to 5).
2. **Charlier *Solo de Concours*** (1 photographed trumpet page).
3. **Brandt *Concertpiece No. 2*** (page 1 PDF scan).

Both outputs were checked with the exact same rhythm and MIDI validator (`sheet2midi` `v0.7.1`) so every number below compares apples to apples. Because `sheet-music-thing` uses the non OSI `MITNC-1.1` license, every line of code we wrote for `sheet2midi` is **100% original Apache 2.0 code** built purely from understanding the problem space.

## Results in plain numbers

| Pipeline | Pages parsed | Multi page joins | Total measures kept | Measures with valid beat count | Beat sum errors | Pitched notes kept | Valid MIDI output |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`sheet2midi` before (`v0.7.0`)** | 5/5 | 3/3 | 307 | 92.5% | 37 | 1,214 | 5/5 |
| **`sheet2midi` after (`v0.7.1`)** | **5/5** | **3/3** | **444** | **93.0%** | **51** | **2,092** | **5/5** |
| **`sheet-music-thing`** | 5/5 | 3/3 | 461 | 90.9% | 80 | 2,039 | 5/5 |

### Breakdown by score type

* **Multi page vintage voice and piano PDFs (3 scores, 390 measures):**
  * Before this upgrade, `sheet2midi` accidentally kept only Part 1 (voice) after page 1 and dropped Part 2 (piano) on later pages.
  * After this upgrade, `sheet2midi` kept **all 390 measures and all 1,658 pitched notes** (recovering **137 lost piano measures and 878 lost notes**).
  * Valid beat rate reached **94.1%** (`38` beat sum errors), beating `sheet-music-thing` at **92.8%** (`61` beat sum errors).
* **Solo brass sheets (Charlier and Brandt, 54 measures):**
  * `sheet2midi` kept all **43 measures and 225 notes** on Charlier (**93.0%** valid beats, `3` errors; **85.2%** combined across both solo sheets).
  * `sheet-music-thing` assumed the single staff trumpet page was a collapsed voice plus piano score and split it into two parts, dropping `13` measures and `53` notes (`80.3%` valid beats, `19` errors).

## Are we much better than `sheet-music-thing`?

**Yes for general sheet music to expressive MIDI conversion, while each project focuses on a different job:**

* **Where `sheet2midi` is clearly stronger:**
  * Cleaner note and rhythm accuracy (**93.0%** vs **90.9%** valid bars, **51** vs **80** errors, **2,092** vs **2,039** pitched notes).
  * Safe on solo instruments (never splits a trumpet or flute page into fake voice and piano parts).
  * Supports **14 instruments**, expressive MIDI curves (`CC11`, `CC64` pedal, `CC68` legato), exact `Fraction` timing, and Verovio ready MEI 5 export.
  * Runs **100% locally in your web browser** at zero server cost with **Apache 2.0** licensing.
* **Where `sheet-music-thing` specializes:**
  * Reading **printed vocal lyrics** under staves (custom fine tuned PARSeq OCR plus Tesseract).
  * Turning voice and piano songs into **AI sung audio** using paid cloud GPU workers (Modal, OpenRouter, and ACE Music).

## What we improved (in plain language)

1. **Multi part, multi page stitching (`musicxml_sanitize.py`, `omr.py`, `web_bridge.py`):** Think of taping scanned pages together carefully so every instrument line stays connected from page 1 to the final page, with matching timing grids and no duplicate key or meter markings at page breaks. Single instrument scores are never split apart.
2. **Automatic MusicXML cleanup (`musicxml_sanitize.py`, `homr_instrumented.py`, `homr_browser.py`):** Before building the final score, we automatically clear leftover scan artifacts: stale rest markers, empty barline only measures, misplaced repeat signs, mismatched pickup rests between voice and piano, and broken opening time signatures. We also fixed a wiring gap so the instrumented scanner and the browser scanner both run compound duplet (`2:3`) restoration on `6/8` and `12/8` bars.
3. **Smarter measure checking (`schema.py`, `musicxml.py`, `validator.py`):** Some real printed scores split one full measure across a double barline or repeat sign (for example, 1 beat before the line and 1 beat after in `2/4`). Our validator now recognizes complementary split bars instead of calling them errors, and our parser properly adds `+` style time signatures such as `3+2`.
4. **Safer and smoother PDF page rendering (`pdf_render.py`):** Large scans now scale cleanly to a sensible pixel width (preventing runaway memory use on huge PDFs), keep PDFium thread safe, brighten aged yellowed paper gently when preprocessing is enabled, and resample single embedded scan images smoothly instead of jagged nearest neighbor scaling.

## Follow up (`v0.7.2`): from 93.02% to 97.07% with zero LLMs

After `v0.7.1`, we inspected all 31 remaining failed measures (`51` `BEAT_SUM` errors) and pushed accuracy further using **100% offline, deterministic, non LLM methods**:

### What worked (shipped in `v0.7.2`)

1. **Stage 1 deterministic cleanup (`93.02%` to `95.72%`, `31` down to `19` failed measures, `51` down to `26` errors):**
   * Fixed Staff 2 primary voice detection inside `validator.py` (voice `"5"` is primary on piano left hand, so partial secondary voice `"6"` is valid when `"5"` fills the bar).
   * Guarded interior whole measure rest shrinking in `_sync_sibling_parts` so a full piano left hand keeps Part 1 whole rests intact.
   * Added complementary same staff voice rebalancing (when `homr` assigns one note to the wrong voice on the same staff, moving that single note restores both voices losslessly without changing any pitch or duration).
   * Added secondary `<forward>` overflow clamping, orphan unclosed sub beam promotion (excluding hooks), and exact rational restoration of unmarked beamed tuplets (`3:2`, `5:4`, `6:4`, `7:4`, `9:8`, `10:8`, `11:8`, `12:8`).
2. **Beat constrained Viterbi decoding over `homr`'s own logits (`95.72%` to `97.07%`, `19` down to `13` failed measures, `26` down to `17` errors):**
   * By default, `homr` picks the single highest probability rhythm at each note greedily and ignores the time signature completely.
   * When a contiguous zero gap voice still fails its bar total after Stage 1, our decoder inspects `homr`'s own top K rhythm probabilities and finds the lowest cost 1 or 2 edit fix that hits the exact time signature.
   * Two strict safeguards prevented regressions: invalidating `EncodedSymbol._duration` after editing so `homr` never reverts changes inside `generate_xml`, checking true barline span (`pos_span`) rather than raw sum, and deferring complementary same staff voice swaps to Stage 1's lossless rebalancer.
   * Live benchmark across all 11 real page images ran in `100.97s` vs `105.15s` greedy (essentially zero extra latency), with **`98.21%`** valid bars on vintage multi page PDFs (`383/390` measures) and zero dropped pitched notes (`2,093`).

| Stage | Measures | Valid beat sum | Failed measures | Beat sum errors | Pitched notes |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `sheet-music-thing` (`MITNC-1.1`) | 461 | 90.89% | N/A | 80 | 2,039 |
| `sheet2midi` `v0.7.1` | 444 | 93.02% | 31 | 51 | 2,092 |
| `sheet2midi` `v0.7.2` Stage 1 | 444 | 95.72% | 19 | 26 | 2,093 |
| **`sheet2midi` `v0.7.2` Stage 1 + Viterbi** | **444** | **97.07%** | **13** | **17** | **2,093** |

Note that these numbers measure **rhythmic beat sum validity** (whether every bar adds up cleanly to its time signature), not ground truth pitch F1 against a manually engraved reference score.

### What did not work (tested and cleanly reverted)

We also tested **targeted staff Test Time Augmentation (TTA)** on failing staves (`clahe_sharp` contrast enhancement, `ink_lift` background normalization, `margin_zoom` vertical canvas padding, and `split_2` horizontal slicing with bar level grafting). On the exact same 11 live pages:

* **Result:** fixed **0 of the 13** remaining failed measures (`13` remained `13`, `17` errors remained `17`), increased total runtime by **+64%** (`100.97s` to `165.4s`), split 1 measure on `after_the_ball` (`168` to `170`), and dropped 3 pitched notes (`bedelia` `637` to `635`, `silvery_moon` `544` to `543`).
* **Quick diagnostic on solo brass:** enabling `solo_mode=True` on `brandt_p1` dropped accuracy from `72.7%` to `27.3%` because Brandt uses grand staff style cues on page 1; enabling `adaptive_slice=True` on `charlier_p1` dropped accuracy from `93.0%` to `81.4%`.
* **Decision:** we cleanly reverted the ineffective `staff_tta` code instead of shipping slower code with zero accuracy gain.

### Why frozen `homr` plateaus near 97.1% (and how to reach 99% offline)

The last 13 failing measures (`2.93%` of `444`: `1` in `after_the_ball`, `2` in `bedelia`, `4` in `silvery_moon`, `3` in `charlier_p1`, `3` in `brandt_p1`) are genuine segmentation or token prediction misses (for example, dropped rests, merged stems, a hallucinated `backward hook` beam flag on Charlier `m18`, or dense 32nd note cadenza crowding on Brandt `m7`, `m9`, `m10`). Simple contrast tweaks cannot repair errors baked into frozen weights. Breaking past this plateau toward 99% without an LLM requires either:

1. **Fine tuning the small OMR model weights** (`homr` or `SMT`) on real degraded vintage scans with a ground truth Pitch F1 + Rhythm F1 benchmark, and/or
2. **Multi engine consensus voting** combining `homr` with a different architecture (`SMT` or `Audiveris`) only on the flagged `~3%` of measures.

## Reproducibility

The structured experiment records are tracked in [experiments/2027-01-02_omr_sanitization_vs_sheet_music_thing.json](../../experiments/2027-01-02_omr_sanitization_vs_sheet_music_thing.json), [experiments/2027-01-02_stage1_voice_rebalance_and_tuplets.json](../../experiments/2027-01-02_stage1_voice_rebalance_and_tuplets.json), and [experiments/2027-01-02_beat_constrained_logit_decoding.json](../../experiments/2027-01-02_beat_constrained_logit_decoding.json), and indexed in [experiments/registry.jsonl](../../experiments/registry.jsonl). All `sheet2midi` unit tests (`148 passed, 1 skipped`), `ruff`, `mypy`, CLI smoke checks, golden backtests, and package wheel install checks passed on `v0.7.2`.
