# OMR v2 Upgrade and Pixtral Training Study

Date: 2026-12-28

## Short Answer: Do We Need to Train Pixtral?

No. Fine tuning Pixtral right now would solve the wrong problem and target the wrong model family.

1. **API and lifecycle reality**: Mistral deprecated `pixtral-12b-2409` in December 2025. Managed Vision fine tuning targeted Pixtral 12B, while Pixtral Large (`pixtral-large-latest`, 124B) does not expose a public managed fine tuning API.
2. **Root cause was pipeline architecture, not raw VLM weights**: Auditing our real repairs on Oskar Böhme Op. 18 (Movement I, bars 58 through 67) and Arban showed that every major failure came from how `sheet2midi` drove OMR and Vision repair:
   * `sheet2midi repair` sent 4 unlabelled strips alongside the entire raw `ScoreIR` JSON without passing `measure_range`.
   * The repair loop exited immediately when `validate_score(score).ok` was true, which let `homr` errors padded to 4.0 beats slip through completely unaudited.
   * `apply_vision_patch` appended slurs, dynamics, and hairpins instead of replacing stale OMR markings in patched measures.
   * `export_mei` quantized durations strictly to binary note values, so triplet and sextuplet passages could not be re rendered accurately for visual diffing.
3. **Where training actually pays off later**: Published OMR literature shows that compact, purpose built encoder decoder models such as Sheet Music Transformer (SMT / SMT++) achieve roughly 2.3% word error rate on polyphonic scores, outperforming general purpose Vision Language Models while being dramatically cheaper to train and run. If we ever invest in training on our own trumpet and piano repertoire, we should fine tune a small OMR backbone (SMT / SMT++ or the symbol recognizer inside `homr`) on paired Verovio synthetic renders plus verified public domain scans, not a 12B or 124B general VLM.

## Recommended Strategy

* **Default today (zero training cost)**: Use frontier Vision models (Gemini 2.5 Pro or Pixtral Large) zero shot on **stacked original scan vs Verovio re render diff strips**, scoped strictly to one system (`measure_range`) per call.
* **Trigger Vision even when `BEAT_SUM` passes**: Run `audit_warnings=True` whenever deterministic heuristics (`OCTAVE_OUTLIER`, `BREATH_MID_TIE`, `SUSPICIOUS_OFFBEAT_DYNAMIC`, `SUSPICIOUS_ASYMMETRIC_BAR_END`) or density mismatch scoring flag a measure.
* **Revisit training only with a real corpus gap**: Build a 20+ page verified benchmark covering 19th century French/Russian brass engravings, dense tuplets, and multi staff piano before deciding whether to fine tune SMT++.

## OMR v2 Changes Implemented

1. **Tuplet and beam aware MEI 5 export** (`src/sheet2midi/verify/audit_render.py`):
   * Added `_quantize_mei_duration` supporting binary durations plus triplet/sextuplet subdivisions (`1/3`, `1/6`, `1/12`, `2/3`).
   * Grouped sub quarter runs inside `<beam>` elements with nested `<tuplet>` tags, including mixed beams (`dotted 16th + 32nd + 16th triplet` and `16th triplet + 8th`).
   * Added `measure_range` filtering, `<hairpin>` export, `build_visual_diff_strip`, and `score_strip_density_mismatch`.
2. **Replacement aware patching** (`src/sheet2midi/ingest/omr.py`):
   * When a measure's events are replaced, orphaned slurs are removed automatically.
   * Added `replace_slurs`, `replace_dynamics`, `replace_hairpins`, `replace_expressions`, and `replace_markings` support plus slur deduplication.
3. **Scan preprocessing and macOS PDF fallback** (`src/sheet2midi/ingest/pdf_render.py`):
   * Added `preprocess_scan_image` (autocontrast + gentle unsharp mask for faint beams and dots).
   * Added a native Swift `PDFKit` fallback in `render_pdf_pages`.
4. **Silent OMR failure detectors** (`src/sheet2midi/verify/validator.py`):
   * Added `BREATH_MID_TIE`, `OCTAVE_OUTLIER`, `SUSPICIOUS_OFFBEAT_DYNAMIC`, `SUSPICIOUS_ASYMMETRIC_BAR_END`, and `flagged_measures_from_report`.
5. **Pluggable Gemini and Pixtral Vision repair** (`src/sheet2midi/ingest/vision_repair.py`, `vision_mistral.py`, `cli.py`):
   * Added `request_gemini_vision_patch`, `infer_system_measure_ranges`, `build_visual_diff_prompt`, and `repair_score_with_vision` (`--provider auto|mistral|gemini`, `--measure-range START:END`, `--audit-warnings`, `--visual-diff`).
   * Updated `sheet2midi doctor` to report `gemini_api_key_set` and `vision_providers`.

## Measured Benchmark: Böhme Concerto Op. 18, Mvt I, mm. 58 to 67

Fixtures: `benchmarks/fixtures/bohme_mvt1_58_67_gt.json` (verified 1899 P. Jurgenson full score) and `benchmarks/fixtures/bohme_mvt1_58_67_omr_buggy.json` (pre fix OMR output). Run with `.venv/bin/python benchmarks/eval_omr_v2.py`.

| Metric | Ground Truth vs GT | Pre Fix OMR vs GT |
| --- | ---: | ---: |
| Note count | 159 / 159 (delta 0) | 134 / 159 (delta -25) |
| Pitch sequence similarity | 1.0000 | 0.9147 |
| Strict Note F1 (pitch + onset + duration) | 1.0000 | 0.1229 |
| Slur F1 | 1.0000 (37/37) | 0.0000 (0/37) |
| Dynamic F1 | 1.0000 (2/2) | 0.0000 (0/2) |
| Validator `ok` (`BEAT_SUM` errors = 0) | `true` | `true` |
| New heuristic flags | none | `SUSPICIOUS_ASYMMETRIC_BAR_END@P1:m58`, `SUSPICIOUS_OFFBEAT_DYNAMIC@P1:m60` |

### Additional Checks on Real 1899 Jurgenson Scans

* **MEI 5 round trip export on Böhme GT**: Valid XML (28,697 bytes) containing 33 `<beam>` elements, 28 `<tuplet num="3">`, 4 `<tuplet num="6">`, 1 `<hairpin>`, and 37 `<slur>` spans.
* **Raw `homr` on 1899 crop (`mm. 60 to 61`)**: Detected 2 measures and 32 notes (expected 36, missing 4 notes), failing validation with `BEAT_SUM` and `PARTIAL_FINAL_BAR`.
* **Column density pre filter on `bar 61` crop**: Estimated 27 vertical ink clusters vs 15 draft notes (ratio 1.80, flagged) and vs 18 GT notes (ratio 1.50, also flagged because sharp/natural accidentals and neighbor bar edges add extra vertical peaks). This confirms column density is useful as a recall oriented trigger for stacked visual diff review rather than an exact standalone note counter.
