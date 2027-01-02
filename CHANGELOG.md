# Changelog

All notable changes to `sheet2midi` are documented in this file.

## 0.7.3 (2027-01-02)

### Added

* Real 19th century IMSLP ground truth OMR evaluation engine and CLI benchmark (`src/sheet2midi/verify/omr_metrics.py`, `benchmarks/eval_imslp_real.py`) measuring Strict Note F1, Pitch F1, Accidental F1, Rhythm F1, Pitch Sequence Similarity, and Beat Sum Valid Rate alongside guarded `homr` plus SMT consensus measure grafting (`merge_homr_with_smt_fallback`).
* Multi spine grand staff `**ekern_1.0` parsing and precropped system batch recognition in `src/sheet2midi/ingest/smt_omr.py`.
* Experiment manifests for the 15 score ground truth benchmark (`experiments/2027-01-02_imslp_gt_pitch_f1_and_smt_voting.json`), the deterministic compound and triplet repairs (`experiments/2027-01-02_deterministic_compound_and_triplet_repairs.json`), and the full 100 distinct scanned IMSLP score baseline (`experiments/2027-01-02_imslp_100_score_gt_baseline.json`: Strict Note F1 `0.9271`, Pitch F1 `0.9762`, Accidental F1 `0.9541`, Rhythm F1 `0.9453`, Beat Sum Valid Rate `92.15%`, `47/100` exact `1.0000` scores).

### Fixed

* Four zero LLM deterministic MusicXML and postprocess repairs in `src/sheet2midi/ingest/musicxml_sanitize.py` and `src/sheet2midi/ingest/homr_postprocess.py`: false compound triplet meter recovery (`_repair_false_compound_triplet_meter`), spurious whole voice triplet reversal (`_repair_spurious_voice_triplets_in_part`), general voice `<forward>` overflow clamping (`_clamp_voice_forward_overflow_in_part`), and rest inclusive uniform `3:2` triplet fallback inside `restore_beamed_tuplets_xml`.
* Raised 15 score real IMSLP ground truth Strict Note F1 from `0.9094` to **`0.9753`** (`+0.0659`), Rhythm F1 from `0.8877` to **`0.9787`** (`+0.0910`), and Beat Sum Valid Rate from `90.54%` (`7/74` failed, `10` errors) to **`98.65%`** (`1/74` failed, `3` errors) with zero regressions, while also improving the 5 score cached regression suite to `97.30%` (`12/444` failed).

## 0.7.2 (2027-01-02)

### Added

* Zero LLM beat constrained Viterbi decoding over `homr`'s own top K rhythm logits (`src/sheet2midi/ingest/homr_instrumented.py`, `src/sheet2midi/ingest/omr.py`), fixing close rhythm hesitations against the active time signature with cost and edit count guards, `EncodedSymbol._duration` cache invalidation, beam stripping when promoting to quarter notes or longer, true barline `pos_span` checking on contiguous zero gap voices, and `inherited_times` propagation across pages.
* Complementary same staff voice rebalancing, secondary `<forward>` overflow clamping, and orphan unclosed sub beam promotion (excluding hooks) inside `src/sheet2midi/ingest/musicxml_sanitize.py`.
* Exact rational beamed tuplet restoration (`3:2`, `5:4`, `6:4`, `7:4`, `9:8`, `10:8`, `11:8`, `12:8`) with `math.lcm` division scaling capped at `360` and aligned `<backup>` updates in `src/sheet2midi/ingest/homr_postprocess.py`.
* Unit and regression test suites (`tests/test_beat_constrained.py`, expanded `tests/test_validator.py`, `tests/test_musicxml_sanitize.py`, and `tests/test_homr_postprocess.py`) and experiment manifests (`experiments/2027-01-02_stage1_voice_rebalance_and_tuplets.json`, `experiments/2027-01-02_beat_constrained_logit_decoding.json`).

### Fixed

* Per staff primary voice detection in `src/sheet2midi/verify/validator.py` so valid partial secondary voices on Staff 2 and higher no longer trigger false `BEAT_SUM` errors.
* Guarded `_sync_sibling_parts` in `src/sheet2midi/ingest/musicxml_sanitize.py` using `_measure_max_staff_quarters` and structural barline boundaries so interior whole measure rests are not shrunk when a sibling piano Staff 2 fills the bar.
* Raised live 5 score rhythmic beat sum validity from `93.02%` (`31` failed measures, `51` errors) to `95.72%` with Stage 1 deterministic fixes (`19` failed, `26` errors) and **`97.07%`** with beat constrained Viterbi decoding (`13` failed, `17` errors; **`98.21%`** on vintage multi page PDFs) with zero regressions, zero dropped pitched notes, and essentially zero runtime overhead (`105.15s` greedy vs `100.97s` constrained).

## 0.7.1 (2027-01-02)

### Added

* Clean room multi part, multi page MusicXML stitcher and structural sanitizer (`src/sheet2midi/ingest/musicxml_sanitize.py`) with exact `math.lcm` divisions scaling, part ID and staff count matching, whole measure rest padding, compound meter preservation across page breaks, repeat and volta cleanup, pickup rest syncing, modal opening time repair, and strict solo score protection.
* Plain language benchmark report comparing `sheet2midi` against `sheet-music-thing` (`docs/research/03-omr-sanitization-and-stitching-benchmark.md`) and experiment manifest (`experiments/2027-01-02_omr_sanitization_vs_sheet_music_thing.json`).
* Additive `+` separated `<beats>` parsing, `Measure.double_barline` tracking, and complementary mid piece split measure validation across double barlines and repeat boundaries.
* Safe width targeted auto DPI scaling (`compute_safe_render_dpi`), PDFium render lock, smooth single scan image resampling (`get_bounds()` with rotation and matrix guards), and gentle percentile paper background normalization in `pdf_render.py`.

### Fixed

* Multi page PDF stitching in both `omr.py` and the live browser app (`web_bridge.py`) now keeps every instrument part across pages instead of dropping Part 2+ after page 1 (recovering 137 lost piano measures and 878 pitched notes on the 3 vintage PDF benchmark scores).
* Wired `postprocess_homr_musicxml` (including compound duplet `2:3` restoration) into both `run_homr_with_diagnostics` (`homr_instrumented.py`) and the live browser scanner (`homr_browser.py`).
* Updated `README.md` with plain language explanations across every section.

## 0.7.0 (2027-01-01)

### Added

* 100% browser sheet music web app on GitHub Pages (`https://gabrielrw.github.io/sheet2midi/`) running full `homr` neural OMR locally via Pyodide, `onnxruntime-web` WASM SIMD, and `pdf.js` at zero server cost, with a live MB progress bar and persistent Cache API storage (`sheet2midi-homr-onnx-v1`) for offline reuse after one 107.5 MB download.
* Minimal 3 card Studio UI with Verovio engraved sheet preview, WebAudio playback, and MIDI, MEI 5, and MusicXML export.
* Piano focused humanize touch and harmony aware syncopated lag `CC64` sustain pedaling (`piano_pedal`) in both CLI and Studio UI.
* End to end caesura (`//`) support across `ScoreIR`, MusicXML, Verovio MEI 5 (`<caesura>`), MIDI pause realization, and an OpenCV sheared parallel slash detector inside `homr_browser.py`.
* Compound meter duplet (`2:3`) restoration for `6/8`, `9/8`, and `12/8` measures in `homr_postprocess.py`, plus Verovio MEI `<tuplet num="2" numbase="3">` rendering.
* Async OMR job queue with progress callbacks (`space/app.py`), `scripts/export_homr_web_bundle.py`, and SegNet staff cropping for `smt_omr.py`.

### Fixed

* Allowed partial secondary cue voices (`voice != "1"`) in `validator.py` when voice 1 fills the bar, eliminating false `BEAT_SUM` errors while continuing to flag overflowing secondary voices.
* Added plain English rhythm diagnostics in the web UI (`formatDiagIssue`) and safe `textContent` rendering.
* Preserved the uploaded filename stem as the score title when `homr` omits `<work-title>` on scanned sheets.

## 0.6.0 (2026-12-31)

### Added

* Local single staff SMT OMR backend (`--backend smt`, `--smt-checkpoint`) with vendored architecture, `**ekern_1.0` parser, and optional `[smt]` extra.
* Phase 1 instrumented `homr` confidence extraction (`OMR_LOW_CONFIDENCE`), overlapping slicing, solo voice filtering, and real IMSLP benchmark script.
* Automated engineering standards: `ruff` linting, `mypy` type checking, package build and wheel install smoke testing, Conventional Commit PR title validation, and tag driven GitHub Release workflow (`SHA256SUMS.txt` plus changelog notes).
* Repository governance and documentation: `CONTRIBUTING.md`, PR template, YAML issue templates (bug, feature, ADR), and Architecture Decision Records starting with `ADR 0001`.
* Structured `experiments/` registry (`schema.json`, `registry.jsonl`, and 3 verified manifests covering `timestral-5m-etudes-v2`, `smt_vintage_v1`, and `smt_monophonic_vintage_v1`) validated by `tests/test_repo_hygiene.py`.

### Fixed

* Synchronized package version (`0.6.0`) between `pyproject.toml` and `sheet2midi.__version__`.
* Guarded optional `numpy`, `torch`, and `transformers` dependencies inside OMR tests so stdlib CI passes cleanly across Python `3.9`, `3.11`, and `3.12`.
* Updated Charlier Study 8 ingest test to reflect the corrected TrompetBox source (`0` `BEAT_SUM` errors).
* Resolved all `ruff` and `mypy` diagnostics across `src/` and `tests/`.

## 0.5.0 (2026-12-28)

### Added

* Verovio ready MEI 5 exporter (`export_mei()` and `sheet2midi export-mei`) with stable `xml:id` note and measure anchors, `tstamp` breath marks placed after notes, slurs, dynamics, articulations, ornaments, and fermatas.
* Redesigned README with light/dark SVG wordmarks, a live Verovio Bravura engraved preview, collapsible onboarding guides, and quick CLI reference.

### Fixed

* `HomrBackend.recognize_pages()` now collects `.musicxml` outputs written beside input PNGs and merges multi page PDFs into a single continuous `ScoreIR`.
* Added `onnxruntime>=1.18` to `[omr]` and `[all]` extras in `pyproject.toml`.
* `export_musicxml()` now emits `<dot/>` on dotted durations, `<breath-mark/>` on `breath_after`, and `<fermata/>` on rests.
* `render_audit_svg()` now renders via MEI 5 and Verovio with Bravura SMuFL font and readable print scale (`scale=48`).

## 0.4.5 (2026-12-27)

### Fixed

* Enabled syncopated lag `CC64` sustain pedaling identically for both baseline and Timestral curve realizations in `sheet2midi.realize.performance`, removing a confound from A/B comparisons so Timestral evaluations isolate purely model predicted velocity, micro timing, and finger legato differences.

## 0.4.4 (2026-12-27)

### Added

* Grand staff dynamic inheritance inside `sheet2midi.realize.performance` so staves without explicit per hand markings inherit shared grand staff dynamics and hairpins instead of falling back to constant `mf`, while explicit per staff dynamics remain isolated.
* Syncopated lag `CC64` sustain pedaling when Timestral curve mode is active, lifting slightly after the new beat (~`24ms`) and repressing (~`70ms`) so harmonies connect smoothly without dry gaps.

### Changed

* Updated `examples/bach_prelude_c_bwv846.json` dynamics and hairpins to canonical shared grand staff markings.

## 0.4.3 (2026-12-27)

### Added

* Piano melody voicing and subtle chord micro roll inside `sheet2midi.realize.performance` when humanized Timestral curve mode is active, bringing out top voice melody lines while keeping left hand accompaniment warm and adding bounded hand asynchrony on simultaneous chords.
* Canonical two staff `examples/bach_prelude_c_bwv846.json` fixture covering the opening 19 bars of Bach's Prelude in C Major with sustain pedal events, phrase slurs, dynamics, and hairpins.

## 0.4.2 (2026-12-27)

### Added

* Correlated AR(1) quantile sampling (`--curve-temperature`) across Timestral's learned `q10` through `q90` distribution so human timing and dynamic variation follows predicted uncertainty rather than flat noise.
* Expressive tempo track rubato via `TempoMap.apply_rubato_curve()` (`--curve-rubato`, values above `1.0` animate the SMF conductor track without double counting onset drift) and contextual micro delay on large upward leaps and dense passages.
* Sustained note `CC11` onset bloom (`--curve-bloom`) shaping gentle swell and taper on long notes and automatic phrase end breath trims (`--curve-breath`).

## 0.4.1 (2026-12-27)

### Added

* Style aware warm start seeding (`style_id` support in `build_expressive_seed()`), `context_anchor` rolling prior blending (`--curve-anchor`, default `0.65`), and gentle timing recentering in `generate_timestral_curves()`.
* Real barline meter tracking via `TempoMap.measure_meters`, shared `derive_phrase_ranges()`, and `meter_weight_and_phase()` supporting simple and compound meters (`3/4`, `4/4`, `3/8`, `6/8`, `12/8`).
* Chord onset grouping inside `align_score_to_performance()` and phrase aligned multi style synthesis inside `_synthesize_human_midi()`.
* Channel balanced `CHANNEL_SCALES` loss weighting, Gaussian context noise (`--context-noise`), linear LR warmup (`--warmup-epochs`), early stopping (`--patience`), and dual balanced and raw pinball reporting in `evaluate_checkpoint()`.
* Research report `docs/research/02-finetuning-iteration.md` covering the 35 etude held out evaluation and long horizon benchmarks.

### Fixed

* Eliminated long horizon rolling window variance collapse (`retention=0.01` to `1.26` velocity and `1.11` CC11 on 75 bar etudes).
* Disabled mismatched upstream `symmetric_averaging=True` during `Timestral` inference and held out evaluation so both match direct `predict_block()` training.
* Expanded `mask_q` to `(B, V, H, Q)` inside `musical_pinball_smoothness_loss()` so mean pinball loss divides by quantile count properly.

## 0.4.0 (2026-12-27)

### Added

* Upgraded Timestral expressive curve engine to 5 residual musical targets (`log_ioi_ratio`, `onset_micro_offset`, `velocity_residual`, `articulation_ratio`, `cc11_envelope_residual`) with 14 continuous and 4 categorical score covariates.
* Rolling phrase window inference with raised cosine overlap blending in `generate_timestral_curves()` preventing long horizon variance collapse.
* Pure stdlib `sheet2midi.train.dataset` module with pitch aware Needleman Wunsch score to MIDI alignment, `decode_midi_ccs()` helper, multi style synthetic dataset generation, and leak free grouped JSONL window splitting.
* Optional `sheet2midi.train.finetune_timestral` PyTorch trainer using multi quantile pinball loss, first difference smoothness regularization, style token dropout, and held out evaluation (`q10` to `q90` coverage, Pearson `r`, MAE).
* CLI subcommands `prepare-dataset`, `finetune`, and `eval-curves`, plus `--curve-style` on `convert`.

## 0.3.0 (2026-12-27)

### Added

* Optional Pixtral / Mistral Vision repair module (`sheet2midi.ingest.vision_mistral`) using pure stdlib HTTP requests and JSON object mode to audit cropped system strips against a draft `ScoreIR`.
* `sheet2midi repair` CLI subcommand supporting multi pass auditing, image batching, `--save-patch`, and part level corrections (`instrument`, `transpose_semitones`, `midi_program`, `staves`) inside `apply_vision_patch()`.
* Optional Timestral 5M expressive curve generator (`sheet2midi.realize.timestral_curves`) extracting 5 normalized score covariates and generating bounded velocity, CC, and rubato curves with quantile support.
* `--curve-model`, `--curve-strength`, `--curve-quantile`, and `--curve-device` flags on `sheet2midi convert`, plus optional `timestral` extra in `pyproject.toml`.
* Extended `sheet2midi doctor` to report `numpy`, `torch`, `timestral`, and `mistral_api_key_set`.

## 0.2.0 (2026-12-27)

### Added

* Automated backtesting engine (`sheet2midi.verify.backtest`) covering note level symbolic fidelity, timing tolerance, MusicXML round trip pitch checks, deterministic golden MIDI snapshots (`benchmarks/golden_fixtures.json`), and paired OMR vs ground truth evaluation.
* `decode_midi_notes()` in `sheet2midi.midi` decoding SMF bytes into FIFO paired note dicts.
* `sheet2midi backtest` CLI subcommand supporting single targets, directories, `--golden`, `--update-golden`, `--trompetbox`, `--report`, and `--json`.
* Per pitch `tie_start` and `tie_stop` fields on `Pitch` so partial chord ties stay isolated to the tied pitch across MusicXML ingest, validation, MusicXML export, and timeline merging.
* `slurred_to_next` tracking on `PlayNote` with chord onset grouping so legato overlap extends from a note into the next connected slurred note instead of extending the final note of a slur.
* `RealizedLyric` dataclass and SMF `0xFF 0x05` lyric meta event encoding and parsing, plus `lyric_count` and `lyrics` in `parse_midi()`.
* `verify_midi(info)` helper in `sheet2midi.midi` validating SMF format, track counts, unclosed notes, negative deltas, time signatures, tempo events, pitch bounds, and velocity bounds.
* Staff aware `DynamicCurvePlanner` filtering dynamics and hairpins per staff in multi staff piano scores.
* Non persistent onset spike handling for `sf`, `sfz`, `fz`, `rf`, `rfz`, and `sffz` via `spike_level_at()`.
* Relative tempo markings (`meno mosso`, `poco meno`, `più mosso`, `piu mosso`) and additional restore terms (`i° tempo`, `stesso tempo`).
* Negation guard skipping false tempo curves for `sans ralentir`, `senza rall`, `senza rit`, `senza string`, `senza accel`, and `non rit`.
* Automatic non percussion MIDI channel allocation across multi part scores to avoid channel collisions.
* Merged global fermata span application across all parts so shared fermatas slow the tempo map exactly once.
* CLI subcommands: `doctor`, `profiles`, `export-xml`, and `batch`.
* GitHub Actions CI matrix across Python 3.9, 3.11, and 3.12.

### Changed

* Aligned Conductor Track 0 End of Track meta event to `performance.total_ticks` so trailing measure rests and final note release tails are preserved in DAWs.
* Replaced character by character brace scanning in TrompetBox JS extraction with `json.JSONDecoder().raw_decode`.
* Switched `DynamicCurvePlanner` and `TempoMap` lookups to `bisect` binary search.
* Combined `<metronome>`, `<sound tempo>`, and `<words>` inside a single MusicXML `<direction>` into one `TempoMark`.
* Ensured explicit `--profile` overrides always apply both `gm_program` and `transpose_semitones`.
* Fixed repeat and volta state resetting when exiting a volta block into a normal measure.
* Guarded time signature denominator exponents against non power of two values.

## 0.1.0 (2026-12-27)

### Added

* Initial universal `ScoreIR` schema with exact rational timing via `fractions.Fraction`.
* Fourteen built in instrument profiles plus custom JSON profile loading.
* MusicXML, MXL, TrompetBox Clarke JSON, Charlier JS, and Arban DSL importers.
* Optional PDF rendering, system strip cropping, `homr`, and `Audiveris` OMR adapters plus Vision patch application.
* Deterministic validator, MusicXML round trip export, and optional Verovio or MuseScore SVG rendering.
* Expressive realizer covering repeats, voltas, Da Capo, Dal Segno, Coda, dynamics, hairpins, tempo ramps, fermatas, ornaments, grace notes, pedal events, and humanization.
* Pure stdlib SMF Type 1 MIDI writer, parser, inspector, and optional FluidSynth WAV preview helper.
* Initial CLI commands (`convert`, `validate`, `inspect`, `import-trompetbox`, `patch`, `render-pdf`, `omr`) and two standalone agent skills.
