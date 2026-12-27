# Changelog

All notable changes to `sheet2midi` are documented in this file.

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
