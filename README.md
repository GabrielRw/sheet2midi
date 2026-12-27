# sheet2midi

Convert any sheet music (PDF, scanned images, MusicXML, or MXL) into expressive SMF Type 1 rich MIDI using exact rational timing and zero mandatory external dependencies in the core package.

## Architecture

```mermaid
flowchart LR
    A["Input Score (PDF, PNG, MusicXML, MXL)"] --> B["Ingest Layer (OMR, Parser, Vision Patch)"]
    B --> C["Universal ScoreIR (Exact Fractions, Multi Staff, Expressive Layers)"]
    C --> D["Validator and Audit Renderer (Invariants, MusicXML Round Trip)"]
    D --> E["Expressive Realizer (Repeats, Tempo, Dynamics, Ornaments, Articulations)"]
    E --> F["SMF Type 1 MIDI Compiler and Inspector"]
```

### Core Layers

* **`schema.py`**: Universal `ScoreIR` dataclasses with exact `fractions.Fraction` timing, multi part, multi staff, multi voice, chords with per pitch ties, repeats, voltas, Da Capo / Dal Segno navigation, slurs, dynamics, hairpins, tempo curves, ornaments, grace notes, breath marks, lyrics, and sustain pedal events.
* **`profiles.py`**: Instrument and sound library profiles (`piano`, `trumpet_bb`, `trumpet_c`, `violin`, `viola`, `cello`, `flute`, `oboe`, `clarinet_bb`, `horn_f`, `trombone`, `guitar`, `choir`, `general`) plus custom JSON profile loading with optional keyswitches.
* **`ingest/`**:
  * `musicxml.py`: Full `.xml`, `.musicxml`, and `.mxl` parser covering polyphony, chords, grace notes, slurs, ties, articulations, ornaments, dynamics, hairpins, pedal, metronome, tempo words, and repeats.
  * `pdf_render.py`: PDF page rendering (`pypdfium2` or `pdftoppm`) and horizontal ink projection system strip cropping (`Pillow`).
  * `omr.py`: Pluggable `homr` and `Audiveris` adapters plus `apply_vision_patch()` for applying structured Vision LLM or manual JSON corrections (including part level instrument, transposition, and staff fixes).
  * `vision_mistral.py`: Optional Pixtral / Mistral Vision API adapter (`MISTRAL_API_KEY`) using pure stdlib HTTP requests and JSON object mode to audit cropped system strips against a draft `ScoreIR`.
* **`verify/`**:
  * `validator.py`: Deterministic checker for beat sums per voice and staff, tie chains, slur anchors, dynamic and hairpin bounds, repeat and volta sanity, instrument range, double accidentals, and large melodic leaps.
  * `audit_render.py`: Clean MusicXML round trip exporter and optional Verovio / MuseScore SVG page renderer.
* **`realize/`**:
  * `timeline.py`: Repeat, volta, Da Capo, Dal Segno, Fine, and Coda unrolling plus per pitch tie merging and `slurred_to_next` phrase tracking.
  * `dynamics.py`: Staff aware continuous dynamic planner mapping `ppp` through `fff`, `fp`, hairpins, and `cresc.`/`dim.` text into velocities and dense `CC11` / `CC1` curves, with non persistent onset spikes for `sf`, `sfz`, `fz`, `rf`, `rfz`, and `sffz`.
  * `tempo.py`: Tempo word parser, `rit.`/`rall.`/`accel.` stepped ramps, relative `meno mosso` / `più mosso` steps, negation guards (`sans ralentir`, `senza rit`), `a tempo` / `I° Tempo` restoration, and globally merged fermata holds.
  * `ornaments.py`: Key aware diatonic trills, acciaccaturas, appoggiaturas, turns, mordents, and arpeggiated chords.
  * `performance.py`: Combines every expressive layer with articulation shaping, `slurred_to_next` legato overlap, `CC68`, `CC64` pedal, lyrics, breath gaps, concert pitch transposition, automatic channel allocation, optional seeded humanization, and optional Timestral 5M curves.
  * `timestral_curves.py`: Optional `mistralai/Timestral-5M` adapter with 5 residual expressive targets (`log_ioi_ratio`, `onset_micro_offset`, `velocity_residual`, `articulation_ratio`, `cc11_envelope_residual`), 14 continuous plus 4 categorical score covariates, and rolling phrase window crossfade to prevent long horizon variance collapse.
* **`train/`**:
  * `dataset.py`: Pure stdlib monotonic Needleman Wunsch score to MIDI aligner, multi style synthetic dataset generator, and grouped window JSONL builder.
  * `finetune_timestral.py`: Optional PyTorch fine tuning loop using multi quantile pinball loss plus smoothness regularization, style token dropout, and held out evaluation.
* **`midi/`**:
  * `smf.py`: Pure stdlib SMF Format 1 binary writer, parser, inspector, lyric meta event encoder, and `verify_midi()` structural checker guaranteeing clean event ordering and zero unclosed notes.
  * `preview.py`: Optional FluidSynth WAV preview helper.

## Installation

The core engine runs on Python 3.9 or newer using only the Python standard library.

```bash
# Editable install with core only (zero external packages)
pip install -e .

# Or with optional extras for PDF rendering, neural OMR, SVG verification, and Timestral curves
uv pip install -e ".[pdf,omr,render]"
uv pip install -e ".[timestral]"
```

You can also run directly without installing by setting `PYTHONPATH=src`.

## Quickstart

```bash
# Validate the included expressive trumpet fixture
PYTHONPATH=src python3 -m sheet2midi validate examples/solo_trumpet_expressive.json

# Convert to rich SMF Type 1 MIDI with strict validation
PYTHONPATH=src python3 -m sheet2midi convert examples/solo_trumpet_expressive.json -o out.mid --strict

# Inspect tempo events, velocities, CC curves, and note counts
PYTHONPATH=src python3 -m sheet2midi inspect out.mid

# Convert a polyphonic multi staff piano MusicXML file or the Bach Prelude in C fixture
PYTHONPATH=src python3 -m sheet2midi convert examples/piano_polyphonic.musicxml -o piano.mid --strict
PYTHONPATH=src python3 -m sheet2midi convert examples/bach_prelude_c_bwv846.json -o bwv846.mid --strict
```

## CLI Reference

* `sheet2midi convert <input> -o <output.mid> [--profile NAME] [--bpm FLOAT] [--humanize 0..1] [--ppq 960] [--strict] [--save-ir FILE] [--curve-model timestral-5m] [--curve-strength 0.5] [--curve-quantile 0.5] [--curve-style 0] [--curve-anchor 0.65] [--curve-temperature 0.0] [--curve-rubato 1.0] [--curve-bloom 0.0] [--curve-breath 0.0] [--curve-device cpu]`
* `sheet2midi prepare-dataset (--manifest FILE | --synthetic-from PATH) -o <out_dir> [--styles 3] [--context-len 48] [--horizon-len 24] [--stride 12] [--val-ratio 0.15] [--json]`
* `sheet2midi finetune --dataset <dir> -o <ckpt_dir> [--base-model timestral-5m] [--epochs 10] [--batch-size 8] [--lr 3e-4] [--smooth-weight 0.2] [--style-dropout 0.15] [--context-noise 0.03] [--warmup-epochs 1] [--patience 4] [--device auto] [--json]`
* `sheet2midi eval-curves --checkpoint <ckpt> --dataset <dir> [--baseline timestral-5m] [--device auto] [--json]`
* `sheet2midi validate <input> [--json]`
* `sheet2midi inspect <file.mid> [--json]`
* `sheet2midi doctor [--json]`
* `sheet2midi profiles [--json]`
* `sheet2midi export-xml <input> -o <out.musicxml>`
* `sheet2midi batch <input_dir> -o <output_dir> [--pattern "*.musicxml"] [--profile NAME] [--ppq 960] [--strict] [--report summary.json]`
* `sheet2midi backtest [target] [--pattern "*.musicxml"] [--no-roundtrip] [--golden FILE] [--update-golden FILE] [--report FILE] [--json]`
* `sheet2midi repair <score> --images <paths...> -o <out.json> [--model pixtral-large-latest] [--api-key KEY] [--save-patch FILE] [--max-passes 2] [--strips-per-call 4] [--json]`
* `sheet2midi patch <score.json> --patch <patch.json> -o <out.json>`
* `sheet2midi render-pdf <input.pdf> -o <out_dir> [--dpi 300] [--crop-systems]`
* `sheet2midi omr <input> -o <out.json> [--backend auto|homr|audiveris] [--dpi 300]`

## Agent Skills

Two standalone, instrument agnostic skills ship under `skills/`:

* [skills/sheet-to-score-ir/SKILL.md](skills/sheet-to-score-ir/SKILL.md): Render PDF pages, run OMR, inspect scans with Vision, apply JSON patches, validate invariants, and run optional SVG round trip checks.
* [skills/score-ir-to-rich-midi/SKILL.md](skills/score-ir-to-rich-midi/SKILL.md): Select instrument profiles, export SMF Type 1 rich MIDI, and audit output telemetry with `sheet2midi inspect`.

## Research and Benchmarks

* [docs/research/01-backtest-and-timestral-eval.md](docs/research/01-backtest-and-timestral-eval.md): Empirical symbolic backtest results (379 real scores), paired OMR vs ground truth evaluation, live zero shot `Timestral-5M` measurements, and the fine tuning roadmap for expressive musicality.
* [docs/research/02-finetuning-iteration.md](docs/research/02-finetuning-iteration.md): Root cause fixes for rolling window variance collapse, meter aware covariates, `symmetric_averaging` alignment, `mask_q` normalization, and 35 etude fine tuning benchmarks.
* `benchmarks/eval_timestral.py`: Reproducible benchmark script comparing baseline realization against live `Timestral-5M` forecasts (requires optional extra `.[timestral]`).

## Running Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 -m sheet2midi backtest --golden benchmarks/golden_fixtures.json
```
