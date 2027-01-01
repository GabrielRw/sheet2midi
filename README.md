<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg">
    <img src="docs/assets/logo-light.svg" alt="sheet2midi" width="560">
  </picture>
</p>

<p align="center">
  <b>Turn PDFs, scanned sheet music, and MusicXML into expressive SMF Type 1 MIDI and Verovio ready MEI 5.</b><br>
  Exact rational timing, neural OMR, deterministic validation, and zero mandatory dependencies in the core package.
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: Apache 2.0" src="https://img.shields.io/badge/License-Apache_2.0-blue?style=flat-square"></a>
  <img alt="Python 3.9+" src="https://img.shields.io/badge/Python-3.9+-3776AB?style=flat-square&logo=python&logoColor=white">
  <img alt="Core dependencies: zero" src="https://img.shields.io/badge/Core_deps-Zero_stdlib_only-16a34a?style=flat-square">
  <img alt="Verovio MEI 5" src="https://img.shields.io/badge/Export-MIDI_%2B_MEI_5_%2B_MusicXML-d97706?style=flat-square">
  <img alt="Neural OMR" src="https://img.shields.io/badge/OMR-homr_%2B_Audiveris-7c3aed?style=flat-square">
  <img alt="Agent skills" src="https://img.shields.io/badge/Agent_skills-2_included-0f172a?style=flat-square">
</p>

<p align="center">
  <a href="#-key-features">Features</a> ·
  <a href="#-get-started">Get started</a> ·
  <a href="#-how-it-works">How it works</a> ·
  <a href="#%EF%B8%8F-cli-reference">CLI</a> ·
  <a href="#-agent-skills">Agent skills</a> ·
  <a href="#-research--benchmarks">Benchmarks</a> ·
  <a href="CHANGELOG.md">Changelog</a>
</p>

<p align="center">
  <img src="docs/assets/preview-score.svg" alt="Verovio Bravura engraving exported directly from sheet2midi ScoreIR via export-mei" width="880">
</p>

<p align="center"><sub>Engraved directly from <code>examples/solo_trumpet_expressive.json</code> using <code>sheet2midi export-mei</code> and Verovio Bravura.</sub></p>

---

### Try It Live in Your Browser

Open **[sheet2midi Studio on GitHub Pages](https://gabrielrw.github.io/sheet2midi/)** to convert PDFs, photos, MusicXML (`.musicxml`, `.xml`), compressed MXL (`.mxl`), and ScoreIR JSON (`.json`) into expressive SMF Type 1 MIDI 100% locally in your browser with zero uploads and zero server cost. The studio runs `sheet2midi` and full `homr` neural OMR directly in WebAssembly via Pyodide, `onnxruntime-web`, and `pdf.js` (107.5 MB models download once with a progress bar and cache locally for future scans), previews engraved sheet music using Verovio WASM, and plays back notes with a built in WebAudio synthesizer.

### 📰 What's new

* **v0.7.0** · Added **100% browser `homr` OMR** on GitHub Pages via Pyodide, `onnxruntime-web` WASM SIMD, and `pdf.js` (one time 107.5 MB cached download with live MB progress bar), minimal 3 card Studio UI, piano humanize and syncopated `CC64` lag auto pedal toggle, **caesura (`//`) detection and pause playback**, **compound meter duplet (`2:3`) restoration**, partial secondary cue voice tolerance, and plain English rhythm diagnostics.
* **v0.6.0** · Added local single staff SMT OMR backend (`--backend smt`), instrumented `homr` confidence extraction, structured `experiments/` registry, and automated CI and tag driven release workflows.
* **v0.5.0** · Added **Verovio ready MEI 5 export** (`sheet2midi export-mei`) with stable `xml:id` note and measure anchors, `tstamp` breath marks placed cleanly after notes, slurs, dynamics, articulations, and fermatas. Fixed `HomrBackend.recognize_pages()` to collect `.musicxml` outputs written beside rendered PNGs and merge multi page PDFs into a single continuous `ScoreIR`, added `onnxruntime>=1.18` to the `[omr]` extra, and fixed dotted duration and `<breath-mark>` round tripping in `export-xml`.
* **v0.4.5** · Unified syncopated `CC64` piano pedaling across baseline and Timestral realization, plus grand staff dynamic inheritance and Bach BWV 846 / Satie Gymnopédie No. 1 fixtures.
* **v0.4.2** · Added `mistralai/Timestral-5M` residual expressive curves (quantile sampling, tempo rubato, `CC11` bloom, and phrase breaths) with rolling window crossfade.

## ✨ Key features

* 🎼 **Universal `ScoreIR` with exact rational timing.** Built on Python's `fractions.Fraction` for multi part, multi staff, multi voice polyphony, chords with per pitch ties, repeats, voltas, Da Capo / Dal Segno navigation, slurs, hairpins, ornaments, grace notes, breath marks, lyrics, and sustain pedal.
* 📄 **PDF & image OMR pipeline.** Renders PDF pages (`pypdfium2` / `pdftoppm`), runs `homr` or `Audiveris`, merges multi page outputs into one continuous score, and supports Vision LLM (`Pixtral` / Mistral) or manual JSON patching (`sheet2midi repair` and `sheet2midi patch`).
* 🎺 **Expressive SMF Type 1 MIDI realization.** Maps `ppp` through `fff`, `fp`, `sfz`, hairpins, `rit.` / `accel.` / `a tempo` curves, diatonic trills, turns, mordents, slurred legato (`CC68`), continuous `CC11` / `CC1`, syncopated `CC64` pedaling, concert pitch transposition, and 14 built in instrument profiles.
* 🖋️ **Publication grade Verovio MEI 5 & MusicXML export.** Export `ScoreIR` straight to Verovio ready MEI 5 (`sheet2midi export-mei`) or clean MusicXML (`sheet2midi export-xml`) for interactive browser rendering or visual round trip verification.
* ✅ **Deterministic musical invariant validator.** Catches wrong measure beat sums, broken tie chains, unanchored slurs, out of range pitches, double accidentals, and suspicious OMR octave leaps before export (`--strict`).
* 🧠 **Optional Timestral 5M neural phrasing.** Pluggable `mistralai/Timestral-5M` residual expressive curve model plus pure stdlib Needleman Wunsch score to MIDI alignment and PyTorch fine tuning scripts.
* 🤖 **Agent ready.** Ships with two standalone agent skills under `skills/` for autonomous PDF transcription, visual auditing, and expressive MIDI compilation.
* 📦 **Zero mandatory dependencies.** The entire core engine (MusicXML parser, `ScoreIR`, validator, expressive realizer, MEI 5 / MusicXML exporter, and SMF Type 1 binary writer) runs on Python 3.9+ standard library alone.

## 🚀 Get started

```bash
git clone https://github.com/GabrielRw/sheet2midi.git
cd sheet2midi
pip install -e .

# Validate the included expressive trumpet fixture
sheet2midi validate examples/solo_trumpet_expressive.json

# Convert to expressive SMF Type 1 MIDI with strict validation
sheet2midi convert examples/solo_trumpet_expressive.json -o out.mid --strict

# Export Verovio ready MEI 5 for publication grade SVG rendering
sheet2midi export-mei examples/solo_trumpet_expressive.json -o out.mei

# Inspect tempo events, velocities, CC curves, and note counts
sheet2midi inspect out.mid
```

<details>
<summary><b>Install optional extras (PDF, neural OMR, Verovio SVG, Timestral)</b></summary>

```bash
# PDF rendering, homr neural OMR (with onnxruntime), and Verovio SVG rendering
uv pip install -e ".[pdf,omr,render]"

# Optional Timestral 5M neural expressive curves
uv pip install -e ".[timestral]"

# Check which local tools and extras are ready
sheet2midi doctor
```
</details>

<details>
<summary><b>Transcribe a multi page PDF concerto or study</b></summary>

```bash
# Run neural OMR across all pages and merge into one ScoreIR JSON
sheet2midi omr concerto.pdf -o draft.json --backend homr --dpi 300

# Validate beat sums, ranges, accidentals, and ties
sheet2midi validate draft.json

# Optional: audit cropped system strips with Pixtral Vision and save a patch
MISTRAL_API_KEY=... sheet2midi repair draft.json --images pages/*.png -o repaired.json

# Compile to expressive MIDI and Verovio MEI 5
sheet2midi convert repaired.json -o concerto.mid --profile trumpet_bb --strict
sheet2midi export-mei repaired.json -o concerto.mei
```
</details>

<details>
<summary><b>Convert polyphonic two staff piano scores</b></summary>

```bash
sheet2midi convert examples/piano_polyphonic.musicxml -o piano.mid --strict
sheet2midi convert examples/bach_prelude_c_bwv846.json -o bwv846.mid --strict
sheet2midi convert examples/satie_gymnopedie_1.json -o satie.mid --strict
```
</details>

## 🧠 How it works

```mermaid
flowchart LR
  A["PDF, PNG, MusicXML, MXL"] --> B["Ingest<br/>(homr / Audiveris / XML)"]
  B --> C["Universal ScoreIR<br/>(exact Fractions)"]
  C --> D["Validator<br/>(beats, ties, range)"]
  D --> E["Expressive Realizer<br/>(dynamics, tempo, ornaments)"]
  E --> F["SMF Type 1 MIDI<br/>(CC11, CC64, CC68)"]
  D --> G["MEI 5 & MusicXML<br/>(Verovio SVG ready)"]
```

| Module | Responsibility |
|---|---|
| `schema.py` | Universal `ScoreIR` dataclasses with exact `Fraction` timing and expressive layers |
| `profiles.py` | 14 instrument profiles (`piano`, `trumpet_bb`, `trumpet_c`, `violin`, `cello`, `flute`, `clarinet_bb`, `horn_f`, `trombone`, `guitar`, `choir`, etc.) |
| `ingest/` | MusicXML / MXL parser, PDF renderer (`pypdfium2`), `homr` / `Audiveris` OMR adapters, and Pixtral Vision patcher |
| `verify/` | Deterministic invariant validator, MusicXML & MEI 5 exporters, Verovio Bravura SVG renderer, and golden backtest runner |
| `realize/` | Repeat unroller, dynamic & `CC11` / `CC64` / `CC68` planner, tempo curve engine, ornament expander, and optional Timestral 5M adapter |
| `midi/` | Pure stdlib SMF Format 1 writer, parser, structural verifier, inspector, and optional FluidSynth WAV preview |
| `train/` | Needleman Wunsch score to MIDI aligner, synthetic dataset generator, and PyTorch multi quantile fine tuning loop |

## ⌨️ CLI reference

| Command | What it does |
|---|---|
| `sheet2midi convert <in> -o <out.mid>` | Compile score to expressive SMF Type 1 MIDI (`--profile`, `--bpm`, `--humanize`, `--strict`, `--save-ir`, `--curve-model timestral-5m`) |
| `sheet2midi export-mei <in> -o <out.mei>` | Export `ScoreIR` or MusicXML to Verovio ready MEI 5 XML with `xml:id` anchors and `tstamp` breath marks |
| `sheet2midi export-xml <in> -o <out.musicxml>` | Export clean round trip MusicXML with dotted rhythms, articulations, slurs, fermatas, and breath marks |
| `sheet2midi validate <in>` | Run deterministic musical invariant checks (`--json`) |
| `sheet2midi omr <pdf> -o <out.json>` | Run neural OMR (`homr` or `audiveris`) across single or multi page PDFs and merge into `ScoreIR` |
| `sheet2midi repair <score> --images <...>` | Audit cropped system strips with Vision LLM and apply structured JSON corrections |
| `sheet2midi inspect <file.mid>` | Inspect tracks, tempo map, velocities, CC curves, and note counts (`--json`) |
| `sheet2midi batch <in_dir> -o <out_dir>` | Batch convert directories of scores with summary reporting |
| `sheet2midi backtest [target]` | Run symbolic round trip and golden fixture regression checks |
| `sheet2midi doctor` / `profiles` | Check installed optional dependencies and list built in instrument profiles |

## 🤖 Agent skills

Two standalone, instrument agnostic skills ship under `skills/`:

* [skills/sheet-to-score-ir/SKILL.md](skills/sheet-to-score-ir/SKILL.md): Render PDF pages, run OMR, inspect scans with Vision, apply JSON patches, validate invariants, and run Verovio SVG round trip checks.
* [skills/score-ir-to-rich-midi/SKILL.md](skills/score-ir-to-rich-midi/SKILL.md): Select instrument profiles, export SMF Type 1 rich MIDI, and audit output telemetry with `sheet2midi inspect`.

## 📊 Research & benchmarks

* [docs/research/01-backtest-and-timestral-eval.md](docs/research/01-backtest-and-timestral-eval.md): Symbolic backtest results across 379 real scores, paired OMR vs ground truth evaluation, and zero shot `Timestral-5M` measurements.
* [docs/research/02-finetuning-iteration.md](docs/research/02-finetuning-iteration.md): Fixes for rolling window variance collapse, meter aware covariates, `symmetric_averaging` alignment, and 35 etude fine tuning benchmarks.
* `benchmarks/eval_timestral.py`: Reproducible benchmark comparing baseline realization against live `Timestral-5M` forecasts.

## 🧪 Running tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 -m sheet2midi backtest --golden benchmarks/golden_fixtures.json
```

---

<p align="center">
  Built for <a href="https://trumpetrank.com">TrumpetRank</a> and open sourced under the <a href="LICENSE">Apache License 2.0</a> (see <a href="NOTICE">NOTICE</a> for optional third party runtimes).
</p>
