<p align="center">
  <img src="docs/assets/logo-light.svg" alt="sheet2midi" width="560">
</p>

<p align="center">
  <b>Turn PDFs, scanned sheet music, and MusicXML into expressive MIDI and printable digital notation.</b><br>
  Reads your sheets accurately, checks every measure for rhythm mistakes, and exports playable files without sending your music to a server.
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

<p align="center"><sub>Sample sheet music engraved straight from <code>examples/solo_trumpet_expressive.json</code> using <code>sheet2midi export-mei</code> and Verovio Bravura.</sub></p>

---

### Try It Live in Your Browser

Open **[sheet2midi Studio on GitHub Pages](https://gabrielrw.github.io/sheet2midi/)** to turn PDFs, photos of sheet music, MusicXML (`.musicxml`, `.xml`), compressed MXL (`.mxl`), or ScoreIR JSON (`.json`) into expressive MIDI files right inside your browser.

In plain terms: nothing you upload ever leaves your computer, and there is no server bill or sign up. The first time you scan a PDF or photo, the page downloads the AI sheet reader once (`107.5 MB`, shown with a progress bar) and saves it locally in your browser cache for instant reuse. You can preview the engraved score, listen with the built in audio player, and download MIDI, MusicXML, or MEI 5. As of `v0.7.1`, the live Studio also stitches multi page, multi instrument scores (like voice plus piano) cleanly while protecting solo parts from being accidentally split.

### 📰 What's new

In plain terms, this section tracks the biggest improvements from each release so you can quickly see what got better.

* **v0.7.2** · **97.07% live rhythmic accuracy with zero LLMs:** Added Stage 1 deterministic cleanup (per staff primary voice detection, guarded interior whole rest sync, complementary same staff voice rebalancing, secondary `<forward>` clamping, orphan sub beam repair, and beamed tuplet restoration `3:2` through `12:8`) plus **beat constrained Viterbi decoding** over `homr`'s own top K rhythm probabilities. On 5 real scanned scores (11 live page images, 444 measures), valid beat sum accuracy climbed from **`93.0%` (`51` errors)** to **`95.7%` (`26` errors)** to **`97.1%` (`17` errors; `98.2%` on vintage multi page PDFs)** with zero dropped notes and essentially zero extra runtime (`105.2s` vs `101.0s`).
* **v0.7.1** · **Upgraded multi page reading and verified benchmark vs `sheet-music-thing`:** Fixed a bug where multi page PDFs dropped the second instrument (such as piano accompaniment) after page 1, added automatic MusicXML cleanup and smarter split bar checking, fixed compound duplet restoration in both the instrumented scanner and the live browser app, and made PDF rendering safer and smoother. On 5 real scanned scores (11 cached `homr` pages), `sheet2midi` jumped from `1,214` to **`2,092` pitched notes kept** (recovering **137 lost piano measures**), reaching **`93.0%` valid beat accuracy** (`51` errors) vs `sheet-music-thing` at **`90.9%`** (`80` errors, `2,039` notes).
* **v0.7.0** · Added **100% browser `homr` OMR** on GitHub Pages (zero uploads, cached `107.5 MB` one time download with live MB progress bar), minimal 3 card Studio UI, piano humanize and syncopated `CC64` lag auto pedal toggle, **caesura (`//`) detection and pause playback**, **compound meter duplet (`2:3`) restoration**, partial secondary cue voice tolerance, and plain English rhythm diagnostics.
* **v0.6.0** · Added local single staff SMT OMR backend (`--backend smt`), instrumented `homr` confidence extraction, structured `experiments/` registry, and automated CI and tag driven release workflows.
* **v0.5.0** · Added **Verovio ready MEI 5 export** (`sheet2midi export-mei`) with stable `xml:id` note and measure anchors, `tstamp` breath marks placed cleanly after notes, slurs, dynamics, articulations, and fermatas.
* **v0.4.5** · Unified syncopated `CC64` piano pedaling across baseline and Timestral realization, plus grand staff dynamic inheritance and Bach BWV 846 / Satie Gymnopédie No. 1 fixtures.
* **v0.4.2** · Added `mistralai/Timestral-5M` residual expressive curves (quantile sampling, tempo rubato, `CC11` bloom, and phrase breaths) with rolling window crossfade.

## ✨ Key features

Think of `sheet2midi` as a careful music engraver and performer rolled into one tool. First it reads your sheet music into exact fractions (so triplets and dotted notes never drift out of sync). Next it double checks every measure for math mistakes. Finally it turns the notes into a lively, human sounding MIDI performance or clean digital notation.

* 🎼 **Universal `ScoreIR` with exact rational timing.** Stores notes, rests, ties, repeats, endings, slurs, dynamics, ornaments, grace notes, breath marks, lyrics, and pedal marks using Python's exact `Fraction` math so rhythms never lose precision.
* 📄 **PDF and photo OMR pipeline.** Turns scanned pages into digital notes using `homr` or `Audiveris`, joins multiple pages and multiple instruments cleanly, repairs common scan glitches automatically, and supports optional Vision LLM (`Pixtral` / Mistral) or manual JSON patching.
* 🎺 **Expressive SMF Type 1 MIDI realization.** Instead of flat robotic notes, it shapes `ppp` through `fff`, `fp`, `sfz`, hairpins, `rit.` / `accel.` / `a tempo` tempo bends, trills, turns, mordents, smooth slurred legato (`CC68`), breath volume (`CC11` / `CC1`), piano sustain pedal (`CC64`), transposition, and 14 built in instrument profiles.
* 🖋️ **Publication grade Verovio MEI 5 and MusicXML export.** Saves clean digital notation that opens cleanly in notation apps or renders sharp SVG sheet music in any web browser.
* ✅ **Deterministic musical invariant validator.** Flags wrong measure beat counts, broken ties, unclosed slurs, out of range pitches, double accidentals, and suspicious octave jumps before you export (`--strict`).
* 🧠 **Optional Timestral 5M neural phrasing.** Lets you plug in an optional Mistral `Timestral-5M` model for learned rubato, phrasing, and dynamic swells, alongside pure stdlib score to MIDI alignment and fine tuning scripts.
* 🤖 **Agent ready.** Includes two step by step guides under `skills/` that teach AI coding assistants how to scan, double check, and export scores reliably.
* 📦 **Zero mandatory dependencies.** The core engine needs nothing beyond Python 3.9+ itself, making it lightweight and easy to run locally or inside a browser via WebAssembly.

## 🚀 Get started

If you just want to try `sheet2midi` on your computer, these four commands install the core tool, check a sample trumpet piece for errors, convert it into an expressive MIDI file, and print out what ended up inside the MIDI.

```bash
git clone https://github.com/GabrielRw/sheet2midi.git
cd sheet2midi
pip install -e .

# Check the included trumpet piece for rhythm or pitch mistakes
sheet2midi validate examples/solo_trumpet_expressive.json

# Turn it into a lively MIDI file (stops if any mistake is found)
sheet2midi convert examples/solo_trumpet_expressive.json -o out.mid --strict

# Save clean digital notation ready for browser SVG engraving
sheet2midi export-mei examples/solo_trumpet_expressive.json -o out.mei

# Print tempo changes, loudness range, controller curves, and note counts
sheet2midi inspect out.mid
```

<details>
<summary><b>Install optional extras (PDF, neural OMR, Verovio SVG, Timestral)</b></summary>

The core package only reads MusicXML, MXL, and JSON. Install these extras when you also want to scan PDFs or photos, draw SVG sheet music, or run neural phrasing.

```bash
# PDF rendering, homr neural OMR (with onnxruntime), and Verovio SVG rendering
uv pip install -e ".[pdf,omr,render]"

# Optional Timestral 5M neural expressive curves
uv pip install -e ".[timestral]"

# Show which optional tools are installed and ready on your machine
sheet2midi doctor
```
</details>

<details>
<summary><b>Transcribe a multi page PDF concerto or study</b></summary>

These steps scan every page of a PDF, stitch all parts together, check for mistakes, optionally let a Vision model fix hard bars, and export both playable MIDI and printable MEI 5.

```bash
# Scan all pages and join them into one clean ScoreIR JSON file
sheet2midi omr concerto.pdf -o draft.json --backend homr --dpi 300

# Check every measure for beat count, range, accidental, and tie errors
sheet2midi validate draft.json

# Optional: send cropped system strips to Pixtral Vision and save fixes
MISTRAL_API_KEY=... sheet2midi repair draft.json --images pages/*.png -o repaired.json

# Export expressive MIDI and Verovio ready MEI 5
sheet2midi convert repaired.json -o concerto.mid --profile trumpet_bb --strict
sheet2midi export-mei repaired.json -o concerto.mei
```
</details>

<details>
<summary><b>Convert polyphonic two staff piano scores</b></summary>

These sample piano files show how `sheet2midi` handles both hands, chords, voices, and pedal marks together.

```bash
sheet2midi convert examples/piano_polyphonic.musicxml -o piano.mid --strict
sheet2midi convert examples/bach_prelude_c_bwv846.json -o bwv846.mid --strict
sheet2midi convert examples/satie_gymnopedie_1.json -o satie.mid --strict
```
</details>

## 🧠 How it works

Every file follows the same four easy stages: **read the sheet**, **store it with exact math**, **check for mistakes**, and **either play it expressively (MIDI) or draw it cleanly (MEI 5 / MusicXML)**. Keeping one clean internal format in the middle makes every bug easier to spot and fix once instead of five times.

```mermaid
flowchart LR
  A["PDF, PNG, MusicXML, MXL"] --> B["Ingest<br/>(homr / Audiveris / XML)"]
  B --> C["Universal ScoreIR<br/>(exact Fractions)"]
  C --> D["Validator<br/>(beats, ties, range)"]
  D --> E["Expressive Realizer<br/>(dynamics, tempo, ornaments)"]
  E --> F["SMF Type 1 MIDI<br/>(CC11, CC64, CC68)"]
  D --> G["MEI 5 & MusicXML<br/>(Verovio SVG ready)"]
```

| Module | What it does in plain language |
|---|---|
| `schema.py` | Defines the internal sheet music blueprint (`ScoreIR`) using exact fractions for every beat and mark |
| `profiles.py` | Stores comfortable ranges, transpositions, and playing styles for 14 instruments (`piano`, `trumpet_bb`, `violin`, `cello`, `flute`, `choir`, and more) |
| `ingest/` | Reads MusicXML and MXL files, converts PDF pages smoothly, runs `homr` / `Audiveris` / `SMT` scanners, cleans up scan glitches, and stitches multi page, multi part scores |
| `verify/` | Checks rhythm and pitch rules, exports clean MusicXML and MEI 5, draws SVG sheet music with Verovio, and runs golden regression tests |
| `realize/` | Unfolds repeats, expands trills and grace notes, plans dynamics, tempo curves, `CC11` breath, `CC64` pedal, `CC68` legato, and optional Timestral 5M phrasing |
| `midi/` | Writes, reads, checks, and inspects standard MIDI files with pure Python (no external libraries required) |
| `train/` | Aligns scores with real MIDI performances and runs optional PyTorch fine tuning |

## ⌨️ CLI reference

Every command below works from your terminal after installing `sheet2midi`. Most commands accept `--json` when you want machine readable output for scripts or apps.

| Command | What it does |
|---|---|
| `sheet2midi convert <in> -o <out.mid>` | Turn any supported score into an expressive MIDI file (`--profile`, `--bpm`, `--humanize`, `--strict`, `--save-ir`, `--curve-model timestral-5m`) |
| `sheet2midi export-mei <in> -o <out.mei>` | Save clean MEI 5 notation ready for Verovio SVG rendering |
| `sheet2midi export-xml <in> -o <out.musicxml>` | Save clean round trip MusicXML notation |
| `sheet2midi validate <in>` | Check beat counts, ties, slurs, ranges, and accidentals (`--json`) |
| `sheet2midi omr <pdf> -o <out.json>` | Scan single or multi page PDFs with `homr` or `audiveris` and stitch all parts into one `ScoreIR` |
| `sheet2midi repair <score> --images <...>` | Send cropped system images to a Vision LLM to catch and patch hard scan mistakes |
| `sheet2midi inspect <file.mid>` | Show tracks, tempo map, velocities, CC curves, and note counts (`--json`) |
| `sheet2midi batch <in_dir> -o <out_dir>` | Convert a whole folder of scores at once and print a summary |
| `sheet2midi backtest [target]` | Run safety checks against saved golden scores to catch regressions |
| `sheet2midi doctor` / `profiles` | Check which optional extras are installed and list all 14 instrument profiles |

## 🤖 Agent skills

Agent skills are plain markdown playbooks that tell AI coding assistants (like Claude, Codex, or Antigravity) the exact best order of steps for a job so they do not guess or skip checks. Two standalone playbooks are included under `skills/`:

* [skills/sheet-to-score-ir/SKILL.md](skills/sheet-to-score-ir/SKILL.md): How to turn a PDF into a clean, visually checked `ScoreIR` (render pages, run OMR, inspect scans, patch errors, validate beats, and check rendered SVG pages).
* [skills/score-ir-to-rich-midi/SKILL.md](skills/score-ir-to-rich-midi/SKILL.md): How to pick the right instrument profile, export expressive MIDI, and verify the finished MIDI file with `sheet2midi inspect`.

## 📊 Research & benchmarks

We test every major change against real scanned sheets and real digital scores so we know what actually improves accuracy and musicality (and we keep the full numbers, including honest trade offs, right in the repo).

### `sheet2midi` v0.7.2 progression vs `sheet-music-thing` (5 real scanned scores)

Across the same 5 real scanned scores (3 multi page voice and piano vintage PDFs, Charlier *Solo de Concours* JPG, and Brandt *Concertpiece No. 2* PDF p1; 11 pages total), `sheet2midi` v0.7.2 cuts rhythmic beat sum errors by **79%** compared with `sheet-music-thing` (`80` down to **`17`**) with zero LLMs and zero latency overhead.

In plain language, **beat constrained Viterbi decoding** stops the sheet reader from guessing blindly at each note one by one. Whenever a measure does not add up to its time signature, it checks `homr`'s own top runner up rhythm probabilities and picks the smallest change that makes the measure add up cleanly (never touching already valid bars or swapping voices that Stage 1 rebalances losslessly). Note that this metric measures **rhythmic beat sum validity**, not ground truth pitch F1 against a manually engraved reference score.

| Pipeline | Measures kept | Valid beat sum rate | Failed measures | Beat sum errors | Pitched notes kept |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `sheet-music-thing` (`MITNC-1.1`) | 461 | 90.89% | N/A | 80 | 2,039 |
| `sheet2midi` before (`v0.7.0`) | 307 | 92.51% | N/A | 37 | 1,214 |
| `sheet2midi` (`v0.7.1` sanitize & stitch) | 444 | 93.02% | 31 | 51 | 2,092 |
| `sheet2midi` (`v0.7.2` Stage 1 deterministic) | 444 | 95.72% | 19 | 26 | 2,093 |
| **`sheet2midi` (`v0.7.2` Stage 1 + Viterbi)** | **444** | **97.07%** | **13** | **17** | **2,093** |

* Vintage multi page PDFs (`390` measures): **`98.21%`** valid (`7` failed, `8` errors).
* Solo brass (`54` measures): **`88.89%`** valid (`6` failed, `9` errors).

Read the full plain language reports:

* [docs/research/03-omr-sanitization-and-stitching-benchmark.md](docs/research/03-omr-sanitization-and-stitching-benchmark.md): Plain language breakdown of `sheet2midi` vs `sheet-music-thing`, Stage 1 cleanup, beat constrained Viterbi decoding, and why image contrast TTA was tested and reverted ([manifest v0.7.1](experiments/2027-01-02_omr_sanitization_vs_sheet_music_thing.json), [Stage 1](experiments/2027-01-02_stage1_voice_rebalance_and_tuplets.json), [Viterbi](experiments/2027-01-02_beat_constrained_logit_decoding.json)).
* [docs/research/01-backtest-and-timestral-eval.md](docs/research/01-backtest-and-timestral-eval.md): Symbolic backtest results across 379 real scores, paired OMR vs ground truth evaluation, and zero shot `Timestral-5M` measurements.
* [docs/research/02-finetuning-iteration.md](docs/research/02-finetuning-iteration.md): Fixes for rolling window variance collapse, meter aware covariates, `symmetric_averaging` alignment, and 35 etude fine tuning benchmarks.
* `benchmarks/eval_timestral.py`: Reproducible benchmark comparing baseline realization against live `Timestral-5M` forecasts.

## 🧪 Running tests

These tests double check every parser, sanitizer, stitcher, validator, MIDI writer, and golden score fixture so updates cannot silently break timing or drop notes.

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 -m sheet2midi backtest --golden benchmarks/golden_fixtures.json
```

---

<p align="center">
  Built for <a href="https://trumpetrank.com">TrumpetRank</a> and open sourced under the <a href="LICENSE">Apache License 2.0</a> (see <a href="NOTICE">NOTICE</a> for optional third party runtimes).
</p>
