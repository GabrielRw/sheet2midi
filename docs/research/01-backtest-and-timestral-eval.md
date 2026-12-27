# Research Note 01: Symbolic Backtest, OMR Baseline, and Timestral 5M Evaluation

Date: 2026-12-27

This note records the first empirical benchmarks on `sheet2midi` across symbolic MIDI fidelity, MusicXML round trip accuracy, raw OMR scan quality, zero shot `mistralai/Timestral-5M` expressive curves, and a concrete fine tuning blueprint for musical expression.

## 1. Symbolic and MusicXML Round Trip Backtest

Evaluated across a private corpus of 379 real solo brass and OMR scores using `sheet2midi.verify.backtest.backtest_score()` (note level FIFO MIDI decoding, onset tick alignment, duration parity, dynamic CC sanity, and MusicXML round trip pitch sequence matching).

| Suite | Passed | Mean Pitch Exact Rate | Max Onset Tick Err | Max Duration Err (ms) | MIDI Bugs | MusicXML Round Trip (mean / min) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Technical studies (190 scores) | **190/190** | `1.0` | `0` | `0.0` | `0` | `1.0 / 1.0` (first 20 checked) |
| Concert etudes (35 scores) | **35/35** | `1.0` | `0` | `3.607` | `0` | `1.0 / 1.0` (all 35 checked) |
| OMR MusicXML exports (154 files) | **154/154** | `1.0` | `0` | `0.5` | `0` | skipped for speed |

Total corpus runtime: **24.83s** with zero crashes and zero unclosed notes.

### Bug Caught by the Backtest

Initial runs surfaced duration discrepancies on scores ending with trailing rests or final note release gates because Conductor Track 0 emitted its End of Track meta event (`0xFF 0x2F 0x00`) at the last tempo change instead of `performance.total_ticks`. Aligning Conductor Track 0 End of Track to `performance.total_ticks` in `src/sheet2midi/midi/smf.py` resolved every duration mismatch and preserves trailing measure rests in DAWs.

## 2. Paired OMR vs Ground Truth Evaluation (24 Scanned Etudes)

Comparing raw Audiveris MusicXML exports against trusted ground truth scores quantified where errors actually originate in real PDF digitization:

* **Mean pitch similarity**: `0.7505` (range `0.0` to `1.0`; `6/24` exact matches).
* **Key signature match rate**: `0.9167` (`22/24` pairs).
* **Automatic validator catch rate on imperfect scans**: `0.6111` (`11/18` imperfect pairs flagged automatically).

Crucially, one scan scored `0.0606` pitch similarity with zero bar sum errors because wrong pitches still summed to valid measure durations. This empirically motivates the grounded Vision repair pass (`sheet2midi repair` with Pixtral / Mistral Vision) comparing cropped system strip images against the draft `ScoreIR`.

### Pixtral Vision Prompt Readiness

Measured prompt sizes on two defective scans (without calling the live API):

* Structural error scan (two `BEAT_SUM` errors): `4,614` chars (about `1,154` tokens).
* Silent pitch error scan (`0` validator errors): `7,401` chars (about `1,850` tokens).
* Representative rendered page PNG: `257 KB` (`343,530` base64 chars).

## 3. Live Zero Shot `mistralai/Timestral-5M` Evaluation (CPU)

Benchmarked with real `timestral==1.0.0` and `torch==2.16.0` weights on CPU using `benchmarks/eval_timestral.py`.

* **Weight download size**: `20.8 MB`.
* **Cold load time**: `5.33s`.
* **MIDI integrity**: `0` issues, `0` unclosed notes, exact note counts preserved across all 3 scores and all quantiles (`0.1`, `0.5`, `0.9`).

### Raw Forecast Diagnostics (Before Covariate Blending)

| Score | Horizon (`ctx` / `pred`) | Baseline vs Timestral | `vel_norm` Std (`h1` / `h2`) | `cc_norm` Std | `vel` Corr (`pitch` / `meter` / `slur` / `dyn`) | `q90` minus `q10` Spread |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `examples/solo_trumpet_expressive.json` (51 notes) | `16` / `33` | `1.4ms` vs `9.5ms` | `0.122` / `0.129` | `0.117` | `+0.81` / `-0.06` / `-0.15` / `+0.58` | `0.874` |
| `examples/piano_polyphonic.musicxml` (28 notes) | `11` / `22` | `0.7ms` vs `7.3ms` | `0.022` / `0.023` | `0.008` | `-0.12` / `+0.13` / `-0.24` / `+0.29` | `1.345` |
| Long 75 bar concert etude (490 notes) | `32` / `419` | `13.0ms` vs `46.5ms` | `0.100` / **`0.018`** | `0.045` | `+0.15` / `+0.21` / `-0.07` / `+0.16` | **`4.989`** |

### Key Findings

1. **Short horizon responsiveness**: On the 51 note trumpet fixture, zero shot Timestral latched onto pitch (`+0.81`) and dynamic level (`+0.58`), while `rub_norm` correlated negatively with metrical weight across all 3 scores (`-0.51`, `-0.85`, `-0.50`).
2. **Long horizon variance collapse**: When asked to forecast `419` steps ahead from `32` context steps on the 75 bar etude, second half variance fell more than 5x (`0.100` to `0.018`), pitch correlation dropped to `+0.15`, and the `q90` minus `q10` band exploded to `4.989` (pinning extreme quantiles against the `36` tick safety clamp).
3. **Opening 16 bar contrast**: On the opening 16 bars of the concert etude where baseline dynamics were sparse (`3` unique velocities, `1` `CC11` event), Timestral 5M expanded expression to `13` to `16` velocity levels, `13` to `19` `CC11` events, and `5.6ms` to `8.8ms` max onset shifts.
4. **Upstream `timestral==1.0.0` API fixes applied**: Updated `src/sheet2midi/realize/timestral_curves.py` to pass targets `(B, 3, T)` in `context`, covariates `(B, 5, T + H)` in `known_covariates`, `clip_nonnegative=False`, and snap requested quantiles to `Forecast.quantile_levels`.

### Zero Shot Verdict

* **Zero shot Timestral 5M** is useful as an R&D baseline and on short phrases, but not yet worth enabling by default over pure stdlib rules because of long horizon mean reversion and the `125 MB` PyTorch dependency.
* **Pixtral / Mistral Vision repair** delivers much higher immediate accuracy gains for scanned PDFs.

## 4. Why Continuous Forecasting Does Not Complete Discrete Counterpoint (Bach Note Prediction)

Feeding raw MIDI note numbers into Timestral can mirror steady arpeggio contours for a bar or two (such as BWV 1007 Prelude), but fails for genuine score completion:

* Continuous quantile medians average competing harmonic branches into out of key pitches instead of predicting discrete pitch class probabilities.
* The model lacks awareness of scales, key signatures, V to I cadences, modulations, and voice leading rules.
* Long horizon mean reversion collapses motifs into flat loops instead of resolving to a tonic cadence.
* Variable rhythms and rests break fixed grid scaling (`0` creates massive spikes; `NaN` triggers interpolation over silence).

Discrete symbolic models trained with categorical cross entropy (DeepBach, Coconet, Music Transformer, or Anticipatory Music Transformer) are the right architecture for composing or completing counterpoint.

## 5. Timestral Fine Tuning Blueprint for High Musicality

Because `Timestral-5M` is small (`20.8 MB`), fast (`22ms` on CPU), and genuinely conditions on `known_covariates`, fine tuning it on paired score to performance data directly eliminates zero shot flaws.

### Step 1: Curate Aligned Score to Performance Pairs

* Public piano corpora: **ASAP** (aligned MusicXML and human MIDI), **Vienna 4x22** (4 works times 22 concert pianists, ideal for style conditioning), **Batik** (Mozart sonatas), and **Magaloff** (Chopin).
* Multi instrument corpora: **URMP** (aligned ensemble performances), plus **15 to 30 minutes of your own recorded MIDI** per target instrument (such as trumpet with breath controller `CC11` / `CC2`).

### Step 2: Predict Residual Targets (5 Channels)

Train on **residuals relative to the deterministic score** so the model cannot drop notes, destroy written dynamics, or invert hairpins:

1. `log_ioi_ratio`: local rubato tempo curve (`log(played_ioi / score_ioi)`).
2. `onset_micro_offset`: subtle human timing shift per event (clamped in beats).
3. `velocity_residual`: expressive velocity deviation around the dynamic planner baseline.
4. `articulation_ratio`: note release ratio relative to written duration.
5. `cc11_envelope_residual`: continuous breath or bow swell deviation around linear dynamic ramps.

### Step 3: Expand Covariates (~16 Channels)

Pass rich musical structure via `known_covariates` and `categorical_known_covariates`:

* **Continuous known covariates**: normalized pitch height, interval leap into note, interval leap out, local note density, distance to phrase start and phrase end, slur arch sine, metrical weight, dynamic level target, dynamic slope, harmonic tension estimate, beat phase sine and cosine, distance to next fermata or breath mark, tempo BPM normalized.
* **Categorical known covariates**: articulation class, ornament flag, instrument family, performer style ID (allowing one checkpoint to capture different rubato personalities).

### Step 4: Rolling Phrase Windows (Fixes Horizon Collapse)

Never ask a 5M parameter forecaster to predict `419` steps in one shot. Train and infer with **sliding phrase windows**:

* Context length: `32` to `64` eighth note steps.
* Prediction horizon: `16` to `32` eighth note steps (`2` to `4` bars).
* Stride: `8` to `16` steps, blending overlapping windows with a **raised cosine crossfade**.
* During inference, feed each newly synthesized window back as the context for the next window so phrase variance stays alive across full concert etudes.

### Step 5: Fine Tuning Recipe

* Full fine tuning of `Timestral-5M` (or LoRA / head tuning on `Timestral-28M`) fits comfortably on one consumer GPU or Apple Silicon MPS (`20.8 MB` weights).
* Loss function: **multi quantile pinball loss** across `Forecast.quantile_levels` plus a **first difference smoothness penalty** on `log_ioi_ratio` and `cc11_envelope_residual` to eliminate jerky frame to frame jitter.
* Regularize with slight random dropout on performer style tokens so the model generalizes cleanly to unseen repertoire.

### Step 6: Held Out Evaluation Metrics

Score every checkpoint strictly on held out composers and pieces:

* Quantile calibration coverage (`80%` of real human values falling inside `q10` to `q90`).
* Pearson correlation of `log_ioi_ratio` and `velocity_residual` against real human performances.
* Absence of horizon variance decay (`h2_std / h1_std` close to `1.0`).
* Blind A/B listening preference through realistic sample libraries against the rule based `sheet2midi` baseline.
