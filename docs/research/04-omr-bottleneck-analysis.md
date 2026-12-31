# OMR Bottleneck and Model Improvement Analysis

Date: 2026-12-30

## Executive Summary

Across our recent audits of Brandt Concertpiece No. 2 (Op. 12), Brandt Concertpiece No. 1 (Op. 11), and Oskar Böhme Concerto (Op. 18), the vast majority of transcription errors passed `BEAT_SUM` validation silently. The problem is not simply that one model occasionally guesses wrong. Five compounding bottlenecks drive nearly every error:

1. **Engraving style shift combined with severe resolution loss** inside `homr`'s `1280 x 256` grayscale TrOmr input window.
2. **Greedy decoding discards model uncertainty**, while our validation pipeline treated `BEAT_SUM == 0` as a stop signal.
3. **Context free single staff decoding**, with no memory across barlines, key signature harmony, or repeated musical motifs.
4. **Brittle layout segmentation (`SegNet`) and tuplet stripping**, which confuse Ossia pairs with piano grand staves and drop irregular subdivisions.
5. **Compressed, low resolution web PDFs**, which amplify every failure above.

## Step 1: Quantified Audit of Real Errors

### Brandt Concertpiece No. 2, Op. 12 (Zimmermann 1910 vs compressed pdfcoffee scan)

Auditing our repaired script (`patch_op12.py`) against the 300 DPI Zimmermann 1910 edition surfaced roughly 30 verified defects across 4 movements:

| Failure Category | Count | Verified Examples |
| --- | ---: | --- |
| Diatonic pitch shift (1 step or a 3rd) | 15+ bars | Mvt 1: B11 (`E4` to `G4`), B34 (`Bb5 A5` to `Ab5 G5`), B35, B48 (`Eb/D` to `Db/C`), B50, B60; Mvt 2: B20 (entire bar shifted); Mvt 3: B7, B13, B21; Mvt 4: B18, B20, B21, B44 to B48 |
| Accidental or enharmonic misread | 9 bars | Mvt 1: B14, B16, B44 (`D#5` to `D5`), B51 (`C5` to `D5` for `Cx5`), B57, B59; Mvt 2: B13 (`A#4` to `A4`), B15 (`E#4` to `F#4`); Mvt 4: B14 (`Eb5` to `E5`) |
| Rhythm, tuplet, or tie corruption | 4 bars | Mvt 1: B17 triplets; Mvt 2: B18 (`1.5 + 0.5` to `1.0 + 1.0`); Mvt 4: B43 sextuplet, B55 to B56 trill tie |
| Missing or misplaced markings | 18+ spots | Breaths, accents, marcato, tenuto, tempo words (`Meno mosso`, `Tempo I.`, `rall.`), grace notes, fermatas, dynamics |

**Key finding:** Roughly 90% of the broken bars in Brandt Op. 12 summed to an exact `4.0` or `2.0` beats, so `BEAT_SUM` validation reported zero errors and never sent them for visual review.

### Brandt Concertpiece No. 1, Op. 11 (Zimmermann 1910)

* **Page 1 Ossia corruption:** `homr` `SegNet` classified Ossia pairs as piano grand staves and merged Systems 5 and 6 into a single two staff system, dropping real solo measures.
* **Irregular tuplets dropped:** `7`, `9`, and `11` tuplets were stripped by `homr` (`Removing tuplets from measure`).
* **Archaic compound meter:** Page 4 notated `2/4 (6/8)` caused 73 `BEAT_SUM` errors because TrOmr decoded 6 eighth notes per bar under a `2/4` meter.

### Oskar Böhme Concerto, Op. 18, Mvt I, mm. 58 to 67 (Jurgenson 1899)

From `benchmarks/eval_omr_v2.py` (documented in `03-omr-v2-and-pixtral-study.md`):

* **Validator `ok` (`BEAT_SUM` errors = 0):** `true` even on the broken pre fix output.
* **Note count:** 134 / 159 (25 notes missing).
* **Strict Note F1 (pitch + onset + duration):** `0.1229`.
* **Slur F1:** `0.0000` (0 / 37).
* **Dynamic F1:** `0.0000` (0 / 2).

## Step 2: The Real Bottlenecks (Ranked by Root Cause)

### Bottleneck 1 (Primary): Engraving Style Shift and Resolution Crushing

Yes, sheet music style diversity is a major driver of our error rate. `homr` (`SegNet` + `TrOmr`) is trained mainly on clean modern synthetic engraving (MuseScore, LilyPond, PrIMuS, GrandStaff). Classical brass repertoire comes largely from 19th and early 20th century German, Russian, and French punched plates (Zimmermann, Jurgenson, Leduc, Fischer). Those plates feature:

* Denser horizontal kerning and tighter spacing between accidentals and noteheads.
* Slight ink bleed that merges crossbars inside `#` and `♮` glyphs.
* Tall curved slurs crossing stems, beams, and ledger lines.
* Alternate Ossia staves printed above the solo part.
* Historic meter spellings such as `2/4 (6/8)` or `C`.

Compounding the style gap, `homr/transformer/configs.py` forces every dewarped staff strip into **`max_width = 1280`, `max_height = 256`, 1 grayscale channel (`patch_size = 16`)**. On a dense 5 bar romantic concerto system with 80+ noteheads and 25 accidentals, each `#` or `♮` glyph is crushed down to roughly 6 to 10 pixels wide. Even a strong vision backbone loses accidental discrimination at that scale.

### Bottleneck 2: Greedy Decoding Discards Uncertainty and `BEAT_SUM` Blind Spot

Inside `homr/transformer/decoder_inference.py`, `ScoreDecoder.generate` predicts full probability logits for 6 separate heads (`out_rhythms`, `out_pitchs`, `out_lifts`, `out_positions`, `out_articulations`, `out_slurs`) plus spatial `attention`. It immediately runs greedy `argmax()` on every head and discards the logits.

Because the decoder throws away its confidence scores and our pipeline historically stopped whenever `BEAT_SUM == 0`, beat valid pitch shifts and accidental flips passed straight into production unchecked.

### Bottleneck 3: Context Free Single Staff Decoding

`Staff2Score.predict()` runs independently on each isolated staff strip with zero cross system memory. It has no awareness of:

* Barline accidental carryover consistency across a phrase.
* Key signature tonal probability (a sudden isolated `E#4` or `Cx5` in a flat key).
* Repeated rhythmic motifs whose pitch contour shifts uniformly by a step or a 3rd.

### Bottleneck 4: Brittle Layout Segmentation and Tuplet Stripping

When `SegNet` misclassifies an Ossia pair as a piano grand staff (`staff.is_grandstaff = True`), `homr/staff_parsing_tromr.py` switches between returning all symbols and filtering by `is_upper_or_has_no_position(r.position)`, silently dropping real solo trumpet notes or injecting Ossia cues. Separately, `homr/music_xml/tuplets.py` and the fixed `irregular_durations` table in `homr/transformer/vocabulary.py` fail on mixed dotted plus triplet beams and on `7`, `9`, and `11` tuplets.

### Bottleneck 5: Compressed Input PDFs

Lower quality web scans (such as compressed pdfcoffee mirrors) blur thin staff lines, turn sharp crossbars into solid blobs, and drop staccato dots before `homr` ever sees the page. Clean 300+ DPI IMSLP plates dramatically improve legibility.

## Step 3: Step by Step Improvement Roadmap

### Phase 1: Immediate, Highest ROI, Zero Retraining

1. **Expose logit confidence and entropy from `homr`.** Wrap `ScoreDecoder.generate` inside `sheet2midi` to keep top 1 minus top 2 logit margin and entropy for `out_pitchs` and `out_lifts` per bar. Any bar with low accidental or pitch confidence gets flagged even when `BEAT_SUM` equals exact `4.0`.
2. **Adaptive crop slicing before TrOmr.** Whenever a system exceeds 3 bars or high horizontal ink density, slice it into overlapping 2 bar crops before calling `Staff2Score.predict()`. Every accidental then receives 2x to 3x more horizontal pixels inside the `1280 x 256` window.
3. **Always on stacked visual diff pass.** Run Gemini 2.5 Pro on stacked original scan vs Verovio re render diff strips per system (or on every high uncertainty or high accidental bar), rather than only on `BEAT_SUM` failures.
4. **Pre OMR layout sanitizer and 300 DPI standard.** Detect and mask Ossia and piano cue staves before `SegNet`, and standardize on 300+ DPI source scans with gentle contrast and sharpening preprocessing.

### Phase 2: Musical Intelligence Verification Layer

5. **Harmonic, key, and motif consistency checker.** Run deterministic checks on the drafted `ScoreIR` before publishing:
   * Flag out of key chromatic outliers (especially isolated `E#`, `B#`, `Cb`, `Fb`, or double sharps).
   * Match repeated rhythmic motifs inside a movement and flag pairs whose melodic contour is identical except for a uniform 1 step or 3rd offset.
   * Flag abrupt dynamic, slur, or breath placement anomalies (`BREATH_MID_TIE`, `SUSPICIOUS_OFFBEAT_DYNAMIC`, `SUSPICIOUS_ASYMMETRIC_BAR_END`).

### Phase 3: Purpose Built Model Fine Tuning and Data Flywheel

6. **Fine tune a compact OMR backbone (SMT++ or `homr`'s ConvNeXt plus Transformer), not a large general VLM.** General purpose VLMs are expensive and prone to hallucination without visual diffs, whereas compact encoder decoder OMR architectures are far cheaper and more accurate once exposed to the target domain.
   * **Multi style synthetic corpus:** Render brass and orchestral MusicXML and MEI parts across 6+ engraving fonts (Bravura, Leland, Petaluma, Gonville, Emmentaler, Opus).
   * **Vintage plate augmentations:** Simulate ink bleed, uneven staff line thickness, slur and stem collisions, crowded ledger lines, slight rotation skew, scan grain, Ossia layouts, and irregular tuplets (`5`, `6`, `7`, `9`, `11`).
   * **Closed loop data flywheel:** Every bar Gabriel flags via the new Admin Bar Audit Tool in TrumpetRank (`bar_flags` in D1), once verified and repaired against the original plate, gets exported as a golden `(original_bar_crop, corrected_ScoreIR)` pair into our evaluation benchmark and fine tuning set.

## Phase 1 Implementation and Real Scan Verification

Implemented in [homr_instrumented.py](file:///Volumes/Crucial%20X9/Development/New%20Projects/sheet2midi/src/sheet2midi/ingest/homr_instrumented.py) and wired into `omr.py`, `validator.py`, `vision_repair.py`, and `cli.py` without modifying any files inside `.venv/lib/python3.12/site-packages/homr/`.

* **Logit confidence extraction (default ON):** Captures top 1 and top 2 probabilities, margins, and entropy from `out_rhythms`, `out_pitchs`, and `out_lifts` on every TrOmr decode step, emits `OMR_LOW_CONFIDENCE` warnings in `validate_score`, and injects exact `top1 vs top2` uncertainty hints into Gemini and Pixtral visual diff prompts.
* **Adaptive overlapping staff slicing (kept opt in via `--slice`):** Slices wide dewarped staves with a prepended clef and key header and merges overlap bars by highest mean confidence.
* **Solo protection (`--solo`) and scan preprocessing (`--preprocess`):** Guards against Ossia cue staves being misclassified as grand staves.
* **Always on visual diff (`--always-visual-diff`):** Runs stacked original vs Verovio diff strips on every system in Pass 1.

### Real Scan Test: Brandt Concertpiece No. 2, Op. 12, Page 5 (Zimmermann 1910, 300 DPI)

| Metric | Whole Staff (`confidence=True`, default) | Experimental Slicing (`--slice`) |
| --- | ---: | ---: |
| Staves parsed / sliced | 9 / 0 | 9 / 9 |
| Score measures / total notes | 46 / 293 | 44 / 296 |
| `BEAT_SUM` errors | 2 (`m18, m27`) | 9 (`m8, m9, m18, m20, m21, m22, m26, m32, m41`) |
| `OMR_LOW_CONFIDENCE` warnings | 8 (`m14..m18, m22, m23, m40`) | 10 (`m8, m15..m17, m19..m21, m26, m27, m44`) |
| Beat valid measures caught silently | **7** (`m14, m15, m16, m17, m22, m23, m40`) | **6** (`m15, m16, m17, m19, m27, m44`) |

Two practical findings emerged immediately:

1. **Confidence tracking works as designed:** On the whole staff run, it flagged 7 beat valid measures including the dense accidental cluster around `m14` to `m18`, and on the sliced run it caught a razor thin pitch ambiguity (`m8`: `C5` vs `D5`, `pitch_margin = 0.0319`).
2. **Naive mid staff slicing hurts continuity today:** Cutting blindly across all 9 staves increased `BEAT_SUM` errors from 2 to 9 and dropped 2 measures because TrOmr struggles with synthetic white pad header splices. Accordingly, confidence extraction stays ON by default while `--slice` remains opt in until barline aligned slicing replaces fixed aspect ratio cuts. Note also that `conf_total_measures` (40) lags `score_measures` (46) on whole staff runs because `homr` expands multirests (`rest_5m`, `rest_3m`) after decoding.

## Phase 3 Clean Dataset Blueprint

Yes, fine tuning a compact OMR backbone (such as SMT++ or `homr`'s ConvNeXt plus Transformer) absolutely requires a clean, noise free dataset. Raw OMR output cannot train a better model because it teaches the model its own mistakes. The cleanest, most practical architecture uses two tiers:

### Tier 1: Clean Synthetic Multi Engraving Corpus (10,000 to 50,000+ strips, 0% label noise)

Start from verified digital symbolic scores (our 1,100+ verified TrumpetRank scores plus public domain MusicXML and MEI corpora such as OpenScore, KernScores, GrandStaff, and PrIMuS). Render every staff strip through Verovio and LilyPond across 6+ engraving fonts (Bravura, Leland, Petaluma, Gonville, Emmentaler, Leipzig), then apply controlled 19th century plate augmentations: ink bleed between sharp and natural crossbars, uneven staff line thickness, slur and stem crowding, slight skew, paper grain, low JPEG compression, Ossia layouts, and irregular tuplets (`5`, `6`, `7`, `9`, `11`). Because labels come directly from the digital symbolic score, ground truth accuracy is 100%.

### Tier 2: Gold Real Vintage Calibration and Evaluation Set (150 to 300 real bars, ~20 pages)

Build a compact, hand verified real plate dataset from our audited Zimmermann, Jurgenson, Leduc, and Fischer scans, continuously fed by every bar you flag with the TrumpetRank Admin Bar Audit Tool (`bar_flags` in D1) once repaired against the original plate. Split this set strictly **50/50 by piece**:

* **Held out real benchmark (never trained on):** Used exclusively to measure whether synthetic fine tuning actually improves real 19th century brass reading (strict Note F1, Accidental F1, Slur F1, and silent beat valid error rate).
* **Domain adaptation fine tuning mix:** Blended lightly (for example 5% to 15% upsampled) alongside Tier 1 synthetic strips so the model adapts to real plate ink physics without overfitting to a few composers.

## Real Public IMSLP Benchmark (`zzsi/olimpic`) and Google Colab Training

### Baseline on Real 19th Century IMSLP Grand Staff Systems (`benchmarks/eval_imslp_real.py`)

We downloaded `zzsi/olimpic` (`data/test-00000-of-00001.parquet`, 244 MB) and benchmarked our `sheet2midi` + `homr` Phase 1 pipeline against the 3 real IMSLP scanned systems present in that test shard (all from OpenScore Lieder `score=6586696`, 4 bar chordal piano systems with lyrics above the staff).

* **Notes extracted:** 83/83, 48/48, and 76/76 (`207/207` total, exact pitch bag match `1.0000` on all 3 samples).
* **Important insight:** These 3 OLiMPiC systems contain sparse quarter and half note chords at crisp scan resolution. Compared directly against our dense virtuosic brass results (Brandt Op. 12 and Böhme Op. 18), this confirms our core diagnosis: `homr` already reads clean, sparse 19th century engraving accurately, and fails specifically under high note density, fast tuplets, crowded accidentals, and Ossia layouts.
* **Notebook quirk noted:** The `musicxml` ground truth in `zzsi/olimpic` uses absolute measure numbers (for example 43 to 46) while `homr` numbers a single cropped system from 1 to 4, so `eval_imslp_real.py` normalizes to relative 0 based measure index inside each system.

### Turnkey Google Colab GPU Fine Tuning Notebook

Created [colab_omr_smt_finetune.ipynb](file:///Volumes/Crucial%20X9/Development/New%20Projects/sheet2midi/notebooks/colab_omr_smt_finetune.ipynb) (17 cells, 8 Python code cells verified with `ast.parse`, zero Weights & Biases login required).

How to run in Google Colab:
1. Upload `notebooks/colab_omr_smt_finetune.ipynb` to Google Colab and select **Runtime, Change runtime type, GPU** (`L4`, `A100`, or `T4`).
2. Run Cells 1 through 8 in order. The notebook clones `antoniorv6/SMT`, loads clean public Hugging Face datasets (`PRAIG/camera-grandstaff`, `PRAIG/polish-scores`, with optional quartet and jazz collections) while keeping TrumpetRank scores completely excluded, applies 19th century plate augmentations, logs the zero shot baseline CER and SER, fine tunes `SMTModelForCausalLM` with mixed precision (`batch_size=1`, `grad_accum_steps=8`), and saves the best checkpoint plus `training_metrics.json` to Google Drive (`/content/drive/MyDrive/sheet2midi_omr/smt_vintage_v1`).
3. In Cell 8, upload any cropped Brandt Op. 12 or IMSLP staff PNG to compare predictions before and after fine tuning.

## Colab GPU Fine Tuning Results (`smt_vintage_v1`)

Executed directly on Google Colab Pro+ via `colab run --gpu T4` ([colab_train_smt.py](file:///Volumes/Crucial%20X9/Development/New%20Projects/sheet2midi/scripts/colab_train_smt.py) and synced [colab_omr_smt_finetune.ipynb](file:///Volumes/Crucial%20X9/Development/New%20Projects/sheet2midi/notebooks/colab_omr_smt_finetune.ipynb)).

### Setup and Fixes Discovered During Execution
* **Hardware:** `Tesla T4` (`PyTorch 2.14.1+cu130`, `fp32` mode selected automatically for Turing `sm_75` because cuDNN depthwise `conv2d` lacks native `bf16` kernels on T4).
* **Total compute cost:** `0.39` compute units (`976.09` down to `975.70`), VM terminated cleanly (`Active assignments: 0`).
* **Model and clean data:** `PRAIG/smt-grandstaff` fine tuned on `1,200` training samples from `PRAIG/camera-grandstaff[train]` with vintage 19th century plate augmentations, evaluated on fixed `40` clean camera and `40` deterministically degraded vintage samples from `PRAIG/camera-grandstaff[test]`. Zero TrumpetRank scores were included.
* **Exact `**ekern_1.0` vocabulary coverage:** `100.00%` (`43,454` kept, `0` dropped).
* **Compatibility fixes applied:** added `loguru`, pinned `transformers>=4.49.0,<5.0.0`, and patched `SMTConfig.__init__` to call `PretrainedConfig.__init__(self)` with `is_encoder_decoder = False` and `tie_word_embeddings = False`.

### Epoch by Epoch Results

| Stage | Train Loss | Clean Camera CER / SER | Vintage Plate CER / SER | Val Loss (Vintage) |
| --- | ---: | ---: | ---: | ---: |
| Zero shot baseline | n/a | 23.46% / 48.50% | 27.55% / 55.59% | 3.4983 |
| Epoch 1 (`267.8s`) | 0.6470 | 4.52% / 6.23% | 4.84% / 6.35% | 0.6374 |
| Epoch 2 (`266.2s`) | 0.1873 | 3.14% / 4.75% | 3.48% / 4.96% | 0.6048 |
| **Epoch 3 Best (`271.6s`)** | **0.1464** | **2.80% / 4.41%** | **3.29% / 4.73%** | **0.6005** |

* **Clean camera improvement:** CER `20.66` points lower, SER `44.09` points lower.
* **Vintage plate improvement:** CER `24.26` points lower, SER `50.86` points lower.

### Saved Local Checkpoint Artifacts
Downloaded to `/Volumes/Crucial X9/Development/New Projects/sheet2midi/checkpoints/smt_vintage_v1/`:
* `model.safetensors` (`82M`)
* `config.json` (`854K`)
* `training_metrics.json` (`1.4K`)

## Single Staff Experiment: Grandstaff Out of the Box vs Dedicated `smt_monophonic_vintage_v1`

Executed on Google Colab Pro+ `Tesla T4` ([colab_mono_experiment.py](file:///Volumes/Crucial%20X9/Development/New%20Projects/sheet2midi/scripts/colab_mono_experiment.py)). Zero TrumpetRank scores were used in training.

### Clean Single Staff Datasets and Key Discovery
* **`PRAIG/JAZZMUS_staffLevel`**: `1,000` train strips, `40` held out test strips, **`99.10%`** `**ekern_1.0` vocabulary coverage (`25,174 / 25,403`).
* **`PRAIG/SMB` Monophonic**: `115` classical pages cropped into **`692` train staves** (`80` pieces) and **`280` held out test staves** (`35` pieces, evaluated on `40`), **`96.83%`** vocabulary coverage (`55,284 / 57,095`).
* **Critical data format note:** `PRAIG/SMB` stores `bbox` coordinates in Label Studio percentages (`0` to `100`), not `0` to `1` or pixels. Fixing `crop_bbox_safe` yielded crisp single staff strips (for example `1496 x 191`).

### Side by Side Comparison

| Metric | Out of the Box `PRAIG/smt-grandstaff` | Dedicated `smt_monophonic_vintage_v1` (Epoch 3) |
| --- | ---: | ---: |
| `JAZZMUS_staffLevel[test]` CER / SER | 987.33% / 2364.06% | **55.38% / 74.27%** |
| `JAZZMUS_staffLevel[test]` phantom 2nd spine | **100.0%** | **0.0%** |
| Classical `PRAIG/SMB` Mono CER / SER | 358.72% / 751.33% | **12.76% / 14.58%** |
| Classical `PRAIG/SMB` Mono phantom 2nd spine | **100.0%** | **0.0%** |
| Brandt Op. 12 strips (unseen 1910 Zimmermann) | `3/3` looped to `1,276` tokens with bass clef | **`0/3` phantom spines (`75`, `93`, `103` tokens)** |

### Qualitative Check on Unseen 1910 Zimmermann Brandt Op. 12 Strips
* **`brandt_sys_01.png` (Opening bars 1 to 5):** Predicted single staff `**ekern_1.0`, `*clefG2`, `*k[b-]`, `*M4/4`, `*met(c)`, with exact notes across bars 1 through 5 (`4ff 8ffL 8a 8b- 8ccJ | 2dd[ 8ddL] 8dd 8ee 8ffJ | ... | 2dd 4cc# 8r 8a | 8b-L 8aJ 4.g 8a 8b-L 8ggJ`).
* **`brandt_sys_03.png` (Chromatic triplet and sextuplet passage):** Cleanly predicted tuplets and chromatic runs (`8aaL 24cc#L 24dd 24eeJJ 12ffL 24ee 24ddJJ ... 16g 16a 16b- 16b | 16cc 16cc# 16dd 16dd# | 16ee 16ff 16ff# 16gg`).

### Saved Local Checkpoint
Downloaded to `/Volumes/Crucial X9/Development/New Projects/sheet2midi/checkpoints/smt_monophonic_vintage_v1/`:
* `model.safetensors` (`85,544,056` bytes, gitignored)
* `config.json` (`854K`, gitignored)
* `mono_experiment_metrics.json` (`9.3K`, tracked)
* Colab VM stopped cleanly (`Active assignments: 0`, `974.06` compute units remaining).

## Head to Head Backend Benchmark on Hansen Cornet Sonata Op. 18 (1903 Scan)

Both `--backend smt` (local Apple Silicon MPS with `smt_monophonic_vintage_v1`) and `--backend homr --solo` (Phase 1 instrumented `homr` using SegNet staff detection) were run across all 5 solo cornet pages (pages 14 to 18) of the 1903 Wilhelm Hansen public domain scan of Thorvald Hansen, Sonata Op. 18.

| Movement | `--backend smt` (MPS) | `--backend homr --solo` |
| --- | --- | --- |
| Mvt 1 (pages 14, 15) | `11` systems, `70` measures, `136` notes, `64` `BEAT_SUM` errors, `28.8s` | `106` measures, `476` notes, `1` `BEAT_SUM` error (Piano cue voice 2), `5` low confidence flags, `45.2s` |
| Mvt 2 (page 16) | `1` system (`2721 x 3571` uncropped blob), `2` measures, `0` notes, `1` `PARTIAL_FINAL_BAR`, `3.7s` | `68` measures, `223` notes, `2` `BEAT_SUM` errors (Piano cue voice 2), `1` low confidence flag, `19.6s` |
| Mvt 3 (pages 17, 18) | `22` systems, `184` measures, `348` notes, `156` `BEAT_SUM` errors, `1` `TIE_ORPHAN_STOP`, `34.2s` | `207` measures, `412` notes, `0` `BEAT_SUM` errors, `5` low confidence flags, `64.7s` |
| **Total (5 pages)** | **`256` measures, `484` notes, `220` `BEAT_SUM` errors** | **`381` measures, `1,111` notes, `3` `BEAT_SUM` errors (`0` in solo voice 1)** |

### Key Takeaways
* `homr --solo` won decisively on full dense 1903 Internet Archive concerto scans and served as the base for the live TrumpetRank Hansen Op. 18 edition (`0` solo voice 1 `BEAT_SUM` errors across all `381` measures, plus `160` slurs and `76` dynamics; visual audit fixed 1 missed sharp on Mvt 2 bar 59 and added 3 missed grace notes).
* `smt_monophonic_vintage_v1` runs fast locally on Apple Silicon MPS and works well on clean, pre cropped single staff plates (such as the Brandt Op. 12 opening strips).
* On full noisy scans, `smt` failed due to two concrete bottlenecks:
  1. `crop_system_strips` uses raw horizontal projection, which merged the entire `page-016` image into one blob when speckles bridged whitespace between staves. Replacing it with a deskew, despeckle, and SegNet staff cropper is required.
  2. Training volume (`1,000` JAZZMUS staves plus `692` SMB classical staves) is still far too small to generalize across dense 1903 concerto engraving, multirests, cues, and full page sequences.

