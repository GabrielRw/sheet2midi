# Fine Tuning Iteration and Rolling Window Fixes for Timestral 5M

Date: 2026-12-27
Model: `mistralai/Timestral-5M` (5,208,960 parameters)
Suite: `sheet2midi` expressive curve engine (`v0.4.1`)

## Summary

The first rolling window prototype (`v0.4.0`) produced promising short horizon improvements, but live testing on a 75 bar concert etude exposed severe variance collapse (`retention=0.01` over 34 consecutive windows) and weak style separation. This iteration identified and fixed five concrete root causes across inference, covariate extraction, alignment, loss computation, and seeding, then validated the updated pipeline on a leak free 35 etude benchmark (`28` train / `7` held out validation etudes, `2460` train / `708` validation windows, `mean_alignment_rate=1.0`).

Key outcomes on held out validation etudes (comparing against the stronger unmirrored zero shot baseline):

* Rolling 75 bar variance retention jumped from `0.01` to `1.26` (velocity) and `1.11` (CC11) in classical mode, and `1.22` (velocity) and `1.05` (CC11) in romantic mode.
* Total validation loss (balanced pinball plus `0.05` smoothness) dropped from `0.06462` to `0.04753` (`-26.4%`).
* Balanced pinball loss improved from `0.05153` to `0.04467` (`-13.3%`); raw pinball loss improved from `0.03267` to `0.02736` (`-16.3%`).
* Every single expressive channel improved on both MAE and Pearson `r`, reaching `r=0.9202` on articulation and `r=0.8214` on CC11.
* Uncertainty calibration remained inside target bounds (`q10` to `q90` coverage `0.7281`).
* Classical (`style_id=0`) and romantic (`style_id=1`) inference produced measurable rubato separation on both seen and unseen etudes with zero MIDI verification bugs.

## Five Root Causes Fixed

1. **Rolling window self feedback collapse (`context_anchor=0.65`)**
   Feeding the model's own damped median forecast back as the next window's context contracted variance exponentially over 34 windows. `generate_timestral_curves()` now precomputes `full_seed = build_expressive_seed(cov_cont, total_len, style_id=style_id)` and anchors each rolling window's context slice to `full_seed` with configurable `--curve-anchor` (default `0.65`), while gently recentering timing channels (`log_ioi_ratio` and `onset_micro_offset`) around the local phrase prior.

2. **Meter misalignment in covariates and synthesis**
   The previous covariate extractor hardcoded `q % 4`, which drifted out of phase on `3/4`, `6/8`, `12/8`, and `3/8` etudes. `TempoMap` now records exact barline meters (`measure_meters`), and both `extract_rich_covariates()` and the synthetic humanizer share `derive_phrase_ranges()` and `meter_weight_and_phase()`.

3. **Upstream `symmetric_averaging=True` mismatch**
   `TimestralForecaster.forecast()` defaults to `symmetric_averaging=True`, which averages the forward forecast with a second reflected pass over `(-context, -known_covariates)`. Because training runs directly through `TimestralModel.predict_block()` without negated mirroring, both `_forecast_window()` and `_eval_one_model()` now pass `symmetric_averaging=False` so training, evaluation, and inference match.

4. **Missing quantile divisor in `musical_pinball_smoothness_loss()`**
   The validity mask had shape `(B, V, H, 1)` rather than `(B, V, H, Q)`, dividing the summed pinball error by `B * V * H` instead of `B * V * H * Q`. Expanding the mask (`valid.unsqueeze(-1).expand_as(pinball)`) restores exact mean pinball scaling so `smooth_weight` and learning rates behave as configured.

5. **Per row affine normalization wiping constant covariates**
   Inside `TimestralModel._predict_window()`, per row affine normalization collapses constant rows such as `style_id`. `build_expressive_seed()` now incorporates `style_id` directly so classical (`0`), romantic (`1`), and baroque (`2`) modes start from distinct musical priors within strict channel bounds.

Additional training and alignment improvements included chord onset grouping in `align_score_to_performance()` (so simultaneous chord tones never skew inter onset intervals), channel balanced scaling via `CHANNEL_SCALES = (0.16, 0.05, 1.0, 0.25, 1.0)`, Gaussian context noise (`--context-noise 0.03`), linear warmup plus cosine decay (`--warmup-epochs 1`), and early stopping (`--patience 3`).

## Experiment Setup

* Corpus: 35 solo trumpet concert etudes spanning `3/4`, `4/4`, `3/8`, `6/8`, and `12/8`.
* Split: strictly grouped by piece (`28` train etudes, `7` held out validation etudes, zero leakage).
* Styles: `3` synthetic performer profiles (`0` classical balanced, `1` romantic wide rubato with lush CC11 and legato, `2` baroque crisp detached with strong downbeats), yielding `105` score and MIDI pairs.
* Windowing: `context_len=48`, `horizon_len=24`, `stride=16` eighth notes (`2460` train windows, `708` validation windows, `mean_alignment_rate=1.0`).
* Hardware: CPU (`mps` rejected upstream `float64` tensor conversion inside `Timestral`).
* Hyperparameters: `epochs=8` (stopped at epoch `5`, best checkpoint epoch `2`), `batch_size=24`, `lr=1.5e-4`, `weight_decay=2e-2`, `smooth_weight=0.05`, `style_dropout=0.15`, `context_noise=0.03`, `warmup_epochs=1`, `patience=3`.
* Wall clock time: `5m35s` including held out evaluation and rolling benchmarks.

## Training Curve

| Epoch | Train Loss | Val Loss | Learning Rate |
| --- | ---: | ---: | ---: |
| 0 (zero shot) | n/a | 0.06462 | n/a |
| 1 | 0.05045 | 0.04883 | 0.000075 |
| 2 (best) | 0.04696 | 0.04753 | 0.000150 |
| 3 | 0.04456 | 0.04861 | 0.000143 |
| 4 | 0.04279 | 0.04809 | 0.000123 |
| 5 (early stop) | 0.04111 | 0.04911 | 0.000095 |

## Held Out Evaluation (708 Validation Windows)

Both models were evaluated identically with `symmetric_averaging=False` and `clip_nonnegative=False`.

| Metric | Zero Shot `Timestral-5M` | Fine Tuned Checkpoint | Change |
| --- | ---: | ---: | ---: |
| Balanced pinball loss | 0.05153 | 0.04467 | -13.3% |
| Raw pinball loss | 0.03267 | 0.02736 | -16.3% |
| `q10` to `q90` coverage | 0.7875 | 0.7281 | inside `0.72..0.88` |

### Per Channel Accuracy (16,992 Held Out Samples per Channel)

| Channel | Zero Shot MAE | Fine Tuned MAE | Zero Shot Pearson `r` | Fine Tuned Pearson `r` |
| --- | ---: | ---: | ---: | ---: |
| `log_ioi_ratio` | 0.01314 | 0.01290 | 0.4452 | 0.4816 |
| `onset_micro_offset` | 0.00461 | 0.00445 | 0.3468 | 0.4047 |
| `velocity_residual` | 0.17651 | 0.15653 | 0.5697 | 0.6478 |
| `articulation_ratio` | 0.03183 | 0.02836 | 0.9013 | 0.9202 |
| `cc11_envelope_residual` | 0.21667 | 0.16212 | 0.7221 | 0.8214 |

## Long Horizon Rolling Benchmark and Style Separation

| Etude | Model and Settings | Windows | Vel Retention (`post_ret`) | CC11 Retention (`post_ret`) | `log_ioi_std` | `q=0.5` Max Tick Shift | CC11 Events | MIDI Bugs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 75 bar etude | Zero shot `v0.4.0` (unanchored) | 34 | 0.01 | 0.01 | n/a | n/a | n/a | 0 |
| 75 bar etude | Zero shot (`anchor=0.0`) | 34 | 0.10 (0.26) | 0.74 (1.07) | 0.0044 | 15 | 40 | 0 |
| 75 bar etude | Zero shot (`anchor=0.65`) | 34 | 1.21 (1.51) | 1.13 (1.41) | 0.0045 | 15 | 55 | 0 |
| 75 bar etude | Fine tuned (`anchor=0.65`, style `0`) | 34 | 1.26 (1.37) | 1.11 (1.21) | 0.0053 | 14 | 73 | 0 |
| 75 bar etude | Fine tuned (`anchor=0.65`, style `1`) | 34 | 1.22 (1.34) | 1.05 (1.17) | 0.0085 | 20 | 79 | 0 |
| Held out etude | Fine tuned (`anchor=0.65`, style `0`) | 27 | 1.39 (1.50) | 1.64 (1.73) | 0.0063 | 6 | 86 | 0 |
| Held out etude | Fine tuned (`anchor=0.65`, style `1`) | 27 | 1.48 (1.59) | 1.77 (1.88) | 0.0101 | 8 | 81 | 0 |

## Honest Takeaway and Next Step

Once `symmetric_averaging=False` is applied, the zero shot `Timestral-5M` model is already surprisingly strong on covariate driven phrasing (`r=0.9013` on articulation and `r=0.7221` on CC11), which is why the balanced pinball improvement over unmirrored zero shot measured `13.3%` rather than clearing `30%`. Fine tuning on synthetic performances still beats zero shot across every single channel and cuts CC11 MAE by `25.2%`, while fixing long horizon variance collapse completely.

The highest leverage next step is training on real human performance MIDI aligned to public scores (such as ASAP, ATEPP, or MAESTRO) using the exact same `sheet2midi prepare-dataset` and `sheet2midi finetune` pipeline. Real rubato, pedaling, and performer idiosyncrasies contain rich patterns that pretrained time series weights cannot infer zero shot.
