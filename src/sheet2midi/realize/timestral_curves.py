"""Optional Timestral 5M expressive MIDI curve generator conditioned on score covariates."""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from .dynamics import DynamicCurvePlanner
from .timeline import PlayNote

TIMESTRAL_MODEL_ALIASES: dict[str, str] = {
    "timestral-5m": "mistralai/Timestral-5M",
    "timestral-28m": "mistralai/Timestral-28M",
    "timestral-123m": "mistralai/Timestral-123M",
    "timestral-209m": "mistralai/Timestral-209M",
}
DEFAULT_TIMESTRAL_MODEL = "mistralai/Timestral-5M"


def _clamp(val: float, low: float, high: float) -> float:
    return max(low, min(high, val))


def resolve_timestral_model_id(name: str) -> str:
    """Resolve a short Timestral alias into a Hugging Face repository ID."""
    key = (name or "timestral-5m").strip().lower()
    return TIMESTRAL_MODEL_ALIASES.get(key, name.strip())


def load_timestral_forecaster(
    model_id: str = DEFAULT_TIMESTRAL_MODEL,
    device: str = "cpu",
) -> Any:
    """Lazy load TimestralForecaster from the optional timestral package."""
    resolved = resolve_timestral_model_id(model_id)
    try:
        from timestral import TimestralForecaster  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "timestral is not installed. Install with: "
            "pip install 'sheet2midi[timestral]' or "
            "pip install git+https://github.com/mistralai/timestral.git"
        ) from exc
    return TimestralForecaster.from_pretrained(resolved, device=device)


@dataclass
class ExpressiveCurvePlan:
    """Smoothed velocity, CC, and micro timing offsets over a uniform quarter note grid."""

    step_quarters: Fraction
    model_id: str
    strength: float
    quantile: float
    velocity_offsets: list[float]
    cc_offsets: list[float]
    rubato_offsets: list[float]

    def _interp(self, values: list[float], q: Fraction) -> float:
        if not values:
            return 0.0
        pos = max(0.0, float(q) / float(self.step_quarters))
        idx = int(math.floor(pos))
        if idx >= len(values) - 1:
            return values[-1]
        frac = pos - idx
        return values[idx] + (values[idx + 1] - values[idx]) * frac

    def velocity_delta_at(self, q: Fraction) -> int:
        return int(round(self._interp(self.velocity_offsets, q)))

    def cc_delta_at(self, q: Fraction) -> int:
        return int(round(self._interp(self.cc_offsets, q)))

    def timing_tick_delta_at(self, q: Fraction, ppq: int) -> int:
        shift_q = self._interp(self.rubato_offsets, q)
        max_ticks = min(36, max(1, ppq // 24))
        return max(-max_ticks, min(max_ticks, int(round(shift_q * ppq))))


def extract_score_covariates(
    play_notes: list[PlayNote],
    slur_spans: list[tuple[Fraction, Fraction]],
    dyn_planner: DynamicCurvePlanner,
    total_quarters: Fraction,
    step_quarters: Fraction = Fraction(1, 2),
) -> list[list[float]]:
    """Extract 5 normalized score covariate tracks on a fixed quarter note grid."""
    step = step_quarters if step_quarters > 0 else Fraction(1, 2)
    n_steps = max(4, int(math.ceil(float(total_quarters / step))) + 1)

    ordered_notes = sorted(play_notes, key=lambda n: n.onset)
    midis = [float(n.pitch.midi) for n in ordered_notes]
    if midis:
        mean_midi = sum(midis) / len(midis)
        var = sum((m - mean_midi) ** 2 for m in midis) / len(midis)
        std_midi = max(6.0, math.sqrt(var))
    else:
        mean_midi = 60.0
        std_midi = 6.0

    pitch_norm: list[float] = []
    interval_leap: list[float] = []
    metrical_weight: list[float] = []
    slur_arch: list[float] = []
    target_dyn: list[float] = []

    note_idx = 0
    last_midi = mean_midi
    for i in range(n_steps):
        q = step * i
        while note_idx + 1 < len(ordered_notes) and ordered_notes[note_idx + 1].onset <= q:
            last_midi = float(ordered_notes[note_idx].pitch.midi)
            note_idx += 1

        if ordered_notes:
            cur_midi = float(ordered_notes[note_idx].pitch.midi)
            pitch_norm.append(_clamp((cur_midi - mean_midi) / std_midi, -2.0, 2.0))
            interval_leap.append(_clamp((cur_midi - last_midi) / 12.0, -1.5, 1.5))
        else:
            pitch_norm.append(0.0)
            interval_leap.append(0.0)

        beat_mod = q % Fraction(4)
        if beat_mod == 0:
            metrical_weight.append(1.0)
        elif q.denominator == 1:
            metrical_weight.append(0.5)
        else:
            metrical_weight.append(0.0)

        arch_val = 0.0
        for s_q, e_q in slur_spans:
            if s_q <= q <= e_q and e_q > s_q:
                pos = float(q - s_q) / float(e_q - s_q)
                arch_val = max(arch_val, math.sin(math.pi * pos))
        slur_arch.append(arch_val)

        target_dyn.append(_clamp((dyn_planner.level_at(q) - 3.5) / 3.5, -1.0, 1.0))

    return [pitch_norm, interval_leap, metrical_weight, slur_arch, target_dyn]


def build_expressive_seed(covariates: list[list[float]], seed_len: int) -> list[list[float]]:
    """Build a 3 channel warm start expressive seed (velocity, CC, rubato) from covariates."""
    pitch_norm, interval_leap, metrical_weight, slur_arch, target_dyn = covariates
    total_len = min(len(pitch_norm), max(1, seed_len))
    vel_seed: list[float] = []
    cc_seed: list[float] = []
    rub_seed: list[float] = []
    for i in range(total_len):
        dyn_prev = target_dyn[i - 1] if i > 0 else target_dyn[i]
        dyn_slope = target_dyn[i] - dyn_prev
        vel_val = _clamp(
            0.35 * pitch_norm[i] + 0.30 * metrical_weight[i] + 0.35 * slur_arch[i] + 0.25 * interval_leap[i],
            -1.0,
            1.0,
        )
        cc_val = _clamp(
            0.40 * slur_arch[i] + 0.35 * pitch_norm[i] + 0.50 * dyn_slope,
            -1.0,
            1.0,
        )
        rub_val = _clamp(
            0.35 * (0.5 - slur_arch[i]) - 0.25 * metrical_weight[i] + 0.20 * abs(interval_leap[i]),
            -1.0,
            1.0,
        )
        vel_seed.append(vel_val)
        cc_seed.append(cc_val)
        rub_seed.append(rub_val)
    return [vel_seed, cc_seed, rub_seed]


def _to_nested_floats(obj: Any) -> Any:
    if hasattr(obj, "detach"):
        obj = obj.detach().cpu()
    if hasattr(obj, "tolist"):
        return obj.tolist()
    return obj


def _extract_forecast_array(forecast_obj: Any, quantile: float) -> list[list[float]]:
    """Normalize Timestral forecast outputs into a list of channel float sequences."""
    raw: Any = None
    if hasattr(forecast_obj, "median") and abs(quantile - 0.5) < 1e-6:
        raw = forecast_obj.median
    elif hasattr(forecast_obj, "quantile") and callable(forecast_obj.quantile):
        levels = getattr(forecast_obj, "quantile_levels", None)
        target_q = quantile
        if levels:
            target_q = min(levels, key=lambda lv: abs(float(lv) - quantile))
        raw = forecast_obj.quantile(target_q)
    elif hasattr(forecast_obj, "quantiles"):
        q_arr = _to_nested_floats(forecast_obj.quantiles)
        if isinstance(q_arr, list) and q_arr:
            idx = max(0, min(len(q_arr) - 1, int(round(quantile * (len(q_arr) - 1)))))
            raw = q_arr[idx]
    else:
        raw = forecast_obj

    data = _to_nested_floats(raw)
    if not isinstance(data, list) or not data:
        return []
    # Unwrap batch dimension (B, C, H) -> (C, H)
    if isinstance(data[0], list) and data[0] and isinstance(data[0][0], list):
        data = data[0]
    # Wrap 1D series (H,) -> (1, H)
    if not isinstance(data[0], list):
        data = [data]
    return [[float(x) for x in ch] for ch in data]


def _smooth_series(vals: list[float]) -> list[float]:
    if len(vals) < 3:
        return list(vals)
    out = [vals[0]]
    for i in range(1, len(vals) - 1):
        out.append(0.25 * vals[i - 1] + 0.5 * vals[i] + 0.25 * vals[i + 1])
    out.append(vals[-1])
    return out


def _as_float32_array(nested: list[list[list[float]]]) -> Any:
    try:
        import numpy as np  # type: ignore

        return np.asarray(nested, dtype=np.float32)
    except ImportError:
        return nested


def generate_timestral_curves(
    play_notes: list[PlayNote],
    slur_spans: list[tuple[Fraction, Fraction]],
    dyn_planner: DynamicCurvePlanner,
    total_quarters: Fraction,
    *,
    model_name: str = "timestral-5m",
    strength: float = 0.5,
    quantile: float = 0.5,
    device: str = "cpu",
    step_quarters: Fraction = Fraction(1, 2),
    forecaster: Any = None,
) -> ExpressiveCurvePlan:
    """Generate bounded velocity, CC, and rubato curves using Timestral 5M."""
    model_id = resolve_timestral_model_id(model_name)
    clamped_strength = _clamp(float(strength), 0.0, 1.0)
    clamped_q = _clamp(float(quantile), 0.01, 0.99)
    covariates = extract_score_covariates(
        play_notes,
        slur_spans,
        dyn_planner,
        total_quarters,
        step_quarters=step_quarters,
    )
    total_len = len(covariates[0])
    ctx_len = min(32, max(4, total_len // 3))
    pred_len = max(1, total_len - ctx_len)

    seed = build_expressive_seed(covariates, ctx_len)
    model = forecaster if forecaster is not None else load_timestral_forecaster(model_id, device=device)

    full_horizon = ctx_len + pred_len
    sig = inspect.signature(model.forecast)
    if "known_covariates" in sig.parameters:
        # Official timestral>=1.0 API: context is (B, V=3, T), known_covariates is (B, C=5, T + H)
        context_payload = _as_float32_array([[ch[:ctx_len] for ch in seed]])
        known_covs = _as_float32_array([[cov[:full_horizon] for cov in covariates]])
        kwargs: dict[str, Any] = {
            "prediction_length": pred_len,
            "known_covariates": known_covs,
        }
        if "clip_nonnegative" in sig.parameters:
            kwargs["clip_nonnegative"] = False
        forecast_obj = model.forecast(context_payload, **kwargs)
    elif "known_future" in sig.parameters:
        context_channels = [ch[:ctx_len] for ch in seed] + [cov[:ctx_len] for cov in covariates]
        context_payload = _as_float32_array([context_channels])
        future_covs = _as_float32_array([[cov[ctx_len:full_horizon] for cov in covariates]])
        forecast_obj = model.forecast(context_payload, prediction_length=pred_len, known_future=future_covs)
    else:
        context_channels = [ch[:ctx_len] for ch in seed] + [cov[:ctx_len] for cov in covariates]
        context_payload = _as_float32_array([context_channels])
        forecast_obj = model.forecast(context_payload, prediction_length=pred_len)

    forecast_channels = _extract_forecast_array(forecast_obj, clamped_q)
    full_channels: list[list[float]] = []
    for ch_idx in range(3):
        base = list(seed[ch_idx])
        if ch_idx < len(forecast_channels):
            pred = forecast_channels[ch_idx][:pred_len]
        else:
            pred = [base[-1]] * pred_len
        if len(pred) < pred_len:
            pad_val = pred[-1] if pred else base[-1]
            pred = pred + [pad_val] * (pred_len - len(pred))
        # Blend lightly with covariate arch for musical coherence
        blended_pred: list[float] = []
        for p_idx, p_val in enumerate(pred):
            g_idx = min(total_len - 1, ctx_len + p_idx)
            if ch_idx == 0:
                cov_hint = 0.25 * covariates[3][g_idx] + 0.15 * covariates[2][g_idx]
            elif ch_idx == 1:
                cov_hint = 0.30 * covariates[3][g_idx] + 0.15 * covariates[0][g_idx]
            else:
                cov_hint = 0.20 * (0.5 - covariates[3][g_idx])
            blended_pred.append(0.75 * p_val + 0.25 * cov_hint)
        full_channels.append(_smooth_series((base + blended_pred)[:total_len]))

    vel_offsets = [_clamp(v * 12.0 * clamped_strength, -12.0, 12.0) for v in full_channels[0]]
    cc_offsets = [_clamp(v * 14.0 * clamped_strength, -14.0, 14.0) for v in full_channels[1]]
    rub_offsets = [_clamp(v * 0.06 * clamped_strength, -0.06, 0.06) for v in full_channels[2]]

    return ExpressiveCurvePlan(
        step_quarters=step_quarters,
        model_id=model_id,
        strength=clamped_strength,
        quantile=clamped_q,
        velocity_offsets=vel_offsets,
        cc_offsets=cc_offsets,
        rubato_offsets=rub_offsets,
    )
