"""Reproducible benchmark comparing baseline realization against live Timestral curves."""

from __future__ import annotations

import argparse
import pathlib
import sys
import time
from typing import Sequence

from sheet2midi.ingest.musicxml import load_musicxml
from sheet2midi.midi.smf import parse_midi, verify_midi, write_midi
from sheet2midi.realize.dynamics import DynamicCurvePlanner
from sheet2midi.realize.performance import realize_score
from sheet2midi.realize.timeline import build_play_notes, unroll_part_measures
from sheet2midi.realize.timestral_curves import (
    build_expressive_seed,
    extract_score_covariates,
    load_timestral_forecaster,
)
from sheet2midi.schema import ScoreIR


def _load_score(path: pathlib.Path) -> ScoreIR:
    if path.suffix.lower() == ".json":
        return ScoreIR.load_json(path)
    return load_musicxml(path)


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = min(len(xs), len(ys))
    if n < 2:
        return 0.0
    mx = sum(xs[:n]) / n
    my = sum(ys[:n]) / n
    vx = sum((x - mx) ** 2 for x in xs[:n])
    vy = sum((y - my) ** 2 for y in ys[:n])
    if vx < 1e-12 or vy < 1e-12:
        return 0.0
    cov = sum((xs[i] - mx) * (ys[i] - my) for i in range(n))
    return cov / ((vx * vy) ** 0.5)


def _eval_score(path: pathlib.Path, model: object, model_name: str, strength: float) -> None:
    import numpy as np  # type: ignore

    score = _load_score(path)
    print(f"\n================ {path.name} ================")

    t0 = time.perf_counter()
    base_perf = realize_score(score, ppq=960)
    base_ms = (time.perf_counter() - t0) * 1000.0
    base_info = parse_midi(write_midi(base_perf))
    base_notes = sorted(base_perf.tracks[0].notes, key=lambda n: (n.tick_on, n.pitch))
    base_vels = [n.velocity for n in base_notes]
    base_cc11 = sum(tr["cc_counts"].get("11", 0) for tr in base_info["tracks"])
    base_cc1 = sum(tr["cc_counts"].get("1", 0) for tr in base_info["tracks"])
    print(
        f"BASELINE: {base_ms:.1f}ms notes={base_info['total_notes']} "
        f"uniq_vel={len(set(base_vels))} vel={min(base_vels)}..{max(base_vels)} "
        f"std={float(np.std(base_vels)):.2f} CC11={base_cc11} CC1={base_cc1}"
    )

    p0 = score.parts[0]
    unr = unroll_part_measures(p0.measures)
    pns, slurs = build_play_notes(p0, unr)
    dyn = DynamicCurvePlanner(p0, unr)
    total_q = unr[-1].global_start + unr[-1].length_quarters
    covs = extract_score_covariates(pns, slurs, dyn, total_q)
    total_len = len(covs[0])
    ctx_len = min(32, max(4, total_len // 3))
    pred_len = max(1, total_len - ctx_len)
    seed = build_expressive_seed(covs, ctx_len)
    ctx_arr = np.asarray([seed], dtype=np.float32)
    k_covs = np.asarray([[c[:ctx_len + pred_len] for c in covs]], dtype=np.float32)

    tf0 = time.perf_counter()
    fc = model.forecast(  # type: ignore[attr-defined]
        ctx_arr,
        prediction_length=pred_len,
        known_covariates=k_covs,
        clip_nonnegative=False,
    )
    fc_ms = (time.perf_counter() - tf0) * 1000.0
    med = fc.median.detach().cpu().numpy()[0]
    half = max(1, pred_len // 2)
    print(f"RAW FORECAST (T={total_len}, ctx={ctx_len}, pred={pred_len}, infer={fc_ms:.1f}ms):")
    for ci, cname in enumerate(("vel_norm", "cc_norm", "rub_norm")):
        arr = med[ci]
        r_pitch = _pearson(arr.tolist(), covs[0][ctx_len:ctx_len + pred_len])
        r_meter = _pearson(arr.tolist(), covs[2][ctx_len:ctx_len + pred_len])
        r_slur = _pearson(arr.tolist(), covs[3][ctx_len:ctx_len + pred_len])
        r_dyn = _pearson(arr.tolist(), covs[4][ctx_len:ctx_len + pred_len])
        print(
            f"  {cname}: min={float(arr.min()):.3f} max={float(arr.max()):.3f} "
            f"mean={float(arr.mean()):.3f} std={float(arr.std()):.3f} "
            f"(h1_std={float(arr[:half].std()):.3f}, h2_std={float(arr[half:].std()):.3f}) "
            f"corr(pitch={r_pitch:+.2f}, meter={r_meter:+.2f}, slur={r_slur:+.2f}, dyn={r_dyn:+.2f})"
        )

    q10 = fc.quantile(0.1).detach().cpu().numpy()[0][0]
    q90 = fc.quantile(0.9).detach().cpu().numpy()[0][0]
    print(f"  vel quantile spread (q90 minus q10 mean): {float((q90 - q10).mean()):.3f}")

    for q in (0.1, 0.5, 0.9):
        tt0 = time.perf_counter()
        tm_perf = realize_score(
            score,
            ppq=960,
            curve_model=model_name,
            curve_strength=strength,
            curve_quantile=q,
            curve_forecaster=model,
        )
        tm_ms = (time.perf_counter() - tt0) * 1000.0
        tm_info = parse_midi(write_midi(tm_perf))
        tm_issues = verify_midi(tm_info)
        tm_notes = sorted(tm_perf.tracks[0].notes, key=lambda n: (n.tick_on, n.pitch))
        tm_vels = [n.velocity for n in tm_notes]
        max_shift = (
            max(abs(a.tick_on - b.tick_on) for a, b in zip(base_notes, tm_notes))
            if len(base_notes) == len(tm_notes)
            else -1
        )
        tm_cc11 = sum(tr["cc_counts"].get("11", 0) for tr in tm_info["tracks"])
        tm_cc1 = sum(tr["cc_counts"].get("1", 0) for tr in tm_info["tracks"])
        print(
            f"TIMESTRAL q={q}: {tm_ms:.1f}ms issues={len(tm_issues)} "
            f"unclosed={tm_info['unclosed_notes']} notes={tm_info['total_notes']} "
            f"uniq_vel={len(set(tm_vels))} vel={min(tm_vels)}..{max(tm_vels)} "
            f"std={float(np.std(tm_vels)):.2f} max_tick_shift={max_shift} "
            f"CC11={tm_cc11} CC1={tm_cc1}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Benchmark live Timestral curves against baseline realization.")
    parser.add_argument("scores", nargs="*", help="Optional score paths (.json, .musicxml, .mxl).")
    parser.add_argument("--model", default="timestral-5m", help="Timestral alias or Hugging Face repo ID.")
    parser.add_argument("--device", default="cpu", help="Inference device (cpu or cuda).")
    parser.add_argument("--strength", type=float, default=0.6, help="Curve strength from 0.0 to 1.0.")
    args = parser.parse_args(argv)

    try:
        import numpy  # noqa: F401
    except ImportError:
        print("Error: numpy is required for eval_timestral.py. Install optional extra '.[timestral]'.", file=sys.stderr)
        return 1

    paths = (
        [pathlib.Path(p) for p in args.scores]
        if args.scores
        else [
            repo_root / "examples" / "solo_trumpet_expressive.json",
            repo_root / "examples" / "piano_polyphonic.musicxml",
        ]
    )

    try:
        t0 = time.perf_counter()
        model = load_timestral_forecaster(args.model, device=args.device)
        print(f"{args.model} cold load: {time.perf_counter() - t0:.2f}s")
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    for p in paths:
        _eval_score(p, model, args.model, args.strength)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
