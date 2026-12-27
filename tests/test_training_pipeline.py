"""Tests for rich covariates, rolling windows, score to MIDI alignment, and dataset CLI."""

from __future__ import annotations

import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from fractions import Fraction
from pathlib import Path
from unittest import mock

from sheet2midi.cli import main as cli_main
from sheet2midi.midi.smf import parse_midi, verify_midi, write_midi
from sheet2midi.realize.dynamics import DynamicCurvePlanner
from sheet2midi.realize.performance import RealizedCC, realize_score
from sheet2midi.realize.tempo import TempoMap
from sheet2midi.realize.timeline import build_play_notes, unroll_part_measures
from sheet2midi.realize.timestral_curves import (
    extract_rich_covariates,
    generate_timestral_curves,
    resolve_timestral_model_id,
)
from sheet2midi.schema import Measure, NoteEvent, Part, Pitch, ScoreIR, SlurSpan, TimeSignature
from sheet2midi.train.dataset import (
    align_score_to_performance,
    generate_synthetic_human_dataset,
    slice_training_windows,
)
from sheet2midi.train.finetune_timestral import finetune_timestral


class _Fake5ChForecast:
    quantile_levels = (0.1, 0.5, 0.9)

    def __init__(self, vals: list[list[float]]) -> None:
        self._vals = [vals]

    @property
    def median(self) -> list[list[list[float]]]:
        return self._vals

    def quantile(self, q: float) -> list[list[list[float]]]:
        return self._vals


class _FakeRolling5ChForecaster:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def forecast(
        self,
        context,
        prediction_length: int,
        known_covariates=None,
        categorical_known_covariates=None,
        clip_nonnegative: bool = True,
    ):
        self.calls.append(
            {
                "pred_len": prediction_length,
                "has_known": known_covariates is not None,
                "has_cat": categorical_known_covariates is not None,
                "clip_nonnegative": clip_nonnegative,
            }
        )
        # Emit oscillating 5 channel signal that never collapses across rolling windows
        vals = [
            [0.05 * math.sin(i * 0.6) for i in range(prediction_length)],
            [0.015 * math.cos(i * 0.5) for i in range(prediction_length)],
            [0.5 * math.sin(i * 0.4) for i in range(prediction_length)],
            [0.1 * math.cos(i * 0.3) for i in range(prediction_length)],
            [0.6 * math.sin(i * 0.35) for i in range(prediction_length)],
        ]
        return _Fake5ChForecast(vals)


def _make_long_score(num_bars: int = 32) -> ScoreIR:
    measures: list[Measure] = []
    slurs: list[SlurSpan] = []
    pitches = ["C4", "D4", "E4", "F4", "G4", "A4", "G4", "E4"]
    for b in range(1, num_bars + 1):
        evs = [
            NoteEvent(
                f"m{b}_n{i}",
                "1",
                1,
                Fraction(i),
                Fraction(1),
                [Pitch.from_name(pitches[(b + i) % len(pitches)])],
            )
            for i in range(4)
        ]
        measures.append(
            Measure(
                number=b,
                time_signature=TimeSignature(4, 4) if b == 1 else None,
                events=evs,
            )
        )
        slurs.append(SlurSpan(f"m{b}_n0", f"m{b}_n3", "1", 1))
    return ScoreIR(
        title="Long Etude",
        composer="Test Composer",
        parts=[Part(id="P1", name="Trumpet", instrument="trumpet_c", measures=measures, slurs=slurs)],
    )


class TestTrainingPipeline(unittest.TestCase):
    def test_resolve_local_checkpoint_preserves_case(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "MyMixedCaseCkpt"
            ckpt.mkdir()
            self.assertEqual(resolve_timestral_model_id(str(ckpt)), str(ckpt))
        self.assertEqual(resolve_timestral_model_id("timestral-5m"), "mistralai/Timestral-5M")

    def test_extract_rich_covariates_shapes_and_finiteness(self) -> None:
        score = _make_long_score(8)
        part = score.parts[0]
        unr = unroll_part_measures(part.measures)
        pns, slurs = build_play_notes(part, unr)
        dyn = DynamicCurvePlanner(part, unr)
        tmap = TempoMap(score, unr)
        cont, cat = extract_rich_covariates(
            pns, slurs, dyn, tmap, tmap.total_quarters, instrument="trumpet_bb", style_id=2
        )
        self.assertEqual(len(cont), 14)
        self.assertEqual(len(cat), 4)
        n_steps = len(cont[0])
        self.assertTrue(all(len(c) == n_steps for c in cont + cat))
        for track in cont + cat:
            self.assertTrue(all(math.isfinite(v) for v in track))
        self.assertEqual(cat[3][0], 2.0)

    def test_rolling_phrase_windows_prevent_collapse_and_bound_channels(self) -> None:
        score = _make_long_score(32)
        part = score.parts[0]
        unr = unroll_part_measures(part.measures)
        pns, slurs = build_play_notes(part, unr)
        dyn = DynamicCurvePlanner(part, unr)
        tmap = TempoMap(score, unr)
        fake = _FakeRolling5ChForecaster()
        plan = generate_timestral_curves(
            pns,
            slurs,
            dyn,
            tmap.total_quarters,
            strength=0.8,
            forecaster=fake,
            instrument=part.instrument,
            style_id=1,
            tempo_source=tmap,
            window_context=48,
            window_horizon=24,
            window_stride=12,
        )
        self.assertGreater(plan.window_count, 5)
        self.assertEqual(len(fake.calls), plan.window_count)
        self.assertTrue(all(c["has_known"] and c["has_cat"] and not c["clip_nonnegative"] for c in fake.calls))
        self.assertTrue(all(-0.16 <= v <= 0.16 for v in plan.log_ioi_ratios))
        self.assertTrue(all(-0.05 <= v <= 0.05 for v in plan.rubato_offsets))
        self.assertTrue(all(-14.0 <= v <= 14.0 for v in plan.velocity_offsets))
        self.assertTrue(all(0.75 <= v <= 1.15 for v in plan.articulation_scales))
        self.assertTrue(all(-16.0 <= v <= 16.0 for v in plan.cc_offsets))

        # Check second half retains variance (no collapse)
        half = len(plan.velocity_offsets) // 2
        h1_var = max(plan.velocity_offsets[:half]) - min(plan.velocity_offsets[:half])
        h2_var = max(plan.velocity_offsets[half:]) - min(plan.velocity_offsets[half:])
        self.assertGreater(h2_var, h1_var * 0.6)

        perf = realize_score(
            score,
            ppq=960,
            curve_model="timestral-5m",
            curve_strength=0.8,
            curve_style_id=1,
            curve_forecaster=fake,
        )
        info = parse_midi(write_midi(perf))
        self.assertEqual(verify_midi(info), [])

    def test_align_score_to_performance_and_missing_cc11_nan(self) -> None:
        score = _make_long_score(8)
        perf = realize_score(score, ppq=960, default_bpm=100.0)
        # Perturb velocities and strip CC11 to verify NaN masking
        for idx, n in enumerate(perf.tracks[0].notes):
            n.velocity = max(1, min(127, n.velocity + (6 if idx % 2 == 0 else -5)))
            n.tick_on = max(0, n.tick_on + (12 if idx % 3 == 0 else -8))
            n.tick_off = max(n.tick_on + 40, n.tick_off - 40)
        perf.tracks[0].ccs = [cc for cc in perf.tracks[0].ccs if cc.controller != 11]
        raw_midi = write_midi(perf)

        aligned = align_score_to_performance(score, raw_midi, piece_id="p1", composer="Bach", style_id=1)
        self.assertEqual(aligned.alignment_rate, 1.0)
        self.assertEqual(len(aligned.targets), 5)
        self.assertTrue(all(math.isnan(v) for v in aligned.targets[4]))
        self.assertTrue(any(abs(v) > 0.05 for v in aligned.targets[2]))

        wins = slice_training_windows(aligned, context_len=32, horizon_len=16, stride=8)
        self.assertGreaterEqual(len(wins), 2)
        self.assertEqual(len(wins[0]["context"]), 5)
        self.assertEqual(len(wins[0]["known_covariates"]), 14)
        self.assertEqual(len(wins[0]["categorical_known_covariates"]), 4)
        # NaN serialized cleanly to JSON null
        self.assertIsNone(wins[0]["target"][4][0])

    def test_synthetic_dataset_and_cli_prepare_dataset(self) -> None:
        examples_dir = Path(__file__).resolve().parents[1] / "examples"
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "ds"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(
                    [
                        "prepare-dataset",
                        "--synthetic-from",
                        str(examples_dir),
                        "-o",
                        str(out_dir),
                        "--styles",
                        "2",
                        "--context-len",
                        "24",
                        "--horizon-len",
                        "12",
                        "--stride",
                        "6",
                        "--json",
                    ]
                )
            self.assertEqual(rc, 0)
            summary = json.loads(buf.getvalue())
            self.assertGreater(summary["train_windows"], 0)
            self.assertGreater(summary["val_windows"], 0)
            self.assertGreaterEqual(summary["mean_alignment_rate"], 0.80)

            train_rows = [json.loads(line) for line in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if line]
            val_rows = [json.loads(line) for line in (out_dir / "val.jsonl").read_text(encoding="utf-8").splitlines() if line]
            train_groups = {(r["composer"], r["piece_id"]) for r in train_rows}
            val_groups = {(r["composer"], r["piece_id"]) for r in val_rows}
            self.assertEqual(train_groups & val_groups, set())

    def test_finetune_without_optional_deps_errors_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict("sys.modules", {"timestral": None}):
                with self.assertRaises(RuntimeError) as ctx:
                    finetune_timestral(tmp, Path(tmp) / "ckpt")
        self.assertIn("timestral", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
