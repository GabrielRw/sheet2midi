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
        symmetric_averaging: bool = True,
        clip_nonnegative: bool = True,
    ):
        self.calls.append(
            {
                "pred_len": prediction_length,
                "has_known": known_covariates is not None,
                "has_cat": categorical_known_covariates is not None,
                "symmetric_averaging": symmetric_averaging,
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


class _FakeDampingForecaster:
    """Mimics zero shot mean reversion by emitting a damped fraction of the input context."""

    def forecast(
        self,
        context,
        prediction_length: int,
        known_covariates=None,
        categorical_known_covariates=None,
        clip_nonnegative: bool = True,
    ):
        ctx = context[0] if isinstance(context, list) else context.tolist()[0]
        vals: list[list[float]] = []
        for ch in ctx:
            # Project the tail of context forward with strong exponential damping
            tail = [float(x) for x in ch[-prediction_length:]]
            if not tail:
                vals.append([0.0] * prediction_length)
                continue
            out = []
            for i in range(prediction_length):
                src = tail[i % len(tail)]
                out.append(src * (0.45 ** (1.0 + i / max(1, prediction_length))))
            vals.append(out)
        return _Fake5ChForecast(vals)


def _std(vals: list[float]) -> float:
    if len(vals) < 2:
        return 0.0
    m = sum(vals) / len(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals))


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
        self.assertTrue(
            all(
                c["has_known"] and c["has_cat"] and not c["symmetric_averaging"] and not c["clip_nonnegative"]
                for c in fake.calls
            )
        )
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

    def test_context_anchor_prevents_damping_collapse_over_75_bars(self) -> None:
        score = _make_long_score(75)
        part = score.parts[0]
        unr = unroll_part_measures(part.measures)
        pns, slurs = build_play_notes(part, unr)
        dyn = DynamicCurvePlanner(part, unr)
        tmap = TempoMap(score, unr)
        damping = _FakeDampingForecaster()

        unanchored = generate_timestral_curves(
            pns,
            slurs,
            dyn,
            tmap.total_quarters,
            strength=0.8,
            forecaster=damping,
            instrument=part.instrument,
            tempo_source=tmap,
            window_context=48,
            window_horizon=24,
            window_stride=12,
            context_anchor=0.0,
        )
        anchored = generate_timestral_curves(
            pns,
            slurs,
            dyn,
            tmap.total_quarters,
            strength=0.8,
            forecaster=damping,
            instrument=part.instrument,
            tempo_source=tmap,
            window_context=48,
            window_horizon=24,
            window_stride=12,
            context_anchor=0.65,
        )
        self.assertGreaterEqual(anchored.window_count, 30)

        # Measure retention on forecasted steps (after initial seed prefix)
        init_ctx = 32
        mid = init_ctx + (len(anchored.velocity_offsets) - init_ctx) // 2
        u_vel_ret = _std(unanchored.velocity_offsets[mid:]) / max(1e-6, _std(unanchored.velocity_offsets[init_ctx:mid]))
        self.assertLess(u_vel_ret, 0.25)

        a_vel_ret = _std(anchored.velocity_offsets[mid:]) / max(1e-6, _std(anchored.velocity_offsets[init_ctx:mid]))
        a_cc_ret = _std(anchored.cc_offsets[mid:]) / max(1e-6, _std(anchored.cc_offsets[init_ctx:mid]))
        self.assertGreaterEqual(a_vel_ret, 0.70)
        self.assertGreaterEqual(a_cc_ret, 0.70)
        # Also confirm anchored late half stays materially alive compared to unanchored collapse
        self.assertGreater(_std(anchored.velocity_offsets[mid:]), _std(unanchored.velocity_offsets[mid:]) * 5.0)

    def test_chord_onset_grouping_in_aligner(self) -> None:
        chords = [
            ["C4", "E4", "G4"],
            ["D4", "F4", "A4"],
            ["E4", "G4", "B4"],
            ["F4", "A4", "C5"],
        ]
        measures: list[Measure] = []
        for b in range(1, 9):
            evs = [
                NoteEvent(
                    f"m{b}_c{i}",
                    "1",
                    1,
                    Fraction(i),
                    Fraction(1),
                    [Pitch.from_name(p) for p in chords[(b + i) % len(chords)]],
                )
                for i in range(4)
            ]
            measures.append(Measure(number=b, time_signature=TimeSignature(4, 4) if b == 1 else None, events=evs))
        score = ScoreIR(
            title="Polyphonic Chords",
            composer="Test",
            parts=[Part(id="P1", name="Piano", instrument="piano", measures=measures)],
        )
        perf = realize_score(score, ppq=960, default_bpm=100.0)
        # Apply uniform chord onset shift per beat so chord tones stay grouped
        for n in perf.tracks[0].notes:
            beat = round(n.tick_on / 960.0)
            shift = 18 if beat % 2 == 0 else -14
            n.tick_on = max(0, n.tick_on + shift)
            n.tick_off = max(n.tick_on + 40, n.tick_off + shift)
            n.velocity = max(1, min(127, n.velocity + (7 if beat % 2 == 0 else -6)))
        raw_midi = write_midi(perf)

        aligned = align_score_to_performance(score, raw_midi, piece_id="chords1", composer="Test", style_id=0)
        self.assertEqual(aligned.alignment_rate, 1.0)
        self.assertEqual(aligned.matched_notes, 8 * 4 * 3)
        for ch_idx in range(4):
            self.assertTrue(all(math.isfinite(v) for v in aligned.targets[ch_idx]))
        # Log IOI ratio should show non zero alternating beat stretch without clipping/NaNs
        self.assertTrue(any(abs(v) > 0.01 for v in aligned.targets[0]))
        self.assertTrue(all(-0.16 <= v <= 0.16 for v in aligned.targets[0]))

    def test_style_aware_seed_separates_romantic_and_baroque(self) -> None:
        score = _make_long_score(16)
        part = score.parts[0]
        unr = unroll_part_measures(part.measures)
        pns, slurs = build_play_notes(part, unr)
        dyn = DynamicCurvePlanner(part, unr)
        tmap = TempoMap(score, unr)
        damping = _FakeDampingForecaster()
        romantic = generate_timestral_curves(
            pns,
            slurs,
            dyn,
            tmap.total_quarters,
            strength=0.8,
            forecaster=damping,
            instrument=part.instrument,
            style_id=1,
            tempo_source=tmap,
        )
        baroque = generate_timestral_curves(
            pns,
            slurs,
            dyn,
            tmap.total_quarters,
            strength=0.8,
            forecaster=damping,
            instrument=part.instrument,
            style_id=2,
            tempo_source=tmap,
        )
        rom_art = sum(romantic.articulation_scales) / len(romantic.articulation_scales)
        bar_art = sum(baroque.articulation_scales) / len(baroque.articulation_scales)
        self.assertGreater(rom_art, bar_art + 0.04)

    def test_correlated_quantile_sampling_respects_bounds_and_seeds(self) -> None:
        class _SpreadForecast:
            quantile_levels = (0.1, 0.5, 0.9)

            def __init__(self, low, mid, high) -> None:
                self._map = {0.1: [low], 0.5: [mid], 0.9: [high]}

            @property
            def median(self):
                return self._map[0.5]

            def quantile(self, q: float):
                key = min(self._map.keys(), key=lambda lv: abs(lv - q))
                return self._map[key]

        class _SpreadForecaster:
            def forecast(
                self,
                context,
                prediction_length: int,
                known_covariates=None,
                categorical_known_covariates=None,
                symmetric_averaging: bool = False,
                clip_nonnegative: bool = False,
            ):
                mid = [
                    [0.04 * math.sin(i * 0.5) for i in range(prediction_length)],
                    [0.01 * math.cos(i * 0.4) for i in range(prediction_length)],
                    [0.3 * math.sin(i * 0.3) for i in range(prediction_length)],
                    [0.04 * math.cos(i * 0.25) for i in range(prediction_length)],
                    [0.35 * math.sin(i * 0.35) for i in range(prediction_length)],
                ]
                low = [[v - s for v in ch] for ch, s in zip(mid, (0.04, 0.02, 0.35, 0.08, 0.35))]
                high = [[v + s for v in ch] for ch, s in zip(mid, (0.04, 0.02, 0.35, 0.08, 0.35))]
                return _SpreadForecast(low, mid, high)

        score = _make_long_score(16)
        part = score.parts[0]
        unr = unroll_part_measures(part.measures)
        pns, slurs = build_play_notes(part, unr)
        dyn = DynamicCurvePlanner(part, unr)
        tmap = TempoMap(score, unr)
        fc = _SpreadForecaster()

        det_a = generate_timestral_curves(
            pns, slurs, dyn, tmap.total_quarters, strength=0.8, forecaster=fc, tempo_source=tmap, temperature=0.0, seed=1
        )
        det_b = generate_timestral_curves(
            pns, slurs, dyn, tmap.total_quarters, strength=0.8, forecaster=fc, tempo_source=tmap, temperature=0.0, seed=99
        )
        self.assertEqual(det_a.velocity_offsets, det_b.velocity_offsets)
        self.assertEqual(det_a.rubato_offsets, det_b.rubato_offsets)

        samp_a = generate_timestral_curves(
            pns, slurs, dyn, tmap.total_quarters, strength=0.8, forecaster=fc, tempo_source=tmap, temperature=0.7, seed=1
        )
        samp_b = generate_timestral_curves(
            pns, slurs, dyn, tmap.total_quarters, strength=0.8, forecaster=fc, tempo_source=tmap, temperature=0.7, seed=99
        )
        self.assertNotEqual(samp_a.velocity_offsets, samp_b.velocity_offsets)
        self.assertNotEqual(samp_a.rubato_offsets, samp_b.rubato_offsets)
        self.assertTrue(all(math.isfinite(v) and -14.0 <= v <= 14.0 for v in samp_a.velocity_offsets))
        self.assertTrue(all(math.isfinite(v) and -16.0 <= v <= 16.0 for v in samp_a.cc_offsets))
        self.assertTrue(all(math.isfinite(v) and -samp_a.max_timing_quarters <= v <= samp_a.max_timing_quarters for v in samp_a.rubato_offsets))

    def test_tempo_rubato_bloom_and_phrase_breaths_produce_valid_midi(self) -> None:
        score = _make_long_score(16)
        fake = _FakeRolling5ChForecaster()
        plain = realize_score(
            score,
            ppq=960,
            curve_model="timestral-5m",
            curve_strength=0.75,
            curve_forecaster=fake,
        )
        human = realize_score(
            score,
            ppq=960,
            curve_model="timestral-5m",
            curve_strength=0.75,
            curve_temperature=0.65,
            curve_rubato=1.8,
            curve_bloom=0.75,
            curve_breath=0.14,
            curve_forecaster=fake,
        )
        self.assertGreater(len(human.tempo_events), 5)
        plain_cc11 = sum(1 for cc in plain.tracks[0].ccs if cc.controller == 11)
        human_cc11 = sum(1 for cc in human.tracks[0].ccs if cc.controller == 11)
        self.assertGreater(human_cc11, plain_cc11)
        info = parse_midi(write_midi(human))
        self.assertEqual(verify_midi(info), [])
        self.assertEqual(info["unclosed_notes"], 0)

    def test_bach_bwv846_and_piano_voicing_chord_roll(self) -> None:
        from sheet2midi.ingest.musicxml import load_musicxml
        from sheet2midi.verify.validator import validate_score

        repo_root = Path(__file__).resolve().parents[1]
        bach = ScoreIR.load_json(repo_root / "examples" / "bach_prelude_c_bwv846.json")
        v_rep = validate_score(bach)
        self.assertTrue(v_rep.ok)
        self.assertEqual(len(v_rep.errors), 0)

        fake = _FakeRolling5ChForecaster()
        bach_human = realize_score(
            bach,
            ppq=960,
            curve_model="timestral-5m",
            curve_strength=0.75,
            curve_temperature=0.6,
            curve_rubato=1.65,
            curve_bloom=0.5,
            curve_forecaster=fake,
        )
        self.assertGreater(len(bach_human.tempo_events), 5)
        b_info = parse_midi(write_midi(bach_human))
        self.assertEqual(verify_midi(b_info), [])
        self.assertEqual(b_info["unclosed_notes"], 0)

        # Verify piano voicing and subtle chord micro roll on polyphonic fixture
        piano = load_musicxml(repo_root / "examples" / "piano_polyphonic.musicxml")
        p_base = realize_score(piano, ppq=960)
        p_human = realize_score(
            piano,
            ppq=960,
            curve_model="timestral-5m",
            curve_strength=0.8,
            curve_temperature=0.5,
            curve_rubato=1.5,
            curve_forecaster=fake,
        )
        p_info = parse_midi(write_midi(p_human))
        self.assertEqual(verify_midi(p_info), [])

        high_vels = [n.velocity for n in p_human.tracks[0].notes if n.pitch >= 72]
        low_vels = [n.velocity for n in p_human.tracks[0].notes if n.pitch <= 55]
        self.assertGreater(sum(high_vels) / len(high_vels), sum(low_vels) / len(low_vels) + 6.0)
        # Simultaneous chords in baseline should gain non zero micro roll spread
        base_bar1_onsets = {n.tick_on for n in p_base.tracks[0].notes if 0 <= n.tick_on < 20}
        human_bar1_onsets = {n.tick_on for n in p_human.tracks[0].notes if 0 <= n.tick_on < 120}
        self.assertGreater(len(human_bar1_onsets), len(base_bar1_onsets))

    def test_grand_staff_dynamic_inheritance_and_syncopated_pedal(self) -> None:
        from sheet2midi.schema import DynamicMark, PedalEvent

        score = ScoreIR(
            title="Grand Staff Inheritance",
            parts=[
                Part(
                    id="P1",
                    name="Piano",
                    instrument="piano",
                    staves=2,
                    measures=[
                        Measure(
                            number=1,
                            time_signature=TimeSignature(4, 4),
                            events=[
                                NoteEvent("rh1", "1", 1, Fraction(0), Fraction(4), [Pitch.from_name("C5")]),
                                NoteEvent("lh1", "2", 2, Fraction(0), Fraction(4), [Pitch.from_name("C3")]),
                            ],
                        ),
                        Measure(
                            number=2,
                            events=[
                                NoteEvent("rh2", "1", 1, Fraction(0), Fraction(4), [Pitch.from_name("D5")]),
                                NoteEvent("lh2", "2", 2, Fraction(0), Fraction(4), [Pitch.from_name("G2")]),
                            ],
                        ),
                    ],
                    dynamics=[DynamicMark(1, Fraction(0), "p", staff=1)],
                    pedals=[
                        PedalEvent(1, Fraction(0), "down"),
                        PedalEvent(2, Fraction(0), "change"),
                        PedalEvent(2, Fraction(15, 4), "up"),
                    ],
                )
            ],
        )
        base = realize_score(score, ppq=960, default_bpm=80.0)
        lh_base = [n for n in base.tracks[0].notes if n.pitch <= 55]
        self.assertTrue(all(n.velocity <= 55 for n in lh_base), lh_base)

        bar2_tick = 4 * 960
        base_cc64 = [(cc.tick, cc.value) for cc in base.tracks[0].ccs if cc.controller == 64]
        up_base = [t for t, v in base_cc64 if v == 0 and bar2_tick < t < bar2_tick + 960]
        down_base = [t for t, v in base_cc64 if v == 127 and bar2_tick < t < bar2_tick + 960]
        self.assertTrue(up_base and down_base, base_cc64)
        self.assertGreater(down_base[0], up_base[0])

        fake = _FakeRolling5ChForecaster()
        curved = realize_score(
            score,
            ppq=960,
            default_bpm=80.0,
            curve_model="timestral-5m",
            curve_strength=0.6,
            curve_forecaster=fake,
        )
        cc64 = [(cc.tick, cc.value) for cc in curved.tracks[0].ccs if cc.controller == 64]
        # Strictly controlled A/B parity: baseline and rigid tempo Timestral emit identical CC64 ticks
        self.assertEqual(cc64, base_cc64)

    def test_grand_staff_dynamic_inheritance_with_staff2_hairpin(self) -> None:
        from sheet2midi.schema import DynamicMark, HairpinSpan

        score = ScoreIR(
            title="Grand Staff Hairpin Inheritance",
            parts=[
                Part(
                    id="P1",
                    name="Piano",
                    instrument="piano",
                    staves=2,
                    measures=[
                        Measure(
                            number=1,
                            time_signature=TimeSignature(4, 4),
                            events=[
                                NoteEvent("rh1", "1", 1, Fraction(0), Fraction(4), [Pitch.from_name("F4")]),
                                NoteEvent("lh1", "2", 2, Fraction(0), Fraction(4), [Pitch.from_name("F2")]),
                            ],
                        ),
                        Measure(
                            number=2,
                            events=[
                                NoteEvent("rh2", "1", 1, Fraction(0), Fraction(4), [Pitch.from_name("G4")]),
                                NoteEvent("lh2", "2", 2, Fraction(0), Fraction(4), [Pitch.from_name("C3")]),
                            ],
                        ),
                    ],
                    dynamics=[DynamicMark(1, Fraction(0), "p", staff=1)],
                    hairpins=[HairpinSpan(1, Fraction(2), 2, Fraction(1), kind="cresc", staff=2)],
                )
            ],
        )
        base = realize_score(score, ppq=960, default_bpm=64.0)
        lh_bar1 = [n for n in base.tracks[0].notes if n.pitch <= 55 and n.tick_on == 0]
        self.assertTrue(lh_bar1, "Expected left hand bar 1 note")
        self.assertLessEqual(lh_bar1[0].velocity, 58, lh_bar1)

    def test_piano_unison_dedup_chord_voicing_and_hairpin_relaxation(self) -> None:
        from sheet2midi.schema import DynamicMark, HairpinSpan

        score = ScoreIR(
            title="Piano Voicing And Unisons",
            parts=[
                Part(
                    id="P1",
                    name="Piano",
                    instrument="piano",
                    staves=2,
                    measures=[
                        Measure(
                            number=1,
                            time_signature=TimeSignature(4, 4),
                            events=[
                                # Two simultaneous F2 unison strikes across voices (different durations)
                                NoteEvent("v2_f2", "2", 2, Fraction(0), Fraction(2), [Pitch.from_name("F2")]),
                                NoteEvent("v3_f2", "3", 2, Fraction(0), Fraction(4), [Pitch.from_name("F2")]),
                                # 5 note chord on beat 1 (C3, G3, C4, E4, A5)
                                NoteEvent("v1_sop", "1", 1, Fraction(2), Fraction(2), [Pitch.from_name("A5")]),
                                NoteEvent("v1_in1", "1", 1, Fraction(2), Fraction(2), [Pitch.from_name("E4")]),
                                NoteEvent("v2_in2", "2", 2, Fraction(2), Fraction(2), [Pitch.from_name("C4")]),
                                NoteEvent("v2_in3", "2", 2, Fraction(2), Fraction(2), [Pitch.from_name("G3")]),
                                NoteEvent("v2_bas", "2", 2, Fraction(2), Fraction(2), [Pitch.from_name("C3")]),
                            ],
                        ),
                        Measure(
                            number=2,
                            events=[NoteEvent("r2", "1", 1, Fraction(0), Fraction(4), [Pitch.from_name("F4")])],
                        ),
                        Measure(
                            number=3,
                            events=[NoteEvent("r3", "1", 1, Fraction(0), Fraction(4), [Pitch.from_name("F4")])],
                        ),
                    ],
                    dynamics=[DynamicMark(1, Fraction(0), "p", staff=1)],
                    hairpins=[HairpinSpan(1, Fraction(0), 1, Fraction(2), kind="cresc", staff=1)],
                )
            ],
        )
        perf = realize_score(score, ppq=960, default_bpm=64.0)
        # Simultaneous unison F2 (41) at tick 0 must collapse to exactly 1 note with the longer 4 quarter duration
        f2_at_0 = [n for n in perf.tracks[0].notes if n.tick_on == 0 and n.pitch == 41]
        self.assertEqual(len(f2_at_0), 1, f2_at_0)
        self.assertGreaterEqual(f2_at_0[0].tick_off, 3500)

        # 5 note chord at beat 3 (tick 1920): soprano (A5=81) must lead inner voices by >= 12 velocity units
        chord_notes = [n for n in perf.tracks[0].notes if n.tick_on == 1920]
        self.assertEqual(len(chord_notes), 5, chord_notes)
        sop = max(chord_notes, key=lambda n: n.pitch)
        inners = [n for n in chord_notes if 48 < n.pitch < sop.pitch]
        for inn in inners:
            self.assertGreaterEqual(sop.velocity - inn.velocity, 12, (sop, inn))

        # Unanchored crescendo hairpin ending at q=2 must relax back toward p (2.0) by q=7
        unr = unroll_part_measures(score.parts[0].measures)
        planner = DynamicCurvePlanner(score.parts[0], unr, default_dynamic="mf")
        lvl_peak = planner.level_at(Fraction(2))
        lvl_after = planner.level_at(Fraction(7))
        self.assertGreater(lvl_peak, 3.0)
        self.assertLessEqual(lvl_after, 2.05)

    def test_satie_gymnopedie_1_validates_and_realizes(self) -> None:
        from sheet2midi.verify.validator import validate_score

        repo_root = Path(__file__).resolve().parents[1]
        satie = ScoreIR.load_json(repo_root / "examples" / "satie_gymnopedie_1.json")
        v_rep = validate_score(satie)
        self.assertTrue(v_rep.ok, v_rep.errors)
        self.assertEqual(len(v_rep.errors), 0)
        perf = realize_score(satie, ppq=960)
        info = parse_midi(write_midi(perf))
        self.assertEqual(verify_midi(info), [])
        self.assertEqual(info["unclosed_notes"], 0)

    def test_polyphonic_top_voice_and_quantile_boost_zero_mean_rubato(self) -> None:
        class _FakeBandForecaster:
            quantile_levels = (0.1, 0.5, 0.9)

            class _BandResult:
                quantile_levels = (0.1, 0.5, 0.9)

                def __init__(self, lo, mid, hi):
                    self._map = {0.1: [lo], 0.5: [mid], 0.9: [hi]}

                @property
                def median(self):
                    return self._map[0.5]

                def quantile(self, q):
                    return self._map[q]

            def forecast(
                self,
                context,
                prediction_length: int,
                known_covariates=None,
                categorical_known_covariates=None,
                symmetric_averaging: bool = False,
                clip_nonnegative: bool = False,
            ):
                mid = [
                    [0.08 * math.sin(i * 0.5) + 0.04 for i in range(prediction_length)],
                    [0.015 * math.cos(i * 0.4) for i in range(prediction_length)],
                    [0.35 * math.sin(i * 0.45) for i in range(prediction_length)],
                    [0.06 * math.cos(i * 0.3) for i in range(prediction_length)],
                    [0.45 * math.sin(i * 0.35) for i in range(prediction_length)],
                ]
                lo = [[v - (0.04 if ch == 0 else 0.35) for v in row] for ch, row in enumerate(mid)]
                hi = [[v + (0.04 if ch == 0 else 0.35) for v in row] for ch, row in enumerate(mid)]
                return self._BandResult(lo, mid, hi)

        repo_root = Path(__file__).resolve().parents[1]
        satie = ScoreIR.load_json(repo_root / "examples" / "satie_gymnopedie_1.json")
        part = satie.parts[0]
        unr = unroll_part_measures(part.measures)
        pns, slurs = build_play_notes(part, unr)
        dyn = DynamicCurvePlanner(part, unr)
        tm = TempoMap(satie, unr)
        cov_cont, _ = extract_rich_covariates(pns, slurs, dyn, tm, tm.total_quarters, instrument="piano")
        # In bar 5 (3/4, starts at quarter 12): beat 2 (step 26) plays RH F#5 (78) above LH chord [59,62,66],
        # and beat 3 (step 28) plays RH A5 (81). Top voice tracking must pick the melody rather than LH bass.
        self.assertGreater(cov_cont[0][26], 0.5)
        self.assertGreater(cov_cont[0][28], 0.8)

        fake = _FakeBandForecaster()
        base = realize_score(satie, ppq=960)
        q50 = realize_score(
            satie,
            ppq=960,
            curve_model="timestral-5m",
            curve_strength=0.75,
            curve_style_id=1,
            curve_anchor=0.35,
            curve_init_context=12,
            curve_forecaster=fake,
        )
        expr = realize_score(
            satie,
            ppq=960,
            curve_model="timestral-5m",
            curve_strength=1.30,
            curve_style_id=1,
            curve_quantile_boost=1.10,
            curve_anchor=0.35,
            curve_init_context=12,
            curve_rubato=1.85,
            curve_temperature=0.0,
            curve_bloom=0.55,
            curve_forecaster=fake,
        )
        e_info = parse_midi(write_midi(expr))
        self.assertEqual(verify_midi(e_info), [])
        self.assertEqual(e_info["unclosed_notes"], 0)
        base_cc64 = sum(1 for cc in base.tracks[0].ccs if cc.controller == 64)
        expr_cc64 = sum(1 for cc in expr.tracks[0].ccs if cc.controller == 64)
        self.assertEqual(expr_cc64, base_cc64)

        base_vels = [n.velocity for n in base.tracks[0].notes]
        q50_vels = [n.velocity for n in q50.tracks[0].notes]
        expr_vels = [n.velocity for n in expr.tracks[0].notes]
        q50_dev = sum(abs(a - b) for a, b in zip(q50_vels, base_vels))
        expr_dev = sum(abs(a - b) for a, b in zip(expr_vels, base_vels))
        self.assertGreater(expr_dev, q50_dev)
        self.assertGreater(len(expr.tempo_events), 5)
        dur_ratio = expr.duration_seconds / max(0.1, base.duration_seconds)
        self.assertLessEqual(abs(dur_ratio - 1.0), 0.05)

    def test_finetune_without_optional_deps_errors_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict("sys.modules", {"timestral": None}):
                with self.assertRaises(RuntimeError) as ctx:
                    finetune_timestral(tmp, Path(tmp) / "ckpt")
        self.assertIn("timestral", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
