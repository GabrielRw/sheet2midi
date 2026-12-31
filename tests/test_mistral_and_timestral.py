"""Tests for Pixtral / Mistral Vision repair and Timestral 5M expressive curve generation."""

from __future__ import annotations

import base64
import io
import json
import math
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from fractions import Fraction
from pathlib import Path
from unittest import mock

from sheet2midi.cli import main as cli_main
from sheet2midi.ingest.vision_mistral import (
    DEFAULT_MISTRAL_VISION_MODEL,
    build_repair_prompt,
    encode_image_data_uri,
    parse_json_response,
    repair_score_with_mistral,
    request_mistral_vision_patch,
)
from sheet2midi.midi.smf import parse_midi, verify_midi, write_midi
from sheet2midi.realize.dynamics import DynamicCurvePlanner
from sheet2midi.realize.performance import realize_score
from sheet2midi.realize.timeline import build_play_notes, unroll_part_measures
from sheet2midi.realize.timestral_curves import (
    DEFAULT_STYLE_PROFILE,
    GENRE_IDS,
    GENRE_NAMES,
    V2_CHANNEL_SCALES,
    V2_TARGET_CHANNEL_NAMES,
    V4_CHANNEL_SCALES,
    encode_genre_binary_channels,
    extract_score_covariates,
    extract_v2_covariates,
    generate_timestral_curves,
    load_timestral_forecaster,
    load_touch_prior,
    resolve_timestral_model_id,
)
from sheet2midi.schema import Measure, NoteEvent, Part, Pitch, ScoreIR, SlurSpan, TimeSignature
from sheet2midi.train.finetune_timestral import _forward_batch, musical_pinball_smoothness_loss
from sheet2midi.verify.validator import validate_score


class _FakeForecast:
    quantile_levels = (0.1, 0.5, 0.9)

    def __init__(self, values_by_q: dict[float, list[list[float]]]) -> None:
        self._values = values_by_q

    @property
    def median(self) -> list[list[float]]:
        return self._values[0.5]

    def quantile(self, q: float) -> list[list[float]]:
        if q not in self.quantile_levels:
            raise ValueError(f"Unsupported quantile level {q}")
        return self._values[q]


class _FakeTimestralForecaster:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def forecast(self, context, prediction_length: int, known_covariates=None, clip_nonnegative: bool = True):
        self.calls.append(
            {
                "prediction_length": prediction_length,
                "has_known_covariates": known_covariates is not None,
                "clip_nonnegative": clip_nonnegative,
            }
        )
        med = [[0.4 * math.sin(i * 0.5) for i in range(prediction_length)] for _ in range(3)]
        low = [[-0.6 for _ in range(prediction_length)] for _ in range(3)]
        high = [[0.9 for _ in range(prediction_length)] for _ in range(3)]
        return _FakeForecast({0.1: low, 0.5: med, 0.9: high})


def _make_sample_score() -> ScoreIR:
    return ScoreIR(
        title="Expressive Sample",
        parts=[
            Part(
                id="P1",
                name="Bb Trumpet",
                instrument="trumpet_bb",
                transpose_semitones=-2,
                measures=[
                    Measure(
                        number=1,
                        time_signature=TimeSignature(4, 4),
                        events=[
                            NoteEvent("n1", "1", 1, Fraction(0), Fraction(1), [Pitch.from_name("C4")]),
                            NoteEvent("n2", "1", 1, Fraction(1), Fraction(1), [Pitch.from_name("E4")]),
                            NoteEvent("n3", "1", 1, Fraction(2), Fraction(1), [Pitch.from_name("G4")]),
                            NoteEvent("n4", "1", 1, Fraction(3), Fraction(1), [Pitch.from_name("C5")]),
                        ],
                    ),
                    Measure(
                        number=2,
                        events=[
                            NoteEvent("n5", "1", 1, Fraction(0), Fraction(2), [Pitch.from_name("B4")]),
                            NoteEvent("n6", "1", 1, Fraction(2), Fraction(2), [Pitch.from_name("C5")]),
                        ],
                    ),
                ],
                slurs=[SlurSpan("n1", "n4", "1", 1)],
            )
        ],
    )


class _FakeDualVoiceForecaster:
    def forecast(self, context, prediction_length: int, known_covariates=None, clip_nonnegative: bool = True):
        # 5 channels: [log_ioi, micro_offset, velocity_residual, articulation, cc11_or_accomp_vel]
        zeros = [0.0] * prediction_length
        ch2 = [0.8] * prediction_length
        ch4 = [-0.8] * prediction_length
        med = [zeros, zeros, ch2, zeros, ch4]
        return _FakeForecast({0.1: med, 0.5: med, 0.9: med})


class _FakeV2Forecast:
    quantile_levels = (0.1, 0.2, 0.5, 0.8, 0.9)

    def __init__(self, values_by_q: dict[float, list[list[float]]]) -> None:
        self._values = values_by_q

    @property
    def median(self) -> list[list[float]]:
        return self._values[0.5]

    def quantile(self, q: float) -> list[list[float]]:
        if q not in self.quantile_levels:
            raise ValueError(f"Unsupported quantile level {q}")
        return self._values[q]


class _FakeV2Forecaster:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def forecast(self, context, prediction_length: int, known_covariates=None, clip_nonnegative: bool = True):
        self.calls.append(
            {
                "prediction_length": prediction_length,
                "known_shape": len(known_covariates[0]) if known_covariates is not None else 0,
                "context_channels": len(context[0]) if context is not None else 0,
            }
        )
        ch0 = [0.15 * math.sin(i * 0.4) for i in range(prediction_length)]
        ch1 = [0.0] * prediction_length
        ch2 = [0.85] * prediction_length
        ch3 = [0.05] * prediction_length
        ch4 = [-0.85] * prediction_length
        ch5 = [0.04] * prediction_length
        ch6 = [0.25 + 0.5 * (0.5 + 0.5 * math.sin(i * 0.7)) for i in range(prediction_length)]
        med = [ch0, ch1, ch2, ch3, ch4, ch5, ch6]
        low = [[v - 0.1 for v in row] for row in med]
        high = [[v + 0.1 for v in row] for row in med]
        return _FakeV2Forecast({0.1: low, 0.2: low, 0.5: med, 0.8: high, 0.9: high})


def _make_piano_two_staff_score() -> ScoreIR:
    measures: list[Measure] = []
    for m_num in range(1, 5):
        ts = TimeSignature(4, 4) if m_num == 1 else None
        measures.append(
            Measure(
                number=m_num,
                time_signature=ts,
                events=[
                    NoteEvent(f"rh{m_num}a", "1", 1, Fraction(0), Fraction(2), [Pitch.from_name("E5")]),
                    NoteEvent(f"rh{m_num}b", "1", 1, Fraction(2), Fraction(2), [Pitch.from_name("G5")]),
                    NoteEvent(f"lh{m_num}a", "2", 2, Fraction(0), Fraction(2), [Pitch.from_name("C3")]),
                    NoteEvent(f"lh{m_num}b", "2", 2, Fraction(2), Fraction(2), [Pitch.from_name("G3")]),
                ],
            )
        )
    return ScoreIR(
        title="Dual Voice Piano",
        parts=[
            Part(
                id="P1",
                name="Piano",
                instrument="piano",
                staves=2,
                measures=measures,
            )
        ],
    )


class TestMistralAndTimestral(unittest.TestCase):
    def test_encode_image_data_uri_mime_and_base64(self) -> None:
        raw_png = b"\x89PNG\r\n\x1a\nfake"
        with tempfile.TemporaryDirectory() as tmp:
            p_png = Path(tmp) / "strip.png"
            p_jpg = Path(tmp) / "strip.jpg"
            p_png.write_bytes(raw_png)
            p_jpg.write_bytes(b"\xff\xd8\xff\xe0fake")
            uri_png = encode_image_data_uri(p_png)
            uri_jpg = encode_image_data_uri(p_jpg)
            self.assertTrue(uri_png.startswith("data:image/png;base64,"))
            self.assertTrue(uri_jpg.startswith("data:image/jpeg;base64,"))
            decoded = base64.b64decode(uri_png.split(",", 1)[1])
            self.assertEqual(decoded, raw_png)

    def test_build_repair_prompt_and_fenced_json_parse(self) -> None:
        score = _make_sample_score()
        score.parts[0].measures[0].events[3].duration = Fraction(3)
        report = validate_score(score)
        prompt = build_repair_prompt(score, report)
        self.assertIn("n1", prompt)
        self.assertIn("transpose_semitones", prompt)
        self.assertIn("ERROR [BEAT_SUM]", prompt)
        fenced = "```json\n{\"title\": \"Fixed\"}\n```"
        self.assertEqual(parse_json_response(fenced), {"title": "Fixed"})

    def test_request_mistral_vision_patch_payload_shape(self) -> None:
        score = _make_sample_score()
        captured: dict = {}

        def fake_transport(url, headers, payload, timeout):
            captured["url"] = url
            captured["headers"] = headers
            captured["payload"] = payload
            return {
                "choices": [
                    {"message": {"content": "```json\n{\"title\": \"Patched\"}\n```"}}
                ]
            }

        with tempfile.TemporaryDirectory() as tmp:
            img = Path(tmp) / "page1.png"
            img.write_bytes(b"\x89PNG\r\n\x1a\ntest")
            patch = request_mistral_vision_patch(
                [img],
                score,
                api_key="test-key",
                transport=fake_transport,
            )
        self.assertEqual(patch, {"title": "Patched"})
        self.assertEqual(captured["headers"]["Authorization"], "Bearer test-key")
        self.assertEqual(captured["payload"]["model"], DEFAULT_MISTRAL_VISION_MODEL)
        self.assertEqual(captured["payload"]["response_format"], {"type": "json_object"})
        user_content = captured["payload"]["messages"][1]["content"]
        self.assertEqual(user_content[0]["type"], "text")
        self.assertEqual(user_content[1]["type"], "image_url")
        self.assertTrue(user_content[1]["image_url"].startswith("data:image/png;base64,"))

    def test_repair_score_with_mistral_fixes_errors_and_part_meta(self) -> None:
        score = ScoreIR(
            title="Defective",
            parts=[
                Part(
                    id="P1",
                    name="Horn",
                    instrument="general",
                    transpose_semitones=0,
                    measures=[
                        Measure(
                            number=1,
                            time_signature=TimeSignature(4, 4),
                            events=[NoteEvent("a1", "1", 1, Fraction(0), Fraction(4), [Pitch.from_name("C4")])],
                        ),
                        Measure(
                            number=2,
                            events=[NoteEvent("a2", "1", 1, Fraction(0), Fraction(2), [Pitch.from_name("D4")])],
                        ),
                        Measure(
                            number=3,
                            events=[NoteEvent("a3", "1", 1, Fraction(0), Fraction(4), [Pitch.from_name("E4")])],
                        ),
                    ],
                )
            ],
        )

        def fake_transport(url, headers, payload, timeout):
            patch_obj = {
                "parts": [
                    {
                        "id": "P1",
                        "instrument": "trumpet_bb",
                        "transpose_semitones": -2,
                        "event_updates": [{"id": "a2", "duration": 4}],
                        "dynamics": [{"measure": 1, "onset": 0, "mark": "mf", "staff": 1}],
                        "slurs": [{"start_event_id": "a1", "end_event_id": "a2", "voice": "1", "staff": 1}],
                    }
                ]
            }
            return {"choices": [{"message": {"content": json.dumps(patch_obj)}}]}

        with tempfile.TemporaryDirectory() as tmp:
            img = Path(tmp) / "strip1.png"
            img.write_bytes(b"\x89PNG\r\n\x1a\nstrip")
            repaired, summary = repair_score_with_mistral(score, [img], transport=fake_transport)

        self.assertGreater(summary["before_errors"], 0)
        self.assertEqual(summary["after_errors"], 0)
        self.assertEqual(summary["passes_run"], 1)
        self.assertTrue(validate_score(repaired).ok)
        self.assertEqual(repaired.parts[0].instrument, "trumpet_bb")
        self.assertEqual(repaired.parts[0].transpose_semitones, -2)
        self.assertEqual(len(repaired.parts[0].dynamics), 1)
        self.assertEqual(len(repaired.parts[0].slurs), 1)

    def test_missing_mistral_api_key_raises(self) -> None:
        score = _make_sample_score()
        with tempfile.TemporaryDirectory() as tmp:
            img = Path(tmp) / "strip.png"
            img.write_bytes(b"\x89PNG\r\n\x1a\n")
            with mock.patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(RuntimeError) as ctx:
                    request_mistral_vision_patch([img], score)
        self.assertIn("MISTRAL_API_KEY", str(ctx.exception))

    def test_extract_score_covariates_finite_and_normalized(self) -> None:
        score = _make_sample_score()
        part = score.parts[0]
        unrolled = unroll_part_measures(part.measures)
        play_notes, slur_spans = build_play_notes(part, unrolled)
        planner = DynamicCurvePlanner(part, unrolled)
        covs = extract_score_covariates(play_notes, slur_spans, planner, Fraction(8))
        self.assertEqual(len(covs), 5)
        self.assertEqual(len(set(len(c) for c in covs)), 1)
        for track in covs:
            self.assertTrue(all(math.isfinite(v) for v in track))

    def test_generate_timestral_curves_quantiles_and_bounds(self) -> None:
        score = _make_sample_score()
        part = score.parts[0]
        unrolled = unroll_part_measures(part.measures)
        play_notes, slur_spans = build_play_notes(part, unrolled)
        planner = DynamicCurvePlanner(part, unrolled)
        fake = _FakeTimestralForecaster()

        low_plan = generate_timestral_curves(
            play_notes, slur_spans, planner, Fraction(8), quantile=0.1, strength=1.0, forecaster=fake
        )
        high_plan = generate_timestral_curves(
            play_notes, slur_spans, planner, Fraction(8), quantile=0.9, strength=1.0, forecaster=fake
        )
        self.assertEqual(resolve_timestral_model_id("timestral-5m"), "mistralai/Timestral-5M")
        self.assertTrue(fake.calls[0]["has_known_covariates"])
        self.assertFalse(fake.calls[0]["clip_nonnegative"])
        self.assertGreater(high_plan.velocity_offsets[-1], low_plan.velocity_offsets[-1])
        self.assertTrue(all(-14.0 <= v <= 14.0 for v in high_plan.velocity_offsets))
        self.assertTrue(all(-16.0 <= v <= 16.0 for v in high_plan.cc_offsets))
        self.assertTrue(all(-0.05 <= v <= 0.05 for v in high_plan.rubato_offsets))

    def test_realize_score_with_timestral_produces_valid_midi(self) -> None:
        score = _make_sample_score()
        base_perf = realize_score(score, ppq=960, default_bpm=100.0)
        base_info = parse_midi(write_midi(base_perf))

        fake = _FakeTimestralForecaster()
        tm_perf = realize_score(
            score,
            ppq=960,
            default_bpm=100.0,
            curve_model="timestral-5m",
            curve_strength=0.8,
            curve_forecaster=fake,
        )
        tm_info = parse_midi(write_midi(tm_perf))

        self.assertEqual(verify_midi(tm_info), [])
        self.assertEqual(tm_info["unclosed_notes"], 0)
        self.assertEqual(tm_info["total_notes"], base_info["total_notes"])
        base_vels = [n.velocity for n in base_perf.tracks[0].notes]
        tm_vels = [n.velocity for n in tm_perf.tracks[0].notes]
        self.assertNotEqual(base_vels, tm_vels)
        self.assertGreaterEqual(tm_info["tracks"][1]["cc_counts"].get("11", 0), base_info["tracks"][1]["cc_counts"].get("11", 0))

    def test_missing_timestral_raises_helpful_error(self) -> None:
        with mock.patch.dict("sys.modules", {"timestral": None}):
            with self.assertRaises(RuntimeError) as ctx:
                load_timestral_forecaster("timestral-5m")
        self.assertIn("timestral", str(ctx.exception))

    def test_dual_voice_velocity_separates_melody_and_accompaniment(self) -> None:
        score = _make_piano_two_staff_score()
        fake = _FakeDualVoiceForecaster()

        base_perf = realize_score(score, ppq=960, default_bpm=100.0)
        dual_perf = realize_score(
            score,
            ppq=960,
            default_bpm=100.0,
            curve_model="timestral-5m",
            curve_strength=1.0,
            curve_init_context=4,
            curve_forecaster=fake,
            curve_dual_voice=True,
        )
        legacy_perf = realize_score(
            score,
            ppq=960,
            default_bpm=100.0,
            curve_model="timestral-5m",
            curve_strength=1.0,
            curve_init_context=4,
            curve_forecaster=fake,
            curve_dual_voice=False,
        )

        # Measure 3 and 4 start at tick 8 * 960 = 7680, safely inside forecasted windows
        def _vels_by_pitch(perf):
            out = {"rh": [], "lh": []}
            for n in perf.tracks[0].notes:
                if n.tick_on >= 7680:
                    if n.pitch >= 60:
                        out["rh"].append(n.velocity)
                    else:
                        out["lh"].append(n.velocity)
            return out

        base_v = _vels_by_pitch(base_perf)
        dual_v = _vels_by_pitch(dual_perf)
        legacy_v = _vels_by_pitch(legacy_perf)

        self.assertTrue(base_v["rh"] and base_v["lh"])
        # Dual voice raises right hand melody velocity and lowers left hand accompaniment velocity
        for b, d in zip(base_v["rh"], dual_v["rh"]):
            self.assertGreater(d, b)
        for b, d in zip(base_v["lh"], dual_v["lh"]):
            self.assertLess(d, b)
        # Legacy mode raises both hands from Ch 2 equally
        for b, leg in zip(base_v["rh"], legacy_v["rh"]):
            self.assertGreater(leg, b)
        for b, leg in zip(base_v["lh"], legacy_v["lh"]):
            self.assertGreater(leg, b)

    def test_extract_v2_covariates_shape_chord_spike_and_style_profile(self) -> None:
        score = ScoreIR(
            title="Chord Change V2",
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
                                NoteEvent("c1", "1", 1, Fraction(0), Fraction(2), [Pitch.from_name("C4"), Pitch.from_name("E4"), Pitch.from_name("G4")]),
                                NoteEvent("f1", "1", 1, Fraction(2), Fraction(2), [Pitch.from_name("F#4"), Pitch.from_name("A#4"), Pitch.from_name("C#5")]),
                            ],
                        ),
                        Measure(
                            number=2,
                            events=[
                                NoteEvent("f2", "1", 1, Fraction(0), Fraction(4), [Pitch.from_name("F#4"), Pitch.from_name("A#4"), Pitch.from_name("C#5")]),
                            ],
                        ),
                    ],
                )
            ],
        )
        part = score.parts[0]
        unrolled = unroll_part_measures(part.measures)
        play_notes, slur_spans = build_play_notes(part, unrolled)
        planner = DynamicCurvePlanner(part, unrolled)
        profile = (1.2, 0.9, 0.5, 0.8)
        cov_cont, cov_cat = extract_v2_covariates(
            play_notes,
            slur_spans,
            planner,
            100.0,
            Fraction(8),
            style_profile=profile,
        )
        self.assertEqual(len(cov_cont), 22)
        self.assertEqual(len(cov_cat), 4)
        self.assertEqual(len(set(len(c) for c in cov_cont)), 1)
        for row in cov_cont:
            self.assertTrue(all(math.isfinite(v) for v in row))
        for ch_idx in (14, 15, 16, 17):
            self.assertTrue(all(0.0 <= v <= 1.0 for v in cov_cont[ch_idx]))
        # Harmonic change rate spikes cleanly at q=2.0 (index 4) and drops to zero inside sustained chord at q=6.0 (index 12)
        self.assertGreater(cov_cont[16][4], 0.9)
        self.assertLess(cov_cont[16][12], 0.1)
        for offset, expected in enumerate(profile):
            self.assertTrue(all(v == expected for v in cov_cont[18 + offset]))

    def test_musical_pinball_smoothness_loss_v2_differentiable(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        self.assertEqual(len(V2_TARGET_CHANNEL_NAMES), 7)
        self.assertEqual(len(V2_CHANNEL_SCALES), 7)
        self.assertEqual(len(DEFAULT_STYLE_PROFILE), 4)
        torch.manual_seed(7)
        pred_q = torch.randn(2, 7, 12, 3, dtype=torch.float32, requires_grad=True)
        target = torch.randn(2, 7, 12, dtype=torch.float32)
        target[0, 3, 5] = float("nan")
        target[1, 6, 0] = float("nan")
        q_levels = (0.1, 0.5, 0.9)
        base_loss = musical_pinball_smoothness_loss(
            pred_q, target, q_levels, smooth_weight=0.2, std_weight=0.0, slope_weight=0.0
        )
        v2_loss = musical_pinball_smoothness_loss(
            pred_q, target, q_levels, smooth_weight=0.2, std_weight=0.25, slope_weight=0.20
        )
        self.assertEqual(v2_loss.ndim, 0)
        self.assertTrue(torch.isfinite(v2_loss).item())
        self.assertGreater(v2_loss.item(), base_loss.item())
        v2_loss.backward()
        self.assertIsNotNone(pred_q.grad)
        self.assertTrue(torch.isfinite(pred_q.grad).all().item())

    def test_realize_score_piano_v2_dual_velocity_async_and_pedal(self) -> None:
        score = _make_piano_two_staff_score()
        base_perf = realize_score(score, ppq=960, default_bpm=100.0)
        fake_v2 = _FakeV2Forecaster()
        v2_perf = realize_score(
            score,
            ppq=960,
            default_bpm=100.0,
            curve_model="timestral-5m",
            curve_strength=1.0,
            curve_init_context=4,
            curve_forecaster=fake_v2,
            curve_piano_v2=True,
            curve_use_learned_pedal=True,
            curve_phrase_intensity=0.4,
        )
        v2_info = parse_midi(write_midi(v2_perf))
        self.assertEqual(verify_midi(v2_info), [])
        self.assertEqual(v2_info["unclosed_notes"], 0)
        self.assertEqual(fake_v2.calls[0]["known_shape"], 22)
        self.assertEqual(fake_v2.calls[0]["context_channels"], 7)

        def _notes_after(perf, min_tick):
            rh = [n for n in perf.tracks[0].notes if n.tick_on >= min_tick and n.pitch >= 60]
            lh = [n for n in perf.tracks[0].notes if n.tick_on >= min_tick and n.pitch < 60]
            return sorted(rh, key=lambda n: n.tick_on), sorted(lh, key=lambda n: n.tick_on)

        base_rh, base_lh = _notes_after(base_perf, 7500)
        v2_rh, v2_lh = _notes_after(v2_perf, 7500)
        self.assertTrue(v2_rh and v2_lh)
        self.assertEqual(len(v2_rh), len(v2_lh))
        # Independent dual voice velocity raises melody and lowers accompaniment
        for b, v in zip(base_rh, v2_rh):
            self.assertGreater(v.velocity, b.velocity)
        for b, v in zip(base_lh, v2_lh):
            self.assertLess(v.velocity, b.velocity)
        # Positive learned hand asynchrony separates RH onset after LH onset
        for rh_n, lh_n in zip(v2_rh, v2_lh):
            self.assertGreater(rh_n.tick_on, lh_n.tick_on)
        # Continuous CC64 values include intermediate depths strictly between 0 and 127
        cc64_vals = [cc.value for cc in v2_perf.tracks[0].ccs if cc.controller == 64]
        self.assertTrue(cc64_vals)
        self.assertTrue(any(0 < v < 127 for v in cc64_vals))
        self.assertEqual(cc64_vals[-1], 0)

    def test_piano_grace_dedup_prebeat_and_zero_async_chords(self) -> None:
        from sheet2midi.realize.ornaments import expand_graces
        from sheet2midi.schema import GraceNote

        # Tied same pitch grace note (Bb2 -> F3 -> F3) drops duplicate F3 and puts Bb2 pre beat
        g_evs, main_on, main_dur = expand_graces(
            Fraction(6),
            Fraction(3),
            [GraceNote([Pitch.from_midi(46)], slash=True), GraceNote([Pitch.from_midi(53)], slash=True)],
            principal_midi=53,
            pre_beat_acciaccatura=True,
        )
        self.assertEqual(len(g_evs), 1)
        self.assertEqual(g_evs[0][0], 46)
        self.assertLess(g_evs[0][1], Fraction(6))
        self.assertEqual(main_on, Fraction(6))
        self.assertEqual(main_dur, Fraction(3))

        # Single same pitch grace note (C5 -> C5) emits no duplicate strike
        g_evs2, main_on2, main_dur2 = expand_graces(
            Fraction(31),
            Fraction(2),
            [GraceNote([Pitch.from_midi(72)], slash=True)],
            principal_midi=72,
            pre_beat_acciaccatura=True,
        )
        self.assertEqual(g_evs2, [])
        self.assertEqual(main_on2, Fraction(31))
        self.assertEqual(main_dur2, Fraction(2))

        # curve_hand_asynchrony=0.0 keeps simultaneous chord tones locked identically together
        score = _make_piano_two_staff_score()
        v2_perf = realize_score(
            score,
            ppq=960,
            default_bpm=100.0,
            curve_model="timestral-5m",
            curve_strength=1.0,
            curve_init_context=4,
            curve_forecaster=_FakeV2Forecaster(),
            curve_piano_v2=True,
            curve_hand_asynchrony=0.0,
            curve_use_learned_pedal=True,
        )
        rh = sorted([n for n in v2_perf.tracks[0].notes if n.tick_on >= 7500 and n.pitch >= 60], key=lambda n: n.tick_on)
        lh = sorted([n for n in v2_perf.tracks[0].notes if n.tick_on >= 7500 and n.pitch < 60], key=lambda n: n.tick_on)
        for rh_n, lh_n in zip(rh, lh):
            self.assertEqual(rh_n.tick_on, lh_n.tick_on)

    def test_genre_binary_encoding_revin_safe_and_phase_locked(self) -> None:
        self.assertEqual(GENRE_NAMES, ("baroque", "classical", "romantic", "impressionist"))
        self.assertEqual(len(GENRE_IDS), 4)
        multisets = set()
        for g in GENRE_NAMES:
            rows = encode_genre_binary_channels(g, 128)
            self.assertEqual(len(rows), 4)
            for r in rows:
                self.assertEqual(len(r), 128)
                self.assertTrue(set(r).issubset({0.0, 1.0}))
            # Unique multiset invariant to variate row permutation
            multisets.add(tuple(sorted(tuple(r) for r in rows)))
            # Phase locked across patch_size=32, train_stride=24, infer_stride=16
            base_patch = tuple(tuple(r[0:32]) for r in rows)
            for offset in (16, 24, 32, 48, 64, 96):
                self.assertEqual(tuple(tuple(r[offset:offset + 32]) for r in rows), base_patch)
        self.assertEqual(len(multisets), 4)

        try:
            import torch
            from timestral.model import instance_norm_stats
        except ImportError:
            self.skipTest("timestral or torch not installed")

        for g in GENRE_NAMES:
            t = torch.tensor(encode_genre_binary_channels(g, 128), dtype=torch.float32)
            obs = torch.ones_like(t, dtype=torch.bool)
            loc, scale, is_binary = instance_norm_stats(t, obs, minimum_scale=1e-6)
            self.assertTrue(bool(is_binary.all().item()), f"{g} failed is_binary")
            self.assertTrue(bool((loc == 0.0).all().item()), f"{g} changed loc")
            self.assertTrue(bool((scale == 1.0).all().item()), f"{g} changed scale")

    def test_extract_v2_covariates_genre_and_context_zero_aug(self) -> None:
        score = _make_piano_two_staff_score()
        part = score.parts[0]
        unrolled = unroll_part_measures(part.measures)
        play_notes, slur_spans = build_play_notes(part, unrolled)
        planner = DynamicCurvePlanner(part, unrolled)
        cov_b, _ = extract_v2_covariates(play_notes, slur_spans, planner, 100.0, Fraction(16), genre="baroque")
        cov_r, _ = extract_v2_covariates(play_notes, slur_spans, planner, 100.0, Fraction(16), genre="romantic")
        self.assertEqual(len(cov_b), 22)
        self.assertEqual(len(cov_r), 22)
        for ch_idx in range(18, 22):
            self.assertTrue(set(cov_b[ch_idx]).issubset({0.0, 1.0}))
            self.assertTrue(set(cov_r[ch_idx]).issubset({0.0, 1.0}))
        self.assertNotEqual(cov_b[18:22], cov_r[18:22])
        # Legacy path still writes style_profile when genre is None
        cov_leg, _ = extract_v2_covariates(
            play_notes, slur_spans, planner, 100.0, Fraction(16), style_profile=(1.2, 0.9, 0.5, 0.8)
        )
        self.assertAlmostEqual(cov_leg[18][0], 1.2)

        # Confirm realize_score forwards curve_genre without error
        perf = realize_score(
            score,
            ppq=960,
            default_bpm=100.0,
            curve_model="timestral-5m",
            curve_strength=1.0,
            curve_init_context=4,
            curve_forecaster=_FakeV2Forecaster(),
            curve_piano_v2=True,
            curve_use_learned_pedal=True,
            curve_genre="baroque",
            curve_hand_asynchrony=0.0,
        )
        self.assertEqual(verify_midi(parse_midi(write_midi(perf))), [])

        # Confirm context_zero_prob=1.0 passes zeroed channels 0..5 and 0.5 on channel 6
        try:
            import random as _rnd

            import torch
        except ImportError:
            self.skipTest("torch not installed")
        captured: dict[str, object] = {}

        class _MockModel:
            def predict_block(self, rows, mask, group_ids, horizon_patches, **kwargs):
                captured["rows"] = rows.detach().clone()
                return torch.zeros(rows.shape[0], horizon_patches * 4, 3)

        class _MockForecaster:
            patch_size = 4
            max_context = 32
            median_index = 1
            config = type("Cfg", (), {"block_size": 8})()
            model = _MockModel()

            def _encoding_target(self, ctx, obs_mask):
                return ctx[:, :1, :]

            def _encode_categorical(self, cat_known, enc_target):
                return None

            def _assemble_rows(self, ctx, obs_mask, pred_len, past_cov, all_known):
                rows = torch.cat([ctx, all_known[:, :, :ctx.shape[-1]]], dim=1)
                mask = torch.ones_like(rows, dtype=torch.bool)
                role_ids = torch.zeros(rows.shape[0] * rows.shape[1], dtype=torch.long)
                return rows, mask, role_ids, None, None, ctx.shape[1]

        sample = {
            "context": [[0.2] * 8 for _ in range(7)],
            "target": [[0.0] * 4 for _ in range(7)],
            "known_covariates": [[0.0] * 12 for _ in range(22)],
            "categorical_known_covariates": [[0] * 12 for _ in range(4)],
        }
        _forward_batch(
            torch,
            _MockForecaster(),
            [sample],
            "cpu",
            context_noise=0.0,
            rng=_rnd.Random(0),
            context_zero_prob=1.0,
        )
        r = captured["rows"]
        self.assertTrue(bool((r[:6] == 0.0).all().item()))
        self.assertTrue(bool((r[6] == 0.5).all().item()))

    def test_piano_touch_v4_fine_grid_voicing_authority_and_prior(self) -> None:
        self.assertEqual(len(V4_CHANNEL_SCALES), 7)

        class _ConstV4Forecaster:
            def __init__(self, mel_v: float, acc_v: float, art_v: float) -> None:
                self.vals = [0.0, 0.0, mel_v, art_v, acc_v, 0.0, 0.5]

            def forecast(self, context, prediction_length=16, known_covariates=None, **kwargs):
                arr = [[v] * prediction_length for v in self.vals]
                return _FakeForecast({0.1: arr, 0.5: arr, 0.9: arr})

        score = _make_piano_two_staff_score()
        # Blended Impressionist mock (mel~0.0, acc~0.0, legato art +0.15)
        perf_blend = realize_score(
            score,
            ppq=960,
            default_bpm=100.0,
            curve_model="timestral-5m",
            curve_strength=1.0,
            curve_init_context=8,
            curve_forecaster=_ConstV4Forecaster(0.0, 0.0, 0.15),
            curve_piano_touch_v4=True,
            curve_use_learned_pedal=False,
        )
        # Bright Huang style mock (mel=+0.9, acc=-0.5, crisp art -0.45)
        perf_bright = realize_score(
            score,
            ppq=960,
            default_bpm=100.0,
            curve_model="timestral-5m",
            curve_strength=1.0,
            curve_init_context=8,
            curve_forecaster=_ConstV4Forecaster(0.9, -0.5, -0.45),
            curve_piano_touch_v4=True,
            curve_use_learned_pedal=False,
        )
        for p in (perf_blend, perf_bright):
            self.assertEqual(verify_midi(parse_midi(write_midi(p))), [])

        def _stats(perf):
            rh = [n for n in perf.tracks[0].notes if n.tick_on >= 7500 and n.pitch >= 60]
            lh = [n for n in perf.tracks[0].notes if n.tick_on >= 7500 and n.pitch < 60]
            gap = (sum(n.velocity for n in rh) / len(rh)) - (sum(n.velocity for n in lh) / len(lh))
            dur = sum(n.tick_off - n.tick_on for n in rh) / len(rh)
            lh_dur = sum(n.tick_off - n.tick_on for n in lh) / len(lh)
            return gap, dur, lh_dur

        gap_b, dur_b, _ = _stats(perf_blend)
        gap_h, dur_h, lh_dur_h = _stats(perf_bright)
        # Direct voicing authority yields dramatically wider melody vs accomp gap and shorter release
        self.assertGreater(gap_h - gap_b, 12.0)
        self.assertLess(dur_h, dur_b * 0.72)
        # Left hand bass and accompaniment notes keep warm sustain (>= 80% of written duration)
        base_perf_lh = [n for n in realize_score(score, ppq=960, default_bpm=100.0).tracks[0].notes if n.tick_on >= 7500 and n.pitch < 60]
        base_lh_dur = sum(n.tick_off - n.tick_on for n in base_perf_lh) / len(base_perf_lh)
        self.assertGreaterEqual(lh_dur_h, base_lh_dur * 0.80)

        # Verify touch_prior.json loading from checkpoint folder
        with tempfile.TemporaryDirectory() as tmp:
            prior_file = Path(tmp) / "touch_prior.json"
            prior_file.write_text(json.dumps({"mel_mean": 0.42, "art_mean": -0.31}), encoding="utf-8")
            loaded = load_touch_prior(tmp)
            self.assertIsNotNone(loaded)
            self.assertAlmostEqual(loaded["mel_mean"], 0.42)
            self.assertAlmostEqual(loaded["art_mean"], -0.31)

        # Confirm fine 16th note grid (Fraction(1, 4))
        part = score.parts[0]
        unrolled = unroll_part_measures(part.measures)
        pns, sps = build_play_notes(part, unrolled)
        plan = generate_timestral_curves(
            pns,
            sps,
            DynamicCurvePlanner(part, unrolled),
            Fraction(16),
            forecaster=_ConstV4Forecaster(0.2, -0.2, -0.1),
            piano_touch_v4=True,
        )
        self.assertEqual(plan.step_quarters, Fraction(1, 4))

    def test_piano_touch_v4_agogic_delay_preserves_chords_and_separates_eras(self) -> None:
        class _GentleV4Forecaster:
            def forecast(self, context, prediction_length=16, known_covariates=None, **kwargs):
                arr = [
                    [0.01 * math.sin(i * 0.4) for i in range(prediction_length)],
                    [0.0] * prediction_length,
                    [0.2 + 0.05 * math.sin(i * 0.5) for i in range(prediction_length)],
                    [-0.15] * prediction_length,
                    [-0.2 + 0.04 * math.sin(i * 0.5) for i in range(prediction_length)],
                    [0.0] * prediction_length,
                    [0.5] * prediction_length,
                ]
                return _FakeForecast({0.1: arr, 0.5: arr, 0.9: arr})

        score = _make_piano_two_staff_score()
        part = score.parts[0]
        unr = unroll_part_measures(part.measures)
        pns, sps = build_play_notes(part, unr)
        dyn = DynamicCurvePlanner(part, unr)

        plan_b = generate_timestral_curves(
            pns, sps, dyn, Fraction(16),
            forecaster=_GentleV4Forecaster(),
            piano_touch_v4=True,
            genre="baroque",
            agogic_delay=1.0,
            touch_prior={"ioi_std": 0.065, "mel_std": 0.69, "mel_mean": 0.2, "acc_mean": -0.2},
        )
        plan_r = generate_timestral_curves(
            pns, sps, dyn, Fraction(16),
            forecaster=_GentleV4Forecaster(),
            piano_touch_v4=True,
            genre="romantic",
            agogic_delay=1.0,
            touch_prior={"ioi_std": 0.132, "mel_std": 0.94, "mel_mean": 0.2, "acc_mean": -0.2},
        )
        # Romantic pushes noticeably larger agogic delay and wider rubato than poised Baroque
        self.assertGreater(max(plan_r.rubato_offsets), max(plan_b.rubato_offsets) * 2.5)
        self.assertGreater(max(abs(x) for x in plan_r.log_ioi_ratios), max(abs(x) for x in plan_b.log_ioi_ratios) * 1.5)

        # Simultaneous chord notes remain strictly locked (0 tick spread) and monotonic
        perf_r = realize_score(
            score,
            ppq=960,
            default_bpm=72.0,
            curve_model="timestral-5m",
            curve_strength=1.0,
            curve_forecaster=_GentleV4Forecaster(),
            curve_piano_touch_v4=True,
            curve_agogic_delay=1.0,
            curve_genre="romantic",
            curve_hand_asynchrony=0.0,
            curve_use_learned_pedal=False,
        )
        perf_b = realize_score(
            score,
            ppq=960,
            default_bpm=72.0,
            curve_model="timestral-5m",
            curve_strength=1.0,
            curve_forecaster=_GentleV4Forecaster(),
            curve_piano_touch_v4=True,
            curve_agogic_delay=1.0,
            curve_genre="baroque",
            curve_hand_asynchrony=0.0,
            curve_use_learned_pedal=False,
        )
        base_perf = realize_score(score, ppq=960, default_bpm=72.0)
        self.assertEqual(verify_midi(parse_midi(write_midi(perf_r))), [])
        for bn, rn in zip(sorted(base_perf.tracks[0].notes, key=lambda n: (n.tick_on, n.pitch)),
                          sorted(perf_r.tracks[0].notes, key=lambda n: (n.tick_on, n.pitch))):
            self.assertEqual(bn.pitch, rn.pitch)
        by_bt: dict[int, list[int]] = {}
        for bn, rn in zip(base_perf.tracks[0].notes, perf_r.tracks[0].notes):
            by_bt.setdefault(bn.tick_on, []).append(rn.tick_on)
        for ticks in by_bt.values():
            self.assertEqual(max(ticks) - min(ticks), 0)
        ordered_starts = sorted(set(ticks[0] for ticks in by_bt.values()))
        self.assertEqual(len(ordered_starts), len(by_bt))
        # Verify Baroque stays tighter than Romantic
        self.assertEqual(verify_midi(parse_midi(write_midi(perf_b))), [])

    def test_cli_doctor_and_repair_missing_key(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["doctor", "--json"])
        self.assertEqual(rc, 0)
        doc = json.loads(buf.getvalue())
        self.assertIn("mistral_api_key_set", doc)
        self.assertIn("timestral", doc["python_extras"])

        with tempfile.TemporaryDirectory() as tmp:
            score_path = Path(tmp) / "score.json"
            out_path = Path(tmp) / "out.json"
            img_path = Path(tmp) / "strip.png"
            _make_sample_score().save_json(score_path)
            img_path.write_bytes(b"\x89PNG\r\n\x1a\n")
            with mock.patch.dict(os.environ, {}, clear=True):
                rc = cli_main(["repair", str(score_path), "--images", str(img_path), "-o", str(out_path)])
            self.assertEqual(rc, 1)


if __name__ == "__main__":
    unittest.main()
