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
    extract_score_covariates,
    generate_timestral_curves,
    load_timestral_forecaster,
    resolve_timestral_model_id,
)
from sheet2midi.schema import Measure, NoteEvent, Part, Pitch, ScoreIR, SlurSpan, TimeSignature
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
