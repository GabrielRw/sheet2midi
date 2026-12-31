"""Unit tests for OMR Phase 1: logit confidence extraction, overlapping slicing, validator, and vision hints."""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional dependency on stdlib CI
    np = None  # type: ignore[assignment]

from sheet2midi.ingest.homr_instrumented import (
    SymbolConfidence,
    aggregate_measure_confidence,
    build_prefixed_slice,
    compute_head_confidence,
    find_staff_split_columns,
    merge_sliced_staff_runs,
)
from sheet2midi.ingest.vision_repair import build_visual_diff_prompt, repair_score_with_vision
from sheet2midi.schema import Measure, NoteEvent, Part, Pitch, ScoreIR, TimeSignature
from sheet2midi.verify.validator import flagged_measures_from_report, validate_score


@dataclass
class _FakeSym:
    rhythm: str
    pitch: str = "."
    lift: str = "_"


def _sym_conf(
    rhythm: str,
    pitch: str = "C5",
    lift: str = "_",
    *,
    p_prob: float = 0.98,
    p_margin: float = 0.96,
    l_prob: float = 0.98,
    l_margin: float = 0.96,
    r_prob: float = 0.99,
    r_margin: float = 0.98,
    top2_pitch: str = "D5",
    top2_lift: str = "#",
) -> SymbolConfidence:
    return SymbolConfidence(
        rhythm=rhythm,
        pitch=pitch,
        lift=lift,
        rhythm_prob=r_prob,
        rhythm_margin=r_margin,
        pitch_prob=p_prob,
        pitch_margin=p_margin,
        pitch_entropy=0.05 if p_prob > 0.9 else 0.9,
        top2_pitch=top2_pitch,
        lift_prob=l_prob,
        lift_margin=l_margin,
        lift_entropy=0.05 if l_prob > 0.9 else 0.9,
        top2_lift=top2_lift,
    )


class TestOMRPhase1(unittest.TestCase):
    @unittest.skipIf(np is None, "numpy not installed")
    def test_compute_head_confidence_sharp_and_ambiguous(self) -> None:
        vocab = {0: "_", 1: "#", 2: "N", 3: "b"}
        sharp_logits = np.array([0.0, 8.0, 0.0, 0.0], dtype=np.float32)
        sharp = compute_head_confidence(sharp_logits, vocab)
        self.assertEqual(sharp["top1_token"], "#")
        self.assertGreater(sharp["top1_prob"], 0.99)
        self.assertGreater(sharp["prob_margin"], 0.98)
        self.assertGreater(sharp["logit_margin"], 7.9)
        self.assertLess(sharp["entropy"], 0.05)

        ambig_logits = np.array([0.0, 2.1, 2.0, 0.0], dtype=np.float32)
        ambig = compute_head_confidence(ambig_logits, vocab)
        self.assertEqual(ambig["top1_token"], "#")
        self.assertEqual(ambig["top2_token"], "N")
        self.assertLess(ambig["prob_margin"], 0.1)
        self.assertAlmostEqual(ambig["logit_margin"], 0.1, places=4)
        self.assertGreater(ambig["entropy"], 0.8)

    def test_aggregate_measure_confidence_flags_and_ranks(self) -> None:
        run = [
            _sym_conf("clef_G2", "."),
            _sym_conf("keySignature_-2", "."),
            # Bar 1: clean
            _sym_conf("note_4", "C5"),
            _sym_conf("note_4", "D5"),
            _sym_conf("barline", "."),
            # Bar 2: low accidental + low pitch + high accidental density
            _sym_conf("note_4", "A4", "#", l_prob=0.52, l_margin=0.06, top2_lift="N"),
            _sym_conf("note_4", "B4", "b"),
            _sym_conf("note_4", "E4", "N"),
            _sym_conf("note_4", "F4", "#", p_prob=0.58, p_margin=0.14, top2_pitch="G4"),
            _sym_conf("barline", "."),
            # Bar 3: low rhythm confidence only
            _sym_conf("note_8", "G4", r_prob=0.55, r_margin=0.12),
            _sym_conf("barline", "."),
        ]
        report = aggregate_measure_confidence([(0, run)])
        self.assertEqual(report["total_measures"], 3)
        self.assertEqual(report["flagged_measures"], [2, 3])
        m2 = report["measures"][1]
        self.assertIn("LOW_ACCIDENTAL_CONFIDENCE", m2["flagged_reasons"])
        self.assertIn("LOW_PITCH_CONFIDENCE", m2["flagged_reasons"])
        self.assertIn("HIGH_ACCIDENTAL_DENSITY", m2["flagged_reasons"])
        self.assertEqual(m2["uncertain_tokens"][0]["lift"], "#")
        self.assertEqual(m2["uncertain_tokens"][0]["top2_lift"], "N")
        m3 = report["measures"][2]
        self.assertEqual(m3["flagged_reasons"], ["LOW_RHYTHM_CONFIDENCE"])

    @unittest.skipIf(np is None, "numpy not installed")
    def test_find_staff_split_columns_and_prefixed_slice(self) -> None:
        h, w = 180, 2200
        img = np.full((h, w), 255, dtype=np.uint8)
        # Draw clef + key ink block on the left
        img[40:140, 20:190] = 20
        # Draw dense dark notehead/stem blocks across 5 bars with clean gaps between bars
        for b in range(5):
            bx = 260 + b * 380
            for n in range(6):
                nx = bx + n * 52
                img[55:125, nx:nx + 16] = 10

        header_end_x, spans = find_staff_split_columns(img, target_slices=2)
        self.assertGreater(header_end_x, 100)
        self.assertEqual(len(spans), 2)
        self.assertEqual(spans[0][0], 0)
        self.assertEqual(spans[1][1], w)
        # Slices must overlap
        self.assertGreater(spans[0][1], spans[1][0])

        s0 = build_prefixed_slice(img, header_end_x, spans[0][0], spans[0][1])
        s1 = build_prefixed_slice(img, header_end_x, spans[1][0], spans[1][1], pad_px=12)
        self.assertEqual(s0.shape, (h, spans[0][1]))
        expected_w1 = header_end_x + 12 + (spans[1][1] - spans[1][0])
        self.assertEqual(s1.shape, (h, expected_w1))
        # Verify prepended header matches original clef/key region and white pad exists
        np.testing.assert_array_equal(s1[:, :header_end_x], img[:, :header_end_x])
        self.assertTrue(np.all(s1[:, header_end_x:header_end_x + 12] == 255))

    def test_merge_sliced_staff_runs_prefers_higher_confidence_overlap(self) -> None:
        # Slice 1: header + bar1 + bar2 (low confidence on bar2)
        s1_syms = [
            _FakeSym("clef_G2"), _FakeSym("keySignature_-2"),
            _FakeSym("note_4", "C5"), _FakeSym("note_4", "D5"), _FakeSym("barline"),
            _FakeSym("note_4", "E5"), _FakeSym("note_4", "F5"), _FakeSym("barline"),
        ]
        s1_confs = [
            _sym_conf("clef_G2", "."), _sym_conf("keySignature_-2", "."),
            _sym_conf("note_4", "C5"), _sym_conf("note_4", "D5"), _sym_conf("barline", "."),
            _sym_conf("note_4", "E5", p_prob=0.55, p_margin=0.10), _sym_conf("note_4", "F5", p_prob=0.58, p_margin=0.12), _sym_conf("barline", "."),
        ]
        # Slice 2: synthetic header + bar2 (high confidence!) + bar3
        s2_syms = [
            _FakeSym("clef_G2"), _FakeSym("keySignature_-2"),
            _FakeSym("note_4", "E5"), _FakeSym("note_4", "F5"), _FakeSym("barline"),
            _FakeSym("note_4", "G5"), _FakeSym("note_4", "A5"), _FakeSym("barline"),
        ]
        s2_confs = [
            _sym_conf("clef_G2", "."), _sym_conf("keySignature_-2", "."),
            _sym_conf("note_4", "E5", p_prob=0.96, p_margin=0.92), _sym_conf("note_4", "F5", p_prob=0.95, p_margin=0.90), _sym_conf("barline", "."),
            _sym_conf("note_4", "G5"), _sym_conf("note_4", "A5"), _sym_conf("barline", "."),
        ]
        m_syms, m_confs = merge_sliced_staff_runs([(s1_syms, s1_confs), (s2_syms, s2_confs)])
        pitches = [s.pitch for s in m_syms if s.rhythm.startswith("note")]
        self.assertEqual(pitches, ["C5", "D5", "E5", "F5", "G5", "A5"])
        # Confirm header was kept once
        self.assertEqual(sum(1 for s in m_syms if s.rhythm == "clef_G2"), 1)
        # Confirm higher confidence bar2 was kept
        e5_conf = [c for c in m_confs if c.pitch == "E5"][0]
        self.assertGreater(e5_conf.pitch_prob, 0.90)

        # Fallback: non overlapping distinct bars keep everything
        s3_syms = [_FakeSym("clef_G2"), _FakeSym("note_4", "B5"), _FakeSym("note_4", "C6"), _FakeSym("barline")]
        s3_confs = [_sym_conf("clef_G2", "."), _sym_conf("note_4", "B5"), _sym_conf("note_4", "C6"), _sym_conf("barline", ".")]
        m2_syms, _ = merge_sliced_staff_runs([(s1_syms, s1_confs), (s3_syms, s3_confs)])
        pitches2 = [s.pitch for s in m2_syms if s.rhythm.startswith("note")]
        self.assertEqual(pitches2, ["C5", "D5", "E5", "F5", "B5", "C6"])

    def test_validator_and_vision_prompt_integrate_omr_confidence(self) -> None:
        score = ScoreIR(
            title="Conf Test",
            source={
                "omr_confidence": {
                    "version": 1,
                    "total_measures": 1,
                    "flagged_measure_count": 1,
                    "flagged_measures": [1],
                    "measures": [
                        {
                            "measure": 1,
                            "staff_index": 0,
                            "note_count": 4,
                            "accidental_count": 1,
                            "min_pitch_prob": 0.62,
                            "min_pitch_margin": 0.14,
                            "mean_pitch_entropy": 0.72,
                            "min_lift_prob": 0.54,
                            "min_lift_margin": 0.08,
                            "min_rhythm_prob": 0.98,
                            "min_rhythm_margin": 0.95,
                            "flagged_reasons": ["LOW_PITCH_CONFIDENCE", "LOW_ACCIDENTAL_CONFIDENCE"],
                            "uncertain_tokens": [
                                {
                                    "token_index": 2,
                                    "rhythm": "note_4",
                                    "pitch": "A4",
                                    "top2_pitch": "G4",
                                    "pitch_prob": 0.62,
                                    "pitch_margin": 0.14,
                                    "lift": "#",
                                    "top2_lift": "N",
                                    "lift_prob": 0.54,
                                    "lift_margin": 0.08,
                                }
                            ],
                        }
                    ],
                }
            },
            parts=[
                Part(
                    id="P1",
                    name="Bb Trumpet",
                    instrument="trumpet_bb",
                    measures=[
                        Measure(
                            number=1,
                            time_signature=TimeSignature(4, 4),
                            events=[
                                NoteEvent("e1", "1", 1, Fraction(0), Fraction(1), [Pitch.from_name("C5")]),
                                NoteEvent("e2", "1", 1, Fraction(1), Fraction(1), [Pitch.from_name("D5")]),
                                NoteEvent("e3", "1", 1, Fraction(2), Fraction(1), [Pitch.from_name("A#4")]),
                                NoteEvent("e4", "1", 1, Fraction(3), Fraction(1), [Pitch.from_name("G4")]),
                            ],
                        )
                    ],
                )
            ],
        )

        report = validate_score(score)
        self.assertTrue(report.ok)
        self.assertIn("OMR_LOW_CONFIDENCE", {i.code for i in report.warnings})
        self.assertEqual(flagged_measures_from_report(report), {1})
        self.assertEqual(report.stats.get("omr_low_confidence_measures"), 1)

        prompt = build_visual_diff_prompt(score, report, (1, 1), is_stacked_diff=True)
        self.assertIn("OMR Logit Uncertainty Hints", prompt)
        self.assertIn("A4(#) vs G4(N)", prompt)

        captured: list[dict] = []

        def fake_transport(url, headers, payload, timeout):
            captured.append(payload)
            return {"candidates": [{"content": {"parts": [{"text": json.dumps({})}]}}]}

        with tempfile.TemporaryDirectory() as tmp:
            img = Path(tmp) / "diff.png"
            img.write_bytes(b"\x89PNG\r\n\x1a\n")
            _, summary = repair_score_with_vision(
                score,
                [img],
                provider="gemini",
                api_key="g-test",
                measure_ranges=[(1, 1)],
                visual_diff_images=[img],
                audit_all_strips=True,
                max_passes=1,
                transport=fake_transport,
            )
        self.assertTrue(summary["audit_all_strips"])
        self.assertEqual(len(captured), 1)
        self.assertIn("OMR Logit Uncertainty Hints", captured[0]["contents"][0]["parts"][0]["text"])


if __name__ == "__main__":
    unittest.main()
