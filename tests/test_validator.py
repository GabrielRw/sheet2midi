"""Tests for deterministic ScoreIR validator."""

from __future__ import annotations

import unittest
from fractions import Fraction

from sheet2midi.schema import (
    DynamicMark,
    HairpinSpan,
    KeySignature,
    Measure,
    NoteEvent,
    Part,
    Pitch,
    ScoreIR,
    SlurSpan,
    TimeSignature,
)
from sheet2midi.verify.validator import validate_score


class TestValidator(unittest.TestCase):
    def _base_score(self) -> ScoreIR:
        return ScoreIR(
            title="Valid",
            parts=[
                Part(
                    id="P1",
                    name="Trumpet",
                    instrument="trumpet_bb",
                    measures=[
                        Measure(
                            number=1,
                            time_signature=TimeSignature(4, 4),
                            key_signature=KeySignature(0),
                            events=[
                                NoteEvent("e1", "1", 1, Fraction(0), Fraction(2), [Pitch.from_name("C4")]),
                                NoteEvent("e2", "1", 1, Fraction(2), Fraction(2), [Pitch.from_name("G4")]),
                            ],
                        )
                    ],
                )
            ],
        )

    def test_valid_score_passes(self) -> None:
        report = validate_score(self._base_score())
        self.assertTrue(report.ok)
        self.assertEqual(len(report.errors), 0)

    def test_beat_sum_error(self) -> None:
        score = self._base_score()
        score.parts[0].measures.append(
            Measure(
                number=2,
                events=[
                    NoteEvent("e3", "1", 1, Fraction(0), Fraction(2), [Pitch.from_name("E4")]),
                ],
            )
        )
        # Add a 3rd measure so measure 2 is not treated as final partial bar
        score.parts[0].measures.append(
            Measure(
                number=3,
                events=[
                    NoteEvent("e4", "1", 1, Fraction(0), Fraction(4), [Pitch.from_name("C4")]),
                ],
            )
        )
        report = validate_score(score)
        self.assertFalse(report.ok)
        self.assertTrue(any(i.code == "BEAT_SUM" for i in report.errors))

    def test_broken_tie_and_bad_slur_and_anchors(self) -> None:
        score = self._base_score()
        p = score.parts[0]
        p.measures[0].events[0].tie_stop = True
        p.measures[0].events[1].tie_start = True
        p.slurs.append(SlurSpan(start_event_id="e2", end_event_id="e1"))
        p.slurs.append(SlurSpan(start_event_id="missing", end_event_id="e1"))
        p.dynamics.append(DynamicMark(measure=99, onset=Fraction(0), mark="f"))
        p.hairpins.append(HairpinSpan(1, Fraction(3), 1, Fraction(1), "cresc"))

        report = validate_score(score)
        self.assertFalse(report.ok)
        err_codes = {i.code for i in report.errors}
        warn_codes = {i.code for i in report.warnings}
        self.assertIn("SLUR_ORDER", err_codes)
        self.assertIn("SLUR_ANCHOR", err_codes)
        self.assertIn("DYN_MEASURE", err_codes)
        self.assertIn("HAIRPIN_ORDER", err_codes)
        self.assertIn("TIE_ORPHAN_STOP", warn_codes)
        self.assertIn("TIE_DANGLING_START", warn_codes)

    def test_range_and_double_accidental_warnings(self) -> None:
        score = self._base_score()
        score.parts[0].measures[0].events[0].pitches = [Pitch.from_components("C", 2, 3)]  # C##3 = MIDI 50
        score.parts[0].measures[0].events[1].pitches = [Pitch.from_name("G5")]  # large leap from 50 -> 79
        report = validate_score(score)
        self.assertTrue(report.ok)
        warn_codes = {i.code for i in report.warnings}
        self.assertIn("RANGE", warn_codes)
        self.assertIn("DOUBLE_ACC", warn_codes)
        self.assertIn("LARGE_LEAP", warn_codes)

    def test_partial_secondary_voice_allowed_when_voice1_complete(self) -> None:
        score = ScoreIR(
            title="Cue Voice",
            parts=[
                Part(
                    id="P1",
                    name="Trumpet",
                    instrument="trumpet_bb",
                    measures=[
                        Measure(
                            number=1,
                            time_signature=TimeSignature(12, 8),
                            key_signature=KeySignature(-3),
                            events=[
                                NoteEvent("v1_1", "1", 1, Fraction(0), Fraction(6), [Pitch.from_name("C5")]),
                                NoteEvent("v2_1", "2", 1, Fraction(0), Fraction(3), [Pitch.from_name("G4")]),
                            ],
                        ),
                        Measure(
                            number=2,
                            events=[
                                NoteEvent("v1_2", "1", 1, Fraction(0), Fraction(6), [Pitch.from_name("D5")]),
                                NoteEvent("v2_2", "2", 1, Fraction(0), Fraction(7), [Pitch.from_name("F4")]),
                            ],
                        ),
                    ],
                )
            ],
        )
        report = validate_score(score)
        self.assertFalse(report.ok)
        self.assertEqual(len(report.errors), 1)
        self.assertEqual(report.errors[0].location, "P1:m2")
        self.assertEqual(report.errors[0].code, "BEAT_SUM")


if __name__ == "__main__":
    unittest.main()
