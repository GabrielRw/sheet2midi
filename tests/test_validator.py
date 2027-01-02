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

    def test_mid_piece_complementary_split_measures_allowed_across_section_breaks(self) -> None:
        # 2/4 score with m2 (1q, right double barline) + m3 (1q) = 2q,
        # and 4/4 section with m5 (3q) + m6 (1q, new_system + restated 4/4) = 4q.
        score = ScoreIR(
            title="Split Bars",
            parts=[
                Part(
                    id="P1",
                    name="Voice",
                    instrument="general",
                    measures=[
                        Measure(
                            number=1,
                            time_signature=TimeSignature(2, 4),
                            events=[NoteEvent("m1", "1", 1, Fraction(0), Fraction(2), [Pitch.from_name("C5")])],
                        ),
                        Measure(
                            number=2,
                            double_barline=True,
                            events=[NoteEvent("m2", "1", 1, Fraction(0), Fraction(1), [Pitch.from_name("D5")])],
                        ),
                        Measure(
                            number=3,
                            events=[NoteEvent("m3", "1", 1, Fraction(0), Fraction(1), [Pitch.from_name("E5")])],
                        ),
                        Measure(
                            number=4,
                            time_signature=TimeSignature(4, 4),
                            events=[NoteEvent("m4", "1", 1, Fraction(0), Fraction(4), [Pitch.from_name("F5")])],
                        ),
                        Measure(
                            number=5,
                            events=[NoteEvent("m5", "1", 1, Fraction(0), Fraction(3), [Pitch.from_name("G5")])],
                        ),
                        Measure(
                            number=6,
                            new_system=True,
                            time_signature=TimeSignature(4, 4),
                            events=[NoteEvent("m6", "1", 1, Fraction(0), Fraction(1), [Pitch.from_name("A5")])],
                        ),
                        Measure(
                            number=7,
                            events=[NoteEvent("m7", "1", 1, Fraction(0), Fraction(4), [Pitch.from_name("C5")])],
                        ),
                    ],
                )
            ],
        )
        report = validate_score(score)
        self.assertTrue(report.ok, f"Unexpected errors: {report.errors}")

    def test_split_measures_without_boundary_or_wrong_sum_still_fail(self) -> None:
        # Two partial 1q measures in 2/4 with NO double barline / repeat / section break must fail.
        score_no_boundary = ScoreIR(
            title="No Boundary",
            parts=[
                Part(
                    id="P1",
                    name="Voice",
                    measures=[
                        Measure(1, time_signature=TimeSignature(2, 4), events=[NoteEvent("a", "1", 1, Fraction(0), Fraction(2), [Pitch.from_name("C5")])]),
                        Measure(2, events=[NoteEvent("b", "1", 1, Fraction(0), Fraction(1), [Pitch.from_name("D5")])]),
                        Measure(3, events=[NoteEvent("c", "1", 1, Fraction(0), Fraction(1), [Pitch.from_name("E5")])]),
                        Measure(4, events=[NoteEvent("d", "1", 1, Fraction(0), Fraction(2), [Pitch.from_name("F5")])]),
                    ],
                )
            ],
        )
        rep1 = validate_score(score_no_boundary)
        self.assertFalse(rep1.ok)
        self.assertEqual(len([e for e in rep1.errors if e.code == "BEAT_SUM"]), 2)

        # Partial measures across a double barline whose sum != 2/4 (1q + 1/2q = 3/2q) must fail.
        score_bad_sum = ScoreIR(
            title="Bad Split Sum",
            parts=[
                Part(
                    id="P1",
                    name="Voice",
                    measures=[
                        Measure(1, time_signature=TimeSignature(2, 4), events=[NoteEvent("a", "1", 1, Fraction(0), Fraction(2), [Pitch.from_name("C5")])]),
                        Measure(2, double_barline=True, events=[NoteEvent("b", "1", 1, Fraction(0), Fraction(1), [Pitch.from_name("D5")])]),
                        Measure(3, events=[NoteEvent("c", "1", 1, Fraction(0), Fraction(1, 2), [Pitch.from_name("E5")])]),
                        Measure(4, events=[NoteEvent("d", "1", 1, Fraction(0), Fraction(2), [Pitch.from_name("F5")])]),
                    ],
                )
            ],
        )
        rep2 = validate_score(score_bad_sum)
        self.assertFalse(rep2.ok)
        self.assertEqual(len([e for e in rep2.errors if e.code == "BEAT_SUM"]), 2)

    def test_staff2_partial_secondary_voice_allowed_when_primary_full(self) -> None:
        score = ScoreIR(
            title="Staff 2 Secondary Voice",
            parts=[
                Part(
                    id="P1",
                    name="Piano",
                    instrument="piano",
                    measures=[
                        Measure(
                            1,
                            time_signature=TimeSignature(4, 4),
                            events=[
                                NoteEvent("a", "1", 1, Fraction(0), Fraction(4), [Pitch.from_name("C5")]),
                                NoteEvent("b", "5", 2, Fraction(0), Fraction(4), [Pitch.from_name("C3")]),
                                NoteEvent("c", "6", 2, Fraction(0), Fraction(2), [Pitch.from_name("G3")]),
                            ],
                        )
                    ],
                )
            ],
        )
        rep = validate_score(score)
        self.assertTrue(rep.ok)
        self.assertEqual([e for e in rep.errors if e.code == "BEAT_SUM"], [])

    def test_staff2_short_primary_voice_still_errors(self) -> None:
        score = ScoreIR(
            title="Staff 2 Short Primary",
            parts=[
                Part(
                    id="P1",
                    name="Piano",
                    instrument="piano",
                    measures=[
                        Measure(
                            1,
                            time_signature=TimeSignature(4, 4),
                            events=[
                                NoteEvent("a", "1", 1, Fraction(0), Fraction(4), [Pitch.from_name("C5")]),
                            ],
                        ),
                        Measure(
                            2,
                            events=[
                                NoteEvent("b", "1", 1, Fraction(0), Fraction(4), [Pitch.from_name("D5")]),
                                NoteEvent("c", "5", 2, Fraction(0), Fraction(2), [Pitch.from_name("C3")]),
                            ],
                        ),
                        Measure(
                            3,
                            events=[
                                NoteEvent("d", "1", 1, Fraction(0), Fraction(4), [Pitch.from_name("E5")]),
                                NoteEvent("e", "5", 2, Fraction(0), Fraction(4), [Pitch.from_name("C3")]),
                            ],
                        ),
                    ],
                )
            ],
        )
        rep = validate_score(score)
        self.assertFalse(rep.ok)
        beat_errs = [e for e in rep.errors if e.code == "BEAT_SUM"]
        self.assertEqual(len(beat_errs), 1)
        self.assertIn("voice 5 staff 2", beat_errs[0].message)


if __name__ == "__main__":
    unittest.main()
