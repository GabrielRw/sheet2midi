"""Unit tests for ground truth OMR metrics, multi spine SMT parsing, and consensus voting."""

from __future__ import annotations

import unittest
from fractions import Fraction

from sheet2midi.ingest.smt_omr import ekern_to_score_ir
from sheet2midi.schema import (
    KeySignature,
    Measure,
    NoteEvent,
    Part,
    Pitch,
    ScoreIR,
    SlurSpan,
    TimeSignature,
)
from sheet2midi.verify.omr_metrics import (
    evaluate_score_against_ground_truth,
    merge_homr_with_smt_fallback,
)
from sheet2midi.verify.validator import validate_score


class TestOmrMetricsAndVoting(unittest.TestCase):
    def _make_sample_score(self, *, pitch_b: str = "F#4", dur_b: Fraction = Fraction(1)) -> ScoreIR:
        return ScoreIR(
            title="MetricsTest",
            parts=[
                Part(
                    id="P1",
                    name="Piano",
                    instrument="piano",
                    measures=[
                        Measure(
                            number=1,
                            time_signature=TimeSignature(4, 4),
                            key_signature=KeySignature(0),
                            events=[
                                NoteEvent("e1", "1", 1, Fraction(0), Fraction(1), [Pitch.from_name("C5")]),
                                NoteEvent("e2", "1", 1, Fraction(1), dur_b, [Pitch.from_name(pitch_b)]),
                                NoteEvent("e3", "1", 1, Fraction(1) + dur_b, Fraction(3) - dur_b, [Pitch.from_name("G4")]),
                            ],
                        )
                    ],
                )
            ],
        )

    def test_evaluate_ground_truth_exact_and_separates_accidental_and_rhythm(self) -> None:
        gt = self._make_sample_score(pitch_b="F#4", dur_b=Fraction(1))
        exact = evaluate_score_against_ground_truth(gt, gt)
        self.assertEqual(exact["note_f1"], 1.0)
        self.assertEqual(exact["pitch_f1"], 1.0)
        self.assertEqual(exact["accidental_f1"], 1.0)
        self.assertEqual(exact["rhythm_f1"], 1.0)
        self.assertEqual(exact["beat_sum_valid_rate"], 1.0)

        # Dropped accidental (F#4 -> F4) lowers Note F1, Pitch F1, and Accidental F1 while keeping Rhythm F1 at 1.0.
        drop_acc = self._make_sample_score(pitch_b="F4", dur_b=Fraction(1))
        res_acc = evaluate_score_against_ground_truth(drop_acc, gt)
        self.assertEqual(res_acc["rhythm_f1"], 1.0)
        self.assertEqual(res_acc["accidental_f1"], 0.0)
        self.assertAlmostEqual(res_acc["pitch_f1"], round(2 / 3, 4), places=4)
        self.assertAlmostEqual(res_acc["note_f1"], round(2 / 3, 4), places=4)

        # Duration shift (1q -> 3/2q) keeps Pitch F1 at 1.0 and Accidental F1 at 1.0 while lowering Note F1 and Rhythm F1.
        dur_shift = self._make_sample_score(pitch_b="F#4", dur_b=Fraction(3, 2))
        res_dur = evaluate_score_against_ground_truth(dur_shift, gt)
        self.assertEqual(res_dur["pitch_f1"], 1.0)
        self.assertEqual(res_dur["accidental_f1"], 1.0)
        self.assertLess(res_dur["rhythm_f1"], 1.0)
        self.assertLess(res_dur["note_f1"], 1.0)

    def test_ekern_grand_staff_chords_and_spine_splits(self) -> None:
        ekern = "\n".join([
            "**ekern_1.0\t**ekern_1.0",
            "*clefF4\t*clefG2",
            "*k[b-]\t*k[b-]",
            "*M4/4\t*M4/4",
            "=-\t=-",
            "2FF2C\t4f4a4cc",
            ".\t4g4b-4dd",
            "2GG2D\t2f2a2cc",
            "=\t=",
            "*^\t*",
            "4FF\t4F\t4c 4e",
            "4GG\t4G\t4d 4f",
            "2AA\t2A\t2e",
            "*v\t*v\t*",
            "=\t=",
            "*-\t*-",
        ])
        score = ekern_to_score_ir([ekern], title="GrandStaffTest", instrument="piano")
        self.assertEqual(len(score.parts), 1)
        self.assertEqual(score.parts[0].staves, 2)
        self.assertEqual(len(score.parts[0].measures), 2)
        # Verify chord tones merged into one event and key flat applied to B-.
        m1_events = score.parts[0].measures[0].events
        treble_chords = [ev for ev in m1_events if ev.staff == 1]
        self.assertEqual(len(treble_chords), 3)
        self.assertEqual(len(treble_chords[0].pitches), 3)
        bass_chords = [ev for ev in m1_events if ev.staff == 2]
        self.assertEqual(len(bass_chords), 2)
        rep = validate_score(score)
        self.assertTrue(rep.ok, f"Expected valid grand staff ekern score, got {rep.errors}")

    def test_merge_homr_with_smt_fallback_grafts_only_failing_matching_bars(self) -> None:
        clean_bar = Measure(
            number=1,
            time_signature=TimeSignature(4, 4),
            events=[NoteEvent("h1", "1", 1, Fraction(0), Fraction(4), [Pitch.from_name("C5")])],
        )
        # homr bar 2 fails BEAT_SUM (sum=3, expected 4).
        bad_bar = Measure(
            number=2,
            events=[
                NoteEvent("h2", "1", 1, Fraction(0), Fraction(1), [Pitch.from_name("D5")]),
                NoteEvent("h3", "1", 1, Fraction(1), Fraction(2), [Pitch.from_name("E5")]),
            ],
        )
        end_bar = Measure(
            number=3,
            events=[NoteEvent("h4", "1", 1, Fraction(0), Fraction(4), [Pitch.from_name("C5")])],
        )
        homr_score = ScoreIR(
            title="VoteTest",
            parts=[Part(id="P1", name="Piano", instrument="piano", measures=[clean_bar, bad_bar, end_bar], slurs=[SlurSpan("h2", "h3")])],
        )
        # SMT bar 2 passes BEAT_SUM with matching pitches (D5, E5, F5).
        smt_good = ScoreIR(
            title="SmtGood",
            parts=[
                Part(
                    id="P1",
                    name="Piano",
                    instrument="piano",
                    measures=[
                        Measure(number=1, time_signature=TimeSignature(4, 4), events=[NoteEvent("s0", "1", 1, Fraction(0), Fraction(4), [Pitch.from_name("A4")])]),
                        Measure(
                            number=2,
                            events=[
                                NoteEvent("s1", "1", 1, Fraction(0), Fraction(1), [Pitch.from_name("D5")]),
                                NoteEvent("s2", "1", 1, Fraction(1), Fraction(1), [Pitch.from_name("E5")]),
                                NoteEvent("s3", "1", 1, Fraction(2), Fraction(2), [Pitch.from_name("F5")]),
                            ],
                        ),
                        Measure(number=3, events=[NoteEvent("s4", "1", 1, Fraction(0), Fraction(4), [Pitch.from_name("C5")])]),
                    ],
                )
            ],
        )
        merged, grafts = merge_homr_with_smt_fallback(homr_score, smt_good, min_pitch_sim=0.45)
        self.assertEqual(len(grafts), 1)
        self.assertEqual(grafts[0]["measure"], 2)
        # Clean bar 1 stays untouched (still C5).
        self.assertEqual(merged.parts[0].measures[0].events[0].pitches[0].step, "C")
        # Orphaned slur pointing to replaced h2/h3 is removed cleanly.
        self.assertEqual(merged.parts[0].slurs, [])
        self.assertTrue(validate_score(merged).ok)

        # Unrelated pitches in SMT are rejected by similarity guard.
        smt_bad_pitch = ScoreIR(
            title="SmtBadPitch",
            parts=[
                Part(
                    id="P1",
                    name="Piano",
                    instrument="piano",
                    measures=[
                        Measure(number=1, time_signature=TimeSignature(4, 4), events=[NoteEvent("s0", "1", 1, Fraction(0), Fraction(4), [Pitch.from_name("C5")])]),
                        Measure(
                            number=2,
                            events=[
                                NoteEvent("s1", "1", 1, Fraction(0), Fraction(2), [Pitch.from_name("A2")]),
                                NoteEvent("s2", "1", 1, Fraction(2), Fraction(2), [Pitch.from_name("B2")]),
                            ],
                        ),
                        Measure(number=3, events=[NoteEvent("s4", "1", 1, Fraction(0), Fraction(4), [Pitch.from_name("C5")])]),
                    ],
                )
            ],
        )
        _untouched, grafts_bad = merge_homr_with_smt_fallback(homr_score, smt_bad_pitch, min_pitch_sim=0.45)
        self.assertEqual(grafts_bad, [])


if __name__ == "__main__":
    unittest.main()
