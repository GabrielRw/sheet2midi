"""Unit tests for canonical inferred opening meter prior (Rules A, B, C, and negative guards)."""

from __future__ import annotations

import importlib.util
import unittest

from sheet2midi.ingest.homr_instrumented import infer_canonical_opening_time_for_staff

HAS_HOMR = importlib.util.find_spec("homr") is not None


def _sym(rhythm: str, pitch: str = "C5", position: str = "upper") -> object:
    from homr.transformer.vocabulary import EncodedSymbol

    if rhythm in ("chord", "barline", "doublebarline", "bolddoublebarline") or rhythm.startswith("timeSignature"):
        return EncodedSymbol(rhythm)
    return EncodedSymbol(rhythm=rhythm, pitch=pitch, lift="_", articulation="_", slur="_", position=position)


def _bar_notes(rhythms: list[str], *, position: str = "upper", pitch: str = "C5") -> list[object]:
    return [_sym(r, pitch=pitch, position=position) for r in rhythms]


@unittest.skipUnless(HAS_HOMR, "homr package not installed")
class TestCanonicalMeterPrior(unittest.TestCase):
    def test_rule_a_infers_9_8_from_triplet_plus_raw_9_8_measures(self) -> None:
        # Four measures without printed timeSignature:
        # m1: 9 x note_12 (= 3/4 raw, 9/8 untupled)
        # m2: 10 x note_8 (= 5/4 raw, overflow)
        # m3: 6 x note_12 + 3 x note_8 (= 7/8 raw, 9/8 untupled)
        # m4: 9 x note_8 (= 9/8 raw without 3:2)
        # Median length hits 1 (4/4), span_default_hits == 0, 3/4 bars hit 9/8 so infer ("9", "8").
        staff: list[object] = [
            _sym("clef_G2", position="upper"),
            *_bar_notes(["note_12"] * 9),
            _sym("barline"),
            *_bar_notes(["note_8"] * 10),
            _sym("barline"),
            *_bar_notes(["note_12"] * 6 + ["note_8"] * 3),
            _sym("barline"),
            *_bar_notes(["note_8"] * 9),
            _sym("barline"),
        ]
        self.assertEqual(infer_canonical_opening_time_for_staff(staff), ("9", "8"))

    def test_rule_a_negative_guard_for_legitimate_4_4_bar(self) -> None:
        # If any opening measure actually spans 4/4, Rule A must NOT override 4/4 to 9/8.
        staff: list[object] = [
            _sym("clef_G2", position="upper"),
            *_bar_notes(["note_4"] * 4),
            _sym("barline"),
            *_bar_notes(["note_12"] * 9),
            _sym("barline"),
            *_bar_notes(["note_8"] * 9),
            _sym("barline"),
        ]
        self.assertIsNone(infer_canonical_opening_time_for_staff(staff))

    def test_rule_b_echoes_later_printed_meter_and_guards_explicit_opening_time(self) -> None:
        # Opening m1 + m2 have clean note sums of 7/8 (with m1 slightly drifted so default guesses 4/4),
        # followed by later printed 5/8 and 7/8 on the same system.
        staff: list[object] = [
            _sym("clef_G2", position="upper"),
            _sym("chord"),
            _sym("clef_F4", position="lower"),
            # m1: upper 3 quarters, lower 7 eighths, staggered to push raw span to 1 (4/4).
            _sym("note_2", "G4", "upper"),
            _sym("chord"),
            _sym("note_4", "C3", "lower"),
            _sym("note_2", "E3", "lower"),
            _sym("note_4", "A4", "upper"),
            _sym("chord"),
            _sym("note_8", "G3", "lower"),
            _sym("barline"),
            # m2: both staves cleanly 7/8.
            _sym("note_2.", "G4", "upper"),
            _sym("chord"),
            _sym("note_2.", "C3", "lower"),
            _sym("note_8", "A4", "upper"),
            _sym("chord"),
            _sym("note_8", "G3", "lower"),
            _sym("barline"),
            _sym("timeSignature5/8"),
            *_bar_notes(["note_8"] * 5),
            _sym("barline"),
            _sym("timeSignature7/8"),
            *_bar_notes(["note_8"] * 7),
            _sym("barline"),
        ]
        self.assertEqual(infer_canonical_opening_time_for_staff(staff), ("7", "8"))

        # Negative guard: explicit opening timeSignature4/4 returns None immediately.
        explicit_staff = [_sym("clef_G2", position="upper"), _sym("timeSignature4/4"), *staff[1:]]
        self.assertIsNone(infer_canonical_opening_time_for_staff(explicit_staff))

    def test_rule_c_repairs_non_canonical_8_4_and_13_16_and_weak_5_4(self) -> None:
        # 8/4 inferred from an overflowing secondary voice while primary voices sum to 4/4.
        staff_8_4: list[object] = [
            _sym("clef_G2", position="upper"),
            _sym("note_1", "C5", "upper"),
            _sym("chord"),
            _sym("note_1", "E4", "upper2"),
            _sym("note_1", "F4", "upper2"),
            _sym("barline"),
            _sym("note_1", "D5", "upper"),
            _sym("chord"),
            _sym("note_1", "G4", "upper2"),
            _sym("note_1", "A4", "upper2"),
            _sym("barline"),
        ]
        self.assertEqual(infer_canonical_opening_time_for_staff(staff_8_4), ("4", "4"))

        # 13/16 inferred from noisy bar while primary voices cleanly sum to 3/4.
        staff_13_16: list[object] = [
            _sym("clef_G2", position="upper"),
            *_bar_notes(["note_4"] * 3),
            _sym("barline"),
            *_bar_notes(["note_4", "note_4", "note_4", "note_16"]),
            _sym("barline"),
            *_bar_notes(["note_4", "note_4", "note_4", "note_16"]),
            _sym("barline"),
        ]
        self.assertEqual(infer_canonical_opening_time_for_staff(staff_13_16), ("3", "4"))

        # Weak 5/4 (primary exact 5/4 ratio 1/4 = 0.25 < 0.75) with primary 4/4 hits infers 4/4.
        staff_weak_5_4: list[object] = [
            _sym("clef_G2", position="upper"),
            _sym("chord"),
            _sym("clef_F4", position="lower"),
            _sym("note_1", "C5", "upper"),
            _sym("chord"),
            _sym("note_1", "C3", "lower"),
            _sym("note_4", "G3", "lower"),
            _sym("barline"),
            _sym("note_1", "D5", "upper"),
            _sym("chord"),
            _sym("note_1", "D3", "lower"),
            _sym("note_4", "A3", "lower"),
            _sym("barline"),
        ]
        self.assertEqual(infer_canonical_opening_time_for_staff(staff_weak_5_4), ("4", "4"))

    def test_rule_c_negative_guard_preserves_legitimate_5_4(self) -> None:
        # Legitimate 5/4 with 100% (>= 75%) primary exact hits must stay untouched.
        staff_true_5_4: list[object] = [
            _sym("clef_G2", position="upper"),
            *_bar_notes(["note_4"] * 5),
            _sym("barline"),
            *_bar_notes(["note_4"] * 5),
            _sym("barline"),
            *_bar_notes(["note_4"] * 5),
            _sym("barline"),
        ]
        self.assertIsNone(infer_canonical_opening_time_for_staff(staff_true_5_4))


if __name__ == "__main__":
    unittest.main()
