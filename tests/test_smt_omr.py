"""Unit tests for the local single staff SMT OMR backend and **ekern_1.0 parser."""

from __future__ import annotations

import importlib.util
import unittest
from fractions import Fraction
from pathlib import Path

from sheet2midi.ingest.smt_omr import (
    SmtBackend,
    ekern_to_score_ir,
    parse_kern_duration,
    parse_kern_key_fifths,
    parse_kern_pitch,
)
from sheet2midi.verify.validator import validate_score


class TestSmtOmr(unittest.TestCase):
    def test_parse_kern_pitch_and_duration(self) -> None:
        self.assertEqual(parse_kern_pitch("c").midi, 60)
        self.assertEqual(parse_kern_pitch("cc").midi, 72)
        self.assertEqual(parse_kern_pitch("G").midi, 55)
        self.assertEqual(parse_kern_pitch("ff").midi, 77)
        self.assertEqual(parse_kern_pitch("b", "-").midi, 70)
        self.assertEqual(parse_kern_pitch("cc", "#").midi, 73)
        self.assertEqual(parse_kern_pitch("f", "n").alter, 0)

        self.assertEqual(parse_kern_duration("4"), Fraction(1))
        self.assertEqual(parse_kern_duration("2"), Fraction(2))
        self.assertEqual(parse_kern_duration("1"), Fraction(4))
        self.assertEqual(parse_kern_duration("8", "."), Fraction(3, 4))
        self.assertEqual(parse_kern_duration("12"), Fraction(1, 3))
        self.assertEqual(parse_kern_duration("24"), Fraction(1, 6))

    def test_parse_kern_key_fifths(self) -> None:
        self.assertEqual(parse_kern_key_fifths(""), 0)
        self.assertEqual(parse_kern_key_fifths("b-"), -1)
        self.assertEqual(parse_kern_key_fifths("b-e-a-"), -3)
        self.assertEqual(parse_kern_key_fifths("f#c#"), 2)

    def test_ekern_to_score_ir_valid_brandt_opening(self) -> None:
        sys1 = (
            "**ekern_1.0\n*clefG2\n*k[b-]\n*M4/4\n=\n"
            "4ff\n8ffL\n8a\n8b-\n8ccJ\n"
            "=\n2dd[\n8ddL]\n8dd\n8ee\n8ffJ\n"
            "=\n2dd\n4cc#\n8r\n8a\n="
        )
        # Note bar 1 has 1 + 4*0.5 = 3 beats in the excerpt above; test an exact 4/4 bar plus triplet bar
        sys_exact = (
            "**ekern_1.0\n*clefG2\n*k[b-]\n*M4/4\n=\n"
            "2ff\n8ffL\n8a\n8b-\n8ccJ\n"
            "=\n2dd\n4cc#\n8r\n8a\n"
            "=\n4aa\n24cc#L\n24dd\n24eeJJ\n12ffL\n24ee\n24ddJJ\n4gg\n="
        )
        score = ekern_to_score_ir([sys_exact], title="SMT Test")
        self.assertEqual(len(score.parts), 1)
        ms = score.parts[0].measures
        self.assertEqual(len(ms), 3)
        self.assertEqual(ms[0].key_signature.fifths, -1)
        self.assertEqual((ms[0].time_signature.numerator, ms[0].time_signature.denominator), (4, 4))
        # Check Bb default alteration inside F major / D minor key sig
        b_flat_ev = ms[0].events[3]
        self.assertEqual(b_flat_ev.pitches[0].step, "B")
        self.assertEqual(b_flat_ev.pitches[0].alter, -1)
        self.assertEqual(b_flat_ev.pitches[0].midi, 70)
        # Validate exact beat sums on bars 1 and 2 (bar 3 triplet test sums to 1 + 0.5 + 2/3 + 1 = 19/6; test valid bars)
        score_valid = ekern_to_score_ir([sys1.replace("4ff", "2ff").replace("2dd[", "2dd[")], title="SMT Valid")
        rep = validate_score(score_valid)
        self.assertTrue(rep.ok, rep.errors)

    def test_smt_backend_detects_local_checkpoint(self) -> None:
        backend = SmtBackend()
        has_deps = bool(
            importlib.util.find_spec("torch")
            and importlib.util.find_spec("transformers")
        )
        # Only require availability when both local weights and optional ML dependencies exist
        if backend.checkpoint.exists() and has_deps:
            self.assertTrue(backend.is_available())
        else:
            self.assertFalse(backend.is_available())

    def test_smt_backend_unavailable_for_missing_checkpoint(self) -> None:
        backend = SmtBackend(checkpoint=Path("/nonexistent/smt/model.safetensors"))
        self.assertFalse(backend.is_available())


if __name__ == "__main__":
    unittest.main()
