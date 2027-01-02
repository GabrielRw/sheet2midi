"""Unit tests for beat constrained logit decoding over homr rhythm probabilities."""

from __future__ import annotations

import importlib.util
import math
import tempfile
import unittest
from fractions import Fraction
from xml.etree import ElementTree as ET

from sheet2midi.ingest.homr_instrumented import (
    _rhythm_token_duration_whole,
    apply_beat_constrained_decoding_to_parts,
    extract_topk_head_candidates,
    solve_measure_rhythm_viterbi,
)
from sheet2midi.ingest.musicxml import load_musicxml
from sheet2midi.verify.validator import validate_score

_HAS_HOMR = importlib.util.find_spec("homr") is not None
_HAS_NUMPY = importlib.util.find_spec("numpy") is not None


class TestBeatConstrainedLogitDecoding(unittest.TestCase):
    def test_rhythm_token_duration_parser_and_rejections(self) -> None:
        self.assertEqual(_rhythm_token_duration_whole("note_1"), Fraction(1, 1))
        self.assertEqual(_rhythm_token_duration_whole("note_4."), Fraction(3, 8))
        self.assertEqual(_rhythm_token_duration_whole("note_8.."), Fraction(7, 32))
        self.assertEqual(_rhythm_token_duration_whole("rest_12"), Fraction(1, 12))
        self.assertEqual(_rhythm_token_duration_whole("note_32"), Fraction(1, 32))

        for bad in ("note_0", "rest_0", "note_128", "note_8G", "rest_2m", "barline", "clef_G2", "note_4..."):
            self.assertIsNone(_rhythm_token_duration_whole(bad), f"Expected None for {bad}")

    @unittest.skipUnless(_HAS_HOMR, "homr not installed")
    def test_rhythm_token_duration_matches_homr_vocabulary(self) -> None:
        from homr.transformer.configs import Config
        from homr.transformer.vocabulary import EncodedSymbol

        cfg = Config()
        checked = 0
        for tok in cfg.rhythm_vocab:
            parsed = _rhythm_token_duration_whole(tok)
            if parsed is not None:
                expected = EncodedSymbol(rhythm=tok).get_duration().fraction
                self.assertEqual(parsed, expected, f"Mismatch on {tok}: {parsed} != {expected}")
                checked += 1
        self.assertGreater(checked, 40)

    @unittest.skipUnless(_HAS_NUMPY, "numpy not installed")
    def test_extract_topk_head_candidates(self) -> None:
        import numpy as np

        inv = {0: "note_4", 1: "note_4.", 2: "note_8", 3: "note_16", 4: "note_2"}
        logits = np.array([2.0, 1.8, 0.2, -5.0, -6.0], dtype=np.float64)
        cands = extract_topk_head_candidates(logits, inv, top_k=4, min_prob=0.05)
        self.assertEqual(cands[0][0], "note_4")
        self.assertEqual(cands[1][0], "note_4.")
        self.assertGreater(cands[0][1], cands[1][1])
        self.assertAlmostEqual(cands[0][2], math.log(cands[0][1] + 1e-12), places=6)
        # Low probability tokens filtered out
        self.assertNotIn("note_16", [t for t, _, _ in cands])

    def test_viterbi_fixes_single_dot_and_beam_flag(self) -> None:
        # 3/8 expected: greedy is quarter (1/4) -> short by 1/8; top2 is dotted quarter (3/8)
        slots_dot = [
            [
                ("note_4", Fraction(1, 4), 0.54, math.log(0.54)),
                ("note_4.", Fraction(3, 8), 0.44, math.log(0.44)),
            ]
        ]
        edits = solve_measure_rhythm_viterbi(slots_dot, Fraction(3, 8))
        self.assertIsNotNone(edits)
        assert edits is not None
        self.assertEqual(len(edits), 1)
        self.assertEqual(edits[0][0], 0)
        self.assertEqual(edits[0][1], "note_4.")

        # 3/8 expected (Charlier m18 motif): eighth + 16th + eighth = 5/16; 16th hesitates vs eighth
        slots_flag = [
            [("note_8", Fraction(1, 8), 0.96, math.log(0.96))],
            [
                ("note_16", Fraction(1, 16), 0.52, math.log(0.52)),
                ("note_8", Fraction(1, 8), 0.46, math.log(0.46)),
            ],
            [("note_8", Fraction(1, 8), 0.95, math.log(0.95))],
        ]
        edits_flag = solve_measure_rhythm_viterbi(slots_flag, Fraction(3, 8))
        self.assertIsNotNone(edits_flag)
        assert edits_flag is not None
        self.assertEqual([(i, t) for i, t, _, _ in edits_flag], [(1, "note_8")])

    def test_viterbi_fixes_two_slot_hesitation_and_respects_guards(self) -> None:
        # 2/4 expected: greedy quarter + eighth = 3/8; both hesitate upward
        slots_two = [
            [
                ("note_4", Fraction(1, 4), 0.55, math.log(0.55)),
                ("note_4.", Fraction(3, 8), 0.40, math.log(0.40)),
            ],
            [
                ("note_8", Fraction(1, 8), 0.90, math.log(0.90)),
            ],
        ]
        edits = solve_measure_rhythm_viterbi(slots_two, Fraction(1, 2), max_changes=2)
        self.assertIsNotNone(edits)
        assert edits is not None
        self.assertEqual([(i, t) for i, t, _, _ in edits], [(0, "note_4.")])

        # Already valid measure returns None
        slots_ok = [
            [("note_4", Fraction(1, 4), 0.9, math.log(0.9))],
            [("note_4", Fraction(1, 4), 0.9, math.log(0.9))],
        ]
        self.assertIsNone(solve_measure_rhythm_viterbi(slots_ok, Fraction(1, 2)))

        # Huge probability drop exceeds max_total_cost -> rejected (no hallucination)
        slots_bad = [
            [
                ("note_4", Fraction(1, 4), 0.999, math.log(0.999)),
                ("note_2", Fraction(1, 2), 0.0005, math.log(0.0005)),
            ]
        ]
        self.assertIsNone(solve_measure_rhythm_viterbi(slots_bad, Fraction(1, 2), max_total_cost=5.5))

        # Requiring 3 edits when max_changes=2 returns None
        slots_three = [
            [
                ("note_8", Fraction(1, 8), 0.55, math.log(0.55)),
                ("note_4", Fraction(1, 4), 0.42, math.log(0.42)),
            ]
            for _ in range(3)
        ]
        self.assertIsNone(solve_measure_rhythm_viterbi(slots_three, Fraction(3, 4), max_changes=2))

    @unittest.skipUnless(_HAS_HOMR, "homr not installed")
    def test_apply_beat_constrained_end_to_end_and_strips_beam(self) -> None:
        from homr.music_xml_generator import XmlGeneratorArguments, generate_xml
        from homr.transformer.vocabulary import EncodedSymbol

        def _sym(r: str, p: str = "C5", s: str = "_", pos: str = ".") -> EncodedSymbol:
            return EncodedSymbol(rhythm=r, pitch=p, lift="_", articulation="_", slur=s, position=pos)

        # Build 3 measures in 3/8: m1 valid, m2 short (note_8 + note_8 beamed -> note_8 + note_4 strips beam), m3 valid
        n_m2_a = _sym("note_8", "C5", "beamStart")
        n_m2_b = _sym("note_8", "D5", "beamStop")
        staff = [
            _sym("clef_G2", ".", ".", "."),
            _sym("timeSignature3/8", ".", ".", "."),
            _sym("note_4.", "C5"),
            _sym("barline", ".", ".", "."),
            n_m2_a,
            n_m2_b,
            _sym("barline", ".", ".", "."),
            _sym("note_4.", "E5"),
            _sym("barline", ".", ".", "."),
        ]
        cand_map = {
            id(n_m2_a): [("note_8", 0.94, math.log(0.94))],
            id(n_m2_b): [("note_8", 0.52, math.log(0.52)), ("note_4", 0.45, math.log(0.45))],
        }
        repairs = apply_beat_constrained_decoding_to_parts([staff], cand_map)
        self.assertEqual(len(repairs), 1)
        self.assertEqual(repairs[0]["measure"], 2)
        self.assertEqual(repairs[0]["old_rhythm"], "note_8")
        self.assertEqual(repairs[0]["new_rhythm"], "note_4")
        # Beam removed when promoted to quarter note
        self.assertNotIn("beam", n_m2_b.slur)

        xml_el = generate_xml(XmlGeneratorArguments(), [staff], "ConstrainedTest")
        xml_str = ET.tostring(xml_el, encoding="unicode", xml_declaration=True)
        with tempfile.NamedTemporaryFile("w", suffix=".musicxml", delete=True) as tf:
            tf.write(xml_str)
            tf.flush()
            rep = validate_score(load_musicxml(tf.name))
        self.assertTrue(rep.ok, f"Expected valid score after constrained decoding, got {rep.errors}")

    @unittest.skipUnless(_HAS_HOMR, "homr not installed")
    def test_skips_span_valid_forward_gap_and_complementary_voice_swap(self) -> None:
        from homr.transformer.vocabulary import EncodedSymbol

        def _sym(r: str, p: str = "G4", pos: str = "upper") -> EncodedSymbol:
            return EncodedSymbol(rhythm=r, pitch=p, lift="_", articulation="_", slur="_", position=pos)

        # Pattern 1: after_the_ball P1:m65, upper2 note_2 at start=0, upper note_4 at start=1/2 in 3/4.
        n_u2 = _sym("note_2", "G4", "upper2")
        n_u1 = _sym("note_4", "G4", "upper")
        staff_gap = [
            _sym("clef_G2", ".", "."),
            _sym("timeSignature3/4", ".", "."),
            _sym("note_2.", "C5", "upper"),
            _sym("barline", ".", "."),
            n_u2,
            n_u1,
            _sym("barline", ".", "."),
            _sym("note_2.", "C5", "upper"),
            _sym("barline", ".", "."),
        ]
        cand_gap = {
            id(n_u2): [("note_2", 0.83, math.log(0.83)), ("note_2.", 0.07, math.log(0.07))],
            id(n_u1): [("note_4", 0.90, math.log(0.90)), ("note_2", 0.08, math.log(0.08))],
        }
        self.assertEqual(apply_beat_constrained_decoding_to_parts([staff_gap], cand_gap), [])
        self.assertEqual(n_u2.rhythm, "note_2")
        self.assertEqual(n_u1.rhythm, "note_4")

        # Pattern 2: complementary same staff voice swap in 2/4 (upper sum=5/8, upper2 sum=3/8 -> total 10/8 = 2*2/4).
        u1_a = _sym("note_4", "C5", "upper")
        u1_b = _sym("note_4", "D5", "upper")
        u1_c = _sym("note_8", "E5", "upper")
        u2_a = _sym("note_4", "G4", "upper2")
        u2_b = _sym("note_8", "F4", "upper2")
        staff_swap = [
            _sym("clef_G2", ".", "."),
            _sym("timeSignature2/4", ".", "."),
            _sym("note_2", "C5", "upper"),
            _sym("barline", ".", "."),
            u1_a,
            u2_a,
            u1_b,
            u2_b,
            u1_c,
            _sym("barline", ".", "."),
            _sym("note_2", "C5", "upper"),
            _sym("barline", ".", "."),
        ]
        cand_swap = {
            id(u1_c): [("note_8", 0.70, math.log(0.70)), ("note_16", 0.20, math.log(0.20))],
            id(u2_b): [("note_8", 0.70, math.log(0.70)), ("note_4", 0.25, math.log(0.25))],
        }
        self.assertEqual(apply_beat_constrained_decoding_to_parts([staff_swap], cand_swap), [])
        self.assertEqual(u2_b.rhythm, "note_8")


if __name__ == "__main__":
    unittest.main()
