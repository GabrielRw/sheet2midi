"""Unit tests for the local single staff SMT OMR backend and **ekern_1.0 parser."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from sheet2midi.ingest.pdf_render import crop_system_strips
from sheet2midi.ingest.smt_omr import (
    SmtBackend,
    cluster_staff_mask_bands,
    ekern_to_score_ir,
    filter_musical_staff_strips,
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

    def test_noisy_page_staff_core_cropping_splits_three_staves(self) -> None:
        if not (importlib.util.find_spec("numpy") and importlib.util.find_spec("PIL")):
            self.skipTest("numpy and Pillow not installed")
        import numpy as np
        from PIL import Image

        rng = np.random.default_rng(42)
        h, w = 1000, 1200
        canvas = np.full((h, w), 255, dtype=np.uint8)
        # Add dense vertical stems/slur bridges and scan border lines that fool raw gap splitters
        for x in range(100, w - 100, 28):
            canvas[60:940, x : x + 2] = 120
        canvas[:8, :] = 0
        canvas[-8:, :] = 0
        # Add random speckle dust across entire page
        noise_mask = rng.random((h, w)) < 0.015
        canvas[noise_mask] = 60

        # Draw 3 distinct 5 line staves
        for top_y in (180, 460, 740):
            for line_idx in range(5):
                y = top_y + line_idx * 14
                canvas[y : y + 2, 80 : w - 80] = 0

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            page_path = tmp / "noisy_page.png"
            Image.fromarray(canvas, mode="L").save(page_path)
            strips = crop_system_strips(page_path, tmp / "strips")
            self.assertEqual(len(strips), 3, f"Expected 3 staves, got {len(strips)}")
            kept = filter_musical_staff_strips(strips)
            self.assertEqual(len(kept), 3)

    def test_cluster_staff_mask_bands_midpoint_clamp(self) -> None:
        if not importlib.util.find_spec("numpy"):
            self.skipTest("numpy not installed")
        import numpy as np

        mask = np.zeros((900, 800), dtype=np.uint8)
        for top_y in (150, 400, 650):
            for line_idx in range(5):
                y = top_y + line_idx * 10
                mask[y : y + 2, 50:750] = 1
        bands = cluster_staff_mask_bands(mask)
        self.assertEqual(len(bands), 3)
        # Adjacent bands never overlap
        self.assertLessEqual(bands[0][1], bands[1][0])
        self.assertLessEqual(bands[1][1], bands[2][0])


if __name__ == "__main__":
    unittest.main()
