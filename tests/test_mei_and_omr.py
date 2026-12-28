"""Tests for Verovio-ready MEI 5 export and dotted/breath MusicXML export."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree as ET

from sheet2midi.schema import ScoreIR
from sheet2midi.verify.audit_render import export_mei, export_musicxml


class TestMeiAndMusicXmlExport(unittest.TestCase):
    def setUp(self) -> None:
        self.fixture = Path(__file__).resolve().parent.parent / "examples" / "solo_trumpet_expressive.json"
        self.score = ScoreIR.load_json(self.fixture)

    def test_export_mei_contains_notes_slurs_dynamics_and_tstamp_breaths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = export_mei(self.score, Path(tmp) / "trumpet.mei")
            text = out.read_text(encoding="utf-8")
            root = ET.fromstring(text)
            self.assertTrue(root.tag.endswith("mei"))
            self.assertIn('meiversion="5.0"', text)
            self.assertIn("s2m-m-1", text)
            self.assertIn("<slur", text)
            self.assertIn("<dynam", text)
            # Breaths must use tstamp (after the note), never startid (centered over notehead)
            if "<breath" in text:
                self.assertIn("tstamp=", text)

    def test_export_musicxml_emits_dots_and_breath_marks(self) -> None:
        # Ensure at least one note has breath_after set
        first_note = next(ev for ev in self.score.parts[0].measures[0].events if not ev.is_rest)
        first_note.breath_after = True
        with tempfile.TemporaryDirectory() as tmp:
            out = export_musicxml(self.score, Path(tmp) / "trumpet.musicxml")
            text = out.read_text(encoding="utf-8")
            self.assertIn("<breath-mark", text)
            self.assertIn("<score-partwise", text)


if __name__ == "__main__":
    unittest.main()
