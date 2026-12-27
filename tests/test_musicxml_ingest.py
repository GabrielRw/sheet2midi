"""Tests for MusicXML (.musicxml / .mxl) ingestion."""

from __future__ import annotations

import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from sheet2midi.ingest.musicxml import load_musicxml
from sheet2midi.verify.audit_render import export_musicxml
from sheet2midi.verify.validator import validate_score

REPO_ROOT = Path(__file__).resolve().parents[1]
PIANO_FIXTURE = REPO_ROOT / "examples" / "piano_polyphonic.musicxml"
REAL_CLARKE_MXL = Path("/Volumes/Crucial X9/Development/New Projects/TrompetBox/.clarke-midi/xml/clarke-08.mxl")


class TestMusicXMLIngest(unittest.TestCase):
    def test_piano_polyphonic_fixture(self) -> None:
        score = load_musicxml(PIANO_FIXTURE)
        self.assertEqual(score.title, "Polyphonic Piano Fixture")
        self.assertEqual(len(score.parts), 1)
        part = score.parts[0]
        self.assertEqual(part.instrument, "piano")
        self.assertEqual(part.staves, 2)
        self.assertEqual(len(part.measures), 2)

        m1, m2 = part.measures
        self.assertTrue(m1.repeat_start)
        self.assertTrue(m2.repeat_end)

        # Verify chord and grace note parsing
        v1_m1 = [e for e in m1.events if e.voice == "1" and e.staff == 1]
        self.assertEqual(len(v1_m1), 3)
        self.assertEqual(len(v1_m1[0].pitches), 2)  # C5 + E5 chord
        self.assertEqual(len(v1_m1[0].graces), 1)   # B4 acciaccatura
        self.assertIn("staccato", v1_m1[1].articulations)

        # Verify bass staff voice 2 chord
        v2_m1 = [e for e in m1.events if e.voice == "2" and e.staff == 2]
        self.assertEqual(len(v2_m1), 2)
        self.assertEqual(len(v2_m1[0].pitches), 2)  # C3 + G3

        # Verify slurs, dynamics, hairpins, pedal, and fermata
        self.assertEqual(len(part.slurs), 1)
        self.assertEqual([d.mark for d in part.dynamics], ["mf", "f"])
        self.assertEqual(len(part.hairpins), 1)
        self.assertEqual(part.hairpins[0].kind, "cresc")
        self.assertEqual([p.kind for p in part.pedals], ["down", "up"])
        self.assertTrue(any("fermata" in e.ornaments for e in m2.events))

        # Validate zero errors
        report = validate_score(score)
        self.assertTrue(report.ok, f"Unexpected validation errors: {report.errors}")

    def test_musicxml_roundtrip_export(self) -> None:
        score = load_musicxml(PIANO_FIXTURE)
        with tempfile.TemporaryDirectory() as tmp:
            out_xml = Path(tmp) / "roundtrip.musicxml"
            export_musicxml(score, out_xml)
            reloaded = load_musicxml(out_xml)
            self.assertEqual(reloaded.title, score.title)
            self.assertEqual(len(reloaded.parts[0].measures), 2)
            # Chords remain intact after round trip
            first_ev = reloaded.parts[0].measures[0].events[0]
            self.assertEqual(len(first_ev.pitches), 2)

    @unittest.skipUnless(REAL_CLARKE_MXL.exists(), "Real TrompetBox clarke-08.mxl not accessible")
    def test_real_audiveris_mxl(self) -> None:
        score = load_musicxml(REAL_CLARKE_MXL)
        self.assertGreaterEqual(len(score.parts), 1)
        self.assertGreater(len(score.parts[0].measures), 0)
        pitched = [e for m in score.parts[0].measures for e in m.events if not e.is_rest]
        self.assertGreater(len(pitched), 20)
        self.assertTrue(all(e.duration > Fraction(0) for e in pitched))


if __name__ == "__main__":
    unittest.main()
