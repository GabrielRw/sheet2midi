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

    def test_additive_beats_and_double_barline_parsing(self) -> None:
        xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<score-partwise version="4.0">'
            '<part-list><score-part id="P1"><part-name>Trumpet</part-name></score-part></part-list>'
            '<part id="P1">'
            '<measure number="1">'
            "<attributes><divisions>2</divisions>"
            "<time><beats>3+2</beats><beat-type>8</beat-type></time>"
            '<clef><sign>G</sign><line>2</line></clef></attributes>'
            "<note><pitch><step>C</step><octave>5</octave></pitch><duration>3</duration><voice>1</voice><type>quarter</type><dot /></note>"
            "<note><pitch><step>D</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice><type>quarter</type></note>"
            '<barline location="right"><bar-style>light-light</bar-style></barline>'
            "</measure>"
            '<measure number="2">'
            "<attributes><time><beats>2+2+3</beats><beat-type>8</beat-type></time></attributes>"
            "<note><pitch><step>E</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>half</type></note>"
            "<note><pitch><step>F</step><octave>5</octave></pitch><duration>3</duration><voice>1</voice><type>quarter</type><dot /></note>"
            "</measure>"
            "</part></score-partwise>"
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "additive.musicxml"
            p.write_text(xml, encoding="utf-8")
            score = load_musicxml(p)
            m1, m2 = score.parts[0].measures
            self.assertEqual((m1.time_signature.numerator, m1.time_signature.denominator), (5, 8))  # type: ignore[union-attr]
            self.assertEqual((m2.time_signature.numerator, m2.time_signature.denominator), (7, 8))  # type: ignore[union-attr]
            self.assertTrue(m1.double_barline)
            self.assertFalse(m2.double_barline)
            self.assertTrue(validate_score(score).ok)
            # Round trip Measure.double_barline through dict serialization.
            from sheet2midi.schema import ScoreIR

            reloaded = ScoreIR.from_dict(score.to_dict())
            self.assertTrue(reloaded.parts[0].measures[0].double_barline)
            self.assertFalse(reloaded.parts[0].measures[1].double_barline)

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
