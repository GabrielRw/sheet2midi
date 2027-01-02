"""Tests for caesura detection/realization, compound duplet restoration, and MEI export."""

from __future__ import annotations

import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree as ET

from sheet2midi.ingest.homr_postprocess import (
    detect_caesuras_in_staff,
    restore_beamed_tuplets_xml,
    restore_compound_duplets_xml,
)
from sheet2midi.ingest.musicxml import load_musicxml
from sheet2midi.realize.performance import realize_score
from sheet2midi.schema import (
    KeySignature,
    Measure,
    NoteEvent,
    Part,
    Pitch,
    ScoreIR,
    TimeSignature,
)
from sheet2midi.verify.audit_render import export_mei, export_musicxml
from sheet2midi.verify.validator import validate_score


def _make_12_8_measure_xml(notes_xml: str, divisions: int = 2) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<score-partwise version="4.0">'
        '<part-list><score-part id="P1"><part-name>Trumpet</part-name></score-part></part-list>'
        '<part id="P1">'
        '<measure number="1">'
        f'<attributes><divisions>{divisions}</divisions>'
        '<time><beats>12</beats><beat-type>8</beat-type></time>'
        '<clef><sign>G</sign><line>2</line></clef></attributes>'
        f"{notes_xml}"
        "</measure>"
        "</part>"
        "</score-partwise>"
    )


def _note(step: str, octave: int, dur: int, typ: str, beam: str | None = None, voice: str = "1") -> str:
    beam_xml = f'<beam number="1">{beam}</beam>' if beam else ""
    return (
        f"<note><pitch><step>{step}</step><octave>{octave}</octave></pitch>"
        f"<duration>{dur}</duration><voice>{voice}</voice><type>{typ}</type>{beam_xml}</note>"
    )


def _rest(dur: int, typ: str, voice: str = "1") -> str:
    return f"<note><rest /><duration>{dur}</duration><voice>{voice}</voice><type>{typ}</type></note>"


class TestHomrPostprocess(unittest.TestCase):
    def test_restore_three_beamed_duplets_in_12_8(self) -> None:
        # m24 shape: 3 beamed eighth pairs (3 * 1.0q) + 3 plain eighths (1.5q) = 4.5q, expected 6q
        notes = (
            _note("E", 4, 1, "eighth", "begin")
            + _note("D", 4, 1, "eighth", "end")
            + _note("F", 4, 1, "eighth", "begin")
            + _note("A", 4, 1, "eighth", "end")
            + _note("G", 4, 1, "eighth", "begin")
            + _note("B", 4, 1, "eighth", "end")
            + _note("C", 5, 1, "eighth", "begin")
            + _note("D", 5, 1, "eighth", "continue")
            + _note("E", 5, 1, "eighth", "end")
        )
        xml_in = _make_12_8_measure_xml(notes, divisions=2)
        xml_out = restore_compound_duplets_xml(xml_in)

        root = ET.fromstring(xml_out)
        tms = root.findall(".//time-modification")
        self.assertEqual(len(tms), 6)
        self.assertTrue(all(tm.findtext("actual-notes") == "2" and tm.findtext("normal-notes") == "3" for tm in tms))

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "duplets.musicxml"
            p.write_text(xml_out, encoding="utf-8")
            score = load_musicxml(p)
            report = validate_score(score)
            self.assertEqual(report.errors, [])
            self.assertEqual(sum(ev.duration for ev in score.parts[0].measures[0].events), Fraction(6))
            mei_path = export_mei(score, Path(td) / "duplets.mei")
            mei_text = mei_path.read_text(encoding="utf-8")
            self.assertEqual(mei_text.count('num="2" numbase="3"'), 3)

    def test_restore_rest_duplet_pair_in_12_8(self) -> None:
        # m29 shape: dotted half (3q) + quarter (1q) + rest8 (0.5q) + note8 (0.5q) + rest8 (0.5q)? Wait:
        # dotted half (3q) + dotted quarter (1.5q) + [rest8 + note8] duplet (1.0q -> 1.5q) = 5.5q -> 6q
        notes = (
            _note("F", 5, 6, "half")
            + _note("E", 5, 3, "quarter")
            + _rest(1, "eighth")
            + _note("D", 5, 1, "eighth")
        )
        xml_in = _make_12_8_measure_xml(notes, divisions=2)
        xml_out = restore_compound_duplets_xml(xml_in)
        root = ET.fromstring(xml_out)
        tms = root.findall(".//time-modification")
        self.assertEqual(len(tms), 2)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "rest_duplet.musicxml"
            p.write_text(xml_out, encoding="utf-8")
            score = load_musicxml(p)
            self.assertEqual(validate_score(score).errors, [])
            self.assertEqual(sum(ev.duration for ev in score.parts[0].measures[0].events), Fraction(6))

    def test_does_not_alter_non_duplet_or_valid_12_8(self) -> None:
        # Missing dot (5.5q) with only 3-note beams should stay untouched
        notes_bad = (
            _note("C", 5, 1, "eighth", "begin")
            + _note("D", 5, 1, "eighth", "continue")
            + _note("E", 5, 1, "eighth", "end")
            + _note("F", 5, 1, "eighth", "begin")
            + _note("G", 5, 1, "eighth", "continue")
            + _note("A", 5, 1, "eighth", "end")
            + _note("G", 5, 1, "eighth", "begin")
            + _note("F", 5, 1, "eighth", "continue")
            + _note("E", 5, 1, "eighth", "end")
            + _note("D", 5, 2, "quarter")
        )
        xml_bad = _make_12_8_measure_xml(notes_bad, divisions=2)
        self.assertEqual(restore_compound_duplets_xml(xml_bad), xml_bad)

        # Valid 12/8 measure (6q) should stay untouched
        notes_ok = (
            _note("C", 5, 3, "quarter")
            + _note("D", 5, 3, "quarter")
            + _note("E", 5, 3, "quarter")
            + _note("F", 5, 3, "quarter")
        )
        xml_ok = _make_12_8_measure_xml(notes_ok, divisions=2)
        self.assertEqual(restore_compound_duplets_xml(xml_ok), xml_ok)

    def test_detect_caesuras_in_synthetic_staff(self) -> None:
        try:
            import cv2
            import numpy as np
        except ImportError:
            self.skipTest("OpenCV not installed")

        h, w = 220, 900
        sp = 20.0
        top_y = 65.0
        blank = np.full((h, w), 255, dtype=np.uint8)
        for line_i in range(5):
            y = int(round(top_y + line_i * sp))
            cv2.line(blank, (0, y), (w - 1, y), 0, 2)

        self.assertEqual(detect_caesuras_in_staff(blank, top_y, sp), [])

        with_caesura = blank.copy()
        cx = 640
        dx = 12
        half_h = 18
        for offset in (-5, 5):
            cv2.line(
                with_caesura,
                (cx + offset - dx, int(top_y + half_h)),
                (cx + offset + dx, int(top_y - half_h)),
                0,
                3,
            )
        hits = detect_caesuras_in_staff(with_caesura, top_y, sp)
        self.assertEqual(len(hits), 1)
        self.assertLess(abs(hits[0] - cx), 10.0)

    def test_caesura_roundtrip_and_playback_pause(self) -> None:
        base_score = ScoreIR(
            title="Caesura Test",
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
                                NoteEvent("e1", "1", 1, Fraction(0), Fraction(2), [Pitch.from_name("G4")]),
                                NoteEvent("e2", "1", 1, Fraction(2), Fraction(2), [Pitch.from_name("C5")]),
                            ],
                        )
                    ],
                )
            ],
        )
        caesura_score = ScoreIR(
            title="Caesura Test",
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
                                NoteEvent(
                                    "e1",
                                    "1",
                                    1,
                                    Fraction(0),
                                    Fraction(2),
                                    [Pitch.from_name("G4")],
                                    caesura_after=True,
                                ),
                                NoteEvent("e2", "1", 1, Fraction(2), Fraction(2), [Pitch.from_name("C5")]),
                            ],
                        )
                    ],
                )
            ],
        )

        with tempfile.TemporaryDirectory() as td:
            xml_path = export_musicxml(caesura_score, Path(td) / "c.musicxml")
            xml_text = xml_path.read_text(encoding="utf-8")
            self.assertIn("<caesura", xml_text)
            reloaded = load_musicxml(xml_path)
            self.assertTrue(reloaded.parts[0].measures[0].events[0].caesura_after)

            mei_path = export_mei(reloaded, Path(td) / "c.mei")
            self.assertIn("<caesura", mei_path.read_text(encoding="utf-8"))

        perf_plain = realize_score(base_score, default_bpm=100.0)
        perf_caesura = realize_score(caesura_score, default_bpm=100.0)
        self.assertGreater(perf_caesura.duration_seconds, perf_plain.duration_seconds + 0.1)
        plain_n0 = perf_plain.tracks[0].notes[0]
        caesura_n0 = perf_caesura.tracks[0].notes[0]
        self.assertLess(caesura_n0.tick_off - caesura_n0.tick_on, plain_n0.tick_off - plain_n0.tick_on)

    def test_restore_beamed_tuplets_3_2_and_6_4_and_9_8(self) -> None:
        def _beamed_run(count: int, dur: int, typ: str, voice: str = "1", staff: str = "1", levels: tuple[int, ...] = (1,)) -> str:
            parts = []
            for idx in range(count):
                st = "begin" if idx == 0 else ("end" if idx == count - 1 else "continue")
                beams = "".join(f'<beam number="{lv}">{st}</beam>' for lv in levels)
                parts.append(
                    f"<note><pitch><step>C</step><octave>5</octave></pitch><duration>{dur}</duration>"
                    f"<voice>{voice}</voice><type>{typ}</type><staff>{staff}</staff>{beams}</note>"
                )
            return "".join(parts)

        # Standard 3:2 eighth triplet in 1/4 bar.
        xml_trip = (
            '<?xml version="1.0" encoding="UTF-8"?><score-partwise version="4.0">'
            '<part-list><score-part id="P1"><part-name>Tpt</part-name></score-part></part-list>'
            '<part id="P1"><measure number="1">'
            '<attributes><divisions>2</divisions><time><beats>1</beats><beat-type>4</beat-type></time></attributes>'
            + _beamed_run(3, 1, "eighth")
            + "</measure></part></score-partwise>"
        )
        out_trip = restore_beamed_tuplets_xml(xml_trip)
        with tempfile.NamedTemporaryFile("w", suffix=".musicxml", delete=True) as tf:
            tf.write(out_trip)
            tf.flush()
            self.assertTrue(validate_score(load_musicxml(tf.name)).ok)
        r_trip = ET.fromstring(out_trip)
        self.assertEqual(r_trip.findtext(".//divisions"), "6")
        self.assertEqual(len(r_trip.findall(".//time-modification")), 3)

        # 6:4 sixteenth sextuplet in 1/4 bar.
        xml_sext = (
            '<?xml version="1.0" encoding="UTF-8"?><score-partwise version="4.0">'
            '<part-list><score-part id="P1"><part-name>Tpt</part-name></score-part></part-list>'
            '<part id="P1"><measure number="1">'
            '<attributes><divisions>4</divisions><time><beats>1</beats><beat-type>4</beat-type></time></attributes>'
            + _beamed_run(6, 1, "16th", levels=(1, 2))
            + "</measure></part></score-partwise>"
        )
        out_sext = restore_beamed_tuplets_xml(xml_sext)
        with tempfile.NamedTemporaryFile("w", suffix=".musicxml", delete=True) as tf:
            tf.write(out_sext)
            tf.flush()
            self.assertTrue(validate_score(load_musicxml(tf.name)).ok)

        # Two 9:8 nonuplets + half note in 4/4 (Brandt m4 pattern) with aligned Staff 2.
        xml_non = (
            '<?xml version="1.0" encoding="UTF-8"?><score-partwise version="4.0">'
            '<part-list><score-part id="P1"><part-name>Tpt</part-name></score-part></part-list>'
            '<part id="P1"><measure number="1">'
            '<attributes><divisions>8</divisions><time><beats>4</beats><beat-type>4</beat-type></time><staves>2</staves></attributes>'
            + _beamed_run(9, 1, "32nd", "1", "1", (1, 2, 3))
            + _beamed_run(9, 1, "32nd", "1", "1", (1, 2, 3))
            + '<note><pitch><step>G</step><octave>4</octave></pitch><duration>16</duration><voice>1</voice><type>half</type><staff>1</staff></note>'
            + "<backup><duration>34</duration></backup>"
            + _beamed_run(9, 1, "32nd", "5", "2", (1, 2, 3))
            + _beamed_run(9, 1, "32nd", "5", "2", (1, 2, 3))
            + '<note><pitch><step>G</step><octave>4</octave></pitch><duration>16</duration><voice>5</voice><type>half</type><staff>2</staff></note>'
            + "</measure></part></score-partwise>"
        )
        out_non = restore_beamed_tuplets_xml(xml_non)
        with tempfile.NamedTemporaryFile("w", suffix=".musicxml", delete=True) as tf:
            tf.write(out_non)
            tf.flush()
            rep = validate_score(load_musicxml(tf.name))
            self.assertTrue(rep.ok, f"Expected valid 9:8 measure, got {rep.errors}")
        r_non = ET.fromstring(out_non)
        self.assertEqual(r_non.findtext(".//divisions"), "72")
        self.assertEqual(r_non.findtext(".//backup/duration"), "288")

    def test_restore_beamed_tuplets_leaves_valid_and_excessive_scale_untouched(self) -> None:
        xml_valid = (
            '<?xml version="1.0" encoding="UTF-8"?><score-partwise version="4.0">'
            '<part-list><score-part id="P1"><part-name>Tpt</part-name></score-part></part-list>'
            '<part id="P1"><measure number="1">'
            '<attributes><divisions>2</divisions><time><beats>2</beats><beat-type>4</beat-type></time></attributes>'
            '<note><pitch><step>C</step><octave>5</octave></pitch><duration>1</duration><voice>1</voice><type>eighth</type><beam number="1">begin</beam></note>'
            '<note><pitch><step>D</step><octave>5</octave></pitch><duration>1</duration><voice>1</voice><type>eighth</type><beam number="1">continue</beam></note>'
            '<note><pitch><step>E</step><octave>5</octave></pitch><duration>1</duration><voice>1</voice><type>eighth</type><beam number="1">end</beam></note>'
            '<note><pitch><step>F</step><octave>5</octave></pitch><duration>1</duration><voice>1</voice><type>eighth</type></note>'
            "</measure></part></score-partwise>"
        )
        self.assertEqual(restore_beamed_tuplets_xml(xml_valid), xml_valid)

    def test_restore_beamed_tuplets_uniform_rest_inclusive_3_2(self) -> None:
        def _note(step: str, dur: int, voice: str, staff: str, beam: str | None = None) -> str:
            b_xml = f'<beam number="1">{beam}</beam>' if beam else ""
            return (
                f"<note><pitch><step>{step}</step><octave>5</octave></pitch>"
                f"<duration>{dur}</duration><voice>{voice}</voice><type>eighth</type>"
                f"<staff>{staff}</staff>{b_xml}</note>"
            )

        def _rest(dur: int, voice: str, staff: str) -> str:
            return (
                f"<note><rest/><duration>{dur}</duration><voice>{voice}</voice>"
                f"<type>eighth</type><staff>{staff}</staff></note>"
            )

        # Sample 14 m1 pattern: leading eighth rest plus 8 beamed eighths in 3/4 at div=6.
        xml_s14 = (
            '<?xml version="1.0" encoding="UTF-8"?><score-partwise version="4.0">'
            '<part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>'
            '<part id="P1"><measure number="1">'
            '<attributes><divisions>6</divisions><time><beats>3</beats><beat-type>4</beat-type></time><staves>2</staves></attributes>'
            + _rest(3, "2", "1")
            + _note("C", 3, "2", "1", "begin")
            + _note("D", 3, "2", "1", "end")
            + _note("E", 3, "2", "1", "begin")
            + _note("F", 3, "2", "1", "continue")
            + _note("G", 3, "2", "1", "end")
            + _note("A", 3, "2", "1", "begin")
            + _note("B", 3, "2", "1", "continue")
            + _note("C", 3, "2", "1", "end")
            + "<backup><duration>27</duration></backup>"
            + '<note><pitch><step>C</step><octave>3</octave></pitch><duration>6</duration><voice>5</voice><type>quarter</type><staff>2</staff></note>'
            + '<note><pitch><step>G</step><octave>3</octave></pitch><duration>12</duration><voice>5</voice><type>half</type><staff>2</staff></note>'
            + "</measure></part></score-partwise>"
        )
        out_s14 = restore_beamed_tuplets_xml(xml_s14)
        r_s14 = ET.fromstring(out_s14)
        self.assertEqual(len(r_s14.findall(".//time-modification")), 9)
        self.assertEqual(r_s14.findtext(".//backup/duration"), "18")
        with tempfile.NamedTemporaryFile("w", suffix=".musicxml", delete=True) as tf:
            tf.write(out_s14)
            tf.flush()
            self.assertTrue(validate_score(load_musicxml(tf.name)).ok)

        # Sample 4 m5 pattern: 3 beamed eighths, interior eighth rest, 5 beamed eighths in 3/4 at div=2.
        xml_s4 = (
            '<?xml version="1.0" encoding="UTF-8"?><score-partwise version="4.0">'
            '<part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>'
            '<part id="P1"><measure number="1">'
            '<attributes><divisions>2</divisions><time><beats>3</beats><beat-type>4</beat-type></time><staves>2</staves></attributes>'
            + _note("C", 1, "1", "1", "begin")
            + _note("D", 1, "1", "1", "continue")
            + _note("E", 1, "1", "1", "end")
            + _rest(1, "1", "1")
            + _note("F", 1, "1", "1", "begin")
            + _note("G", 1, "1", "1", "continue")
            + _note("A", 1, "1", "1", "continue")
            + _note("B", 1, "1", "1", "continue")
            + _note("C", 1, "1", "1", "end")
            + "<backup><duration>9</duration></backup>"
            + '<note><pitch><step>C</step><octave>3</octave></pitch><duration>2</duration><voice>5</voice><type>quarter</type><staff>2</staff></note>'
            + '<note><pitch><step>G</step><octave>3</octave></pitch><duration>2</duration><voice>5</voice><type>quarter</type><staff>2</staff></note>'
            + '<note><pitch><step>C</step><octave>3</octave></pitch><duration>2</duration><voice>5</voice><type>quarter</type><staff>2</staff></note>'
            + "</measure></part></score-partwise>"
        )
        out_s4 = restore_beamed_tuplets_xml(xml_s4)
        r_s4 = ET.fromstring(out_s4)
        self.assertEqual(len(r_s4.findall(".//time-modification")), 9)
        self.assertEqual(r_s4.findtext(".//backup/duration"), "18")
        with tempfile.NamedTemporaryFile("w", suffix=".musicxml", delete=True) as tf:
            tf.write(out_s4)
            tf.flush()
            self.assertTrue(validate_score(load_musicxml(tf.name)).ok)

        # Negative guards: unbeamable quarters in 2/4 and runs with more than one third rests stay untouched.
        xml_quarters = (
            '<?xml version="1.0" encoding="UTF-8"?><score-partwise version="4.0">'
            '<part-list><score-part id="P1"><part-name>Tpt</part-name></score-part></part-list>'
            '<part id="P1"><measure number="1">'
            '<attributes><divisions>1</divisions><time><beats>2</beats><beat-type>4</beat-type></time></attributes>'
            '<note><pitch><step>C</step><octave>5</octave></pitch><duration>1</duration><voice>1</voice><type>quarter</type></note>'
            '<note><pitch><step>D</step><octave>5</octave></pitch><duration>1</duration><voice>1</voice><type>quarter</type></note>'
            '<note><pitch><step>E</step><octave>5</octave></pitch><duration>1</duration><voice>1</voice><type>quarter</type></note>'
            "</measure></part></score-partwise>"
        )
        self.assertEqual(restore_beamed_tuplets_xml(xml_quarters), xml_quarters)

        xml_many_rests = (
            '<?xml version="1.0" encoding="UTF-8"?><score-partwise version="4.0">'
            '<part-list><score-part id="P1"><part-name>Tpt</part-name></score-part></part-list>'
            '<part id="P1"><measure number="1">'
            '<attributes><divisions>2</divisions><time><beats>1</beats><beat-type>4</beat-type></time></attributes>'
            + _rest(1, "1", "1")
            + _rest(1, "1", "1")
            + _note("C", 1, "1", "1", "begin")
            + "</measure></part></score-partwise>"
        )
        self.assertEqual(restore_beamed_tuplets_xml(xml_many_rests), xml_many_rests)

    def test_restore_compound_duplets_updates_backup_and_guards_multivoice_forwards(self) -> None:
        # Case 1 (#68 m2 pattern): sole voice on staff 1 with 1 beamed duplet pair + spurious <forward>,
        # followed by <backup> and sole voice on staff 2 with 3 beamed duplet pairs + spurious <forward>.
        xml_sole = (
            '<?xml version="1.0" encoding="UTF-8"?><score-partwise version="4.0">'
            '<part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>'
            '<part id="P1"><measure number="1">'
            '<attributes><divisions>2</divisions><time><beats>9</beats><beat-type>8</beat-type></time><staves>2</staves></attributes>'
            '<note><pitch><step>C</step><octave>5</octave></pitch><duration>1</duration><voice>1</voice><type>eighth</type><staff>1</staff><beam number="1">begin</beam></note>'
            '<note><pitch><step>D</step><octave>5</octave></pitch><duration>1</duration><voice>1</voice><type>eighth</type><staff>1</staff><beam number="1">end</beam></note>'
            "<forward><duration>2</duration></forward>"
            '<note><pitch><step>E</step><octave>5</octave></pitch><duration>6</duration><voice>1</voice><type>half</type><dot /><staff>1</staff></note>'
            "<backup><duration>10</duration></backup>"
            '<note><pitch><step>C</step><octave>3</octave></pitch><duration>1</duration><voice>5</voice><type>eighth</type><staff>2</staff><beam number="1">begin</beam></note>'
            '<note><pitch><step>G</step><octave>3</octave></pitch><duration>1</duration><voice>5</voice><type>eighth</type><staff>2</staff><beam number="1">end</beam></note>'
            "<forward><duration>3</duration></forward>"
            '<note><pitch><step>C</step><octave>3</octave></pitch><duration>1</duration><voice>5</voice><type>eighth</type><staff>2</staff><beam number="1">begin</beam></note>'
            '<note><pitch><step>G</step><octave>3</octave></pitch><duration>1</duration><voice>5</voice><type>eighth</type><staff>2</staff><beam number="1">end</beam></note>'
            '<note><pitch><step>C</step><octave>3</octave></pitch><duration>1</duration><voice>5</voice><type>eighth</type><staff>2</staff><beam number="1">begin</beam></note>'
            '<note><pitch><step>G</step><octave>3</octave></pitch><duration>1</duration><voice>5</voice><type>eighth</type><staff>2</staff><beam number="1">end</beam></note>'
            "</measure></part></score-partwise>"
        )
        out_sole = restore_compound_duplets_xml(xml_sole)
        r_sole = ET.fromstring(out_sole)
        # Divisions doubled to 4; <forward> removed; backup adjusted from 20 to 20 + 2 - 4 = 18 (= 4.5q).
        self.assertEqual(len(r_sole.findall(".//forward")), 0)
        self.assertEqual(r_sole.findtext(".//divisions"), "4")
        self.assertEqual(r_sole.findtext(".//backup/duration"), "18")
        with tempfile.NamedTemporaryFile("w", suffix=".musicxml", delete=True) as tf:
            tf.write(out_sole)
            tf.flush()
            score = load_musicxml(tf.name)
            self.assertTrue(validate_score(score).ok)
            v5_first = next(e for e in score.parts[0].measures[0].events if e.voice == "5")
            self.assertEqual(v5_first.onset, Fraction(0))

        # Case 2 (#8 m4 pattern): multi voice staff 1 where voice 2 has <forward> + beamed eighths
        # MUST NOT be altered as duplets and <backup> must remain untouched.
        xml_multi = (
            '<?xml version="1.0" encoding="UTF-8"?><score-partwise version="4.0">'
            '<part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>'
            '<part id="P1"><measure number="1">'
            '<attributes><divisions>2</divisions><time><beats>9</beats><beat-type>8</beat-type></time><staves>2</staves></attributes>'
            '<note><pitch><step>G</step><octave>5</octave></pitch><duration>9</duration><voice>1</voice><type>half</type><staff>1</staff></note>'
            "<backup><duration>9</duration></backup>"
            "<forward><duration>3</duration></forward>"
            '<note><pitch><step>E</step><octave>4</octave></pitch><duration>1</duration><voice>2</voice><type>eighth</type><staff>1</staff><beam number="1">begin</beam></note>'
            '<note><pitch><step>D</step><octave>4</octave></pitch><duration>1</duration><voice>2</voice><type>eighth</type><staff>1</staff><beam number="1">end</beam></note>'
            '<note><pitch><step>C</step><octave>4</octave></pitch><duration>1</duration><voice>2</voice><type>eighth</type><staff>1</staff><beam number="1">begin</beam></note>'
            '<note><pitch><step>B</step><octave>3</octave></pitch><duration>1</duration><voice>2</voice><type>eighth</type><staff>1</staff><beam number="1">end</beam></note>'
            '<note><pitch><step>A</step><octave>3</octave></pitch><duration>1</duration><voice>2</voice><type>eighth</type><staff>1</staff><beam number="1">begin</beam></note>'
            '<note><pitch><step>G</step><octave>3</octave></pitch><duration>1</duration><voice>2</voice><type>eighth</type><staff>1</staff><beam number="1">end</beam></note>'
            "<backup><duration>9</duration></backup>"
            '<note><pitch><step>C</step><octave>3</octave></pitch><duration>9</duration><voice>5</voice><type>half</type><staff>2</staff></note>'
            "</measure></part></score-partwise>"
        )
        self.assertEqual(restore_compound_duplets_xml(xml_multi), xml_multi)


if __name__ == "__main__":
    unittest.main()
