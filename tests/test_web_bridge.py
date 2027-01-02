"""Unit tests for the pure stdlib browser web_bridge module."""

from __future__ import annotations

import base64
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from sheet2midi.midi.smf import parse_midi, verify_midi
from sheet2midi.web_bridge import (
    convert_bytes_for_web,
    convert_ekern_for_web,
    convert_musicxml_pages_for_web,
    list_web_profiles,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestWebBridge(unittest.TestCase):
    def test_list_web_profiles(self) -> None:
        profiles = list_web_profiles()
        names = {p["name"] for p in profiles}
        self.assertIn("piano", names)
        self.assertIn("trumpet_bb", names)
        self.assertGreaterEqual(len(profiles), 10)

    def test_convert_score_ir_json_example(self) -> None:
        src = REPO_ROOT / "examples" / "solo_trumpet_expressive.json"
        res = convert_bytes_for_web(src.name, src.read_bytes(), humanize=0.2, seed=42)
        self.assertTrue(res["validation"]["ok"])
        self.assertGreater(res["note_count"], 0)
        self.assertGreater(res["measure_count"], 0)
        self.assertIn("<mei", res["mei_xml"])
        self.assertIn("<score-partwise", res["musicxml"])
        self.assertEqual(len(res["playback_events"]), res["note_count"])

        midi_bytes = base64.b64decode(res["midi_b64"])
        self.assertTrue(midi_bytes.startswith(b"MThd"))
        parsed = parse_midi(midi_bytes)
        self.assertEqual(verify_midi(parsed), [])
        self.assertEqual(len(midi_bytes), res["midi_size_bytes"])

    def test_convert_musicxml_and_mxl_archive(self) -> None:
        xml_path = REPO_ROOT / "examples" / "piano_polyphonic.musicxml"
        xml_bytes = xml_path.read_bytes()

        res_xml = convert_bytes_for_web("piano_polyphonic.musicxml", xml_bytes, profile="piano")
        self.assertTrue(res_xml["validation"]["ok"])
        self.assertGreater(res_xml["note_count"], 0)
        midi_bytes = base64.b64decode(res_xml["midi_b64"])
        self.assertEqual(verify_midi(parse_midi(midi_bytes)), [])

        # Wrap the same MusicXML inside a standard compressed .mxl container
        with tempfile.TemporaryDirectory() as tmpdir:
            mxl_path = Path(tmpdir) / "piano.mxl"
            container_xml = (
                '<?xml version="1.0" encoding="UTF-8"?>'
                "<container><rootfiles>"
                '<rootfile full-path="score.musicxml"/>'
                "</rootfiles></container>"
            )
            with zipfile.ZipFile(mxl_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("META-INF/container.xml", container_xml)
                zf.writestr("score.musicxml", xml_bytes)
            res_mxl = convert_bytes_for_web("piano.mxl", mxl_path.read_bytes())

        self.assertEqual(res_mxl["note_count"], res_xml["note_count"])
        self.assertEqual(res_mxl["measure_count"], res_xml["measure_count"])

    def test_profile_and_tempo_overrides(self) -> None:
        src = REPO_ROOT / "examples" / "solo_trumpet_expressive.json"
        payload = json.loads(src.read_text(encoding="utf-8"))
        # Remove explicit tempo marks so default_bpm governs playback speed
        payload["tempo_marks"] = []
        data = json.dumps(payload).encode("utf-8")

        slow = convert_bytes_for_web(src.name, data, profile="piano", default_bpm=60.0, humanize=0.5)
        fast = convert_bytes_for_web(src.name, data, profile="trumpet_bb", default_bpm=120.0, humanize=0.5)
        self.assertGreater(slow["duration_seconds"], fast["duration_seconds"] * 1.5)
        self.assertTrue(all(ev["program"] == 0 for ev in slow["playback_events"]))
        self.assertTrue(all(ev["program"] == 56 for ev in fast["playback_events"]))
        # Humanize applies only when piano is active
        self.assertTrue(slow["has_piano"])
        self.assertEqual(slow["piano_humanize_applied"], 0.5)
        self.assertFalse(fast["has_piano"])
        self.assertEqual(fast["piano_humanize_applied"], 0.0)
        self.assertEqual(fast["pedal_source"], "none")
        self.assertEqual(fast["pedal_event_count"], 0)

    def test_piano_auto_syncopated_lag_pedal_and_toggle(self) -> None:
        src = REPO_ROOT / "examples" / "bach_prelude_c_bwv846.json"
        payload = json.loads(src.read_text(encoding="utf-8"))
        # With written pedals intact
        res_score = convert_bytes_for_web(src.name, json.dumps(payload).encode("utf-8"), piano_pedal=True, humanize=0.25)
        self.assertTrue(res_score["has_piano"])
        self.assertEqual(res_score["pedal_source"], "score")
        self.assertGreater(res_score["pedal_event_count"], 10)

        # Toggle pedal off
        res_off = convert_bytes_for_web(src.name, json.dumps(payload).encode("utf-8"), piano_pedal=False, humanize=0.25)
        self.assertEqual(res_off["pedal_source"], "off")
        self.assertEqual(res_off["pedal_event_count"], 0)

        # Strip written pedals to verify harmony aware auto syncopated lag pedaling
        for part in payload["parts"]:
            part["pedals"] = []
        res_auto = convert_bytes_for_web(src.name, json.dumps(payload).encode("utf-8"), piano_pedal=True, humanize=0.25)
        self.assertTrue(res_auto["has_piano"])
        self.assertEqual(res_auto["pedal_source"], "auto")
        self.assertGreaterEqual(res_auto["pedal_event_count"], 20)
        midi_bytes = base64.b64decode(res_auto["midi_b64"])
        self.assertEqual(verify_midi(parse_midi(midi_bytes)), [])

    def test_rejects_pdf_with_cli_hint(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            convert_bytes_for_web("concerto.pdf", b"%PDF-1.4 dummy")
        self.assertIn("sheet2midi[omr,pdf]", str(ctx.exception))

    def test_convert_ekern_for_web_roundtrip(self) -> None:
        sys_txt = (
            "**ekern_1.0\n*clefG2\n*k[b-]\n*M4/4\n=\n"
            "2ff\n8ffL\n8a\n8b-\n8ccJ\n"
            "=\n2dd\n4cc#\n8r\n8a\n="
        )
        res = convert_ekern_for_web("scan.png", [sys_txt], profile="trumpet_bb")
        self.assertTrue(res["validation"]["ok"])
        self.assertEqual(res["measure_count"], 2)
        self.assertGreater(res["note_count"], 5)
        self.assertIn("score_json", res)
        self.assertIn("<mei", res["mei_xml"])
        midi_bytes = base64.b64decode(res["midi_b64"])
        self.assertEqual(verify_midi(parse_midi(midi_bytes)), [])

    def test_convert_musicxml_pages_for_web_merges_pages(self) -> None:
        xml_text = (REPO_ROOT / "examples" / "piano_polyphonic.musicxml").read_text(encoding="utf-8")
        single = convert_musicxml_pages_for_web("single.png", [xml_text], profile="piano")
        merged = convert_musicxml_pages_for_web("multi.pdf", [xml_text, xml_text], profile="piano")
        self.assertEqual(merged["measure_count"], single["measure_count"] * 2)
        self.assertIn("score_json", merged)
        midi_bytes = base64.b64decode(merged["midi_b64"])
        self.assertEqual(verify_midi(parse_midi(midi_bytes)), [])

        untitled_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<score-partwise version="4.0">'
            '<part-list><score-part id="P1"><part-name>Trumpet</part-name></score-part></part-list>'
            '<part id="P1"><measure number="1">'
            '<attributes><divisions>1</divisions>'
            '<time><beats>4</beats><beat-type>4</beat-type></time>'
            '<clef><sign>G</sign><line>2</line></clef></attributes>'
            '<note><pitch><step>C</step><octave>4</octave></pitch>'
            '<duration>4</duration><type>whole</type></note>'
            '</measure></part></score-partwise>'
        )
        untitled = convert_musicxml_pages_for_web("charlier_solo.jpg", [untitled_xml])
        self.assertEqual(untitled["title"], "charlier_solo")

    def test_convert_musicxml_pages_preserves_multiple_parts(self) -> None:
        two_part_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<score-partwise version="4.0">'
            '<part-list>'
            '<score-part id="P1"><part-name>Voice</part-name></score-part>'
            '<score-part id="P2"><part-name>Piano</part-name></score-part>'
            '</part-list>'
            '<part id="P1"><measure number="1">'
            '<attributes><divisions>1</divisions>'
            '<time><beats>4</beats><beat-type>4</beat-type></time>'
            '<clef><sign>G</sign><line>2</line></clef></attributes>'
            '<note><pitch><step>E</step><octave>4</octave></pitch>'
            '<duration>4</duration><type>whole</type></note>'
            '</measure></part>'
            '<part id="P2"><measure number="1">'
            '<attributes><divisions>1</divisions>'
            '<time><beats>4</beats><beat-type>4</beat-type></time>'
            '<clef><sign>F</sign><line>4</line></clef></attributes>'
            '<note><pitch><step>C</step><octave>3</octave></pitch>'
            '<duration>4</duration><type>whole</type></note>'
            '</measure></part>'
            '</score-partwise>'
        )
        merged = convert_musicxml_pages_for_web("song.pdf", [two_part_xml, two_part_xml])
        self.assertEqual(merged["parts_count"], 2)
        self.assertEqual(merged["measure_count"], 2)
        self.assertEqual(merged["note_count"], 4)
        self.assertTrue(merged["validation"]["ok"])
        midi_bytes = base64.b64decode(merged["midi_b64"])
        self.assertEqual(verify_midi(parse_midi(midi_bytes)), [])


if __name__ == "__main__":
    unittest.main()
