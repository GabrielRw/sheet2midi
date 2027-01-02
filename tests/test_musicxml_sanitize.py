"""Unit tests for clean room MusicXML sanitization, multi page stitching, instrumented wiring, and PDF rendering."""

from __future__ import annotations

import tempfile
import threading
import unittest
from fractions import Fraction
from pathlib import Path
from unittest import mock
from xml.etree import ElementTree as ET

from sheet2midi.ingest.musicxml import load_musicxml
from sheet2midi.ingest.musicxml_sanitize import (
    postprocess_homr_musicxml,
    sanitize_musicxml,
    stitch_musicxml_files,
    stitch_musicxml_strings,
)
from sheet2midi.ingest.omr import run_omr
from sheet2midi.ingest.pdf_render import (
    _PDFIUM_LOCK,
    _try_smooth_single_scan_image,
    compute_safe_render_dpi,
    preprocess_scan_image,
)
from sheet2midi.verify.validator import validate_score


def _wrap_score(part_list_xml: str, parts_xml: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<score-partwise version="4.0">'
        f"<part-list>{part_list_xml}</part-list>"
        f"{parts_xml}"
        "</score-partwise>"
    )


def _note_xml(step: str, octave: int, dur: int, typ: str, voice: str = "1", staff: str = "1") -> str:
    return (
        f"<note><pitch><step>{step}</step><octave>{octave}</octave></pitch>"
        f"<duration>{dur}</duration><voice>{voice}</voice><type>{typ}</type><staff>{staff}</staff></note>"
    )


class TestMusicXMLSanitizeAndStitch(unittest.TestCase):
    def test_merge_and_order_leading_attributes_and_strip_stale_multirest(self) -> None:
        xml = _wrap_score(
            '<score-part id="P1"><part-name>Trumpet</part-name></score-part>',
            '<part id="P1"><measure number="1">'
            "<attributes><clef number=\"1\"><sign>G</sign><line>2</line></clef><divisions>2</divisions></attributes>"
            "<attributes><time><beats>4</beats><beat-type>4</beat-type></time><key><fifths>-2</fifths></key>"
            "<measure-style><multiple-rest>4</multiple-rest></measure-style></attributes>"
            + _note_xml("C", 5, 8, "whole")
            + "</measure></part>",
        )
        out = sanitize_musicxml(xml)
        root = ET.fromstring(out)
        measure = root.find("./part/measure")
        assert measure is not None
        attrs = measure.findall("attributes")
        self.assertEqual(len(attrs), 1)
        tags = [c.tag for c in attrs[0]]
        self.assertEqual(tags, ["divisions", "key", "time", "clef"])
        self.assertIsNone(root.find(".//multiple-rest"))

    def test_fold_empty_barline_and_print_measures(self) -> None:
        xml = _wrap_score(
            '<score-part id="P1"><part-name>Solo</part-name></score-part>',
            '<part id="P1">'
            '<measure number="1"><attributes><divisions>1</divisions>'
            "<time><beats>4</beats><beat-type>4</beat-type></time></attributes>"
            + _note_xml("C", 5, 4, "whole")
            + "</measure>"
            '<measure number="2"><barline location="right"><bar-style>light-light</bar-style></barline>'
            '<print new-system="yes" /></measure>'
            '<measure number="3">' + _note_xml("D", 5, 4, "whole") + "</measure>"
            "</part>",
        )
        out = sanitize_musicxml(xml)
        root = ET.fromstring(out)
        measures = root.findall("./part/measure")
        self.assertEqual(len(measures), 2)
        self.assertEqual([m.get("number") for m in measures], ["1", "2"])
        self.assertIsNotNone(measures[0].find("barline"))
        self.assertIsNotNone(measures[1].find("print"))

    def test_normalize_right_forward_repeats_and_dedupe_voltas(self) -> None:
        xml = _wrap_score(
            '<score-part id="P1"><part-name>Solo</part-name></score-part>',
            '<part id="P1">'
            '<measure number="1"><attributes><divisions>1</divisions>'
            "<time><beats>4</beats><beat-type>4</beat-type></time></attributes>"
            + _note_xml("C", 5, 4, "whole")
            + '<barline location="right"><repeat direction="backward" /><repeat direction="forward" /></barline>'
            "</measure>"
            '<measure number="2">'
            '<barline location="left"><ending number="1" type="start" /></barline>'
            + _note_xml("D", 5, 4, "whole")
            + "</measure>"
            '<measure number="3">'
            '<barline location="left"><ending number="1" type="start" /></barline>'
            + _note_xml("E", 5, 4, "whole")
            + '<barline location="right"><ending number="1" type="stop" /></barline>'
            "</measure>"
            "</part>",
        )
        out = sanitize_musicxml(xml)
        root = ET.fromstring(out)
        m1, m2, m3 = root.findall("./part/measure")
        m1_reps = [r.get("direction") for r in m1.findall("./barline/repeat")]
        self.assertEqual(m1_reps, ["backward"])
        m2_left_reps = [r.get("direction") for r in m2.findall('./barline[@location="left"]/repeat')]
        self.assertEqual(m2_left_reps, ["forward"])
        # Duplicate consecutive volta 1 start on m3 was removed while m2 start & m3 stop remain.
        self.assertIsNotNone(m2.find('./barline/ending[@type="start"]'))
        self.assertIsNone(m3.find('./barline/ending[@type="start"]'))
        self.assertIsNotNone(m3.find('./barline/ending[@type="stop"]'))

    def test_repair_broken_opening_time_preserving_mid_page_change(self) -> None:
        # Opening claims 4/4, but 5 interior full bars have 3 quarters (3/4), followed by real 2/4 change.
        m_3q = _note_xml("C", 5, 3, "half")
        m_2q = _note_xml("G", 4, 2, "half")
        xml = _wrap_score(
            '<score-part id="P1"><part-name>Solo</part-name></score-part>',
            '<part id="P1">'
            '<measure number="1"><attributes><divisions>1</divisions>'
            "<time><beats>4</beats><beat-type>4</beat-type></time></attributes>"
            + _note_xml("C", 5, 1, "quarter")
            + "</measure>"
            + "".join(f'<measure number="{i}">{m_3q}</measure>' for i in range(2, 8))
            + '<measure number="8"><attributes><time><beats>2</beats><beat-type>4</beat-type></time></attributes>'
            + m_2q
            + "</measure>"
            "</part>",
        )
        out = sanitize_musicxml(xml)
        root = ET.fromstring(out)
        measures = root.findall("./part/measure")
        t1 = measures[0].find("./attributes/time")
        t8 = measures[7].find("./attributes/time")
        assert t1 is not None and t8 is not None
        self.assertEqual((t1.findtext("beats"), t1.findtext("beat-type")), ("3", "4"))
        self.assertEqual((t8.findtext("beats"), t8.findtext("beat-type")), ("2", "4"))

    def test_sync_sibling_pickup_whole_rest_and_spurious_forward_repair(self) -> None:
        xml = _wrap_score(
            '<score-part id="P1"><part-name>Voice</part-name></score-part>'
            '<score-part id="P2"><part-name>Piano</part-name></score-part>',
            '<part id="P1">'
            '<measure number="1"><attributes><divisions>2</divisions>'
            "<time><beats>2</beats><beat-type>4</beat-type></time></attributes>"
            '<note><rest measure="yes" /><duration>4</duration><voice>1</voice><staff>1</staff></note>'
            "</measure>"
            '<measure number="2">' + _note_xml("G", 4, 4, "half") + "</measure>"
            "</part>"
            '<part id="P2">'
            '<measure number="1"><attributes><divisions>2</divisions>'
            "<time><beats>2</beats><beat-type>4</beat-type></time><staves>2</staves></attributes>"
            + _note_xml("C", 5, 2, "quarter", "1", "1")
            + "<backup><duration>2</duration></backup>"
            + _note_xml("C", 3, 2, "quarter", "5", "2")
            + "</measure>"
            '<measure number="2">'
            # Voice 1 exact 4 ticks + spurious forward 2 ticks -> span 6 ticks in 2/4.
            + _note_xml("E", 5, 2, "quarter", "1", "1")
            + "<forward><duration>2</duration></forward>"
            + _note_xml("G", 5, 2, "quarter", "1", "1")
            + "<backup><duration>6</duration></backup>"
            # Voice 2 legitimate cue voice with leading forward 2 + note 2 = 4 ticks (untouched).
            + "<forward><duration>2</duration></forward>"
            + _note_xml("C", 5, 2, "quarter", "2", "1")
            + "<backup><duration>4</duration></backup>"
            + _note_xml("C", 3, 4, "half", "5", "2")
            + "</measure>"
            "</part>",
        )
        out = sanitize_musicxml(xml)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "synced.musicxml"
            p.write_text(out, encoding="utf-8")
            score = load_musicxml(p)
            # Pickup whole rest on P1 m1 synced to 1 quarter matching P2 m1.
            self.assertEqual(score.parts[0].measures[0].events[0].duration, Fraction(1))
            rep = validate_score(score)
            self.assertTrue(rep.ok, f"Unexpected errors: {rep.errors}")
            # Legitimate cue voice onset at beat 2 (1 quarter) preserved.
            v2_m2 = [e for e in score.parts[1].measures[1].events if e.voice == "2"]
            self.assertEqual(len(v2_m2), 1)
            self.assertEqual(v2_m2[0].onset, Fraction(1))

    def test_stitch_multipart_multipage_lcm_divisions_and_compound_meter(self) -> None:
        # Page 1: Voice (div=4, 6/8) + Piano (div=2, 6/8, 2 staves).
        p1_xml = _wrap_score(
            '<score-part id="P1"><part-name>Voice</part-name></score-part>'
            '<score-part id="P2"><part-name>Piano</part-name></score-part>',
            '<part id="P1"><measure number="1"><attributes><divisions>4</divisions><key><fifths>-1</fifths></key>'
            '<time><beats>6</beats><beat-type>8</beat-type></time><clef number="1"><sign>G</sign><line>2</line></clef>'
            "</attributes>"
            + _note_xml("A", 4, 12, "half")
            + "</measure></part>"
            '<part id="P2"><measure number="1"><attributes><divisions>2</divisions><key><fifths>-1</fifths></key>'
            '<time><beats>6</beats><beat-type>8</beat-type></time><staves>2</staves>'
            '<clef number="1"><sign>G</sign><line>2</line></clef><clef number="2"><sign>F</sign><line>4</line></clef>'
            "</attributes>"
            + _note_xml("F", 4, 6, "half", "1", "1")
            + "<backup><duration>6</duration></backup>"
            + _note_xml("F", 3, 6, "half", "5", "2")
            + "</measure></part>",
        )
        # Page 2: Voice (div=6, homr reverted 6/8 -> 3/4) + Piano (div=6, reverted 6/8 -> 3/4).
        p2_xml = _wrap_score(
            '<score-part id="P1"><part-name>Voice</part-name></score-part>'
            '<score-part id="P2"><part-name>Piano</part-name></score-part>',
            '<part id="P1"><measure number="1"><attributes><divisions>6</divisions><key><fifths>-1</fifths></key>'
            '<time><beats>3</beats><beat-type>4</beat-type></time><clef number="1"><sign>G</sign><line>2</line></clef>'
            "</attributes>"
            + _note_xml("B", 4, 18, "half")
            + "</measure></part>"
            '<part id="P2"><measure number="1"><attributes><divisions>6</divisions><key><fifths>-1</fifths></key>'
            '<time><beats>3</beats><beat-type>4</beat-type></time><staves>2</staves>'
            '<clef number="1"><sign>G</sign><line>2</line></clef><clef number="2"><sign>F</sign><line>4</line></clef>'
            "</attributes>"
            + _note_xml("G", 4, 18, "half", "1", "1")
            + "<backup><duration>18</duration></backup>"
            + _note_xml("G", 3, 18, "half", "5", "2")
            + "</measure></part>",
        )
        stitched_str = stitch_musicxml_strings([p1_xml, p2_xml], title="Stitched Duet")
        root = ET.fromstring(stitched_str)

        p1, p2 = root.findall("part")
        # Divisions harmonized via LCM: lcm(4, 6) = 12 for P1, lcm(2, 6) = 6 for P2.
        self.assertEqual(p1.findtext("./measure[1]/attributes/divisions"), "12")
        self.assertEqual(p2.findtext("./measure[1]/attributes/divisions"), "6")
        # Unchanged attributes & spurious 3/4 fallback on page 2 removed, keeping 6/8 active.
        self.assertIsNone(p1.find("./measure[2]/attributes"))
        self.assertIsNone(p2.find("./measure[2]/attributes"))

        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "stitched.musicxml"
            out_p.write_text(stitched_str, encoding="utf-8")
            score = load_musicxml(out_p)
            self.assertEqual(len(score.parts), 2)
            self.assertEqual(len(score.parts[0].measures), 2)
            self.assertEqual(len(score.parts[1].measures), 2)
            self.assertEqual(score.parts[0].measures[0].time_signature.numerator, 6)  # type: ignore[union-attr]
            self.assertIsNone(score.parts[0].measures[1].time_signature)
            self.assertTrue(validate_score(score).ok)

    def test_stitch_single_part_intro_pads_missing_voice_and_matches_piano_by_staves(self) -> None:
        # Page 1: single 2 staff piano intro (2 measures).
        p1_xml = _wrap_score(
            '<score-part id="P1"><part-name>Piano</part-name></score-part>',
            '<part id="P1">'
            '<measure number="1"><attributes><divisions>2</divisions><key><fifths>0</fifths></key>'
            '<time><beats>4</beats><beat-type>4</beat-type></time><staves>2</staves>'
            '<clef number="1"><sign>G</sign><line>2</line></clef><clef number="2"><sign>F</sign><line>4</line></clef>'
            "</attributes>"
            + _note_xml("C", 5, 8, "whole", "1", "1")
            + "<backup><duration>8</duration></backup>"
            + _note_xml("C", 3, 8, "whole", "5", "2")
            + "</measure></part>",
        )
        # Page 2: Voice (1 staff) + Piano (2 staves).
        p2_xml = _wrap_score(
            '<score-part id="P1"><part-name>Voice</part-name></score-part>'
            '<score-part id="P2"><part-name>Piano</part-name></score-part>',
            '<part id="P1"><measure number="1"><attributes><divisions>2</divisions>'
            '<time><beats>4</beats><beat-type>4</beat-type></time><clef number="1"><sign>G</sign><line>2</line></clef>'
            "</attributes>"
            + _note_xml("E", 5, 8, "whole", "1", "1")
            + "</measure></part>"
            '<part id="P2"><measure number="1"><attributes><divisions>2</divisions>'
            '<time><beats>4</beats><beat-type>4</beat-type></time><staves>2</staves>'
            '<clef number="1"><sign>G</sign><line>2</line></clef><clef number="2"><sign>F</sign><line>4</line></clef>'
            "</attributes>"
            + _note_xml("G", 4, 8, "whole", "1", "1")
            + "<backup><duration>8</duration></backup>"
            + _note_xml("G", 2, 8, "whole", "5", "2")
            + "</measure></part>",
        )
        stitched = stitch_musicxml_strings([p1_xml, p2_xml])
        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "intro.musicxml"
            out_p.write_text(stitched, encoding="utf-8")
            score = load_musicxml(out_p)
            self.assertEqual(len(score.parts), 2)
            voice, piano = score.parts
            self.assertEqual(len(voice.measures), 2)
            self.assertEqual(len(piano.measures), 2)
            # Voice measure 1 padded with whole measure rest; Piano measure 1 preserved pitched intro.
            self.assertTrue(voice.measures[0].events[0].is_rest)
            self.assertFalse(piano.measures[0].events[0].is_rest)
            self.assertTrue(validate_score(score).ok)

    def test_solo_score_never_split_into_multiple_parts(self) -> None:
        # Multi system single part solo brass page must stay strictly 1 part with all measures intact.
        measures_xml = []
        for idx in range(1, 13):
            pr = '<print new-system="yes" />' if idx in (5, 9) else ""
            attr = (
                "<attributes><divisions>2</divisions><time><beats>4</beats><beat-type>4</beat-type></time>"
                '<clef number="1"><sign>G</sign><line>2</line></clef></attributes>'
                if idx == 1
                else ""
            )
            measures_xml.append(f'<measure number="{idx}">{pr}{attr}{_note_xml("C", 5, 8, "whole")}</measure>')
        solo_xml = _wrap_score(
            '<score-part id="P1"><part-name>Trumpet</part-name></score-part>',
            f'<part id="P1">{"".join(measures_xml)}</part>',
        )
        cleaned = postprocess_homr_musicxml(solo_xml)
        stitched = stitch_musicxml_strings([cleaned])
        root = ET.fromstring(stitched)
        self.assertEqual(len(root.findall("part")), 1)
        self.assertEqual(len(root.findall("./part/measure")), 12)

    def test_run_omr_stitches_multipart_pages_in_musicxml(self) -> None:
        page_xml = _wrap_score(
            '<score-part id="P1"><part-name>Voice</part-name></score-part>'
            '<score-part id="P2"><part-name>Piano</part-name></score-part>',
            '<part id="P1"><measure number="1"><attributes><divisions>1</divisions>'
            "<time><beats>4</beats><beat-type>4</beat-type></time></attributes>"
            + _note_xml("C", 5, 4, "whole")
            + "</measure></part>"
            '<part id="P2"><measure number="1"><attributes><divisions>1</divisions>'
            "<time><beats>4</beats><beat-type>4</beat-type></time><staves>2</staves></attributes>"
            + _note_xml("G", 4, 4, "whole", "1", "1")
            + "<backup><duration>4</duration></backup>"
            + _note_xml("C", 3, 4, "whole", "5", "2")
            + "</measure></part>",
        )
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            pdf = tmp / "song.pdf"
            pdf.write_bytes(b"%PDF-1.4")
            img1 = tmp / "p1.png"
            img2 = tmp / "p2.png"
            img1.write_bytes(b"png")
            img2.write_bytes(b"png")
            x1 = tmp / "p1.musicxml"
            x2 = tmp / "p2.musicxml"
            x1.write_text(page_xml, encoding="utf-8")
            x2.write_text(page_xml, encoding="utf-8")

            with (
                mock.patch("sheet2midi.ingest.omr.render_pdf_pages", return_value=[img1, img2]),
                mock.patch("sheet2midi.ingest.omr.is_homr_python_available", return_value=False),
                mock.patch("sheet2midi.ingest.omr.HomrBackend.is_available", return_value=True),
                mock.patch("sheet2midi.ingest.omr.HomrBackend.recognize_pages", return_value=[x1, x2]),
            ):
                score = run_omr(pdf, tmp / "out", backend="homr", confidence=False)

            self.assertEqual(len(score.parts), 2)
            self.assertEqual(len(score.parts[0].measures), 2)
            self.assertEqual(len(score.parts[1].measures), 2)
            self.assertTrue(Path(score.source["musicxml"]).exists())
            self.assertEqual(len(score.source["page_musicxml"]), 2)
            self.assertTrue(validate_score(score).ok)

    def test_stitch_musicxml_files_roundtrip(self) -> None:
        xml = _wrap_score(
            '<score-part id="P1"><part-name>Solo</part-name></score-part>',
            '<part id="P1"><measure number="1"><attributes><divisions>1</divisions>'
            "<time><beats>4</beats><beat-type>4</beat-type></time></attributes>"
            + _note_xml("E", 5, 4, "whole")
            + "</measure></part>",
        )
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "a.musicxml"
            p2 = Path(td) / "b.musicxml"
            out = Path(td) / "merged.musicxml"
            p1.write_text(xml, encoding="utf-8")
            p2.write_text(xml, encoding="utf-8")
            res = stitch_musicxml_files([p1, p2], out, title="Merged")
            self.assertEqual(res, out)
            score = load_musicxml(out)
            self.assertEqual(len(score.parts[0].measures), 2)

    def test_homr_instrumented_source_wires_duplet_and_sanitizer(self) -> None:
        # Verify postprocess_homr_musicxml restores compound duplets AND is wired in homr_instrumented.
        import inspect

        from sheet2midi.ingest import homr_instrumented

        src = inspect.getsource(homr_instrumented.run_homr_with_diagnostics)
        self.assertIn("postprocess_homr_musicxml", src)

        duplet_xml = _wrap_score(
            '<score-part id="P1"><part-name>Trumpet</part-name></score-part>',
            '<part id="P1"><measure number="1">'
            "<attributes><divisions>2</divisions><time><beats>12</beats><beat-type>8</beat-type></time>"
            "<measure-style><multiple-rest>2</multiple-rest></measure-style></attributes>"
            "<note><pitch><step>F</step><octave>5</octave></pitch><duration>6</duration><voice>1</voice><type>half</type></note>"
            "<note><pitch><step>E</step><octave>5</octave></pitch><duration>3</duration><voice>1</voice><type>quarter</type></note>"
            "<note><rest /><duration>1</duration><voice>1</voice><type>eighth</type></note>"
            "<note><pitch><step>D</step><octave>5</octave></pitch><duration>1</duration><voice>1</voice><type>eighth</type></note>"
            "</measure></part>",
        )
        out = postprocess_homr_musicxml(duplet_xml)
        root = ET.fromstring(out)
        self.assertIsNone(root.find(".//multiple-rest"))
        self.assertEqual(len(root.findall(".//time-modification")), 2)


class TestPdfRenderSafetyAndParchment(unittest.TestCase):
    def test_compute_safe_render_dpi_auto_width_and_pixel_bomb_clamps(self) -> None:
        # Standard US letter (612x792 pt = 8.5x11 in): targeting 3000 px width gives ~352.94 DPI.
        auto_dpi = compute_safe_render_dpi(612.0, 792.0, target_width=3000)
        self.assertAlmostEqual(612.0 * auto_dpi / 72.0, 3000.0, delta=2.0)

        # Oversized poster MediaBox (10000x10000 pt) at 300 DPI would be > 41000 px edge -> clamped!
        clamped_dpi = compute_safe_render_dpi(10000.0, 10000.0, dpi=300, max_edge_px=6000, max_megapixels=36.0)
        w_px = 10000.0 * clamped_dpi / 72.0
        h_px = 10000.0 * clamped_dpi / 72.0
        self.assertLessEqual(max(w_px, h_px), 6001.0)
        self.assertLessEqual(w_px * h_px, 36_100_000.0)

        # PDFium lock is a valid threading lock object.
        self.assertIsInstance(_PDFIUM_LOCK, type(threading.Lock()))

    def test_preprocess_scan_image_normalizes_aged_parchment_background(self) -> None:
        try:
            from PIL import Image, ImageDraw
        except ImportError:
            self.skipTest("Pillow not installed")

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "parchment.png"
            dst = Path(td) / "cleaned.png"
            # Aged parchment background (intensity 205) with dark ink lines (intensity 30).
            im = Image.new("L", (200, 120), 205)
            draw = ImageDraw.Draw(im)
            for y in (30, 40, 50, 60, 70):
                draw.line([(10, y), (190, y)], fill=30, width=2)
            im.save(src)

            preprocess_scan_image(src, dst, autocontrast_cutoff=0, normalize_background=True)
            out_im = Image.open(dst).convert("L")
            # Background corner should be lifted to near white while staff ink stays dark.
            self.assertGreaterEqual(out_im.getpixel((5, 5)), 245)
            self.assertLessEqual(out_im.getpixel((100, 30)), 80)

    def test_try_smooth_single_scan_image_bounds_matrix_and_rotation_guards(self) -> None:
        try:
            import pypdfium2.raw as pdfium_c  # type: ignore
            from PIL import Image
        except ImportError:
            self.skipTest("pypdfium2 or Pillow not installed")

        class _Matrix:
            def __init__(self, a: float, b: float, c: float, d: float) -> None:
                self.a, self.b, self.c, self.d = a, b, c, d

        class _FakeBitmap:
            def __init__(self, img: Image.Image) -> None:
                self._img = img
                self.closed = False
                self.warn_on_close = True

            def to_pil(self) -> Image.Image:
                return self._img

            def close(self) -> None:
                self.closed = True

        class _FakeImageObj:
            type = getattr(pdfium_c, "FPDF_PAGEOBJ_IMAGE", 3)

            def __init__(self, mat: _Matrix, bmp: _FakeBitmap) -> None:
                self._mat = mat
                self._bmp = bmp

            def get_matrix(self) -> _Matrix:
                return self._mat

            def get_bounds(self) -> tuple[float, float, float, float]:
                return (0.0, 0.0, 600.0, 800.0)

            def get_bitmap(self, *, render: bool = False) -> _FakeBitmap:
                return self._bmp

        class _FakePage:
            def __init__(self, rotation: int, objs: list[object]) -> None:
                self._rot = rotation
                self._objs = objs

            def get_rotation(self) -> int:
                return self._rot

            def get_objects(self, *, max_depth: int = 1) -> list[object]:
                return self._objs

            def get_size(self) -> tuple[float, float]:
                return (600.0, 800.0)

        src_img = Image.new("RGB", (1200, 1600), (240, 240, 240))
        bmp_ok = _FakeBitmap(src_img)
        page_ok = _FakePage(0, [_FakeImageObj(_Matrix(600.0, 0.0, 0.0, 800.0), bmp_ok)])
        resized = _try_smooth_single_scan_image(page_ok, 600, 800)
        self.assertIsNotNone(resized)
        assert resized is not None
        self.assertEqual(resized.size, (600, 800))
        self.assertTrue(bmp_ok.closed)
        self.assertFalse(bmp_ok.warn_on_close)

        # Rotated page falls back to None.
        page_rot = _FakePage(90, [_FakeImageObj(_Matrix(600.0, 0.0, 0.0, 800.0), _FakeBitmap(src_img))])
        self.assertIsNone(_try_smooth_single_scan_image(page_rot, 600, 800))

        # Flipped or rotated image matrix falls back to None.
        page_flip = _FakePage(0, [_FakeImageObj(_Matrix(600.0, 0.0, 0.0, -800.0), _FakeBitmap(src_img))])
        self.assertIsNone(_try_smooth_single_scan_image(page_flip, 600, 800))
        page_skew = _FakePage(0, [_FakeImageObj(_Matrix(0.0, 600.0, -800.0, 0.0), _FakeBitmap(src_img))])
        self.assertIsNone(_try_smooth_single_scan_image(page_skew, 600, 800))


class TestStage1SanitizerUpgrades(unittest.TestCase):
    def test_sync_sibling_parts_does_not_shrink_interior_rest_when_staff2_full(self) -> None:
        xml = _wrap_score(
            '<score-part id="P1"><part-name>Voice</part-name></score-part>'
            '<score-part id="P2"><part-name>Piano</part-name></score-part>',
            '<part id="P1">'
            '<measure number="1"><attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>'
            + _note_xml("C", 5, 4, "whole")
            + "</measure>"
            '<measure number="2"><note><rest measure="yes"/><duration>2</duration><voice>1</voice><staff>1</staff></note></measure>'
            '<measure number="3">' + _note_xml("D", 5, 4, "whole") + "</measure>"
            "</part>"
            '<part id="P2">'
            '<measure number="1"><attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time><staves>2</staves></attributes>'
            + _note_xml("C", 5, 4, "whole", "1", "1")
            + "<backup><duration>4</duration></backup>"
            + _note_xml("C", 3, 4, "whole", "5", "2")
            + "</measure>"
            '<measure number="2">'
            + _note_xml("A", 5, 2, "half", "1", "1")
            + "<backup><duration>2</duration></backup>"
            + _note_xml("C", 3, 4, "whole", "5", "2")
            + "</measure>"
            '<measure number="3">'
            + _note_xml("G", 4, 4, "whole", "1", "1")
            + "<backup><duration>4</duration></backup>"
            + _note_xml("G", 2, 4, "whole", "5", "2")
            + "</measure>"
            "</part>",
        )
        root = ET.fromstring(sanitize_musicxml(xml))
        p1_m2 = root.find("part[@id='P1']/measure[@number='2']/note/duration")
        self.assertIsNotNone(p1_m2)
        assert p1_m2 is not None
        self.assertEqual(p1_m2.text, "4")

    def test_rebalance_same_staff_voices_fixes_forward_gap_and_keeps_staff2_aligned(self) -> None:
        xml = _wrap_score(
            '<score-part id="P1"><part-name>Piano</part-name></score-part>',
            '<part id="P1">'
            '<measure number="1">'
            '<attributes><divisions>2</divisions><time><beats>3</beats><beat-type>4</beat-type></time><staves>2</staves></attributes>'
            '<note><pitch><step>F</step><octave>5</octave></pitch><duration>1</duration><voice>1</voice><type>eighth</type><staff>1</staff><beam number="1">begin</beam></note>'
            "<forward><duration>2</duration></forward>"
            '<note><pitch><step>A</step><octave>5</octave></pitch><duration>1</duration><voice>1</voice><type>eighth</type><staff>1</staff><beam number="1">continue</beam></note>'
            '<note><pitch><step>B</step><octave>5</octave></pitch><duration>1</duration><voice>1</voice><type>eighth</type><staff>1</staff><beam number="1">continue</beam></note>'
            '<note><pitch><step>C</step><octave>6</octave></pitch><duration>1</duration><voice>1</voice><type>eighth</type><staff>1</staff><beam number="1">continue</beam></note>'
            '<note><pitch><step>D</step><octave>6</octave></pitch><duration>1</duration><voice>1</voice><type>eighth</type><staff>1</staff><beam number="1">end</beam></note>'
            "<backup><duration>7</duration></backup>"
            '<note><rest/><duration>2</duration><voice>2</voice><type>quarter</type><staff>1</staff></note>'
            '<note><pitch><step>G</step><octave>5</octave></pitch><duration>1</duration><voice>2</voice><type>eighth</type><staff>1</staff></note>'
            '<note><pitch><step>F</step><octave>4</octave></pitch><duration>2</duration><voice>2</voice><type>quarter</type><staff>1</staff></note>'
            '<note><chord/><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><voice>2</voice><type>quarter</type><staff>1</staff></note>'
            '<note><pitch><step>F</step><octave>4</octave></pitch><duration>2</duration><voice>2</voice><type>quarter</type><staff>1</staff></note>'
            "<backup><duration>7</duration></backup>"
            '<note><pitch><step>C</step><octave>3</octave></pitch><duration>2</duration><voice>5</voice><type>quarter</type><staff>2</staff></note>'
            '<note><rest/><duration>2</duration><voice>5</voice><type>quarter</type><staff>2</staff></note>'
            '<note><rest/><duration>2</duration><voice>5</voice><type>quarter</type><staff>2</staff></note>'
            "</measure>"
            "</part>",
        )
        sanitized = sanitize_musicxml(xml)
        with tempfile.NamedTemporaryFile("w", suffix=".musicxml", delete=True) as tf:
            tf.write(sanitized)
            tf.flush()
            score = load_musicxml(tf.name)
        report = validate_score(score)
        self.assertTrue(report.ok, f"Expected valid score, got {report.errors}")
        self.assertEqual(len(score.parts[0].measures[0].events), 12)

    def test_rebalance_same_staff_voices_skips_non_complementary(self) -> None:
        xml = _wrap_score(
            '<score-part id="P1"><part-name>Piano</part-name></score-part>',
            '<part id="P1">'
            '<measure number="1">'
            '<attributes><divisions>2</divisions><time><beats>2</beats><beat-type>4</beat-type></time></attributes>'
            + _note_xml("C", 5, 4, "half", "1", "1")
            + "</measure>"
            '<measure number="2">'
            + _note_xml("C", 5, 2, "quarter", "1", "1")
            + _note_xml("D", 5, 2, "quarter", "1", "1")
            + _note_xml("E", 5, 1, "eighth", "1", "1")
            + "<backup><duration>5</duration></backup>"
            + _note_xml("G", 4, 2, "quarter", "2", "1")
            + "</measure>"
            '<measure number="3">'
            + _note_xml("C", 5, 4, "half", "1", "1")
            + "</measure>"
            "</part>",
        )
        sanitized = sanitize_musicxml(xml)
        with tempfile.NamedTemporaryFile("w", suffix=".musicxml", delete=True) as tf:
            tf.write(sanitized)
            tf.flush()
            score = load_musicxml(tf.name)
        report = validate_score(score)
        self.assertFalse(report.ok)
        self.assertEqual(len([e for e in report.errors if e.code == "BEAT_SUM"]), 2)

    def test_clamp_secondary_voice_forward_overflow_trims_only_secondary_forward(self) -> None:
        xml = _wrap_score(
            '<score-part id="P1"><part-name>Piano</part-name></score-part>',
            '<part id="P1">'
            '<measure number="1">'
            '<attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time><staves>2</staves></attributes>'
            + _note_xml("C", 5, 4, "whole", "1", "1")
            + "<backup><duration>4</duration></backup>"
            + "<forward><duration>2</duration></forward>"
            + _note_xml("E", 4, 3, "half", "2", "1")
            + "<backup><duration>5</duration></backup>"
            + _note_xml("C", 3, 4, "whole", "5", "2")
            + "<backup><duration>4</duration></backup>"
            + "<forward><duration>5</duration></forward>"
            + _note_xml("G", 3, 1, "quarter", "6", "2")
            + "</measure>"
            "</part>",
        )
        sanitized = sanitize_musicxml(xml)
        with tempfile.NamedTemporaryFile("w", suffix=".musicxml", delete=True) as tf:
            tf.write(sanitized)
            tf.flush()
            score = load_musicxml(tf.name)
        report = validate_score(score)
        self.assertTrue(report.ok, f"Expected valid score after forward clamp, got {report.errors}")

    def test_repair_orphan_subbeam_note_fixes_unclosed_begin_and_ignores_hooks(self) -> None:
        xml_bad = _wrap_score(
            '<score-part id="P1"><part-name>Trumpet</part-name></score-part>',
            '<part id="P1">'
            '<measure number="1">'
            '<attributes><divisions>4</divisions><time><beats>3</beats><beat-type>8</beat-type></time></attributes>'
            '<note><pitch><step>F</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice><type>eighth</type><staff>1</staff><beam number="1">begin</beam></note>'
            '<note><pitch><step>D</step><octave>5</octave></pitch><duration>1</duration><voice>1</voice><type>16th</type><staff>1</staff><beam number="1">continue</beam><beam number="2">begin</beam></note>'
            '<note><pitch><step>E</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice><type>eighth</type><staff>1</staff><beam number="1">end</beam></note>'
            "</measure>"
            "</part>",
        )
        repaired = ET.fromstring(sanitize_musicxml(xml_bad))
        notes = repaired.findall(".//note")
        self.assertEqual(notes[1].findtext("duration"), "2")
        self.assertEqual(notes[1].findtext("type"), "eighth")
        self.assertIsNone(notes[1].find("beam[@number='2']"))

        xml_hook = _wrap_score(
            '<score-part id="P1"><part-name>Trumpet</part-name></score-part>',
            '<part id="P1">'
            '<measure number="1">'
            '<attributes><divisions>4</divisions><time><beats>3</beats><beat-type>8</beat-type></time></attributes>'
            '<note><pitch><step>F</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice><type>eighth</type><staff>1</staff><beam number="1">begin</beam></note>'
            '<note><pitch><step>D</step><octave>5</octave></pitch><duration>1</duration><voice>1</voice><type>16th</type><staff>1</staff><beam number="1">continue</beam><beam number="2">backward hook</beam></note>'
            '<note><pitch><step>E</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice><type>eighth</type><staff>1</staff><beam number="1">end</beam></note>'
            "</measure>"
            "</part>",
        )
        untouched = ET.fromstring(sanitize_musicxml(xml_hook))
        self.assertEqual(untouched.findall(".//note")[1].findtext("duration"), "1")
        self.assertIsNotNone(untouched.findall(".//note")[1].find("beam[@number='2']"))

    def test_repair_false_compound_triplet_meter_recovers_9_8(self) -> None:
        def _tm_note(step: str, octv: int, dur: int, typ: str, voice: str, staff: str, is_rest: bool = False) -> str:
            body = "<rest/>" if is_rest else f"<pitch><step>{step}</step><octave>{octv}</octave></pitch>"
            return (
                f"<note>{body}<duration>{dur}</duration><voice>{voice}</voice><type>{typ}</type>"
                "<time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>"
                f"<staff>{staff}</staff><notations><tuplet type=\"start\"/></notations></note>"
            )

        bar_body = (
            "".join(_tm_note("C", 5, 2, "eighth", "1", "1") for _ in range(2))
            + "<forward><duration>2</duration></forward>"
            + "".join(_tm_note("D", 5, 2, "eighth", "1", "1") for _ in range(7))
            + "<backup><duration>20</duration></backup>"
            + _note_xml("C", 3, 6, "quarter", "5", "2")
            + _tm_note("C", 3, 2, "eighth", "5", "2", is_rest=True)
            + _tm_note("E", 3, 4, "quarter", "5", "2")
            + _tm_note("C", 3, 2, "eighth", "5", "2", is_rest=True)
            + _tm_note("G", 3, 4, "quarter", "5", "2")
            + _tm_note("C", 3, 2, "eighth", "5", "2", is_rest=True)
        )
        xml = _wrap_score(
            '<score-part id="P1"><part-name>Piano</part-name></score-part>',
            '<part id="P1">'
            '<measure number="1">'
            '<attributes><divisions>6</divisions><time><beats>3</beats><beat-type>4</beat-type></time><staves>2</staves></attributes>'
            + bar_body
            + '</measure><measure number="2">'
            + bar_body
            + '</measure><measure number="3">'
            + bar_body
            + "</measure></part>",
        )
        sanitized = sanitize_musicxml(xml)
        root = ET.fromstring(sanitized)
        self.assertEqual(root.findtext(".//time/beats"), "9")
        self.assertEqual(root.findtext(".//time/beat-type"), "8")
        self.assertEqual(len(root.findall(".//time-modification")), 0)
        self.assertEqual(len(root.findall(".//tuplet")), 0)
        self.assertEqual(len(root.findall(".//forward")), 0)
        self.assertEqual(root.findtext(".//measure[@number='1']/backup/duration"), "27")
        with tempfile.NamedTemporaryFile("w", suffix=".musicxml", delete=True) as tf:
            tf.write(sanitized)
            tf.flush()
            rep = validate_score(load_musicxml(tf.name))
        self.assertTrue(rep.ok, f"Expected valid 9/8 score, got {rep.errors}")

    def test_repair_false_compound_triplet_meter_preserves_genuine_3_4_triplets(self) -> None:
        def _tm_eighth(step: str, octv: int) -> str:
            return (
                f"<note><pitch><step>{step}</step><octave>{octv}</octave></pitch>"
                "<duration>2</duration><voice>1</voice><type>eighth</type>"
                "<time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>"
                "<staff>1</staff></note>"
            )

        bar_body = (
            "".join(_tm_eighth("E", 5) for _ in range(9))
            + "<backup><duration>18</duration></backup>"
            + _note_xml("C", 3, 6, "quarter", "5", "2")
            + _note_xml("G", 3, 6, "quarter", "5", "2")
            + _note_xml("C", 3, 6, "quarter", "5", "2")
        )
        xml = _wrap_score(
            '<score-part id="P1"><part-name>Piano</part-name></score-part>',
            '<part id="P1">'
            '<measure number="1">'
            '<attributes><divisions>6</divisions><time><beats>3</beats><beat-type>4</beat-type></time><staves>2</staves></attributes>'
            + bar_body
            + '</measure><measure number="2">'
            + bar_body
            + "</measure></part>",
        )
        sanitized = sanitize_musicxml(xml)
        root = ET.fromstring(sanitized)
        self.assertEqual(root.findtext(".//time/beats"), "3")
        self.assertEqual(root.findtext(".//time/beat-type"), "4")
        self.assertEqual(len(root.findall(".//time-modification")), 18)

    def test_repair_spurious_voice_triplets_restores_exact_bar(self) -> None:
        def _tm(step: str, octv: int, dur: int, typ: str, is_rest: bool = False) -> str:
            body = "<rest/>" if is_rest else f"<pitch><step>{step}</step><octave>{octv}</octave></pitch>"
            return (
                f"<note>{body}<duration>{dur}</duration><voice>1</voice><type>{typ}</type>"
                "<time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>"
                "<staff>1</staff><notations><tuplet type=\"start\"/></notations></note>"
            )

        xml = _wrap_score(
            '<score-part id="P1"><part-name>Piano</part-name></score-part>',
            '<part id="P1">'
            '<measure number="1">'
            '<attributes><divisions>6</divisions><time><beats>3</beats><beat-type>4</beat-type></time><staves>2</staves></attributes>'
            + _tm("C", 5, 2, "eighth", is_rest=True)
            + _tm("E", 5, 4, "quarter")
            + "<forward><duration>6</duration></forward>"
            + _tm("G", 5, 4, "quarter")
            + "<forward><duration>6</duration></forward>"
            + _tm("C", 5, 2, "eighth")
            + "<backup><duration>24</duration></backup>"
            + _note_xml("C", 3, 6, "quarter", "5", "2")
            + _note_xml("G", 3, 6, "quarter", "5", "2")
            + _note_xml("C", 3, 6, "quarter", "5", "2")
            + "</measure></part>",
        )
        sanitized = sanitize_musicxml(xml)
        root = ET.fromstring(sanitized)
        self.assertEqual(len(root.findall(".//time-modification")), 0)
        self.assertEqual(len(root.findall(".//tuplet")), 0)
        self.assertEqual(len(root.findall(".//forward")), 0)
        self.assertEqual(root.findtext(".//backup/duration"), "18")
        v1_durs = [n.findtext("duration") for n in root.findall(".//note") if n.findtext("voice") == "1"]
        self.assertEqual(v1_durs, ["3", "6", "6", "3"])
        with tempfile.NamedTemporaryFile("w", suffix=".musicxml", delete=True) as tf:
            tf.write(sanitized)
            tf.flush()
            rep = validate_score(load_musicxml(tf.name))
        self.assertTrue(rep.ok, f"Expected valid bar after triplet repair, got {rep.errors}")

    def test_clamp_voice_forward_overflow_trims_interior_before_leading(self) -> None:
        xml = _wrap_score(
            '<score-part id="P1"><part-name>Piano</part-name></score-part>',
            '<part id="P1">'
            '<measure number="1">'
            '<attributes><divisions>6</divisions><time><beats>3</beats><beat-type>4</beat-type></time><staves>2</staves></attributes>'
            "<forward><duration>9</duration></forward>"
            + _note_xml("E", 5, 6, "quarter", "1", "1")
            + "<forward><duration>3</duration></forward>"
            + _note_xml("G", 5, 6, "quarter", "1", "1")
            + "<backup><duration>24</duration></backup>"
            + _note_xml("C", 3, 6, "quarter", "5", "2")
            + _note_xml("G", 3, 12, "half", "5", "2")
            + "</measure></part>",
        )
        sanitized = sanitize_musicxml(xml)
        root = ET.fromstring(sanitized)
        fwds = [f.findtext("duration") for f in root.findall(".//forward")]
        self.assertEqual(fwds, ["6"])
        self.assertEqual(root.findtext(".//backup/duration"), "18")
        with tempfile.NamedTemporaryFile("w", suffix=".musicxml", delete=True) as tf:
            tf.write(sanitized)
            tf.flush()
            score = load_musicxml(tf.name)
        rep = validate_score(score)
        self.assertTrue(rep.ok, f"Expected valid bar after primary forward clamp, got {rep.errors}")
        v1_onsets = [ev.onset for ev in score.parts[0].measures[0].events if ev.voice == "1"]
        self.assertEqual(v1_onsets, [Fraction(1), Fraction(2)])

    def test_partial_spurious_triplets_repaired_in_compound_meter_and_genuine_triplets_kept(self) -> None:
        def _tm_note(step: str, octave: int, dur: int, voice: str = "1", staff: str = "1") -> str:
            return (
                f"<note><pitch><step>{step}</step><octave>{octave}</octave></pitch>"
                f"<duration>{dur}</duration><voice>{voice}</voice><type>eighth</type>"
                "<time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>"
                f"<staff>{staff}</staff></note>"
            )

        # 9/8 bar (expected 4.5q = 27 ticks at div=6):
        # voice 1 has 6 spurious 3:2 eighths (12 ticks) + 3 plain eighths (9 ticks) = 21 ticks (< 27),
        # untupled sum = 18 + 9 = 27 ticks exact, followed by backup(21) and voice 5 (27 ticks).
        xml = _wrap_score(
            '<score-part id="P1"><part-name>Piano</part-name></score-part>',
            '<part id="P1"><measure number="1">'
            '<attributes><divisions>6</divisions><time><beats>9</beats><beat-type>8</beat-type></time><staves>2</staves></attributes>'
            + "".join(_tm_note("E", 5, 2, "1", "1") for _ in range(6))
            + "".join(_note_xml("G", 5, 3, "eighth", "1", "1") for _ in range(3))
            + "<backup><duration>21</duration></backup>"
            + "".join(_note_xml("C", 3, 3, "eighth", "5", "2") for _ in range(9))
            + "</measure></part>",
        )
        out = sanitize_musicxml(xml)
        root = ET.fromstring(out)
        self.assertEqual(len(root.findall(".//time-modification")), 0)
        self.assertEqual(root.findtext(".//backup/duration"), "27")
        with tempfile.NamedTemporaryFile("w", suffix=".musicxml", delete=True) as tf:
            tf.write(out)
            tf.flush()
            self.assertTrue(validate_score(load_musicxml(tf.name)).ok)

        # Negative guard: genuine 3:2 triplets already summing to exact 9/8 (27 ticks) stay untouched.
        xml_genuine = _wrap_score(
            '<score-part id="P1"><part-name>Piano</part-name></score-part>',
            '<part id="P1"><measure number="1">'
            '<attributes><divisions>6</divisions><time><beats>9</beats><beat-type>8</beat-type></time></attributes>'
            + "".join(_tm_note("E", 5, 2, "1", "1") for _ in range(3))
            + "".join(_note_xml("G", 5, 3, "eighth", "1", "1") for _ in range(7))
            + "</measure></part>",
        )
        out_genuine = sanitize_musicxml(xml_genuine)
        self.assertEqual(len(ET.fromstring(out_genuine).findall(".//time-modification")), 3)


if __name__ == "__main__":
    unittest.main()
