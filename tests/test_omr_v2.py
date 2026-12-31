"""Unit tests for OMR v2 upgrades: MEI tuplets/beams, visual diff, patch replacement, validator, and Gemini Vision."""

from __future__ import annotations

import json
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree as ET

from sheet2midi.cli import main as cli_main
from sheet2midi.ingest.omr import apply_vision_patch
from sheet2midi.ingest.vision_repair import (
    DEFAULT_GEMINI_VISION_MODEL,
    infer_system_measure_ranges,
    repair_score_with_vision,
    request_gemini_vision_patch,
)
from sheet2midi.schema import (
    DynamicMark,
    HairpinSpan,
    KeySignature,
    Measure,
    NoteEvent,
    Part,
    Pitch,
    ScoreIR,
    SlurSpan,
    TimeSignature,
)
from sheet2midi.verify.audit_render import (
    build_visual_diff_strip,
    export_mei,
    score_strip_density_mismatch,
)
from sheet2midi.verify.validator import flagged_measures_from_report, validate_score


def _make_triplet_score() -> ScoreIR:
    events = [
        # Beat 1: dotted 16th + 32nd + 16th triplet
        NoteEvent("e1", "1", 1, Fraction(0), Fraction(3, 8), [Pitch.from_name("C#4")]),
        NoteEvent("e2", "1", 1, Fraction(3, 8), Fraction(1, 8), [Pitch.from_name("E#4")]),
        NoteEvent("e3", "1", 1, Fraction(1, 2), Fraction(1, 6), [Pitch.from_name("A4")]),
        NoteEvent("e4", "1", 1, Fraction(2, 3), Fraction(1, 6), [Pitch.from_name("E#4")]),
        NoteEvent("e5", "1", 1, Fraction(5, 6), Fraction(1, 6), [Pitch.from_name("A4")]),
        # Beat 2: sextuplet (6 x 1/6)
        NoteEvent("e6", "1", 1, Fraction(1), Fraction(1, 6), [Pitch.from_name("C#5")]),
        NoteEvent("e7", "1", 1, Fraction(7, 6), Fraction(1, 6), [Pitch.from_name("A4")]),
        NoteEvent("e8", "1", 1, Fraction(4, 3), Fraction(1, 6), [Pitch.from_name("C#5")]),
        NoteEvent("e9", "1", 1, Fraction(3, 2), Fraction(1, 6), [Pitch.from_name("E#5")]),
        NoteEvent("e10", "1", 1, Fraction(5, 3), Fraction(1, 6), [Pitch.from_name("C#5")]),
        NoteEvent("e11", "1", 1, Fraction(11, 6), Fraction(1, 6), [Pitch.from_name("E#5")]),
        # Beats 3 & 4: quarter notes
        NoteEvent("e12", "1", 1, Fraction(2), Fraction(1), [Pitch.from_name("F#5")]),
        NoteEvent("e13", "1", 1, Fraction(3), Fraction(1), [Pitch.from_name("D5")]),
    ]
    return ScoreIR(
        title="Triplet Test",
        parts=[
            Part(
                id="P1",
                name="Bb Trumpet",
                instrument="trumpet_bb",
                measures=[
                    Measure(
                        number=58,
                        time_signature=TimeSignature(4, 4),
                        key_signature=KeySignature(-2, "minor"),
                        events=events,
                    ),
                    Measure(
                        number=59,
                        events=[
                            NoteEvent("f1", "1", 1, Fraction(0), Fraction(4), [Pitch.from_name("G4")]),
                        ],
                    ),
                ],
                slurs=[SlurSpan("e3", "e4", "1", 1)],
                dynamics=[DynamicMark(58, Fraction(0), "p", 1)],
                hairpins=[HairpinSpan(58, Fraction(0), 58, Fraction(4), "cresc", 1)],
            )
        ],
    )


class TestOMRv2(unittest.TestCase):
    def test_export_mei_mixed_beams_tuplets_hairpins_and_range(self) -> None:
        score = _make_triplet_score()
        with tempfile.TemporaryDirectory() as tmp:
            mei_path = export_mei(score, Path(tmp) / "m58.mei", measure_range=(58, 58))
            text = mei_path.read_text(encoding="utf-8")
            root = ET.fromstring(text)
            self.assertTrue(root.tag.endswith("mei"))
            self.assertIn("<beam", text)
            self.assertIn('num="3"', text)
            self.assertIn('num="6"', text)
            self.assertIn('<hairpin', text)
            self.assertIn('form="cres"', text)
            self.assertIn('n="58"', text)
            self.assertNotIn('n="59"', text)

    def test_visual_diff_strip_and_density_mismatch(self) -> None:
        try:
            from PIL import Image, ImageDraw
        except ImportError:
            self.skipTest("Pillow not installed")

        with tempfile.TemporaryDirectory() as tmp:
            orig = Path(tmp) / "orig.png"
            draft = Path(tmp) / "draft.png"
            out = Path(tmp) / "diff.png"
            im = Image.new("RGB", (600, 140), (255, 255, 255))
            dr = ImageDraw.Draw(im)
            for y in (40, 52, 64, 76, 88):
                dr.line([(10, y), (590, y)], fill=(0, 0, 0), width=1)
            for i in range(18):
                x = 40 + i * 28
                dr.rectangle([(x, 42), (x + 8, 86)], fill=(0, 0, 0))
            im.save(orig)
            im.resize((480, 120)).save(draft)

            diff_path = build_visual_diff_strip(orig, draft, out, label="mm. 61-62")
            self.assertTrue(diff_path.exists())
            diff_im = Image.open(diff_path)
            self.assertGreater(diff_im.height, im.height * 2)

            bad = score_strip_density_mismatch(orig, draft_note_count=10, measure_count=1)
            good = score_strip_density_mismatch(orig, draft_note_count=18, measure_count=1)
            self.assertTrue(bad["flagged"])
            self.assertFalse(good["flagged"])

    def test_apply_vision_patch_replaces_stale_markings(self) -> None:
        score = _make_triplet_score()
        patch = {
            "parts": [
                {
                    "id": "P1",
                    "replace_slurs": True,
                    "replace_dynamics": True,
                    "replace_hairpins": True,
                    "measures": [
                        {
                            "number": 58,
                            "events": [
                                {"id": "n1", "voice": "1", "staff": 1, "onset": 0, "duration": 2, "pitches": [{"midi": 67, "step": "G", "octave": 4}]},
                                {"id": "n2", "voice": "1", "staff": 1, "onset": 2, "duration": 2, "pitches": [{"midi": 69, "step": "A", "octave": 4}]},
                            ],
                        }
                    ],
                    "slurs": [{"start_event_id": "n1", "end_event_id": "n2", "voice": "1", "staff": 1}],
                    "dynamics": [{"measure": 58, "onset": 0, "mark": "f", "staff": 1}],
                    "hairpins": [{"start_measure": 58, "start_onset": 0, "end_measure": 58, "end_onset": 4, "kind": "dim", "staff": 1}],
                }
            ]
        }
        apply_vision_patch(score, patch)
        p = score.parts[0]
        self.assertEqual(len(p.slurs), 1)
        self.assertEqual(p.slurs[0].start_event_id, "n1")
        self.assertEqual(len(p.dynamics), 1)
        self.assertEqual(p.dynamics[0].mark, "f")
        self.assertEqual(len(p.hairpins), 1)
        self.assertEqual(p.hairpins[0].kind, "dim")

    def test_validator_new_omr_heuristics(self) -> None:
        score = ScoreIR(
            title="OMR Heuristics",
            parts=[
                Part(
                    id="P1",
                    name="Bb Trumpet",
                    instrument="trumpet_bb",
                    measures=[
                        Measure(
                            number=1,
                            time_signature=TimeSignature(4, 4),
                            events=[
                                NoteEvent("o1", "1", 1, Fraction(0), Fraction(1), [Pitch.from_name("C5")]),
                                NoteEvent("o2", "1", 1, Fraction(1), Fraction(1), [Pitch.from_name("C4")]),
                                NoteEvent("o3", "1", 1, Fraction(2), Fraction(1), [Pitch.from_name("C5")]),
                                NoteEvent("o4", "1", 1, Fraction(3), Fraction(1), [Pitch.from_name("D5")], tie_start=True, breath_after=True),
                            ],
                        ),
                        Measure(
                            number=2,
                            events=[
                                *[
                                    NoteEvent(f"f{i}", "1", 1, Fraction(i, 4), Fraction(1, 4), [Pitch.from_name("G4")])
                                    for i in range(11)
                                ],
                                NoteEvent("f11", "1", 1, Fraction(11, 4), Fraction(1, 2), [Pitch.from_name("F#5")]),
                                NoteEvent("f12", "1", 1, Fraction(13, 4), Fraction(3, 4), [Pitch.from_name("D5")]),
                            ],
                        ),
                    ],
                    dynamics=[DynamicMark(2, Fraction(5, 2), "p", 1)],
                )
            ],
        )
        rep = validate_score(score)
        self.assertTrue(rep.ok)
        codes = {i.code for i in rep.warnings}
        self.assertIn("OCTAVE_OUTLIER", codes)
        self.assertIn("BREATH_MID_TIE", codes)
        self.assertIn("SUSPICIOUS_ASYMMETRIC_BAR_END", codes)
        self.assertIn("SUSPICIOUS_OFFBEAT_DYNAMIC", codes)
        self.assertEqual(flagged_measures_from_report(rep), {1, 2})

    def test_gemini_vision_repair_audits_warnings_even_when_ok(self) -> None:
        score = _make_triplet_score()
        score.parts[0].measures[0].events[3].pitches = [Pitch.from_name("E#5")]  # isolate octave outlier
        calls: list[dict] = []

        def fake_transport(url, headers, payload, timeout):
            calls.append({"url": url, "payload": payload})
            patch = {
                "parts": [
                    {
                        "id": "P1",
                        "event_updates": [
                            {"id": "e4", "pitches": [{"midi": 65, "step": "E", "alter": 1, "octave": 4}]}
                        ],
                    }
                ]
            }
            return {"candidates": [{"content": {"parts": [{"text": json.dumps(patch)}]}}]}

        with tempfile.TemporaryDirectory() as tmp:
            img = Path(tmp) / "strip.png"
            img.write_bytes(b"\x89PNG\r\n\x1a\n")
            repaired, summary = repair_score_with_vision(
                score,
                [img],
                provider="gemini",
                api_key="g-test",
                measure_ranges=[(58, 58)],
                visual_diff_images=[img],
                audit_warnings=True,
                max_passes=1,
                transport=fake_transport,
            )

        self.assertEqual(summary["provider"], "gemini")
        self.assertEqual(summary["model"], DEFAULT_GEMINI_VISION_MODEL)
        self.assertTrue(summary["stacked_diff"])
        self.assertEqual(len(calls), 1)
        self.assertIn("TOP PANEL", calls[0]["payload"]["contents"][0]["parts"][0]["text"])
        self.assertEqual(repaired.parts[0].measures[0].events[3].pitches[0].octave, 4)

    def test_infer_ranges_and_doctor_reports_gemini(self) -> None:
        score = _make_triplet_score()
        self.assertEqual(infer_system_measure_ranges(score, 2), [(58, 58), (59, 59)])
        import io
        from contextlib import redirect_stdout
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["doctor", "--json"])
        self.assertEqual(rc, 0)
        doc = json.loads(buf.getvalue())
        self.assertIn("gemini_api_key_set", doc)
        self.assertIn("gemini", doc["vision_providers"])

    def test_pitch_from_dict_ignores_inconsistent_midi(self) -> None:
        p = Pitch.from_dict({"step": "F", "alter": 1, "octave": 4, "midi": 65})
        self.assertEqual(p.midi, 66)
        p_fallback = Pitch.from_dict({"midi": 60})
        self.assertEqual(p_fallback.midi, 60)

    def test_homr_backend_stages_copy_without_polluting_source_dir(self) -> None:
        from unittest import mock
        from sheet2midi.ingest.omr import HomrBackend

        with tempfile.TemporaryDirectory() as tmp:
            src_dir = Path(tmp) / "src"
            out_dir = Path(tmp) / "out"
            src_dir.mkdir()
            img = src_dir / "page.png"
            img.write_bytes(b"\x89PNG\r\n\x1a\n")

            seen_paths: list[Path] = []

            def fake_run(cmd, cwd=None, check=True):
                staged = Path(cmd[1])
                seen_paths.append(staged)
                staged.with_suffix(".musicxml").write_text("<score-partwise/>", encoding="utf-8")
                staged.with_name(f"{staged.stem}_teaser.png").write_bytes(b"teaser")
                return mock.Mock(returncode=0)

            backend = HomrBackend()
            with mock.patch.object(HomrBackend, "_exe", return_value="/mock/homr"), mock.patch(
                "sheet2midi.ingest.omr.subprocess.run", side_effect=fake_run
            ):
                results = backend.recognize_pages([img], out_dir)

            self.assertEqual(len(results), 1)
            self.assertTrue(results[0].exists())
            self.assertEqual([p.name for p in src_dir.iterdir()], ["page.png"])
            self.assertEqual(seen_paths[0].parent, out_dir / "_homr_work")

    def test_mistral_visual_diff_prompt_and_rollback(self) -> None:
        score = _make_triplet_score()
        calls: list[dict] = []

        def bad_transport(url, headers, payload, timeout):
            calls.append(payload)
            # Replace measure 58 with overflowing beat sum (6 beats in 4/4) to trigger BEAT_SUM error
            bad_patch = {
                "parts": [
                    {
                        "id": "P1",
                        "measures": [
                            {
                                "number": 58,
                                "events": [
                                    {"id": "x1", "voice": "1", "staff": 1, "onset": 0, "duration": 6, "pitches": [{"step": "C", "octave": 4}]}
                                ],
                            }
                        ],
                    }
                ]
            }
            return {"choices": [{"message": {"content": json.dumps(bad_patch)}}]}

        with tempfile.TemporaryDirectory() as tmp:
            img = Path(tmp) / "diff.png"
            img.write_bytes(b"\x89PNG\r\n\x1a\n")
            repaired, summary = repair_score_with_vision(
                score,
                [img],
                provider="mistral",
                api_key="m-test",
                measure_ranges=[(58, 58)],
                visual_diff_images=[img],
                audit_warnings=False,
                max_passes=1,
                transport=bad_transport,
            )

        self.assertEqual(summary["provider"], "mistral")
        self.assertTrue(summary["rolled_back"])
        self.assertEqual(summary["after_errors"], 0)
        self.assertEqual(len(calls), 1)
        user_text = calls[0]["messages"][1]["content"][0]["text"]
        self.assertIn("TOP PANEL", user_text)
        self.assertEqual(len(repaired.parts[0].measures[0].events), 13)


if __name__ == "__main__":
    unittest.main()
