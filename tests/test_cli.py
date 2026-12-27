"""Tests for the unified sheet2midi CLI."""

from __future__ import annotations

import json
import tempfile
import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from sheet2midi.cli import main

REPO_ROOT = Path(__file__).resolve().parents[1]
TRUMPET_FIXTURE = REPO_ROOT / "examples" / "solo_trumpet_expressive.json"
PIANO_FIXTURE = REPO_ROOT / "examples" / "piano_polyphonic.musicxml"


class TestCLI(unittest.TestCase):
    def test_validate_convert_inspect_and_patch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_mid = tmp_path / "trumpet.mid"
            piano_mid = tmp_path / "piano.mid"
            patched_ir = tmp_path / "patched.json"
            patch_file = tmp_path / "patch.json"

            # validate JSON fixture
            buf = StringIO()
            with patch("sys.stdout", buf):
                rc = main(["validate", str(TRUMPET_FIXTURE), "--json"])
            self.assertEqual(rc, 0)
            rep = json.loads(buf.getvalue())
            self.assertTrue(rep["ok"])

            # convert strict to MIDI
            buf = StringIO()
            with patch("sys.stdout", buf):
                rc = main(["convert", str(TRUMPET_FIXTURE), "-o", str(out_mid), "--strict"])
            self.assertEqual(rc, 0)
            self.assertTrue(out_mid.exists())

            # inspect MIDI JSON
            buf = StringIO()
            with patch("sys.stdout", buf):
                rc = main(["inspect", str(out_mid), "--json"])
            self.assertEqual(rc, 0)
            info = json.loads(buf.getvalue())
            self.assertEqual(info["format"], 1)
            self.assertEqual(info["unclosed_notes"], 0)

            # convert MusicXML
            buf = StringIO()
            with patch("sys.stdout", buf):
                rc = main(["convert", str(PIANO_FIXTURE), "-o", str(piano_mid), "--strict", "--humanize", "0.25"])
            self.assertEqual(rc, 0)
            self.assertTrue(piano_mid.exists())

            # patch ScoreIR
            patch_file.write_text(
                json.dumps(
                    {
                        "title": "Patched Trumpet Study",
                        "parts": [
                            {
                                "id": "P1",
                                "dynamics": [{"measure": 4, "onset": 2, "mark": "fff"}],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            buf = StringIO()
            with patch("sys.stdout", buf):
                rc = main(["patch", str(TRUMPET_FIXTURE), "--patch", str(patch_file), "-o", str(patched_ir)])
            self.assertEqual(rc, 0)
            patched = json.loads(patched_ir.read_text(encoding="utf-8"))
            self.assertEqual(patched["title"], "Patched Trumpet Study")
            self.assertTrue(any(d["mark"] == "fff" for d in patched["parts"][0]["dynamics"]))


if __name__ == "__main__":
    unittest.main()
