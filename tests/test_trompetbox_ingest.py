"""Tests for TrompetBox Clarke, Charlier, and Arban DSL importers."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from sheet2midi.ingest.trompetbox import import_arban_dsl, import_charlier_js, import_clarke_json
from sheet2midi.verify.validator import validate_score

REAL_CLARKE_JSON = Path("/Volumes/Crucial X9/Development/New Projects/TrompetBox/assets/clarke/exercises.json")
REAL_CHARLIER_2 = Path("/Volumes/Crucial X9/Development/New Projects/TrompetBox/assets/charlier-study2.js")
REAL_CHARLIER_BUNDLE = Path("/Volumes/Crucial X9/Development/New Projects/TrompetBox/assets/charlier-studies-8-22.js")


class TestTrompetBoxIngest(unittest.TestCase):
    def test_import_clarke_synthetic(self) -> None:
        fixture = {
            "1": {
                "meter": [3, 4],
                "beatQuarter": 1,
                "fifths": 0,
                "bars": [[3, False], [3, True]],
                "systemBars": [2],
                "written": [
                    [60, 0.0, 1.0, 1, 28, 0],
                    [62, 1.0, 1.0, 1, 29, 0],
                    [64, 2.0, 1.0, 1, 30, 0],
                    [65, 3.0, 1.0, 2, 31, 0],
                    [64, 4.0, 1.0, 2, 30, 0],
                    [60, 5.0, 1.0, 2, 28, 0],
                ],
                "articulations": {"0": {"kind": "accent"}},
            }
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "exercises.json"
            p.write_text(json.dumps(fixture), encoding="utf-8")
            score = import_clarke_json(p, 1)
            self.assertEqual(score.parts[0].instrument, "trumpet_bb")
            self.assertEqual(score.parts[0].transpose_semitones, -2)
            self.assertTrue(score.parts[0].measures[1].repeat_end)
            self.assertIn("accent", score.parts[0].measures[0].events[0].articulations)
            report = validate_score(score)
            self.assertTrue(report.ok, f"Unexpected errors: {report.errors}")

    def test_import_charlier_synthetic(self) -> None:
        js = (
            'const CHARLIER_STUDY_99_DATA = {'
            '"systemBars":[2],"bars":['
            '[{"m":60,"s":28,"a":0,"d":1.0,"art":"staccato"},{"m":62,"s":29,"a":0,"d":1.0},{"m":64,"s":30,"a":0,"d":2.0,"tie":1}],'
            '[{"m":64,"s":30,"a":0,"d":2.0},{"r":1,"d":2.0}]'
            '],'
            '"barSlurs":[[[1,1],[1,2]]],'
            '"barDynamics":[[1,0,"mf"],[2,0,"p"]],'
            '"barExpressions":[[1,0,"dolce",false]]'
            '};'
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "charlier-study99.js"
            p.write_text(js, encoding="utf-8")
            score = import_charlier_js(p)
            part = score.parts[0]
            self.assertEqual(len(part.measures), 2)
            self.assertEqual(len(part.slurs), 1)
            self.assertEqual(len(part.dynamics), 2)
            self.assertEqual(len(part.expressions), 1)
            self.assertTrue(part.measures[0].events[2].tie_start)
            self.assertTrue(part.measures[1].events[0].tie_stop)
            report = validate_score(score)
            self.assertTrue(report.ok, f"Unexpected errors: {report.errors}")

    def test_import_arban_dsl(self) -> None:
        score = import_arban_dsl(
            staves=["1111/C4> D4. E4- F4~ | 22/F4 R"],
            fifths=0,
            options={
                "meter": [4, 4],
                "unit": 1,
                "tempo": "Allegro",
                "slurs": [[1, 2]],
                "dynamics": {"0": "f"},
                "hairpins": [[0, 3, "dim"]],
                "ornaments": {"4": "fermata"},
                "graces": {"1": ["D#4"]},
                "breaths": [3],
            },
            title="Arban Test",
        )
        part = score.parts[0]
        self.assertEqual(len(part.measures), 2)
        self.assertIn("accent", part.measures[0].events[0].articulations)
        self.assertIn("staccato", part.measures[0].events[1].articulations)
        self.assertEqual(len(part.measures[0].events[1].graces), 1)
        self.assertTrue(part.measures[0].events[3].tie_start)
        self.assertTrue(part.measures[1].events[0].tie_stop)
        self.assertIn("fermata", part.measures[1].events[0].ornaments)
        report = validate_score(score)
        self.assertTrue(report.ok, f"Unexpected errors: {report.errors}")

    @unittest.skipUnless(REAL_CLARKE_JSON.exists(), "Real Clarke exercises.json not accessible")
    def test_real_clarke_117(self) -> None:
        score = import_clarke_json(REAL_CLARKE_JSON, 117)
        self.assertEqual(len(score.parts[0].measures), 25)
        report = validate_score(score)
        self.assertTrue(report.ok, f"Clarke 117 validation errors: {report.errors}")

    @unittest.skipUnless(REAL_CHARLIER_2.exists(), "Real charlier-study2.js not accessible")
    def test_real_charlier_study_2(self) -> None:
        score = import_charlier_js(REAL_CHARLIER_2)
        part = score.parts[0]
        self.assertGreater(len(part.measures), 60)
        self.assertGreater(len(part.slurs), 40)
        self.assertGreater(len(part.dynamics), 5)
        self.assertGreater(len(part.expressions), 5)
        report = validate_score(score)
        self.assertTrue(report.ok, f"Charlier 2 validation errors: {report.errors}")

    @unittest.skipUnless(REAL_CHARLIER_BUNDLE.exists(), "Real charlier-studies-8-22.js not accessible")
    def test_real_charlier_bundle_study_8(self) -> None:
        score = import_charlier_js(REAL_CHARLIER_BUNDLE, study_key="8")
        # Study 8 has 1 pickup bar + 60 full measures = 61 measures total
        self.assertEqual(len(score.parts[0].measures), 61)
        report = validate_score(score)
        # Validator catches 3 genuine source beat sum discrepancies in TrompetBox Study 8
        beat_sum_locs = {i.location for i in report.errors if i.code == "BEAT_SUM"}
        self.assertEqual(beat_sum_locs, {"P1:m26", "P1:m27", "P1:m42"})


if __name__ == "__main__":
    unittest.main()
