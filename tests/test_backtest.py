"""Tests for symbolic MIDI decoding, backtest engine, golden snapshots, and OMR metrics."""

from __future__ import annotations

import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from fractions import Fraction
from pathlib import Path

from sheet2midi.cli import main as cli_main
from sheet2midi.ingest.musicxml import load_musicxml
from sheet2midi.midi.smf import decode_midi_notes, parse_midi, write_midi
from sheet2midi.realize.performance import realize_score
from sheet2midi.schema import Measure, NoteEvent, Part, Pitch, ScoreIR, TimeSignature
from sheet2midi.verify.backtest import (
    backtest_score,
    compare_omr_to_ground_truth,
    verify_golden_snapshot,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TRUMPET_FIXTURE = REPO_ROOT / "examples" / "solo_trumpet_expressive.json"
PIANO_FIXTURE = REPO_ROOT / "examples" / "piano_polyphonic.musicxml"
GOLDEN_PATH = REPO_ROOT / "benchmarks" / "golden_fixtures.json"


class TestBacktest(unittest.TestCase):
    def test_decode_midi_notes_matches_realized(self) -> None:
        score = ScoreIR(
            title="Decode Check",
            parts=[
                Part(
                    id="P1",
                    name="Piano",
                    instrument="piano",
                    measures=[
                        Measure(
                            number=1,
                            time_signature=TimeSignature(4, 4),
                            events=[
                                NoteEvent("n1", "1", 1, Fraction(0), Fraction(2), [Pitch.from_name("C4"), Pitch.from_name("E4")]),
                                NoteEvent("n2", "1", 1, Fraction(2), Fraction(2), [Pitch.from_name("G4")]),
                            ],
                        )
                    ],
                )
            ],
        )
        perf = realize_score(score, ppq=960, default_bpm=100.0)
        decoded = decode_midi_notes(write_midi(perf))
        self.assertEqual(len(decoded), 3)
        self.assertEqual([n["pitch"] for n in decoded], [60, 64, 67])
        self.assertEqual([n["tick_on"] for n in decoded], [0, 0, 1920])
        self.assertTrue(all(n["tick_off"] > n["tick_on"] for n in decoded))

    def test_backtest_score_passes_built_in_examples(self) -> None:
        trumpet = ScoreIR.load_json(TRUMPET_FIXTURE)
        res_t = backtest_score(trumpet, name="trumpet", check_roundtrip=True)
        self.assertTrue(res_t.ok, res_t.errors + res_t.midi_issues)
        self.assertEqual(res_t.roundtrip_pitch_match, 1.0)
        self.assertLess(res_t.duration_err_ms, 25.0)
        self.assertEqual(res_t.midi_issues, [])

        piano = load_musicxml(PIANO_FIXTURE)
        res_p = backtest_score(piano, name="piano", check_roundtrip=True)
        self.assertTrue(res_p.ok, res_p.errors + res_p.midi_issues)
        self.assertEqual(res_p.roundtrip_pitch_match, 1.0)
        self.assertLess(res_p.duration_err_ms, 25.0)
        self.assertEqual(res_p.midi_issues, [])

    def test_golden_snapshot_passes_and_detects_mutation(self) -> None:
        res = verify_golden_snapshot(GOLDEN_PATH, REPO_ROOT)
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["passed"], 2)

        with tempfile.TemporaryDirectory() as tmp:
            mutated_path = Path(tmp) / "mutated.json"
            snap = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
            snap["entries"][0]["total_notes"] += 1
            snap["entries"][0]["sha256"] = "0" * 64
            mutated_path.write_text(json.dumps(snap), encoding="utf-8")
            bad_res = verify_golden_snapshot(mutated_path, REPO_ROOT)
            self.assertFalse(bad_res["ok"])
            self.assertEqual(bad_res["failed"], 1)

    def test_compare_omr_to_ground_truth(self) -> None:
        truth = ScoreIR(
            title="Truth",
            parts=[
                Part(
                    id="P1",
                    name="Trumpet",
                    instrument="trumpet_c",
                    measures=[
                        Measure(
                            number=1,
                            time_signature=TimeSignature(4, 4),
                            events=[
                                NoteEvent("a", "1", 1, Fraction(0), Fraction(2), [Pitch.from_name("C4")]),
                                NoteEvent("b", "1", 1, Fraction(2), Fraction(2), [Pitch.from_name("D4")]),
                            ],
                        )
                    ],
                )
            ],
        )
        same = compare_omr_to_ground_truth(copy.deepcopy(truth), truth, name="identical")
        self.assertEqual(same["pitch_similarity"], 1.0)
        self.assertTrue(same["key_match"])
        self.assertFalse(same["validator_flagged"])

        # Put short bar as interior bar 2 so validator flags it
        omr_bad = copy.deepcopy(truth)
        omr_bad.parts[0].measures.append(
            Measure(
                number=2,
                events=[NoteEvent("c", "1", 1, Fraction(0), Fraction(2), [Pitch.from_name("E4")])],
            )
        )
        omr_bad.parts[0].measures.append(
            Measure(
                number=3,
                events=[NoteEvent("d", "1", 1, Fraction(0), Fraction(4), [Pitch.from_name("F4")])],
            )
        )
        diff = compare_omr_to_ground_truth(omr_bad, truth, name="altered")
        self.assertLess(diff["pitch_similarity"], 1.0)
        self.assertTrue(diff["validator_flagged"])

    def test_trailing_rest_preserves_full_barline_duration(self) -> None:
        score = ScoreIR(
            title="Trailing Rest",
            parts=[
                Part(
                    id="P1",
                    name="Trumpet",
                    instrument="trumpet_c",
                    measures=[
                        Measure(
                            number=1,
                            time_signature=TimeSignature(4, 4),
                            events=[
                                NoteEvent("n1", "1", 1, Fraction(0), Fraction(1), [Pitch.from_name("C4")]),
                                NoteEvent("r1", "1", 1, Fraction(1), Fraction(3), []),
                            ],
                        )
                    ],
                )
            ],
        )
        perf = realize_score(score, ppq=960, default_bpm=100.0)
        info = parse_midi(write_midi(perf))
        self.assertEqual(info["total_ticks"], perf.total_ticks)
        res = backtest_score(score, name="trailing_rest", check_roundtrip=False)
        self.assertTrue(res.ok, res.errors + res.midi_issues)
        self.assertLess(res.duration_err_ms, 5.0)

    def test_cli_backtest_golden_json(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["backtest", "--golden", str(GOLDEN_PATH), "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["ok"])
        self.assertEqual(data["golden"]["passed"], 2)


if __name__ == "__main__":
    unittest.main()
