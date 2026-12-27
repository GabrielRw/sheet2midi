"""End to end tests for realization, ornaments, dynamics, tempo curves, and SMF Type 1 MIDI."""

from __future__ import annotations

import unittest
from fractions import Fraction
from pathlib import Path

from sheet2midi.ingest.musicxml import load_musicxml
from sheet2midi.midi.smf import parse_midi, write_midi
from sheet2midi.realize.ornaments import diatonic_upper_neighbor, expand_trill, expand_turn
from sheet2midi.realize.performance import realize_score
from sheet2midi.schema import (
    Measure,
    NoteEvent,
    Part,
    Pitch,
    ScoreIR,
    TempoMark,
    TimeSignature,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TRUMPET_FIXTURE = REPO_ROOT / "examples" / "solo_trumpet_expressive.json"
PIANO_FIXTURE = REPO_ROOT / "examples" / "piano_polyphonic.musicxml"


class TestRealizeAndMidi(unittest.TestCase):
    def test_expressive_trumpet_roundtrip(self) -> None:
        score = ScoreIR.load_json(TRUMPET_FIXTURE)
        perf = realize_score(score, ppq=960)
        midi_bytes = write_midi(perf)
        info = parse_midi(midi_bytes)

        # Structural SMF invariants
        self.assertEqual(info["format"], 1)
        self.assertEqual(info["track_count"], 2)
        self.assertEqual(info["ppq"], 960)
        self.assertEqual(info["unclosed_notes"], 0)
        self.assertEqual(info["negative_deltas"], 0)

        # Tempo map reflects Allegretto + rit. ramp + a tempo + fermata
        self.assertGreater(info["tempo_change_count"], 6)
        self.assertGreaterEqual(len(info["markers"]), 2)
        self.assertEqual(info["time_signatures"][0]["numerator"], 4)
        self.assertEqual(info["time_signatures"][0]["denominator"], 4)
        self.assertEqual(info["key_signatures"][0]["fifths"], -1)
        self.assertTrue(any(ks["fifths"] == 1 for ks in info["key_signatures"]))

        tr = info["tracks"][1]
        self.assertEqual(tr["programs"], [56])  # GM Trumpet
        # Written lowest F4(65) -> concert Eb4(63); highest G5(79) -> concert F5(77)
        self.assertEqual(tr["pitch_min"], 63)
        self.assertLessEqual(tr["pitch_max"], 80)

        # Expressive dynamics: wide velocity spread & dense CC11/CC1/CC68
        self.assertGreater(tr["velocity_max"] - tr["velocity_min"], 25)
        self.assertGreater(tr["cc_counts"].get("11", 0), 10)
        self.assertGreater(tr["cc_counts"].get("1", 0), 10)
        self.assertGreaterEqual(tr["cc_counts"].get("68", 0), 2)

        # Repeat unrolling + trill + turn + grace notes inflate note count far above 13 written notes
        self.assertGreater(tr["note_count"], 40)

    def test_piano_polyphony_pedal_and_transposition(self) -> None:
        score = load_musicxml(PIANO_FIXTURE)
        perf = realize_score(score, ppq=960)
        info = parse_midi(write_midi(perf))

        self.assertEqual(info["format"], 1)
        self.assertEqual(info["unclosed_notes"], 0)
        tr = info["tracks"][1]
        self.assertEqual(tr["programs"], [0])
        # Piano stays at concert pitch (C3=48 .. G5=79)
        self.assertEqual(tr["pitch_min"], 48)
        self.assertEqual(tr["pitch_max"], 79)
        # Sustain pedal CC64 present across both repeated passes
        self.assertGreaterEqual(tr["cc_counts"].get("64", 0), 4)

    def test_articulation_gate_difference(self) -> None:
        score = ScoreIR(
            title="Gate Test",
            tempo_marks=[TempoMark(measure=1, onset=Fraction(0), bpm=120.0)],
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
                                NoteEvent("s1", "1", 1, Fraction(0), Fraction(1), [Pitch.from_name("C4")], articulations=["staccato"]),
                                NoteEvent("t1", "1", 1, Fraction(1), Fraction(1), [Pitch.from_name("D4")], articulations=["tenuto"]),
                            ],
                        )
                    ],
                )
            ],
        )
        perf = realize_score(score, ppq=960)
        notes = sorted(perf.tracks[0].notes, key=lambda n: n.tick_on)
        stac_len = notes[0].tick_off - notes[0].tick_on
        ten_len = notes[1].tick_off - notes[1].tick_on
        self.assertLess(stac_len, ten_len * 0.65)

    def test_ornament_helpers_respect_key_signature(self) -> None:
        # In F major (1 flat), upper neighbor of A4 (69) is Bb4 (70), not B4 (71)
        self.assertEqual(diatonic_upper_neighbor(69, fifths=-1), 70)
        # In G major (1 sharp), upper neighbor of E5 (76) is F#5 (78), not F5 (77)
        self.assertEqual(diatonic_upper_neighbor(76, fifths=1), 78)

        trill = expand_trill(69, Fraction(0), Fraction(2), fifths=-1, bpm=90.0)
        self.assertGreaterEqual(len(trill), 4)
        self.assertEqual({p for p, _, _ in trill}, {69, 70})

        turn = expand_turn(69, Fraction(0), Fraction(2), fifths=-1)
        self.assertEqual([p for p, _, _ in turn], [70, 69, 67, 69])

    def test_da_capo_increases_duration(self) -> None:
        score = ScoreIR(
            title="DC Test",
            tempo_marks=[TempoMark(measure=1, onset=Fraction(0), bpm=120.0)],
            parts=[
                Part(
                    id="P1",
                    name="Flute",
                    instrument="flute",
                    measures=[
                        Measure(1, [NoteEvent("a", "1", 1, Fraction(0), Fraction(4), [Pitch.from_name("C5")])], time_signature=TimeSignature(4, 4), navigation=["fine"]),
                        Measure(2, [NoteEvent("b", "1", 1, Fraction(0), Fraction(4), [Pitch.from_name("D5")])], navigation=["da_capo"]),
                    ],
                )
            ],
        )
        perf = realize_score(score, ppq=960)
        # Unrolled measures: m1, m2, m1 -> 12 quarters at 120 BPM = 6.0s
        self.assertAlmostEqual(perf.duration_seconds, 6.0, places=2)


if __name__ == "__main__":
    unittest.main()
