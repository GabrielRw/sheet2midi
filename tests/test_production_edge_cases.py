"""Production edge case tests covering chord ties, dynamics, tempo, repeats, MIDI, CLI, and speed."""

from __future__ import annotations

import io
import json
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from fractions import Fraction
from pathlib import Path

from sheet2midi.cli import main as cli_main
from sheet2midi.ingest.musicxml import load_musicxml
from sheet2midi.ingest.trompetbox import import_charlier_js
from sheet2midi.midi.smf import inspect_midi, parse_midi, verify_midi, write_midi
from sheet2midi.realize.dynamics import DynamicCurvePlanner, level_to_velocity
from sheet2midi.realize.performance import realize_score
from sheet2midi.realize.tempo import TempoMap
from sheet2midi.realize.timeline import build_play_notes, unroll_part_measures
from sheet2midi.schema import (
    DynamicMark,
    KeySignature,
    Measure,
    NoteEvent,
    Part,
    Pitch,
    ScoreIR,
    SlurSpan,
    TempoMark,
    TimeSignature,
)
from sheet2midi.verify.audit_render import export_musicxml
from sheet2midi.verify.validator import validate_score

TROMPETBOX_CHARLIER_2 = Path(
    "/Volumes/Crucial X9/Development/New Projects/TrompetBox/assets/charlier-study2.js"
)


def _simple_quarter_note(ev_id: str, onset: int, name: str, staff: int = 1, voice: str = "1") -> NoteEvent:
    return NoteEvent(
        id=ev_id,
        voice=voice,
        staff=staff,
        onset=Fraction(onset),
        duration=Fraction(1),
        pitches=[Pitch.from_name(name)],
    )


class TestProductionEdgeCases(unittest.TestCase):
    def test_musicxml_partial_chord_ties(self) -> None:
        xml = """<?xml version="1.0" encoding="UTF-8"?>
        <score-partwise version="3.1">
          <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
          <part id="P1">
            <measure number="1">
              <attributes>
                <divisions>1</divisions>
                <time><beats>4</beats><beat-type>4</beat-type></time>
              </attributes>
              <note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><staff>1</staff></note>
              <note><chord/><pitch><step>G</step><octave>4</octave></pitch><duration>2</duration><tie type="start"/><voice>1</voice><staff>1</staff>
                <notations><tied type="start"/></notations>
              </note>
              <note><pitch><step>D</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><staff>1</staff></note>
              <note><chord/><pitch><step>G</step><octave>4</octave></pitch><duration>2</duration><tie type="stop"/><voice>1</voice><staff>1</staff>
                <notations><tied type="stop"/></notations>
              </note>
            </measure>
          </part>
        </score-partwise>
        """
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "partial_tie.musicxml"
            p.write_text(xml, encoding="utf-8")
            score = load_musicxml(p)
            report = validate_score(score)
            self.assertTrue(report.ok, report.errors)
            self.assertEqual(len(report.warnings), 0, report.warnings)

            ev1, ev2 = score.parts[0].measures[0].events
            self.assertFalse(ev1.tie_start)
            self.assertFalse(ev1.pitches[0].tie_start)
            self.assertTrue(ev1.pitches[1].tie_start)
            self.assertFalse(ev2.tie_stop)
            self.assertFalse(ev2.pitches[0].tie_stop)
            self.assertTrue(ev2.pitches[1].tie_stop)

            unrolled = unroll_part_measures(score.parts[0].measures)
            pns, _ = build_play_notes(score.parts[0], unrolled)
            # C4 (2q), D4 (2q), and one merged G4 (4q)
            self.assertEqual(len(pns), 3)
            g4 = [n for n in pns if n.pitch.midi == Pitch.from_name("G4").midi][0]
            self.assertEqual(g4.duration, Fraction(4))

            # Round trip export keeps per pitch tie isolated
            out_xml = export_musicxml(score, Path(tmp) / "roundtrip.musicxml")
            reloaded = load_musicxml(out_xml)
            r_ev1 = reloaded.parts[0].measures[0].events[0]
            self.assertFalse(r_ev1.pitches[0].tie_start)
            self.assertTrue(r_ev1.pitches[1].tie_start)

    def test_musicxml_first_chord_pitch_tied_does_not_bleed(self) -> None:
        xml = """<?xml version="1.0" encoding="UTF-8"?>
        <score-partwise version="3.1">
          <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
          <part id="P1">
            <measure number="1">
              <attributes>
                <divisions>1</divisions>
                <time><beats>4</beats><beat-type>4</beat-type></time>
              </attributes>
              <note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><tie type="start"/><voice>1</voice><staff>1</staff>
                <notations><tied type="start"/></notations>
              </note>
              <note><chord/><pitch><step>E</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><staff>1</staff></note>
              <note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><tie type="stop"/><voice>1</voice><staff>1</staff>
                <notations><tied type="stop"/></notations>
              </note>
              <note><chord/><pitch><step>F</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><staff>1</staff></note>
            </measure>
          </part>
        </score-partwise>
        """
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "first_tie.musicxml"
            p.write_text(xml, encoding="utf-8")
            score = load_musicxml(p)
            ev1, ev2 = score.parts[0].measures[0].events
            self.assertFalse(ev1.tie_start)
            self.assertTrue(ev1.pitches[0].tie_start)
            self.assertFalse(ev1.pitches[1].tie_start)
            self.assertFalse(ev2.tie_stop)
            self.assertTrue(ev2.pitches[0].tie_stop)
            self.assertFalse(ev2.pitches[1].tie_stop)

    def test_staff_aware_piano_dynamics(self) -> None:
        part = Part(
            id="P1",
            name="Piano",
            instrument="piano",
            staves=2,
            measures=[
                Measure(
                    number=1,
                    time_signature=TimeSignature(4, 4),
                    events=[
                        NoteEvent("rh1", "1", 1, Fraction(0), Fraction(4), [Pitch.from_name("C5")]),
                        NoteEvent("lh1", "2", 2, Fraction(0), Fraction(4), [Pitch.from_name("C3")]),
                    ],
                )
            ],
            dynamics=[
                DynamicMark(1, Fraction(0), "f", staff=1),
                DynamicMark(1, Fraction(0), "p", staff=2),
            ],
        )
        score = ScoreIR(title="Grand Staff Test", parts=[part])
        perf = realize_score(score, default_bpm=100.0)
        notes = sorted(perf.tracks[0].notes, key=lambda n: n.pitch)
        self.assertEqual(len(notes), 2)
        lh_note, rh_note = notes[0], notes[1]
        self.assertGreater(rh_note.velocity, lh_note.velocity + 25)

    def test_non_persistent_sfz_spike(self) -> None:
        part = Part(
            id="P1",
            name="Trumpet",
            instrument="trumpet_c",
            measures=[
                Measure(
                    number=1,
                    time_signature=TimeSignature(4, 4),
                    events=[
                        _simple_quarter_note("n1", 0, "C4"),
                        _simple_quarter_note("n2", 1, "D4"),
                        _simple_quarter_note("n3", 2, "E4"),
                        _simple_quarter_note("n4", 3, "F4"),
                    ],
                )
            ],
            dynamics=[
                DynamicMark(1, Fraction(0), "p"),
                DynamicMark(1, Fraction(1), "sfz"),
            ],
        )
        score = ScoreIR(title="SFZ Test", parts=[part])
        unrolled = unroll_part_measures(part.measures)
        planner = DynamicCurvePlanner(part, unrolled, default_dynamic="mf")
        self.assertAlmostEqual(planner.level_at(Fraction(2)), 2.0)
        self.assertIsNotNone(planner.spike_level_at(Fraction(1)))

        perf = realize_score(score, default_bpm=100.0)
        vels = [n.velocity for n in sorted(perf.tracks[0].notes, key=lambda n: n.tick_on)]
        self.assertEqual(vels[0], level_to_velocity(2.0))
        self.assertGreater(vels[1], vels[0] + 40)
        self.assertEqual(vels[2], level_to_velocity(2.0))
        cc11_vals = [cc.value for cc in perf.tracks[0].ccs if cc.controller == 11]
        self.assertTrue(all(v < 70 for v in cc11_vals), cc11_vals)

    def test_slurred_to_next_overlap_direction(self) -> None:
        part = Part(
            id="P1",
            name="C Trumpet",
            instrument="trumpet_c",
            measures=[
                Measure(
                    number=1,
                    time_signature=TimeSignature(4, 4),
                    events=[
                        _simple_quarter_note("n1", 0, "C4"),
                        _simple_quarter_note("n2", 1, "D4"),
                        _simple_quarter_note("n3", 2, "E4"),
                        _simple_quarter_note("n4", 3, "F4"),
                    ],
                )
            ],
            slurs=[SlurSpan(start_event_id="n1", end_event_id="n2", voice="1", staff=1)],
        )
        score = ScoreIR(title="Slur Direction", parts=[part])
        perf = realize_score(score, ppq=960, default_bpm=100.0)
        notes = sorted(perf.tracks[0].notes, key=lambda n: n.tick_on)
        # First note overlaps into second note; final note of slur (n2) releases before n3
        self.assertGreater(notes[0].tick_off, 960)
        self.assertLess(notes[1].tick_off, 1920)
        self.assertEqual(notes[1].velocity, notes[0].velocity - 4)

    def test_profile_override_forces_program_and_transpose(self) -> None:
        part = Part(
            id="P1",
            name="Horn",
            instrument="horn_f",
            midi_program=60,
            transpose_semitones=-7,
            measures=[
                Measure(
                    number=1,
                    time_signature=TimeSignature(4, 4),
                    events=[NoteEvent("n1", "1", 1, Fraction(0), Fraction(4), [Pitch.from_name("C4")])],
                )
            ],
        )
        score = ScoreIR(title="Override Test", parts=[part])
        perf = realize_score(score, profile_overrides={"*": "trumpet_bb"}, default_bpm=100.0)
        tr = perf.tracks[0]
        self.assertEqual(tr.program, 56)
        self.assertEqual(tr.notes[0].pitch, 58)  # C4 (60) - 2 = Bb3 (58)

    def test_multipart_shared_fermata_and_channel_allocation(self) -> None:
        parts = []
        for idx, (pid, name, pitch_name) in enumerate(
            [("P1", "Flute", "C5"), ("P2", "Oboe", "E4"), ("P3", "Cello", "C3")]
        ):
            parts.append(
                Part(
                    id=pid,
                    name=name,
                    instrument=name.lower(),
                    midi_channel=0,  # Intentionally colliding
                    measures=[
                        Measure(
                            number=1,
                            time_signature=TimeSignature(4, 4),
                            events=[
                                NoteEvent(
                                    f"{pid}_n1",
                                    "1",
                                    1,
                                    Fraction(0),
                                    Fraction(2),
                                    [Pitch.from_name(pitch_name)],
                                    ornaments=["fermata"],
                                ),
                                NoteEvent(
                                    f"{pid}_n2",
                                    "1",
                                    1,
                                    Fraction(2),
                                    Fraction(2),
                                    [Pitch.from_name(pitch_name)],
                                ),
                            ],
                        )
                    ],
                )
            )
        score = ScoreIR(
            title="Trio Fermata",
            tempo_marks=[TempoMark(measure=1, onset=Fraction(0), bpm=100.0)],
            parts=parts,
        )
        perf = realize_score(score, ppq=960)
        channels = [tr.channel for tr in perf.tracks]
        self.assertEqual(len(set(channels)), 3)
        self.assertNotIn(9, channels)
        # Fermata applied once: 100 * 0.48 = 48 BPM (not 100 * 0.48^3)
        self.assertAlmostEqual(perf.tempo_events[0][1], 48.0, places=2)
        self.assertAlmostEqual(perf.tempo_events[1][1], 100.0, places=2)

    def test_sequential_repeats_multibar_voltas_and_ds_al_coda(self) -> None:
        measures = [
            Measure(1, [_simple_quarter_note("m1", 0, "C4")], time_signature=TimeSignature(4, 4), repeat_start=True),
            Measure(2, [_simple_quarter_note("m2", 0, "D4")], volta=[1]),
            Measure(3, [_simple_quarter_note("m3", 0, "E4")], volta=[1], repeat_end=True, repeat_times=2),
            Measure(4, [_simple_quarter_note("m4", 0, "F4")], volta=[2]),
            Measure(5, [_simple_quarter_note("m5", 0, "G4")], volta=[2]),
            Measure(6, [_simple_quarter_note("m6", 0, "A4")], navigation=["segno"]),
            Measure(7, [_simple_quarter_note("m7", 0, "B4")], volta=[1], repeat_end=True, repeat_times=2),
            Measure(8, [_simple_quarter_note("m8", 0, "C5")], volta=[2]),
            Measure(9, [_simple_quarter_note("m9", 0, "D5")], navigation=["to_coda"]),
            Measure(10, [_simple_quarter_note("m10", 0, "E5")], navigation=["dal_segno"]),
            Measure(11, [_simple_quarter_note("m11", 0, "F5")], navigation=["coda"]),
        ]
        unrolled = unroll_part_measures(measures)
        seq = [um.measure.number for um in unrolled]
        self.assertEqual(seq, [1, 2, 3, 1, 4, 5, 6, 7, 6, 8, 9, 10, 6, 7, 9, 11])

    def test_holistic_direction_negation_and_relative_tempos(self) -> None:
        xml = """<?xml version="1.0" encoding="UTF-8"?>
        <score-partwise version="3.1">
          <part-list><score-part id="P1"><part-name>Flute</part-name></score-part></part-list>
          <part id="P1">
            <measure number="1">
              <attributes>
                <divisions>1</divisions>
                <time><beats>4</beats><beat-type>4</beat-type></time>
              </attributes>
              <direction placement="above">
                <direction-type><words>Allegro</words></direction-type>
                <direction-type><metronome><beat-unit>quarter</beat-unit><per-minute>120</per-minute></metronome></direction-type>
                <sound tempo="120"/>
              </direction>
              <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>
            </measure>
            <measure number="2">
              <direction placement="above">
                <direction-type><words>sans ralentir</words></direction-type>
              </direction>
              <note><pitch><step>D</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>
            </measure>
            <measure number="3">
              <direction placement="above">
                <direction-type><words>Meno mosso</words></direction-type>
              </direction>
              <note><pitch><step>E</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>
            </measure>
            <measure number="4">
              <direction placement="above">
                <direction-type><words>I° Tempo</words></direction-type>
              </direction>
              <note><pitch><step>F</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>
            </measure>
            <measure number="5">
              <direction placement="above">
                <direction-type><words>Più mosso</words></direction-type>
              </direction>
              <note><pitch><step>G</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>
            </measure>
          </part>
        </score-partwise>
        """
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "tempo.musicxml"
            p.write_text(xml, encoding="utf-8")
            score = load_musicxml(p)
            # Measure 1 emits a single combined TempoMark; sans ralentir emits none
            self.assertEqual(len(score.tempo_marks), 4)
            self.assertEqual(score.tempo_marks[0].bpm, 120.0)
            self.assertEqual(score.tempo_marks[0].text, "Allegro")

            unrolled = unroll_part_measures(score.parts[0].measures)
            tmap = TempoMap(score, unrolled)
            self.assertAlmostEqual(tmap.bpm_at(Fraction(0)), 120.0)
            self.assertAlmostEqual(tmap.bpm_at(Fraction(4)), 120.0)
            self.assertAlmostEqual(tmap.bpm_at(Fraction(8)), 120.0 * 0.84, places=2)
            self.assertAlmostEqual(tmap.bpm_at(Fraction(12)), 120.0, places=2)
            self.assertAlmostEqual(tmap.bpm_at(Fraction(16)), 120.0 * 1.16, places=2)

    def test_lyric_meta_roundtrip_and_non_pow2_timesig(self) -> None:
        part = Part(
            id="P1",
            name="Voice",
            instrument="choir",
            measures=[
                Measure(
                    number=1,
                    time_signature=TimeSignature(3, 3),  # Intentionally non power of 2 guard check
                    events=[
                        NoteEvent("v1", "1", 1, Fraction(0), Fraction(2), [Pitch.from_name("C4")], lyric="Ky-"),
                        NoteEvent("v2", "1", 1, Fraction(2), Fraction(2), [Pitch.from_name("D4")], lyric="rie"),
                    ],
                )
            ],
        )
        score = ScoreIR(title="Lyric Test", parts=[part])
        perf = realize_score(score, default_bpm=100.0)
        data = write_midi(perf)
        info = parse_midi(data)
        self.assertEqual(verify_midi(info), [])
        self.assertEqual(info["lyric_count"], 2)
        self.assertEqual([l["text"] for l in info["lyrics"]], ["Ky-", "rie"])
        self.assertEqual(info["time_signatures"][0]["denominator"], 4)

    def test_new_cli_commands_and_strict_exit_code(self) -> None:
        examples_dir = Path(__file__).resolve().parent.parent / "examples"
        trumpet = examples_dir / "solo_trumpet_expressive.json"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # doctor --json
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["doctor", "--json"])
            self.assertEqual(rc, 0)
            doc = json.loads(buf.getvalue())
            self.assertTrue(doc["core_ready"])

            # profiles --json
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["profiles", "--json"])
            self.assertEqual(rc, 0)
            profs = json.loads(buf.getvalue())
            self.assertGreaterEqual(len(profs), 14)

            # export-xml
            out_xml = tmp_path / "exported.musicxml"
            rc = cli_main(["export-xml", str(trumpet), "-o", str(out_xml)])
            self.assertEqual(rc, 0)
            self.assertTrue(out_xml.exists())

            # batch
            batch_in = tmp_path / "in"
            batch_out = tmp_path / "out"
            batch_in.mkdir()
            (batch_in / "a.musicxml").write_text(out_xml.read_text(encoding="utf-8"), encoding="utf-8")
            report_path = batch_out / "summary.json"
            rc = cli_main(
                ["batch", str(batch_in), "-o", str(batch_out), "--pattern", "*.musicxml", "--strict", "--report", str(report_path)]
            )
            self.assertEqual(rc, 0)
            summary = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["succeeded"], 1)
            self.assertEqual(summary["failed"], 0)

            # validate invalid score returns exit code 1
            bad_score = tmp_path / "bad.json"
            bad_score.write_text(
                json.dumps(
                    {
                        "title": "Bad",
                        "parts": [
                            {
                                "id": "P1",
                                "name": "Trumpet",
                                "measures": [
                                    {
                                        "number": 1,
                                        "time_signature": {"numerator": 4, "denominator": 4},
                                        "events": [
                                            {"id": "n1", "voice": "1", "staff": 1, "onset": 0, "duration": 4, "pitches": [{"midi": 60, "step": "C", "octave": 4}]}
                                        ],
                                    },
                                    {
                                        "number": 2,
                                        "events": [
                                            {"id": "n2", "voice": "1", "staff": 1, "onset": 0, "duration": 2, "pitches": [{"midi": 62, "step": "D", "octave": 4}]}
                                        ],
                                    },
                                    {
                                        "number": 3,
                                        "events": [
                                            {"id": "n3", "voice": "1", "staff": 1, "onset": 0, "duration": 4, "pitches": [{"midi": 64, "step": "E", "octave": 4}]}
                                        ],
                                    },
                                ],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["validate", str(bad_score)])
            self.assertEqual(rc, 1)

    @unittest.skipUnless(TROMPETBOX_CHARLIER_2.exists(), "Real TrompetBox Charlier Study 2 not present")
    def test_charlier_study_2_speed_benchmark(self) -> None:
        t0 = time.perf_counter()
        score = import_charlier_js(TROMPETBOX_CHARLIER_2, "2")
        report = validate_score(score)
        self.assertTrue(report.ok, report.errors)
        perf = realize_score(score)
        midi_bytes = write_midi(perf)
        info = parse_midi(midi_bytes)
        elapsed = time.perf_counter() - t0
        self.assertEqual(verify_midi(info), [])
        self.assertLess(elapsed, 0.35, f"Pipeline took {elapsed:.3f}s (expected < 0.35s)")


if __name__ == "__main__":
    unittest.main()
