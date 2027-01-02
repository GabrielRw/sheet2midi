"""Universal rich Score IR with exact rational timing."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Union

PITCH_CLASSES: dict[str, int] = {
    "C": 0,
    "D": 2,
    "E": 4,
    "F": 5,
    "G": 7,
    "A": 9,
    "B": 11,
}
LETTERS: tuple[str, ...] = ("C", "D", "E", "F", "G", "A", "B")
_SHARP_SPELLING: tuple[tuple[str, int], ...] = (
    ("C", 0), ("C", 1), ("D", 0), ("D", 1), ("E", 0), ("F", 0),
    ("F", 1), ("G", 0), ("G", 1), ("A", 0), ("A", 1), ("B", 0),
)
_FLAT_SPELLING: tuple[tuple[str, int], ...] = (
    ("C", 0), ("D", -1), ("D", 0), ("E", -1), ("E", 0), ("F", 0),
    ("G", -1), ("G", 0), ("A", -1), ("A", 0), ("B", -1), ("B", 0),
)

_NOTE_NAME_RE = re.compile(r"^([A-Ga-g])([#bnx]{0,3})(-?\d+)$")


def to_fraction(val: Union[Fraction, int, float, str, list[int], tuple[int, int]]) -> Fraction:
    """Convert numeric, rational string, or [num, den] pair to an exact Fraction."""
    if isinstance(val, Fraction):
        return val
    if isinstance(val, bool):
        return Fraction(int(val))
    if isinstance(val, int):
        return Fraction(val)
    if isinstance(val, float):
        return Fraction(val).limit_denominator(1920)
    if isinstance(val, (list, tuple)) and len(val) == 2:
        return Fraction(int(val[0]), int(val[1]))
    if isinstance(val, str):
        s = val.strip()
        if "/" in s:
            num_s, den_s = s.split("/", 1)
            return Fraction(int(num_s.strip()), int(den_s.strip()))
        return Fraction(s).limit_denominator(1920)
    raise ValueError(f"Cannot convert {val!r} to Fraction")


def fraction_to_json(val: Fraction) -> Union[int, float, str]:
    """Serialize a Fraction cleanly while preserving non binary tuplets."""
    frac = to_fraction(val)
    if frac.denominator == 1:
        return int(frac.numerator)
    if frac.denominator in (2, 4, 8, 16, 32):
        return float(frac)
    return f"{frac.numerator}/{frac.denominator}"


@dataclass
class Pitch:
    midi: int
    step: str
    alter: int = 0
    octave: int = 4
    tie_start: bool = False
    tie_stop: bool = False

    @classmethod
    def from_components(cls, step: str, alter: int = 0, octave: int = 4) -> Pitch:
        letter = step.upper()
        if letter not in PITCH_CLASSES:
            raise ValueError(f"Invalid pitch step: {step!r}")
        alt = int(alter)
        octv = int(octave)
        midi = (octv + 1) * 12 + PITCH_CLASSES[letter] + alt
        return cls(midi=midi, step=letter, alter=alt, octave=octv)

    @classmethod
    def from_name(cls, name: str) -> Pitch:
        m = _NOTE_NAME_RE.match(name.strip())
        if not m:
            raise ValueError(f"Invalid pitch name: {name!r}")
        letter = m.group(1).upper()
        acc_str = m.group(2)
        octave = int(m.group(3))
        alter = 0
        for ch in acc_str:
            if ch == "#":
                alter += 1
            elif ch == "x":
                alter += 2
            elif ch == "b":
                alter -= 1
            elif ch == "n":
                alter = 0
        return cls.from_components(letter, alter, octave)

    @classmethod
    def from_midi(cls, midi: int, prefer_flats: bool = False) -> Pitch:
        m = int(midi)
        octave, semitone = divmod(m, 12)
        table = _FLAT_SPELLING if prefer_flats else _SHARP_SPELLING
        step, alter = table[semitone]
        return cls(midi=m, step=step, alter=alter, octave=octave - 1)

    @classmethod
    def from_step_index(cls, step_idx: int, alter: int = 0) -> Pitch:
        """Build Pitch from TrompetBox diatonic step index (step = octave * 7 + letter_idx)."""
        octave, letter_idx = divmod(int(step_idx), 7)
        step = LETTERS[letter_idx]
        return cls.from_components(step, int(alter), octave)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "midi": self.midi,
            "step": self.step,
            "octave": self.octave,
        }
        if self.alter:
            d["alter"] = self.alter
        if self.tie_start:
            d["tie_start"] = True
        if self.tie_stop:
            d["tie_stop"] = True
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Pitch:
        tie_start = bool(data.get("tie_start", False))
        tie_stop = bool(data.get("tie_stop", False))
        if "step" in data and "octave" in data:
            alter = int(data.get("alter", 0))
            p = cls.from_components(data["step"], alter, int(data["octave"]))
            p.tie_start = tie_start
            p.tie_stop = tie_stop
            return p
        p = cls.from_midi(int(data["midi"]))
        p.tie_start = tie_start
        p.tie_stop = tie_stop
        return p


@dataclass
class GraceNote:
    pitches: list[Pitch]
    slash: bool = True
    duration: Fraction = field(default_factory=lambda: Fraction(1, 8))

    def to_dict(self) -> dict[str, Any]:
        return {
            "pitches": [p.to_dict() for p in self.pitches],
            "slash": self.slash,
            "duration": fraction_to_json(self.duration),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GraceNote:
        return cls(
            pitches=[Pitch.from_dict(p) for p in data.get("pitches", [])],
            slash=bool(data.get("slash", True)),
            duration=to_fraction(data.get("duration", Fraction(1, 8))),
        )


@dataclass
class NoteEvent:
    id: str
    voice: str
    staff: int
    onset: Fraction
    duration: Fraction
    pitches: list[Pitch] = field(default_factory=list)
    tie_start: bool = False
    tie_stop: bool = False
    articulations: list[str] = field(default_factory=list)
    ornaments: list[str] = field(default_factory=list)
    graces: list[GraceNote] = field(default_factory=list)
    breath_after: bool = False
    caesura_after: bool = False
    tuplet: tuple[int, int] | None = None
    explicit_accidental: bool = False
    lyric: str | None = None

    @property
    def is_rest(self) -> bool:
        return len(self.pitches) == 0

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "id": self.id,
            "voice": self.voice,
            "staff": self.staff,
            "onset": fraction_to_json(self.onset),
            "duration": fraction_to_json(self.duration),
            "pitches": [p.to_dict() for p in self.pitches],
        }
        if self.tie_start:
            d["tie_start"] = True
        if self.tie_stop:
            d["tie_stop"] = True
        if self.articulations:
            d["articulations"] = list(self.articulations)
        if self.ornaments:
            d["ornaments"] = list(self.ornaments)
        if self.graces:
            d["graces"] = [g.to_dict() for g in self.graces]
        if self.breath_after:
            d["breath_after"] = True
        if self.caesura_after:
            d["caesura_after"] = True
        if self.tuplet is not None:
            d["tuplet"] = [self.tuplet[0], self.tuplet[1]]
        if self.explicit_accidental:
            d["explicit_accidental"] = True
        if self.lyric is not None:
            d["lyric"] = self.lyric
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NoteEvent:
        raw_tuplet = data.get("tuplet")
        tuplet: tuple[int, int] | None = None
        if isinstance(raw_tuplet, (list, tuple)) and len(raw_tuplet) == 2:
            tuplet = (int(raw_tuplet[0]), int(raw_tuplet[1]))
        return cls(
            id=str(data["id"]),
            voice=str(data.get("voice", "1")),
            staff=int(data.get("staff", 1)),
            onset=to_fraction(data.get("onset", 0)),
            duration=to_fraction(data.get("duration", 1)),
            pitches=[Pitch.from_dict(p) for p in data.get("pitches", [])],
            tie_start=bool(data.get("tie_start", False)),
            tie_stop=bool(data.get("tie_stop", False)),
            articulations=[str(a) for a in data.get("articulations", [])],
            ornaments=[str(o) for o in data.get("ornaments", [])],
            graces=[GraceNote.from_dict(g) for g in data.get("graces", [])],
            breath_after=bool(data.get("breath_after", False)),
            caesura_after=bool(data.get("caesura_after", False)),
            tuplet=tuplet,
            explicit_accidental=bool(data.get("explicit_accidental", False)),
            lyric=data.get("lyric"),
        )


@dataclass
class KeySignature:
    fifths: int = 0
    mode: str = "major"

    def to_dict(self) -> dict[str, Any]:
        return {"fifths": self.fifths, "mode": self.mode}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> KeySignature:
        return cls(fifths=int(data.get("fifths", 0)), mode=str(data.get("mode", "major")))


@dataclass
class TimeSignature:
    numerator: int = 4
    denominator: int = 4
    symbol: str | None = None

    @property
    def measure_quarters(self) -> Fraction:
        return Fraction(4 * self.numerator, self.denominator)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"numerator": self.numerator, "denominator": self.denominator}
        if self.symbol:
            d["symbol"] = self.symbol
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TimeSignature:
        return cls(
            numerator=int(data.get("numerator", 4)),
            denominator=int(data.get("denominator", 4)),
            symbol=data.get("symbol"),
        )


@dataclass
class Measure:
    number: int
    events: list[NoteEvent] = field(default_factory=list)
    time_signature: TimeSignature | None = None
    key_signature: KeySignature | None = None
    repeat_start: bool = False
    repeat_end: bool = False
    repeat_times: int = 2
    volta: list[int] | None = None
    navigation: list[str] = field(default_factory=list)
    implicit_pickup: bool = False
    new_system: bool = False
    double_barline: bool = False

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "number": self.number,
            "events": [e.to_dict() for e in self.events],
        }
        if self.time_signature is not None:
            d["time_signature"] = self.time_signature.to_dict()
        if self.key_signature is not None:
            d["key_signature"] = self.key_signature.to_dict()
        if self.repeat_start:
            d["repeat_start"] = True
        if self.repeat_end:
            d["repeat_end"] = True
        if self.repeat_times != 2:
            d["repeat_times"] = self.repeat_times
        if self.volta is not None:
            d["volta"] = list(self.volta)
        if self.navigation:
            d["navigation"] = list(self.navigation)
        if self.implicit_pickup:
            d["implicit_pickup"] = True
        if self.new_system:
            d["new_system"] = True
        if self.double_barline:
            d["double_barline"] = True
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Measure:
        ts = data.get("time_signature")
        ks = data.get("key_signature")
        volta = data.get("volta")
        return cls(
            number=int(data["number"]),
            events=[NoteEvent.from_dict(e) for e in data.get("events", [])],
            time_signature=TimeSignature.from_dict(ts) if ts else None,
            key_signature=KeySignature.from_dict(ks) if ks else None,
            repeat_start=bool(data.get("repeat_start", False)),
            repeat_end=bool(data.get("repeat_end", False)),
            repeat_times=int(data.get("repeat_times", 2)),
            volta=[int(v) for v in volta] if volta is not None else None,
            navigation=[str(n) for n in data.get("navigation", [])],
            implicit_pickup=bool(data.get("implicit_pickup", False)),
            new_system=bool(data.get("new_system", False)),
            double_barline=bool(data.get("double_barline", False)),
        )


@dataclass
class SlurSpan:
    start_event_id: str
    end_event_id: str
    voice: str = "1"
    staff: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_event_id": self.start_event_id,
            "end_event_id": self.end_event_id,
            "voice": self.voice,
            "staff": self.staff,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SlurSpan:
        return cls(
            start_event_id=str(data["start_event_id"]),
            end_event_id=str(data["end_event_id"]),
            voice=str(data.get("voice", "1")),
            staff=int(data.get("staff", 1)),
        )


@dataclass
class DynamicMark:
    measure: int
    onset: Fraction
    mark: str
    voice: str | None = None
    staff: int | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "measure": self.measure,
            "onset": fraction_to_json(self.onset),
            "mark": self.mark,
        }
        if self.voice is not None:
            d["voice"] = self.voice
        if self.staff is not None:
            d["staff"] = self.staff
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DynamicMark:
        return cls(
            measure=int(data["measure"]),
            onset=to_fraction(data.get("onset", 0)),
            mark=str(data["mark"]),
            voice=data.get("voice"),
            staff=int(data["staff"]) if data.get("staff") is not None else None,
        )


@dataclass
class HairpinSpan:
    start_measure: int
    start_onset: Fraction
    end_measure: int
    end_onset: Fraction
    kind: str
    staff: int | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "start_measure": self.start_measure,
            "start_onset": fraction_to_json(self.start_onset),
            "end_measure": self.end_measure,
            "end_onset": fraction_to_json(self.end_onset),
            "kind": self.kind,
        }
        if self.staff is not None:
            d["staff"] = self.staff
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HairpinSpan:
        return cls(
            start_measure=int(data["start_measure"]),
            start_onset=to_fraction(data.get("start_onset", 0)),
            end_measure=int(data["end_measure"]),
            end_onset=to_fraction(data.get("end_onset", 0)),
            kind=str(data["kind"]),
            staff=int(data["staff"]) if data.get("staff") is not None else None,
        )


@dataclass
class TempoMark:
    measure: int
    onset: Fraction
    bpm: float | None = None
    beat_unit: Fraction = field(default_factory=lambda: Fraction(1))
    text: str | None = None
    curve: str | None = None
    end_measure: int | None = None
    end_onset: Fraction | None = None
    target_ratio: float | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "measure": self.measure,
            "onset": fraction_to_json(self.onset),
        }
        if self.bpm is not None:
            d["bpm"] = self.bpm
        if self.beat_unit != Fraction(1):
            d["beat_unit"] = fraction_to_json(self.beat_unit)
        if self.text is not None:
            d["text"] = self.text
        if self.curve is not None:
            d["curve"] = self.curve
        if self.end_measure is not None:
            d["end_measure"] = self.end_measure
        if self.end_onset is not None:
            d["end_onset"] = fraction_to_json(self.end_onset)
        if self.target_ratio is not None:
            d["target_ratio"] = self.target_ratio
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TempoMark:
        return cls(
            measure=int(data["measure"]),
            onset=to_fraction(data.get("onset", 0)),
            bpm=float(data["bpm"]) if data.get("bpm") is not None else None,
            beat_unit=to_fraction(data.get("beat_unit", 1)),
            text=data.get("text"),
            curve=data.get("curve"),
            end_measure=int(data["end_measure"]) if data.get("end_measure") is not None else None,
            end_onset=to_fraction(data["end_onset"]) if data.get("end_onset") is not None else None,
            target_ratio=float(data["target_ratio"]) if data.get("target_ratio") is not None else None,
        )


@dataclass
class PedalEvent:
    measure: int
    onset: Fraction
    kind: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "measure": self.measure,
            "onset": fraction_to_json(self.onset),
            "kind": self.kind,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PedalEvent:
        return cls(
            measure=int(data["measure"]),
            onset=to_fraction(data.get("onset", 0)),
            kind=str(data["kind"]),
        )


@dataclass
class ExpressionMark:
    measure: int
    onset: Fraction
    text: str
    above: bool = False

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "measure": self.measure,
            "onset": fraction_to_json(self.onset),
            "text": self.text,
        }
        if self.above:
            d["above"] = True
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExpressionMark:
        return cls(
            measure=int(data["measure"]),
            onset=to_fraction(data.get("onset", 0)),
            text=str(data["text"]),
            above=bool(data.get("above", False)),
        )


@dataclass
class Part:
    id: str
    name: str
    instrument: str = "general"
    midi_channel: int = 0
    midi_program: int = 0
    transpose_semitones: int = 0
    staves: int = 1
    measures: list[Measure] = field(default_factory=list)
    slurs: list[SlurSpan] = field(default_factory=list)
    dynamics: list[DynamicMark] = field(default_factory=list)
    hairpins: list[HairpinSpan] = field(default_factory=list)
    expressions: list[ExpressionMark] = field(default_factory=list)
    pedals: list[PedalEvent] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "id": self.id,
            "name": self.name,
            "instrument": self.instrument,
            "midi_channel": self.midi_channel,
            "midi_program": self.midi_program,
            "transpose_semitones": self.transpose_semitones,
            "staves": self.staves,
            "measures": [m.to_dict() for m in self.measures],
        }
        if self.slurs:
            d["slurs"] = [s.to_dict() for s in self.slurs]
        if self.dynamics:
            d["dynamics"] = [dm.to_dict() for dm in self.dynamics]
        if self.hairpins:
            d["hairpins"] = [h.to_dict() for h in self.hairpins]
        if self.expressions:
            d["expressions"] = [ex.to_dict() for ex in self.expressions]
        if self.pedals:
            d["pedals"] = [pe.to_dict() for pe in self.pedals]
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Part:
        return cls(
            id=str(data["id"]),
            name=str(data.get("name", data["id"])),
            instrument=str(data.get("instrument", "general")),
            midi_channel=int(data.get("midi_channel", 0)),
            midi_program=int(data.get("midi_program", 0)),
            transpose_semitones=int(data.get("transpose_semitones", 0)),
            staves=int(data.get("staves", 1)),
            measures=[Measure.from_dict(m) for m in data.get("measures", [])],
            slurs=[SlurSpan.from_dict(s) for s in data.get("slurs", [])],
            dynamics=[DynamicMark.from_dict(dm) for dm in data.get("dynamics", [])],
            hairpins=[HairpinSpan.from_dict(h) for h in data.get("hairpins", [])],
            expressions=[ExpressionMark.from_dict(ex) for ex in data.get("expressions", [])],
            pedals=[PedalEvent.from_dict(pe) for pe in data.get("pedals", [])],
        )


@dataclass
class ScoreIR:
    title: str = "Untitled"
    composer: str | None = None
    version: str = "1.0"
    source: dict[str, Any] = field(default_factory=dict)
    tempo_marks: list[TempoMark] = field(default_factory=list)
    parts: list[Part] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "version": self.version,
            "title": self.title,
        }
        if self.composer:
            d["composer"] = self.composer
        if self.source:
            d["source"] = dict(self.source)
        if self.tempo_marks:
            d["tempo_marks"] = [tm.to_dict() for tm in self.tempo_marks]
        d["parts"] = [p.to_dict() for p in self.parts]
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ScoreIR:
        return cls(
            title=str(data.get("title", "Untitled")),
            composer=data.get("composer"),
            version=str(data.get("version", "1.0")),
            source=dict(data.get("source", {})),
            tempo_marks=[TempoMark.from_dict(tm) for tm in data.get("tempo_marks", [])],
            parts=[Part.from_dict(p) for p in data.get("parts", [])],
        )

    def save_json(self, path: Union[str, Path]) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return out

    @classmethod
    def load_json(cls, path: Union[str, Path]) -> ScoreIR:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)
