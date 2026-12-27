"""Instrument and sound library profiles for expressive MIDI realization."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Union


@dataclass(frozen=True)
class InstrumentProfile:
    name: str
    gm_program: int = 0
    transpose_semitones: int = 0
    min_midi: int = 21
    max_midi: int = 108
    sustained: bool = True
    cc_dynamics: tuple[int, ...] = (11, 1)
    legato_overlap_ticks: int = 24
    use_cc68_legato: bool = True
    default_gate: float = 0.94
    breath_gap_quarters: Fraction = field(default_factory=lambda: Fraction(1, 8))
    supports_pedal: bool = False
    keyswitches: dict[str, int] = field(default_factory=dict)


PROFILES: dict[str, InstrumentProfile] = {
    "piano": InstrumentProfile(
        name="piano",
        gm_program=0,
        transpose_semitones=0,
        min_midi=21,
        max_midi=108,
        sustained=False,
        cc_dynamics=(11,),
        legato_overlap_ticks=12,
        use_cc68_legato=False,
        default_gate=0.95,
        breath_gap_quarters=Fraction(1, 16),
        supports_pedal=True,
    ),
    "trumpet_bb": InstrumentProfile(
        name="trumpet_bb",
        gm_program=56,
        transpose_semitones=-2,
        min_midi=53,
        max_midi=86,
        sustained=True,
        cc_dynamics=(11, 1),
        legato_overlap_ticks=28,
        use_cc68_legato=True,
        default_gate=0.93,
        breath_gap_quarters=Fraction(1, 8),
        supports_pedal=False,
    ),
    "trumpet_c": InstrumentProfile(
        name="trumpet_c",
        gm_program=56,
        transpose_semitones=0,
        min_midi=53,
        max_midi=86,
        sustained=True,
        cc_dynamics=(11, 1),
        legato_overlap_ticks=28,
        use_cc68_legato=True,
        default_gate=0.93,
        breath_gap_quarters=Fraction(1, 8),
        supports_pedal=False,
    ),
    "violin": InstrumentProfile(
        name="violin",
        gm_program=40,
        transpose_semitones=0,
        min_midi=55,
        max_midi=103,
        sustained=True,
        cc_dynamics=(11, 1),
        legato_overlap_ticks=32,
        use_cc68_legato=True,
        default_gate=0.96,
        breath_gap_quarters=Fraction(1, 12),
        supports_pedal=False,
    ),
    "viola": InstrumentProfile(
        name="viola",
        gm_program=41,
        transpose_semitones=0,
        min_midi=48,
        max_midi=91,
        sustained=True,
        cc_dynamics=(11, 1),
        legato_overlap_ticks=32,
        use_cc68_legato=True,
        default_gate=0.96,
        breath_gap_quarters=Fraction(1, 12),
        supports_pedal=False,
    ),
    "cello": InstrumentProfile(
        name="cello",
        gm_program=42,
        transpose_semitones=0,
        min_midi=36,
        max_midi=76,
        sustained=True,
        cc_dynamics=(11, 1),
        legato_overlap_ticks=34,
        use_cc68_legato=True,
        default_gate=0.96,
        breath_gap_quarters=Fraction(1, 10),
        supports_pedal=False,
    ),
    "flute": InstrumentProfile(
        name="flute",
        gm_program=73,
        transpose_semitones=0,
        min_midi=60,
        max_midi=96,
        sustained=True,
        cc_dynamics=(11, 1),
        legato_overlap_ticks=24,
        use_cc68_legato=True,
        default_gate=0.94,
        breath_gap_quarters=Fraction(1, 8),
        supports_pedal=False,
    ),
    "oboe": InstrumentProfile(
        name="oboe",
        gm_program=68,
        transpose_semitones=0,
        min_midi=58,
        max_midi=91,
        sustained=True,
        cc_dynamics=(11, 1),
        legato_overlap_ticks=24,
        use_cc68_legato=True,
        default_gate=0.94,
        breath_gap_quarters=Fraction(1, 8),
        supports_pedal=False,
    ),
    "clarinet_bb": InstrumentProfile(
        name="clarinet_bb",
        gm_program=71,
        transpose_semitones=-2,
        min_midi=50,
        max_midi=91,
        sustained=True,
        cc_dynamics=(11, 1),
        legato_overlap_ticks=26,
        use_cc68_legato=True,
        default_gate=0.95,
        breath_gap_quarters=Fraction(1, 8),
        supports_pedal=False,
    ),
    "horn_f": InstrumentProfile(
        name="horn_f",
        gm_program=60,
        transpose_semitones=-7,
        min_midi=41,
        max_midi=81,
        sustained=True,
        cc_dynamics=(11, 1),
        legato_overlap_ticks=32,
        use_cc68_legato=True,
        default_gate=0.94,
        breath_gap_quarters=Fraction(1, 8),
        supports_pedal=False,
    ),
    "trombone": InstrumentProfile(
        name="trombone",
        gm_program=57,
        transpose_semitones=0,
        min_midi=40,
        max_midi=77,
        sustained=True,
        cc_dynamics=(11, 1),
        legato_overlap_ticks=28,
        use_cc68_legato=True,
        default_gate=0.93,
        breath_gap_quarters=Fraction(1, 8),
        supports_pedal=False,
    ),
    "guitar": InstrumentProfile(
        name="guitar",
        gm_program=24,
        transpose_semitones=0,
        min_midi=40,
        max_midi=84,
        sustained=False,
        cc_dynamics=(11,),
        legato_overlap_ticks=14,
        use_cc68_legato=False,
        default_gate=0.95,
        breath_gap_quarters=Fraction(1, 16),
        supports_pedal=False,
    ),
    "choir": InstrumentProfile(
        name="choir",
        gm_program=52,
        transpose_semitones=0,
        min_midi=36,
        max_midi=88,
        sustained=True,
        cc_dynamics=(11, 1),
        legato_overlap_ticks=36,
        use_cc68_legato=True,
        default_gate=0.97,
        breath_gap_quarters=Fraction(1, 8),
        supports_pedal=False,
    ),
    "general": InstrumentProfile(
        name="general",
        gm_program=0,
        transpose_semitones=0,
        min_midi=21,
        max_midi=108,
        sustained=True,
        cc_dynamics=(11,),
        legato_overlap_ticks=20,
        use_cc68_legato=False,
        default_gate=0.94,
        breath_gap_quarters=Fraction(1, 8),
        supports_pedal=False,
    ),
}

_HINT_PATTERNS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("trumpet in c", "c trumpet", "trumpet_c"), "trumpet_c"),
    (("trumpet", "cornet", "flugelhorn", "trumpet_bb"), "trumpet_bb"),
    (("piano", "grand", "keyboard", "forte", "harpsichord"), "piano"),
    (("violin", "fiddle"), "violin"),
    (("viola",), "viola"),
    (("cello", "violoncello"), "cello"),
    (("flute", "piccolo"), "flute"),
    (("oboe", "english horn"), "oboe"),
    (("clarinet",), "clarinet_bb"),
    (("horn", "cor"), "horn_f"),
    (("trombone", "baritone", "euphonium"), "trombone"),
    (("guitar", "lute"), "guitar"),
    (("choir", "voice", "vocal", "soprano", "alto", "tenor", "bass"), "choir"),
)


def resolve_profile(name_or_hint: str) -> InstrumentProfile:
    """Resolve an instrument profile by exact key or case insensitive substring match."""
    raw = (name_or_hint or "general").strip().lower()
    if raw in PROFILES:
        return PROFILES[raw]
    normalized = raw.replace("-", "_").replace(" ", "_")
    if normalized in PROFILES:
        return PROFILES[normalized]
    for hints, key in _HINT_PATTERNS:
        if any(h in raw for h in hints):
            return PROFILES[key]
    return PROFILES["general"]


def load_custom_profile(path: Union[str, Path]) -> InstrumentProfile:
    """Load an InstrumentProfile override from a JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    cc_raw = data.get("cc_dynamics", [11, 1])
    bg_raw = data.get("breath_gap_quarters", "1/8")
    if isinstance(bg_raw, str) and "/" in bg_raw:
        n, d = bg_raw.split("/", 1)
        breath_gap = Fraction(int(n), int(d))
    else:
        breath_gap = Fraction(bg_raw).limit_denominator(1920)
    return InstrumentProfile(
        name=str(data.get("name", Path(path).stem)),
        gm_program=int(data.get("gm_program", 0)),
        transpose_semitones=int(data.get("transpose_semitones", 0)),
        min_midi=int(data.get("min_midi", 21)),
        max_midi=int(data.get("max_midi", 108)),
        sustained=bool(data.get("sustained", True)),
        cc_dynamics=tuple(int(c) for c in cc_raw),
        legato_overlap_ticks=int(data.get("legato_overlap_ticks", 24)),
        use_cc68_legato=bool(data.get("use_cc68_legato", True)),
        default_gate=float(data.get("default_gate", 0.94)),
        breath_gap_quarters=breath_gap,
        supports_pedal=bool(data.get("supports_pedal", False)),
        keyswitches={str(k): int(v) for k, v in data.get("keyswitches", {}).items()},
    )
