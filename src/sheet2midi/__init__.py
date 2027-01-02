"""sheet2midi: convert sheet music into expressive SMF Type 1 MIDI."""

from .profiles import PROFILES, InstrumentProfile, load_custom_profile, resolve_profile
from .schema import (
    DynamicMark,
    ExpressionMark,
    GraceNote,
    HairpinSpan,
    KeySignature,
    Measure,
    NoteEvent,
    Part,
    PedalEvent,
    Pitch,
    ScoreIR,
    SlurSpan,
    TempoMark,
    TimeSignature,
    fraction_to_json,
    to_fraction,
)

__version__ = "0.7.2"

__all__ = [
    "__version__",
    "PROFILES",
    "InstrumentProfile",
    "load_custom_profile",
    "resolve_profile",
    "DynamicMark",
    "ExpressionMark",
    "GraceNote",
    "HairpinSpan",
    "KeySignature",
    "Measure",
    "NoteEvent",
    "Part",
    "PedalEvent",
    "Pitch",
    "ScoreIR",
    "SlurSpan",
    "TempoMark",
    "TimeSignature",
    "fraction_to_json",
    "to_fraction",
]
