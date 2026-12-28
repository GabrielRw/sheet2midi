"""Ornament realization: trills, grace notes, turns, mordents, and arpeggios."""

from __future__ import annotations

from fractions import Fraction

from ..schema import GraceNote, Pitch

_MAJOR_ORDER: tuple[int, ...] = (0, 2, 4, 5, 7, 9, 11)


def _scale_pitch_classes(fifths: int) -> set[int]:
    f = max(-7, min(7, int(fifths)))
    tonic = (f * 7) % 12
    return {(tonic + iv) % 12 for iv in _MAJOR_ORDER}


def diatonic_upper_neighbor(midi: int, fifths: int) -> int:
    """Return the diatonic upper neighbor MIDI pitch in the active key signature."""
    scale = _scale_pitch_classes(fifths)
    if (midi + 1) % 12 in scale:
        return midi + 1
    if (midi + 2) % 12 in scale:
        return midi + 2
    return midi + 2


def diatonic_lower_neighbor(midi: int, fifths: int) -> int:
    """Return the diatonic lower neighbor MIDI pitch in the active key signature."""
    scale = _scale_pitch_classes(fifths)
    if (midi - 1) % 12 in scale:
        return midi - 1
    if (midi - 2) % 12 in scale:
        return midi - 2
    return midi - 2


def expand_graces(
    onset: Fraction,
    duration: Fraction,
    graces: list[GraceNote],
    principal_midi: int | None = None,
    pre_beat_acciaccatura: bool = False,
) -> tuple[list[tuple[int, Fraction, Fraction, float]], Fraction, Fraction]:
    """Expand grace notes before a principal note.

    Returns (grace_events, adjusted_principal_onset, adjusted_principal_duration),
    where each grace event is (midi, onset, duration, velocity_scale).
    """
    if not graces:
        return [], onset, duration

    total_grace_dur = Fraction(0)
    is_appoggiatura = any(not g.slash for g in graces)
    events: list[tuple[int, Fraction, Fraction, float]] = []

    if is_appoggiatura:
        # Appoggiatura takes up to half of the principal note duration
        take = min(duration / Fraction(2), sum((g.duration for g in graces), Fraction(0)))
        if take <= 0:
            return [], onset, duration
        each = take / Fraction(len(graces))
        cur = onset
        for g in graces:
            for p in g.pitches:
                events.append((p.midi, cur, each, 1.05))
            cur += each
        if principal_midi is not None and events:
            last_on = events[-1][1]
            events = [ev for ev in events if not (ev[1] == last_on and ev[0] == principal_midi)]
            if not events:
                return [], onset, duration
        return events, onset + take, max(Fraction(1, 32), duration - take)

    # Acciaccatura: quick crushed note(s)
    max_take = min(duration / Fraction(3), Fraction(1, 4))
    each = min(Fraction(1, 16), max_take / Fraction(len(graces)))
    if each <= 0:
        return [], onset, duration
    cur = onset
    for g in graces:
        for p in g.pitches:
            events.append((p.midi, cur, each, 0.85))
        cur += each
        total_grace_dur += each

    if principal_midi is not None and events:
        last_on = events[-1][1]
        events = [ev for ev in events if not (ev[1] == last_on and ev[0] == principal_midi)]
        if not events:
            return [], onset, duration

    if pre_beat_acciaccatura and events:
        distinct_onsets = sorted({ev[1] for ev in events})
        step = Fraction(1, 24)
        n_slots = len(distinct_onsets)
        if onset >= step * n_slots:
            pickup_start = onset - step * n_slots
            onset_map = {old_on: pickup_start + step * idx for idx, old_on in enumerate(distinct_onsets)}
            pre_events = [
                (midi, onset_map[old_on], min(step, max(Fraction(1, 48), onset - onset_map[old_on])), scale)
                for midi, old_on, _dur, scale in events
            ]
            return pre_events, onset, duration

    return events, onset + total_grace_dur, max(Fraction(1, 32), duration - total_grace_dur)


def expand_trill(
    midi: int,
    onset: Fraction,
    duration: Fraction,
    fifths: int,
    bpm: float,
) -> list[tuple[int, Fraction, Fraction]]:
    """Expand a trill into alternating principal and diatonic upper neighbor notes."""
    upper = diatonic_upper_neighbor(midi, fifths)
    # Target ~11 notes per second, snapped to clean fraction of a quarter note
    notes_per_quarter = max(4.0, min(16.0, 11.0 * (60.0 / max(30.0, bpm))))
    if notes_per_quarter >= 12:
        step = Fraction(1, 12)
    elif notes_per_quarter >= 8:
        step = Fraction(1, 8)
    else:
        step = Fraction(1, 6)

    if duration < step * 2:
        return [(midi, onset, duration)]

    count = max(2, int(duration / step))
    actual_step = duration / Fraction(count)
    out: list[tuple[int, Fraction, Fraction]] = []
    cur = onset
    for i in range(count):
        pitch = midi if i % 2 == 0 else upper
        out.append((pitch, cur, actual_step))
        cur += actual_step
    return out


def expand_turn(
    midi: int,
    onset: Fraction,
    duration: Fraction,
    fifths: int,
    inverted: bool = False,
) -> list[tuple[int, Fraction, Fraction]]:
    """Expand a turn (upper, principal, lower, principal) or inverted turn."""
    upper = diatonic_upper_neighbor(midi, fifths)
    lower = diatonic_lower_neighbor(midi, fifths)
    seq = [lower, midi, upper, midi] if inverted else [upper, midi, lower, midi]
    slice_dur = min(duration / Fraction(4), Fraction(1, 8))
    if slice_dur <= 0:
        return [(midi, onset, duration)]
    out: list[tuple[int, Fraction, Fraction]] = []
    cur = onset
    for idx, p in enumerate(seq):
        d = duration - (cur - onset) if idx == 3 else slice_dur
        out.append((p, cur, d))
        cur += d
    return out


def expand_mordent(
    midi: int,
    onset: Fraction,
    duration: Fraction,
    fifths: int,
    inverted: bool = False,
) -> list[tuple[int, Fraction, Fraction]]:
    """Expand a mordent (principal, lower, principal) or inverted/upper mordent."""
    neighbor = diatonic_upper_neighbor(midi, fifths) if inverted else diatonic_lower_neighbor(midi, fifths)
    snap = min(duration / Fraction(4), Fraction(1, 12))
    if snap <= 0:
        return [(midi, onset, duration)]
    return [
        (midi, onset, snap),
        (neighbor, onset + snap, snap),
        (midi, onset + snap * 2, duration - snap * 2),
    ]


def expand_arpeggio(
    pitches: list[Pitch],
    onset: Fraction,
    duration: Fraction,
    stagger: Fraction = Fraction(1, 32),
) -> list[tuple[int, Fraction, Fraction]]:
    """Stagger chord note onsets upward by a short arpeggio offset."""
    ordered = sorted(pitches, key=lambda p: p.midi)
    out: list[tuple[int, Fraction, Fraction]] = []
    for i, p in enumerate(ordered):
        offset = min(duration / Fraction(2), stagger * i)
        out.append((p.midi, onset + offset, max(Fraction(1, 32), duration - offset)))
    return out
