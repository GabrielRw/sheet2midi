"""Measure repeat/jump unrolling and tie merged PlayNote builder."""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction

from ..schema import GraceNote, KeySignature, Measure, Part, Pitch, TimeSignature


@dataclass
class UnrolledMeasure:
    measure: Measure
    global_start: Fraction
    length_quarters: Fraction
    time_signature: TimeSignature
    key_signature: KeySignature
    occurrence: int = 1


@dataclass
class PlayNote:
    id: str
    voice: str
    staff: int
    onset: Fraction
    duration: Fraction
    pitch: Pitch
    measure_number: int
    key_fifths: int
    articulations: list[str] = field(default_factory=list)
    ornaments: list[str] = field(default_factory=list)
    graces: list[GraceNote] = field(default_factory=list)
    breath_after: bool = False
    caesura_after: bool = False
    slurred_from_prev: bool = False
    slurred_to_next: bool = False
    lyric: str | None = None
    written_segments: list[tuple[str, Fraction, Fraction]] = field(default_factory=list)


def _measure_span(measure: Measure, active_ts: TimeSignature) -> Fraction:
    expected = active_ts.measure_quarters
    if not measure.events:
        return expected
    max_end = max(e.onset + e.duration for e in measure.events)
    if measure.implicit_pickup or max_end < expected - Fraction(1, 32):
        return max_end
    return max(max_end, expected) if abs(max_end - expected) > Fraction(1, 32) else expected


def unroll_part_measures(measures: list[Measure]) -> list[UnrolledMeasure]:
    """Unroll repeats, voltas, Da Capo, Dal Segno, Fine, and Coda into a linear timeline."""
    if not measures:
        return []

    # Precompute active key/time signatures per measure index
    active_ts_list: list[TimeSignature] = []
    active_ks_list: list[KeySignature] = []
    lengths: list[Fraction] = []
    cur_ts = TimeSignature(4, 4)
    cur_ks = KeySignature(0, "major")
    for m in measures:
        if m.time_signature is not None:
            cur_ts = m.time_signature
        if m.key_signature is not None:
            cur_ks = m.key_signature
        active_ts_list.append(cur_ts)
        active_ks_list.append(cur_ks)
        lengths.append(_measure_span(m, cur_ts))

    segno_idx = next((i for i, m in enumerate(measures) if "segno" in m.navigation), 0)
    coda_idx = next((i for i, m in enumerate(measures) if "coda" in m.navigation), None)

    result: list[UnrolledMeasure] = []
    global_q = Fraction(0)
    repeat_start_idx = 0
    repeat_pass = 1
    in_volta_block = False
    seen_counts: dict[int, int] = {}
    repeat_done: set[int] = set()
    dc_ds_taken = False
    max_steps = max(64, len(measures) * 12)

    idx = 0
    steps = 0
    while 0 <= idx < len(measures) and steps < max_steps:
        steps += 1
        m = measures[idx]

        # Reset repeat state when exiting a volta block into a normal measure
        if m.volta is not None:
            in_volta_block = True
            if repeat_pass not in m.volta:
                idx += 1
                continue
        elif in_volta_block:
            in_volta_block = False
            repeat_pass = 1
            repeat_start_idx = idx

        # Track repeat start marker
        if m.repeat_start:
            if repeat_start_idx != idx:
                repeat_start_idx = idx
                repeat_pass = 1

        occ = seen_counts.get(idx, 0) + 1
        seen_counts[idx] = occ
        length_q = lengths[idx]
        result.append(
            UnrolledMeasure(
                measure=m,
                global_start=global_q,
                length_quarters=length_q,
                time_signature=active_ts_list[idx],
                key_signature=active_ks_list[idx],
                occurrence=occ,
            )
        )
        global_q += length_q

        # Handle Fine or To Coda after a Da Capo / Dal Segno jump
        if dc_ds_taken and "fine" in m.navigation:
            break
        if dc_ds_taken and "to_coda" in m.navigation and coda_idx is not None:
            in_volta_block = False
            idx = coda_idx
            continue

        # Handle backward repeat (if not already exhausted on this section)
        if m.repeat_end and idx not in repeat_done:
            if repeat_pass < max(2, m.repeat_times):
                repeat_pass += 1
                if repeat_pass >= max(2, m.repeat_times) and m.volta is not None:
                    repeat_done.add(idx)
                in_volta_block = False
                idx = repeat_start_idx
                continue
            repeat_done.add(idx)
            repeat_pass = 1
            repeat_start_idx = idx + 1
            in_volta_block = False

        # Handle Da Capo / Dal Segno (take once)
        if not dc_ds_taken:
            if "da_capo" in m.navigation:
                dc_ds_taken = True
                repeat_pass = 1
                repeat_start_idx = 0
                in_volta_block = False
                idx = 0
                continue
            if "dal_segno" in m.navigation:
                dc_ds_taken = True
                repeat_pass = 1
                repeat_start_idx = segno_idx
                in_volta_block = False
                idx = segno_idx
                continue

        idx += 1

    return result


def build_play_notes(part: Part, unrolled: list[UnrolledMeasure]) -> tuple[list[PlayNote], list[tuple[Fraction, Fraction]]]:
    """Build tie merged PlayNotes and active slur spans across the unrolled timeline."""
    # Map written event id -> list of unrolled occurrence indices (for slurs)
    slur_start_ids = {s.start_event_id for s in part.slurs}
    slur_end_ids = {s.end_event_id for s in part.slurs}
    slur_pair_by_start: dict[str, list[str]] = {}
    for s in part.slurs:
        slur_pair_by_start.setdefault(s.start_event_id, []).append(s.end_event_id)

    # First pass: collect ordered linear events across unrolled measures
    raw_notes: list[PlayNote] = []
    # Track active tie per (voice, staff, midi) -> PlayNote
    open_ties: dict[tuple[str, int, int], PlayNote] = {}
    # Track open slurs per (voice, staff) -> list of (start_event_id, end_event_id, start_q)
    active_slurs: dict[tuple[str, int], list[tuple[str, Fraction]]] = {}
    slur_spans: list[tuple[Fraction, Fraction]] = []
    # Track last played event end per (voice, staff) for slur continuity
    prev_end_by_vs: dict[tuple[str, int], Fraction] = {}

    for um in unrolled:
        m = um.measure
        key_fifths = um.key_signature.fifths
        ordered_events = sorted(m.events, key=lambda e: (e.staff, e.voice, e.onset))
        for ev in ordered_events:
            vs = (ev.voice, ev.staff)
            g_start = um.global_start + ev.onset
            if ev.is_rest:
                # Rest closes slur continuation for next note check
                continue

            # Determine if this note lies inside an open slur
            in_slur = bool(active_slurs.get(vs))
            connected_to_prev = (
                vs in prev_end_by_vs and abs(g_start - prev_end_by_vs[vs]) <= Fraction(1, 32)
            )
            slurred_from_prev = in_slur and connected_to_prev

            # Open any new slurs starting on this event
            if ev.id in slur_start_ids:
                for end_id in slur_pair_by_start.get(ev.id, []):
                    active_slurs.setdefault(vs, []).append((end_id, g_start))

            # Close any slurs ending on this event
            if ev.id in slur_end_ids and vs in active_slurs:
                remaining: list[tuple[str, Fraction]] = []
                for end_id, start_q in active_slurs[vs]:
                    if end_id == ev.id:
                        slur_spans.append((start_q, g_start + ev.duration))
                    else:
                        remaining.append((end_id, start_q))
                active_slurs[vs] = remaining

            for p_idx, pitch in enumerate(ev.pitches):
                tie_key = (ev.voice, ev.staff, pitch.midi)
                p_tie_stop = pitch.tie_stop or ev.tie_stop
                p_tie_start = pitch.tie_start or ev.tie_start
                if p_tie_stop and tie_key in open_ties:
                    prev_note = open_ties[tie_key]
                    if abs((prev_note.onset + prev_note.duration) - g_start) <= Fraction(1, 32):
                        prev_note.duration += ev.duration
                        prev_note.written_segments.append((ev.id, g_start, ev.duration))
                        if ev.breath_after:
                            prev_note.breath_after = True
                        if ev.caesura_after:
                            prev_note.caesura_after = True
                        if not p_tie_start:
                            del open_ties[tie_key]
                        continue
                    del open_ties[tie_key]

                pn = PlayNote(
                    id=ev.id if p_idx == 0 else f"{ev.id}_c{p_idx}",
                    voice=ev.voice,
                    staff=ev.staff,
                    onset=g_start,
                    duration=ev.duration,
                    pitch=pitch,
                    measure_number=m.number,
                    key_fifths=key_fifths,
                    articulations=list(ev.articulations),
                    ornaments=list(ev.ornaments),
                    graces=list(ev.graces) if p_idx == 0 else [],
                    breath_after=ev.breath_after,
                    caesura_after=ev.caesura_after,
                    slurred_from_prev=slurred_from_prev,
                    lyric=ev.lyric if p_idx == 0 else None,
                    written_segments=[(ev.id, g_start, ev.duration)],
                )
                raw_notes.append(pn)
                if p_tie_start:
                    open_ties[tie_key] = pn
                elif tie_key in open_ties:
                    del open_ties[tie_key]

            prev_end_by_vs[vs] = g_start + ev.duration

    # Mark slurred_to_next per (voice, staff) grouping simultaneous chord tones
    by_vs: dict[tuple[str, int], list[PlayNote]] = {}
    for n in raw_notes:
        by_vs.setdefault((n.voice, n.staff), []).append(n)
    for notes in by_vs.values():
        groups: list[list[PlayNote]] = []
        for n in sorted(notes, key=lambda x: x.onset):
            if groups and abs(n.onset - groups[-1][0].onset) <= Fraction(1, 64):
                groups[-1].append(n)
            else:
                groups.append([n])
        for g_idx in range(len(groups) - 1):
            cur_group = groups[g_idx]
            next_group = groups[g_idx + 1]
            if not any(nn.slurred_from_prev for nn in next_group):
                continue
            next_onset = next_group[0].onset
            for cn in cur_group:
                if abs((cn.onset + cn.duration) - next_onset) <= Fraction(1, 32):
                    cn.slurred_to_next = True

    raw_notes.sort(key=lambda n: (n.onset, n.staff, n.voice, n.pitch.midi))
    return raw_notes, slur_spans
