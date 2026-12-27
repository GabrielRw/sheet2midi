"""Importers for TrompetBox Clarke JSON, Charlier JS, and Arban DSL scores."""

from __future__ import annotations

import json
import re
from fractions import Fraction
from pathlib import Path
from typing import Any, Union

from ..schema import (
    DynamicMark,
    ExpressionMark,
    GraceNote,
    HairpinSpan,
    KeySignature,
    Measure,
    NoteEvent,
    Part,
    Pitch,
    ScoreIR,
    SlurSpan,
    TempoMark,
    TimeSignature,
    to_fraction,
)

_ARBAN_EFFECTS: dict[str, str] = {
    ">": "accent",
    "^": "staccatissimo",
    "!": "marcato",
    ".": "staccato",
    "-": "tenuto",
    "=": "portato",
}

_ARBAN_TOKEN_RE = re.compile(
    r"^(_)?([CDEFGABRcdefgab])([#bn]?)(\d?)(?::([234]))?(?:([>^!.\-=])(\+)?)?(~)?$"
)


def _key_signature_map(fifths: int) -> dict[str, int]:
    sig: dict[str, int] = {}
    sharps = "FCGDAEB"
    flats = "BEADGCF"
    if fifths > 0:
        for i in range(min(7, fifths)):
            sig[sharps[i]] = 1
    elif fifths < 0:
        for i in range(min(7, -fifths)):
            sig[flats[i]] = -1
    return sig


def _parse_tempo_mark(tempo_text: str | None) -> list[TempoMark]:
    if not tempo_text:
        return []
    mm = re.search(r"(?:M\.?\s*M\.?|=\s*)(\d+(?:\.\d+)?)", tempo_text, re.IGNORECASE)
    bpm = float(mm.group(1)) if mm else None
    return [TempoMark(measure=1, onset=Fraction(0), bpm=bpm, text=tempo_text)]


def _extract_js_object(text: str, marker_re: str) -> dict[str, Any]:
    m = re.search(marker_re, text)
    if not m:
        raise ValueError(f"Could not find JSON object matching {marker_re!r}")
    start = text.find("{", m.end())
    if start < 0:
        raise ValueError("Missing opening brace for JS object")
    depth = 0
    in_str = False
    esc = False
    end = -1
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
    if end < 0:
        raise ValueError("Unterminated JS object literal")
    return json.loads(text[start:end])


def _clean_tuplet_duration(val: Union[int, float, Fraction], pulse: Fraction = Fraction(1)) -> Fraction:
    """Convert TrompetBox float duration (often rounded to 4 or 5 decimals) into an exact Fraction."""
    q = to_fraction(val) * pulse
    # Snap common rounded triplets / sextuplets / nonuplets within tolerance
    best = q
    best_err = Fraction(1, 1000)
    for denom in (1, 2, 3, 4, 6, 8, 9, 12, 16, 18, 24, 32):
        num = round(float(q) * denom)
        if num <= 0:
            continue
        cand = Fraction(num, denom)
        err = abs(cand - q)
        if err < best_err:
            best_err = err
            best = cand
    return best


def import_clarke_json(path: Union[str, Path], exercise_id: Union[str, int]) -> ScoreIR:
    """Import one exercise from TrompetBox assets/clarke/exercises.json."""
    src_path = Path(path)
    catalog = json.loads(src_path.read_text(encoding="utf-8"))
    key = str(exercise_id)
    if key not in catalog:
        raise KeyError(f"Clarke exercise {key!r} not found in {src_path}")
    raw = catalog[key]

    fifths = int(raw.get("fifths", 0))
    meter_pair = raw.get("meter", [raw.get("countInBeats", 4), 4])
    meter_num = int(meter_pair[0])
    meter_den = int(meter_pair[1])
    pulse = to_fraction(raw.get("beatQuarter", 1))
    bars_raw = raw.get("bars", [])
    written = raw.get("written", [])
    art_map = raw.get("articulations", {}) or {}
    system_bars = raw.get("systemBars") or []

    # Precompute system break measure numbers (1 indexed)
    sys_break_measures: set[int] = set()
    acc = 0
    for count in system_bars[:-1]:
        acc += int(count)
        sys_break_measures.add(acc + 1)

    # Group written notes by bar number (1 indexed)
    by_bar: dict[int, list[tuple[int, list[Any]]]] = {}
    for w_idx, entry in enumerate(written):
        bar_num = int(entry[3])
        by_bar.setdefault(bar_num, []).append((w_idx, entry))

    measures: list[Measure] = []
    bar_start = Fraction(0)
    full_bar_q = TimeSignature(meter_num, meter_den).measure_quarters

    for b_idx, bar_info in enumerate(bars_raw):
        b_num = b_idx + 1
        bar_len_beats = to_fraction(bar_info[0]) if isinstance(bar_info, list) else to_fraction(bar_info)
        bar_len_q = _clean_tuplet_duration(bar_len_beats, pulse)
        rep_end = bool(bar_info[1]) if isinstance(bar_info, list) and len(bar_info) > 1 else False
        rep_start = bool(bar_info[2]) if isinstance(bar_info, list) and len(bar_info) > 2 else False

        measure = Measure(
            number=b_num,
            time_signature=TimeSignature(meter_num, meter_den, raw.get("meterSymbol")) if b_num == 1 else None,
            key_signature=KeySignature(fifths=fifths) if b_num == 1 else None,
            repeat_start=rep_start,
            repeat_end=rep_end,
            implicit_pickup=(b_num == 1 and bar_len_q < full_bar_q - Fraction(1, 16)),
            new_system=(b_num in sys_break_measures),
        )

        # Normalize note onsets relative to bar start and fill any rests
        entries = sorted(by_bar.get(b_num, []), key=lambda pair: float(pair[1][1]))
        cursor = Fraction(0)
        for w_idx, entry in entries:
            midi = int(entry[0])
            onset_beats = to_fraction(entry[1])
            dur_beats = to_fraction(entry[2])
            rel_onset = _clean_tuplet_duration(onset_beats - bar_start, pulse) if onset_beats > bar_start else Fraction(0)
            if rel_onset > cursor + Fraction(1, 32):
                measure.events.append(
                    NoteEvent(
                        id=f"c{key}_m{b_num}_r{len(measure.events) + 1}",
                        voice="1",
                        staff=1,
                        onset=cursor,
                        duration=rel_onset - cursor,
                        pitches=[],
                    )
                )
                cursor = rel_onset
            dur_q = _clean_tuplet_duration(dur_beats, pulse)
            if len(entry) >= 6 and entry[4] is not None and entry[5] is not None:
                pitch = Pitch.from_step_index(int(entry[4]), int(entry[5]))
                pitch.midi = midi
            else:
                pitch = Pitch.from_midi(midi, prefer_flats=(fifths < 0))
            arts: list[str] = []
            art_entry = art_map.get(str(w_idx))
            if isinstance(art_entry, dict) and art_entry.get("kind"):
                arts.append(str(art_entry["kind"]))
            elif isinstance(art_entry, str):
                arts.append(art_entry)
            measure.events.append(
                NoteEvent(
                    id=f"c{key}_n{w_idx}",
                    voice="1",
                    staff=1,
                    onset=cursor,
                    duration=dur_q,
                    pitches=[pitch],
                    articulations=arts,
                )
            )
            cursor += dur_q

        if cursor < bar_len_q - Fraction(1, 32):
            measure.events.append(
                NoteEvent(
                    id=f"c{key}_m{b_num}_tail",
                    voice="1",
                    staff=1,
                    onset=cursor,
                    duration=bar_len_q - cursor,
                    pitches=[],
                )
            )

        measures.append(measure)
        bar_start += bar_len_beats

    part = Part(
        id="P1",
        name="Bb Trumpet",
        instrument="trumpet_bb",
        midi_channel=0,
        midi_program=56,
        transpose_semitones=-2,
        staves=1,
        measures=measures,
    )
    return ScoreIR(
        title=raw.get("title") or f"Clarke Technical Study Exercise {key}",
        composer="Herbert L. Clarke",
        source={"format": "trompetbox_clarke", "path": str(src_path), "exercise": key},
        tempo_marks=[TempoMark(measure=1, onset=Fraction(0), bpm=100.0)],
        parts=[part],
    )


def _infer_charlier_meta(data: dict[str, Any], study_key: str) -> tuple[int, tuple[int, int], Fraction, str, str | None]:
    fifths = int(data.get("fifths", 0))
    meter_raw = data.get("meter")
    if isinstance(meter_raw, list) and len(meter_raw) == 2:
        meter = (int(meter_raw[0]), int(meter_raw[1]))
    else:
        # Infer meter from first full bar duration
        first_sum = sum(float(item.get("d", 0)) for item in (data.get("bars") or [[]])[0])
        if abs(first_sum - 2.0) < 0.05:
            meter = (6, 8)
        elif abs(first_sum - 3.0) < 0.05:
            meter = (3, 4)
        else:
            meter = (4, 4)
    beat_q = to_fraction(data.get("beatQuarter", Fraction(3, 2) if meter == (6, 8) else 1))
    title = str(data.get("title") or f"Charlier Study {study_key}")
    tempo = data.get("tempo")

    # Infer initial fifths from filename/study number when absent
    if "fifths" not in data:
        known_fifths = {"2": -5, "3": 2, "4": 1, "5": 2, "6": 1, "7": 1}
        if str(study_key) in known_fifths:
            fifths = known_fifths[str(study_key)]
    return fifths, meter, beat_q, title, tempo


def _build_score_from_charlier_data(
    data: dict[str, Any],
    study_key: str,
    src_path: Path,
) -> ScoreIR:
    fifths, meter, beat_q, title, tempo_text = _infer_charlier_meta(data, study_key)
    key_changes_raw = data.get("keyChanges") or {}
    key_changes = {int(k): int(v) for k, v in key_changes_raw.items()}
    system_bars = [int(x) for x in (data.get("systemBars") or [])]

    sys_break_measures: set[int] = set()
    acc = 0
    for count in system_bars[:-1]:
        acc += count
        sys_break_measures.add(acc + 1)

    measures: list[Measure] = []
    # Map (barNum, 0 based pitched note index in bar) -> (event_id, onset_q)
    note_ref: dict[tuple[int, int], tuple[str, Fraction]] = {}
    pitched_counter = 0

    for b_idx, bar_items in enumerate(data.get("bars", [])):
        b_num = b_idx + 1
        ts = TimeSignature(meter[0], meter[1]) if b_num == 1 else None
        ks: KeySignature | None = None
        if b_num == 1:
            ks = KeySignature(fifths=fifths)
        elif b_num in key_changes:
            ks = KeySignature(fifths=key_changes[b_num])

        measure = Measure(
            number=b_num,
            time_signature=ts,
            key_signature=ks,
            new_system=(b_num in sys_break_measures),
        )

        # Compute exact rational durations normalized to the measure target
        raw_durs = [float(item.get("d", 0)) for item in bar_items]
        target_q = TimeSignature(meter[0], meter[1]).measure_quarters
        snapped = [_clean_tuplet_duration(d, beat_q) for d in raw_durs]
        # Correct minor rounding residue on the last item if within 1/32
        residue = target_q - sum(snapped, Fraction(0))
        if snapped and Fraction(0) < abs(residue) <= Fraction(1, 32):
            if snapped[-1] + residue > 0:
                snapped[-1] += residue

        cursor = Fraction(0)
        pos_in_bar = 0
        for item, dur_q in zip(bar_items, snapped):
            if item.get("r"):
                orn_list = [str(item["orn"])] if item.get("orn") else []
                measure.events.append(
                    NoteEvent(
                        id=f"ch{study_key}_m{b_num}_r{len(measure.events) + 1}",
                        voice="1",
                        staff=1,
                        onset=cursor,
                        duration=dur_q,
                        pitches=[],
                        ornaments=orn_list,
                    )
                )
            else:
                pitched_counter += 1
                ev_id = f"ch{study_key}_n{pitched_counter}"
                midi = int(item["m"])
                step_idx = int(item["s"])
                alter = int(item.get("a", 0))
                pitch = Pitch.from_step_index(step_idx, alter)
                pitch.midi = midi
                arts = [str(item["art"])] if item.get("art") else []
                orns = [str(item["orn"])] if item.get("orn") else []
                tie_start = bool(item.get("tie"))
                measure.events.append(
                    NoteEvent(
                        id=ev_id,
                        voice="1",
                        staff=1,
                        onset=cursor,
                        duration=dur_q,
                        pitches=[pitch],
                        tie_start=tie_start,
                        articulations=arts,
                        ornaments=orns,
                        explicit_accidental=bool(item.get("ex")),
                    )
                )
                note_ref[(b_num, pos_in_bar)] = (ev_id, cursor)
                pos_in_bar += 1
            cursor += dur_q
        measures.append(measure)

    # Mark matching tie_stop on the event immediately following tie_start
    all_pitched = [ev for m in measures for ev in m.events if not ev.is_rest]
    for i in range(len(all_pitched) - 1):
        if all_pitched[i].tie_start and all_pitched[i + 1].pitches[0].midi == all_pitched[i].pitches[0].midi:
            all_pitched[i + 1].tie_stop = True

    slurs: list[SlurSpan] = []
    for slur_spec in data.get("barSlurs", []) or []:
        if len(slur_spec) < 2:
            continue
        a_ref = note_ref.get((int(slur_spec[0][0]), int(slur_spec[0][1])))
        b_ref = note_ref.get((int(slur_spec[1][0]), int(slur_spec[1][1])))
        if a_ref and b_ref:
            slurs.append(SlurSpan(start_event_id=a_ref[0], end_event_id=b_ref[0], voice="1", staff=1))

    dynamics: list[DynamicMark] = []
    for dyn_spec in data.get("barDynamics", []) or []:
        if len(dyn_spec) < 3:
            continue
        b_num, pos, mark = int(dyn_spec[0]), int(dyn_spec[1]), str(dyn_spec[2]).lower()
        ref = note_ref.get((b_num, pos))
        onset_q = ref[1] if ref else Fraction(0)
        dynamics.append(DynamicMark(measure=b_num, onset=onset_q, mark=mark))

    expressions: list[ExpressionMark] = []
    tempo_marks = _parse_tempo_mark(tempo_text)
    for ex_spec in data.get("barExpressions", []) or []:
        if len(ex_spec) < 3:
            continue
        b_num, pos, text = int(ex_spec[0]), int(ex_spec[1]), str(ex_spec[2])
        above = bool(ex_spec[3]) if len(ex_spec) > 3 else False
        ref = note_ref.get((b_num, pos))
        onset_q = ref[1] if ref else Fraction(0)
        expressions.append(ExpressionMark(measure=b_num, onset=onset_q, text=text, above=above))
        low = text.lower()
        if any(k in low for k in ("rit", "rall", "reten", "allarg")):
            tempo_marks.append(TempoMark(measure=b_num, onset=onset_q, text=text, curve="rit", target_ratio=0.72))
        elif any(k in low for k in ("string", "accel")):
            tempo_marks.append(TempoMark(measure=b_num, onset=onset_q, text=text, curve="accel", target_ratio=1.2))
        elif "a tempo" in low or "tempo i" in low:
            tempo_marks.append(TempoMark(measure=b_num, onset=onset_q, text=text))

    part = Part(
        id="P1",
        name="Bb Trumpet",
        instrument="trumpet_bb",
        midi_channel=0,
        midi_program=56,
        transpose_semitones=-2,
        staves=1,
        measures=measures,
        slurs=slurs,
        dynamics=dynamics,
        expressions=expressions,
    )
    return ScoreIR(
        title=title,
        composer="Theo Charlier",
        source={"format": "trompetbox_charlier", "path": str(src_path), "study": str(study_key)},
        tempo_marks=tempo_marks or [TempoMark(measure=1, onset=Fraction(0), bpm=96.0)],
        parts=[part],
    )


def import_charlier_js(path: Union[str, Path], study_key: Union[str, int, None] = None) -> ScoreIR:
    """Import a Charlier study from charlier-studyN.js or charlier-studies-*.js."""
    src_path = Path(path)
    text = src_path.read_text(encoding="utf-8")

    # Single study file: const CHARLIER_STUDY_2_DATA = {...};
    single_m = re.search(r"const\s+CHARLIER_STUDY_(\d+)_DATA\s*=", text)
    if single_m:
        key = str(study_key if study_key is not None else single_m.group(1))
        data = _extract_js_object(text, r"const\s+CHARLIER_STUDY_\d+_DATA\s*=")
        # Attach optional header comment metadata (e.g. tempo / title)
        return _build_score_from_charlier_data(data, key, src_path)

    # Multi study bundle: const CHARLIER_STUDIES_8_22 = {...};
    bundle_m = re.search(r"const\s+CHARLIER_STUDIES_[0-9_]+\s*=", text)
    if bundle_m:
        bundle = _extract_js_object(text, r"const\s+CHARLIER_STUDIES_[0-9_]+\s*=")
        if study_key is None:
            key = next(iter(bundle.keys()))
        else:
            key = str(study_key)
        if key not in bundle:
            raise KeyError(f"Study {key!r} not found in {src_path}. Available: {sorted(bundle.keys())}")
        return _build_score_from_charlier_data(bundle[key], key, src_path)

    raise ValueError(f"Unrecognized Charlier JS format in {src_path}")


def import_arban_dsl(
    staves: list[str],
    fifths: int = 0,
    options: dict[str, Any] | None = None,
    title: str = "Arban Exercise",
) -> ScoreIR:
    """Python port of TrompetBox compileArbanExercise() into ScoreIR."""
    opts = dict(options or {})
    key_changes = {int(k): int(v) for k, v in (opts.get("keyChanges") or {}).items()}
    meter_opt = opts.get("meter", [4, 4])
    if isinstance(meter_opt, list) and len(meter_opt) == 2:
        meter = (int(meter_opt[0]), int(meter_opt[1]))
    else:
        meter = (int(meter_opt), 4)
    default_bq = Fraction(3, 2) if meter[1] == 8 and meter[0] % 3 == 0 else Fraction(1)
    beat_q = to_fraction(opts.get("beatQuarter", default_bq))
    unit = to_fraction(opts.get("unit", Fraction(1, 4)))
    default_rhythm = opts.get("rhythm")

    current_fifths = fifths
    sig = _key_signature_map(current_fifths)
    all_bars: list[tuple[str, bool]] = []
    for staff_str in staves:
        chunks = staff_str.split("|")
        for idx, chunk in enumerate(chunks):
            all_bars.append((chunk, idx == 0 and bool(all_bars)))

    measures: list[Measure] = []
    written_refs: list[tuple[int, Fraction, str]] = []
    pending_tie_from: dict[int, NoteEvent] = {}

    for b_idx, (bar_str, is_new_sys) in enumerate(all_bars):
        b_num = b_idx + 1
        ks: KeySignature | None = None
        if b_num == 1:
            ks = KeySignature(fifths=fifths)
        elif b_num in key_changes:
            current_fifths = key_changes[b_num]
            sig = _key_signature_map(current_fifths)
            ks = KeySignature(fifths=current_fifths)

        measure = Measure(
            number=b_num,
            time_signature=TimeSignature(meter[0], meter[1], opts.get("meterSymbol")) if b_num == 1 else None,
            key_signature=ks,
            new_system=is_new_sys,
        )

        if "/" in bar_str:
            rhythm_str, content_str = bar_str.strip().split("/", 1)
        else:
            rhythm_str, content_str = default_rhythm, bar_str

        tokens = content_str.strip().split()
        if rhythm_str and len(rhythm_str) != len(tokens):
            raise ValueError(f"Rhythm length mismatch in {title}, bar {b_num}")

        bar_acc: dict[tuple[str, int], int] = {}
        cursor = Fraction(0)
        for pos, token in enumerate(tokens):
            m = _ARBAN_TOKEN_RE.match(token)
            if not m:
                raise ValueError(f"Invalid Arban token {token!r} in {title}, bar {b_num}")
            _, letter_raw, acc_str, oct_str, val_str, mark, _, tie_flag = m.groups()
            letter = letter_raw.upper()
            octave = int(oct_str) if oct_str else (4 if letter_raw == letter else 5)
            dur_beats = (
                Fraction(int(rhythm_str[pos], 36)) * unit
                if rhythm_str
                else Fraction(int(val_str)) if val_str else Fraction(1)
            )
            dur_q = _clean_tuplet_duration(dur_beats, beat_q)

            if letter == "R":
                measure.events.append(
                    NoteEvent(
                        id=f"arb_m{b_num}_r{pos + 1}",
                        voice="1",
                        staff=1,
                        onset=cursor,
                        duration=dur_q,
                        pitches=[],
                    )
                )
            else:
                w_idx = len(written_refs)
                if acc_str:
                    alter = {"#": 1, "b": -1, "n": 0}[acc_str]
                    bar_acc[(letter, octave)] = alter
                else:
                    alter = bar_acc.get((letter, octave), sig.get(letter, 0))
                pitch = Pitch.from_components(letter, alter, octave)
                arts = [_ARBAN_EFFECTS[mark]] if mark else []
                ev_id = f"arb_n{w_idx}"
                tie_stop = pitch.midi in pending_tie_from
                if tie_stop:
                    pending_tie_from.pop(pitch.midi)
                ev = NoteEvent(
                    id=ev_id,
                    voice="1",
                    staff=1,
                    onset=cursor,
                    duration=dur_q,
                    pitches=[pitch],
                    tie_start=bool(tie_flag),
                    tie_stop=tie_stop,
                    articulations=arts,
                    explicit_accidental=bool(acc_str),
                )
                if tie_flag:
                    pending_tie_from[pitch.midi] = ev
                measure.events.append(ev)
                written_refs.append((b_num, cursor, ev_id))
            cursor += dur_q

        if b_num == 1 and cursor < TimeSignature(meter[0], meter[1]).measure_quarters - Fraction(1, 16):
            measure.implicit_pickup = True
        measures.append(measure)

    # Apply Da Capo marker if specified
    if opts.get("daCapo"):
        dc_bar = int(opts["daCapo"])
        if 1 <= dc_bar <= len(measures):
            measures[dc_bar - 1].navigation.append("fine")
        if measures:
            measures[-1].navigation.append("da_capo")

    slurs: list[SlurSpan] = []
    for sl in opts.get("slurs", []) or []:
        if len(sl) >= 2:
            a_i, b_i = int(sl[0]), int(sl[1])
            if 0 <= a_i < len(written_refs) and 0 <= b_i < len(written_refs):
                slurs.append(SlurSpan(start_event_id=written_refs[a_i][2], end_event_id=written_refs[b_i][2]))

    dynamics: list[DynamicMark] = []
    for k, mark in (opts.get("dynamics") or {}).items():
        idx = int(k)
        if 0 <= idx < len(written_refs):
            b_num, onset_q, _ = written_refs[idx]
            dynamics.append(DynamicMark(measure=b_num, onset=onset_q, mark=str(mark).lower()))

    hairpins: list[HairpinSpan] = []
    for hp in opts.get("hairpins", []) or []:
        if len(hp) >= 3:
            a_i, b_i, kind = int(hp[0]), int(hp[1]), str(hp[2]).lower()
            if 0 <= a_i < len(written_refs) and 0 <= b_i < len(written_refs):
                hairpins.append(
                    HairpinSpan(
                        start_measure=written_refs[a_i][0],
                        start_onset=written_refs[a_i][1],
                        end_measure=written_refs[b_i][0],
                        end_onset=written_refs[b_i][1],
                        kind="dim" if kind.startswith("dim") else "cresc",
                    )
                )

    ev_by_id = {ev.id: ev for m in measures for ev in m.events}
    for k, orn in (opts.get("ornaments") or {}).items():
        idx = int(k)
        if 0 <= idx < len(written_refs):
            ev = ev_by_id[written_refs[idx][2]]
            o_name = str(orn)
            if o_name not in ev.ornaments:
                ev.ornaments.append(o_name)

    for k, tokens in (opts.get("graces") or {}).items():
        idx = int(k)
        if 0 <= idx < len(written_refs):
            ev = ev_by_id[written_refs[idx][2]]
            for tok in tokens:
                ev.graces.append(GraceNote(pitches=[Pitch.from_name(str(tok))], slash=True, duration=Fraction(1, 16)))

    for idx in opts.get("breaths", []) or []:
        i = int(idx)
        if 0 <= i < len(written_refs):
            ev_by_id[written_refs[i][2]].breath_after = True

    expressions: list[ExpressionMark] = []
    for k, ex in (opts.get("expressions") or {}).items():
        idx = int(k)
        if 0 <= idx < len(written_refs):
            b_num, onset_q, _ = written_refs[idx]
            if isinstance(ex, dict):
                expressions.append(
                    ExpressionMark(measure=b_num, onset=onset_q, text=str(ex.get("text", "")), above=bool(ex.get("above")))
                )
            else:
                expressions.append(ExpressionMark(measure=b_num, onset=onset_q, text=str(ex)))

    tempo_marks = _parse_tempo_mark(opts.get("tempo"))
    if not tempo_marks:
        tempo_marks = [TempoMark(measure=1, onset=Fraction(0), bpm=100.0)]

    part = Part(
        id="P1",
        name="Bb Trumpet",
        instrument="trumpet_bb",
        midi_channel=0,
        midi_program=56,
        transpose_semitones=-2,
        staves=1,
        measures=measures,
        slurs=slurs,
        dynamics=dynamics,
        hairpins=hairpins,
        expressions=expressions,
    )
    return ScoreIR(
        title=opts.get("title") or title,
        composer="Jean-Baptiste Arban",
        source={"format": "trompetbox_arban_dsl"},
        tempo_marks=tempo_marks,
        parts=[part],
    )
