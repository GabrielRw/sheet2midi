"""MusicXML (.xml, .musicxml, .mxl) parser into universal ScoreIR."""

from __future__ import annotations

import re
from fractions import Fraction
from pathlib import Path
from typing import Union
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from ..profiles import resolve_profile
from ..schema import (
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
)

_NOTE_TYPE_QUARTERS: dict[str, Fraction] = {
    "maxima": Fraction(32),
    "long": Fraction(16),
    "breve": Fraction(8),
    "whole": Fraction(4),
    "half": Fraction(2),
    "quarter": Fraction(1),
    "eighth": Fraction(1, 2),
    "16th": Fraction(1, 4),
    "32nd": Fraction(1, 8),
    "64th": Fraction(1, 16),
    "128th": Fraction(1, 32),
}

_ARTICULATION_TAGS: dict[str, str] = {
    "staccato": "staccato",
    "staccatissimo": "staccatissimo",
    "spiccato": "staccatissimo",
    "tenuto": "tenuto",
    "accent": "accent",
    "strong-accent": "marcato",
    "detached-legato": "portato",
}

_ORNAMENT_TAGS: dict[str, str] = {
    "trill-mark": "trill",
    "turn": "turn",
    "inverted-turn": "inverted_turn",
    "delayed-turn": "turn",
    "mordent": "mordent",
    "inverted-mordent": "inverted_mordent",
}

_TEMPO_WORD_RE = re.compile(
    r"\b(grave|largo|larghetto|adagio|andante|andantino|moderato|allegretto|allegro|vivace|presto|prestissimo|"
    r"rit\.?|ritardando|rall\.?|rallentando|allargando|stringendo|accel\.?|accelerando|"
    r"meno mosso|poco meno|più mosso|piu mosso|a tempo|tempo i|tempo primo|stesso tempo)\b|i°\s*tempo",
    re.IGNORECASE,
)

_NEGATED_TEMPO_RE = re.compile(
    r"\b(?:sans|senza|non)\s+(?:ralentir|rall\.?|rit\.?|ritardando|string\.?|stringendo|accel\.?|accelerando|allarg\.?)",
    re.IGNORECASE,
)

_CURVE_WORD_RE = re.compile(
    r"\b(rit\.?|ritardando|rall\.?|rallentando|allargando|stringendo|accel\.?|accelerando)\b",
    re.IGNORECASE,
)

_METRONOME_TEXT_RE = re.compile(r"(?:M\.?\s*M\.?|=\s*)(\d+(?:\.\d+)?)", re.IGNORECASE)


def _strip_ns(tag: str) -> str:
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def _read_xml_root(path: Path) -> ET.Element:
    suffix = path.suffix.lower()
    if suffix == ".mxl":
        with ZipFile(path, "r") as zf:
            names = zf.namelist()
            target_name: str | None = None
            if "META-INF/container.xml" in names:
                container = ET.fromstring(zf.read("META-INF/container.xml"))
                for elem in container.iter():
                    if _strip_ns(elem.tag) == "rootfile":
                        full_path = elem.get("full-path")
                        if full_path and full_path in names:
                            target_name = full_path
                            break
            if target_name is None:
                xml_candidates = [
                    n for n in names
                    if n.lower().endswith(".xml") and not n.upper().startswith("META-INF/")
                ]
                if not xml_candidates:
                    raise ValueError(f"No MusicXML score file found inside {path}")
                target_name = xml_candidates[0]
            data = zf.read(target_name)
            return ET.fromstring(data)
    return ET.fromstring(path.read_bytes())


def _beat_unit_from_name(name: str | None, dotted: bool = False) -> Fraction:
    base = _NOTE_TYPE_QUARTERS.get((name or "quarter").lower(), Fraction(1))
    if dotted:
        base *= Fraction(3, 2)
    return base


def _note_duration_from_element(note_el: ET.Element, divisions: int) -> Fraction:
    dur_text = note_el.findtext("duration")
    if dur_text is not None and divisions > 0:
        try:
            raw = int(float(dur_text.strip()))
            if raw > 0:
                return Fraction(raw, divisions)
        except ValueError:
            pass
    type_text = note_el.findtext("type")
    exact = _NOTE_TYPE_QUARTERS.get((type_text or "").strip().lower())
    if exact is not None:
        dots = len(note_el.findall("dot"))
        if dots:
            mult = sum(Fraction(1, 2 ** i) for i in range(dots + 1))
            exact *= mult
        tm = note_el.find("time-modification")
        if tm is not None:
            actual = int(tm.findtext("actual-notes", "1"))
            normal = int(tm.findtext("normal-notes", "1"))
            if actual > 0 and normal > 0:
                exact *= Fraction(normal, actual)
        return exact
    return Fraction(0)


def _parse_pitch(pitch_el: ET.Element) -> Pitch:
    step = (pitch_el.findtext("step") or "C").strip().upper()
    octave = int(pitch_el.findtext("octave", "4").strip())
    alter_text = pitch_el.findtext("alter")
    alter = int(round(float(alter_text))) if alter_text is not None else 0
    return Pitch.from_components(step, alter, octave)


def _parse_part_list(root: ET.Element) -> dict[str, dict[str, Union[str, int]]]:
    meta: dict[str, dict[str, Union[str, int]]] = {}
    part_list = root.find("part-list")
    if part_list is None:
        return meta
    for sp in part_list.findall("score-part"):
        pid = sp.get("id")
        if not pid:
            continue
        name = (sp.findtext("part-name") or pid).strip()
        info: dict[str, Union[str, int]] = {"name": name, "channel": 0, "program": 0}
        midi_inst = sp.find("midi-instrument")
        if midi_inst is not None:
            ch = midi_inst.findtext("midi-channel")
            prog = midi_inst.findtext("midi-program")
            if ch is not None:
                try:
                    info["channel"] = max(0, min(15, int(ch) - 1))
                except ValueError:
                    pass
            if prog is not None:
                try:
                    info["program"] = max(0, min(127, int(prog) - 1))
                except ValueError:
                    pass
        inst_name = sp.findtext("score-instrument/instrument-name")
        if inst_name:
            info["instrument_name"] = inst_name.strip()
        meta[pid] = info
    return meta


def _curve_kind_from_text(text: str) -> str | None:
    if _NEGATED_TEMPO_RE.search(text):
        return None
    low = text.lower()
    if any(k in low for k in ("rit", "rall", "allarg", "reten", "slarg")):
        return "rit"
    if any(k in low for k in ("accel", "string")):
        return "accel"
    return None


def load_musicxml(path: Union[str, Path]) -> ScoreIR:
    """Parse a MusicXML (.xml, .musicxml, or .mxl) file into a ScoreIR."""
    src_path = Path(path)
    root = _read_xml_root(src_path)

    # Extract title and composer
    title = root.findtext("work/work-title") or root.findtext("movement-title") or src_path.stem
    title = title.strip()
    composer: str | None = None
    for creator in root.findall("identification/creator"):
        if (creator.get("type") or "").lower() == "composer" and creator.text:
            composer = creator.text.strip()
            break

    part_meta = _parse_part_list(root)
    tempo_marks: list[TempoMark] = []
    parts: list[Part] = []

    for part_idx, part_el in enumerate(root.findall("part")):
        pid = part_el.get("id") or f"P{part_idx + 1}"
        info = part_meta.get(pid, {"name": pid, "channel": part_idx % 16, "program": 0})
        part_name = str(info.get("name", pid))
        inst_hint = str(info.get("instrument_name") or part_name)
        profile = resolve_profile(inst_hint)

        channel = int(info.get("channel", part_idx % 16))
        if part_idx > 0 and channel == 0 and all(p.midi_channel != part_idx % 16 for p in parts):
            channel = part_idx % 16
        if channel == 9:
            channel = (channel + 1) % 16
        program = int(info.get("program", profile.gm_program))

        part = Part(
            id=pid,
            name=part_name,
            instrument=profile.name,
            midi_channel=channel,
            midi_program=program,
            transpose_semitones=profile.transpose_semitones,
            staves=1,
        )

        divisions = 1
        event_counter = 0
        # Open slur stacks keyed by (slur_number, staff)
        open_slurs: dict[tuple[str, int], str] = {}
        # Open hairpin anchors keyed by (wedge_number, staff)
        open_hairpins: dict[tuple[str, int], tuple[int, Fraction, str]] = {}
        # Track active grace notes per (voice, staff)
        pending_graces: dict[tuple[str, int], list[GraceNote]] = {}
        # Track last non rest event per (voice, staff) for chord merging
        last_event_at: dict[tuple[str, int, Fraction], NoteEvent] = {}
        seen_transpose = False
        active_pedal_down: set[int] = set()

        for m_idx, m_el in enumerate(part_el.findall("measure"), start=1):
            raw_num = m_el.get("number")
            try:
                m_num = int(re.sub(r"[^0-9]", "", raw_num or "")) if raw_num else m_idx
            except ValueError:
                m_num = m_idx
            if m_num <= 0:
                m_num = m_idx

            measure = Measure(
                number=m_num,
                implicit_pickup=(m_el.get("implicit", "").lower() == "yes"),
            )

            cursor = Fraction(0)
            for child in m_el:
                tag = _strip_ns(child.tag)

                if tag == "print":
                    if child.get("new-system", "").lower() == "yes":
                        measure.new_system = True

                elif tag == "attributes":
                    div_text = child.findtext("divisions")
                    if div_text is not None:
                        try:
                            divisions = max(1, int(float(div_text.strip())))
                        except ValueError:
                            pass
                    staves_text = child.findtext("staves")
                    if staves_text is not None:
                        try:
                            part.staves = max(part.staves, int(staves_text.strip()))
                        except ValueError:
                            pass
                    key_el = child.find("key")
                    if key_el is not None:
                        fifths = int(key_el.findtext("fifths", "0").strip())
                        mode = (key_el.findtext("mode") or "major").strip().lower()
                        measure.key_signature = KeySignature(fifths=fifths, mode=mode)
                    time_el = child.find("time")
                    if time_el is not None:
                        beats_text = time_el.findtext("beats")
                        beat_type_text = time_el.findtext("beat-type")
                        if beats_text and beat_type_text:
                            beat_tokens = [tok.strip() for tok in beats_text.strip().split("+") if tok.strip()]
                            num = sum(int(tok) for tok in beat_tokens) if beat_tokens else 4
                            den = int(beat_type_text.strip())
                            sym = time_el.get("symbol")
                            measure.time_signature = TimeSignature(numerator=num, denominator=den, symbol=sym)
                    trans_el = child.find("transpose")
                    if trans_el is not None and not seen_transpose:
                        chrom = trans_el.findtext("chromatic")
                        oct_chg = trans_el.findtext("octave-change")
                        if chrom is not None:
                            semis = int(float(chrom.strip()))
                            if oct_chg is not None:
                                semis += 12 * int(float(oct_chg.strip()))
                            part.transpose_semitones = semis
                            seen_transpose = True

                elif tag == "backup":
                    dur = int(float(child.findtext("duration", "0")))
                    cursor = max(Fraction(0), cursor - Fraction(dur, divisions))

                elif tag == "forward":
                    dur = int(float(child.findtext("duration", "0")))
                    cursor += Fraction(dur, divisions)

                elif tag == "direction":
                    offset_text = child.findtext("offset")
                    dir_onset = cursor
                    if offset_text is not None:
                        try:
                            dir_onset = max(Fraction(0), cursor + Fraction(int(float(offset_text)), divisions))
                        except ValueError:
                            pass
                    staff_text = child.findtext("staff")
                    dir_staff = int(staff_text) if staff_text is not None else None

                    dir_met_bpm: float | None = None
                    dir_met_unit: Fraction = Fraction(1)
                    dir_sound_bpm: float | None = None
                    dir_words_bpm: float | None = None
                    dir_words_texts: list[str] = []
                    dir_curve: str | None = None

                    for dir_type in child.findall("direction-type"):
                        # Dynamics
                        dyn_el = dir_type.find("dynamics")
                        if dyn_el is not None:
                            for d_child in dyn_el:
                                d_tag = _strip_ns(d_child.tag).lower()
                                if d_tag and d_tag != "other-dynamics":
                                    part.dynamics.append(
                                        DynamicMark(measure=m_num, onset=dir_onset, mark=d_tag, staff=dir_staff)
                                    )
                                elif d_tag == "other-dynamics" and d_child.text:
                                    part.dynamics.append(
                                        DynamicMark(
                                            measure=m_num,
                                            onset=dir_onset,
                                            mark=d_child.text.strip().lower(),
                                            staff=dir_staff,
                                        )
                                    )

                        # Wedges / hairpins
                        wedge_el = dir_type.find("wedge")
                        if wedge_el is not None:
                            w_type = (wedge_el.get("type") or "").lower()
                            w_num = wedge_el.get("number", "1")
                            w_key = (w_num, dir_staff or 1)
                            if w_type in ("crescendo", "diminuendo"):
                                kind = "cresc" if w_type == "crescendo" else "dim"
                                open_hairpins[w_key] = (m_num, dir_onset, kind)
                            elif w_type == "stop" and w_key in open_hairpins:
                                sm, so, kind = open_hairpins.pop(w_key)
                                part.hairpins.append(
                                    HairpinSpan(
                                        start_measure=sm,
                                        start_onset=so,
                                        end_measure=m_num,
                                        end_onset=dir_onset,
                                        kind=kind,
                                        staff=dir_staff,
                                    )
                                )

                        # Pedal
                        pedal_el = dir_type.find("pedal")
                        if pedal_el is not None:
                            p_type = (pedal_el.get("type") or "").lower()
                            mapped = {"start": "down", "stop": "up", "change": "change", "continue": "down"}.get(p_type)
                            if mapped:
                                part.pedals.append(PedalEvent(measure=m_num, onset=dir_onset, kind=mapped))
                                if mapped == "down":
                                    active_pedal_down.add(dir_staff or 1)
                                elif mapped == "up":
                                    active_pedal_down.discard(dir_staff or 1)

                        # Metronome
                        met_el = dir_type.find("metronome")
                        if met_el is not None and part_idx == 0:
                            per_min_text = met_el.findtext("per-minute")
                            bu_name = met_el.findtext("beat-unit")
                            bu_dotted = met_el.find("beat-unit-dot") is not None
                            if per_min_text is not None:
                                try:
                                    bpm = float(re.sub(r"[^0-9.]", "", per_min_text))
                                    if bpm > 0:
                                        dir_met_bpm = bpm
                                        dir_met_unit = _beat_unit_from_name(bu_name, bu_dotted)
                                except ValueError:
                                    pass

                        # Words (tempo markings & expressions)
                        for words_el in dir_type.findall("words"):
                            text = (words_el.text or "").strip()
                            if not text:
                                continue
                            part.expressions.append(
                                ExpressionMark(
                                    measure=m_num,
                                    onset=dir_onset,
                                    text=text,
                                    above=(child.get("placement", "").lower() == "above"),
                                )
                            )
                            if part_idx == 0 and not _NEGATED_TEMPO_RE.search(text):
                                curve = _curve_kind_from_text(text)
                                mm_match = _METRONOME_TEXT_RE.search(text)
                                if mm_match:
                                    dir_words_bpm = float(mm_match.group(1))
                                    dir_words_texts.append(text)
                                elif _TEMPO_WORD_RE.search(text):
                                    dir_words_texts.append(text)
                                    if curve is not None:
                                        dir_curve = curve

                        # Segno / Coda direction symbols
                        if dir_type.find("segno") is not None and "segno" not in measure.navigation:
                            measure.navigation.append("segno")
                        if dir_type.find("coda") is not None and "coda" not in measure.navigation:
                            measure.navigation.append("coda")

                    # Sound attributes (tempo, navigation)
                    sound_el = child.find("sound")
                    if sound_el is not None:
                        if part_idx == 0 and sound_el.get("tempo") is not None:
                            try:
                                bpm = float(sound_el.get("tempo") or "0")
                                if bpm > 0:
                                    dir_sound_bpm = bpm
                            except ValueError:
                                pass
                        if sound_el.get("dacapo", "").lower() == "yes" and "da_capo" not in measure.navigation:
                            measure.navigation.append("da_capo")
                        if sound_el.get("dalsegno") and "dal_segno" not in measure.navigation:
                            measure.navigation.append("dal_segno")
                        if sound_el.get("fine", "").lower() == "yes" and "fine" not in measure.navigation:
                            measure.navigation.append("fine")
                        if sound_el.get("tocoda") and "to_coda" not in measure.navigation:
                            measure.navigation.append("to_coda")

                    if part_idx == 0:
                        chosen_bpm = (
                            dir_met_bpm
                            if dir_met_bpm is not None
                            else (dir_sound_bpm if dir_sound_bpm is not None else dir_words_bpm)
                        )
                        chosen_unit = dir_met_unit if dir_met_bpm is not None else Fraction(1)
                        combined_text = " ".join(dir_words_texts).strip() or None
                        if chosen_bpm is not None or combined_text is not None or dir_curve is not None:
                            tempo_marks.append(
                                TempoMark(
                                    measure=m_num,
                                    onset=dir_onset,
                                    bpm=chosen_bpm,
                                    beat_unit=chosen_unit,
                                    text=combined_text,
                                    curve=dir_curve,
                                    target_ratio=0.72 if dir_curve == "rit" else (1.22 if dir_curve == "accel" else None),
                                )
                            )

                elif tag == "barline":
                    loc = (child.get("location") or "right").strip().lower()
                    bar_style = (child.findtext("bar-style") or "").strip().lower()
                    if loc == "right" and bar_style in ("light-light", "light-heavy", "heavy-light", "heavy-heavy"):
                        measure.double_barline = True
                    rep = child.find("repeat")
                    if rep is not None:
                        direction = (rep.get("direction") or "").lower()
                        if direction == "forward":
                            measure.repeat_start = True
                        elif direction == "backward":
                            measure.repeat_end = True
                            times_attr = rep.get("times")
                            if times_attr:
                                try:
                                    measure.repeat_times = max(2, int(times_attr))
                                except ValueError:
                                    pass
                    ending = child.find("ending")
                    if ending is not None and (ending.get("type") or "").lower() == "start":
                        num_str = ending.get("number") or ""
                        voltas: list[int] = []
                        for tok in re.split(r"[,\s]+", num_str.strip()):
                            if tok.isdigit():
                                voltas.append(int(tok))
                        if voltas:
                            measure.volta = voltas

                elif tag == "note":
                    voice = (child.findtext("voice") or "1").strip()
                    staff_text = child.findtext("staff")
                    staff = int(staff_text.strip()) if staff_text is not None else 1
                    is_chord = child.find("chord") is not None
                    grace_el = child.find("grace")
                    pitch_el = child.find("pitch")
                    is_rest = child.find("rest") is not None or pitch_el is None

                    if grace_el is not None:
                        if pitch_el is not None:
                            slash = grace_el.get("slash", "yes").lower() != "no"
                            g_dur = Fraction(1, 16) if slash else Fraction(1, 4)
                            g_note = GraceNote(pitches=[_parse_pitch(pitch_el)], slash=slash, duration=g_dur)
                            pending_graces.setdefault((voice, staff), []).append(g_note)
                        continue

                    duration = _note_duration_from_element(child, divisions)
                    if duration <= 0:
                        continue

                    # Chord note merges into previous event at the same (voice, staff, onset)
                    if is_chord and pitch_el is not None:
                        prev_ev: NoteEvent | None = None
                        for candidate in reversed(measure.events):
                            if candidate.voice == voice and candidate.staff == staff and not candidate.is_rest:
                                prev_ev = candidate
                                break
                        if prev_ev is not None:
                            chord_ties = {(t.get("type") or "").lower() for t in child.findall("tie")}
                            ch_nots = child.find("notations")
                            if ch_nots is not None:
                                for tied_el in ch_nots.findall("tied"):
                                    t_type = (tied_el.get("type") or "").lower()
                                    if t_type:
                                        chord_ties.add(t_type)
                            # Move any event level flags on the anchor pitch before clearing them
                            if prev_ev.pitches and (prev_ev.tie_start or prev_ev.tie_stop):
                                if prev_ev.tie_start:
                                    prev_ev.pitches[0].tie_start = True
                                if prev_ev.tie_stop:
                                    prev_ev.pitches[0].tie_stop = True
                                prev_ev.tie_start = False
                                prev_ev.tie_stop = False
                            chord_pitch = _parse_pitch(pitch_el)
                            chord_pitch.tie_start = "start" in chord_ties
                            chord_pitch.tie_stop = "stop" in chord_ties
                            prev_ev.pitches.append(chord_pitch)
                            continue

                    event_counter += 1
                    ev_id = f"{pid}_m{m_num}_n{event_counter}"
                    pitches = [] if (is_rest or pitch_el is None) else [_parse_pitch(pitch_el)]
                    tie_types = {(t.get("type") or "").lower() for t in child.findall("tie")}
                    articulations: list[str] = []
                    ornaments: list[str] = []
                    breath_after = False
                    caesura_after = False

                    notations = child.find("notations")
                    if notations is not None:
                        for slur_el in notations.findall("slur"):
                            s_type = (slur_el.get("type") or "").lower()
                            s_num = slur_el.get("number", "1")
                            s_key = (s_num, staff)
                            if s_type == "start":
                                open_slurs[s_key] = ev_id
                            elif s_type == "stop" and s_key in open_slurs:
                                start_id = open_slurs.pop(s_key)
                                part.slurs.append(
                                    SlurSpan(start_event_id=start_id, end_event_id=ev_id, voice=voice, staff=staff)
                                )
                        art_el = notations.find("articulations")
                        if art_el is not None:
                            for ac in art_el:
                                a_tag = _strip_ns(ac.tag).lower()
                                if a_tag in _ARTICULATION_TAGS:
                                    mapped_art = _ARTICULATION_TAGS[a_tag]
                                    if mapped_art not in articulations:
                                        articulations.append(mapped_art)
                                elif a_tag == "breath-mark":
                                    breath_after = True
                                elif a_tag == "caesura":
                                    caesura_after = True
                        orn_el = notations.find("ornaments")
                        if orn_el is not None:
                            for oc in orn_el:
                                o_tag = _strip_ns(oc.tag).lower()
                                if o_tag in _ORNAMENT_TAGS:
                                    mapped_orn = _ORNAMENT_TAGS[o_tag]
                                    if mapped_orn not in ornaments:
                                        ornaments.append(mapped_orn)
                        if notations.find("fermata") is not None and "fermata" not in ornaments:
                            ornaments.append("fermata")
                        if notations.find("arpeggiate") is not None and "arpeggio" not in ornaments:
                            ornaments.append("arpeggio")
                        for tied_el in notations.findall("tied"):
                            t_type = (tied_el.get("type") or "").lower()
                            if t_type:
                                tie_types.add(t_type)

                    if pitches:
                        pitches[0].tie_start = "start" in tie_types
                        pitches[0].tie_stop = "stop" in tie_types

                    graces = pending_graces.pop((voice, staff), []) if not is_rest else []
                    lyric_text = child.findtext("lyric/text")
                    explicit_acc = child.find("accidental") is not None
                    tuplet: tuple[int, int] | None = None
                    tm_el = child.find("time-modification")
                    if tm_el is not None:
                        try:
                            act = int(tm_el.findtext("actual-notes") or "0")
                            norm = int(tm_el.findtext("normal-notes") or "0")
                            if act > 0 and norm > 0 and act != norm:
                                tuplet = (act, norm)
                        except ValueError:
                            tuplet = None

                    ev = NoteEvent(
                        id=ev_id,
                        voice=voice,
                        staff=staff,
                        onset=cursor,
                        duration=duration,
                        pitches=pitches,
                        tie_start=("start" in tie_types),
                        tie_stop=("stop" in tie_types),
                        articulations=articulations,
                        ornaments=ornaments,
                        graces=graces,
                        breath_after=breath_after,
                        caesura_after=caesura_after,
                        tuplet=tuplet,
                        explicit_accidental=explicit_acc,
                        lyric=lyric_text.strip() if lyric_text else None,
                    )
                    measure.events.append(ev)
                    if not is_rest:
                        last_event_at[(voice, staff, cursor)] = ev
                    cursor += duration

            part.measures.append(measure)

        parts.append(part)

    return ScoreIR(
        title=title,
        composer=composer,
        source={"format": "musicxml", "path": str(src_path)},
        tempo_marks=tempo_marks,
        parts=parts,
    )
