"""Clean room MusicXML structural sanitizer and multi page, multi part stitcher."""

from __future__ import annotations

import copy
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Union
from xml.etree import ElementTree as ET

from .homr_postprocess import restore_compound_duplets_xml

# Standard MusicXML child ordering inside <attributes>.
_ATTRIBUTES_ORDER: dict[str, int] = {
    "footnote": 0,
    "level": 1,
    "divisions": 2,
    "key": 3,
    "time": 4,
    "staves": 5,
    "part-symbol": 6,
    "instruments": 7,
    "clef": 8,
    "staff-details": 9,
    "transpose": 10,
    "directive": 11,
    "measure-style": 12,
}

_SINGLETON_ATTR_TAGS = frozenset({"divisions", "time", "staves", "part-symbol", "transpose"})

_COMPOUND_METERS = frozenset({
    (6, 8),
    (9, 8),
    (12, 8),
    (6, 4),
    (9, 4),
    (12, 4),
    (6, 16),
    (9, 16),
    (12, 16),
})

_SIMPLE_TO_COMPOUND_TRIPLET_METER: dict[tuple[int, int], tuple[int, int]] = {
    (2, 4): (6, 8),
    (3, 4): (9, 8),
    (4, 4): (12, 8),
}

_CANONICAL_METERS_BY_QUARTERS: dict[Fraction, tuple[int, int]] = {
    Fraction(3, 2): (3, 8),
    Fraction(2): (2, 4),
    Fraction(3): (3, 4),
    Fraction(4): (4, 4),
    Fraction(9, 2): (9, 8),
    Fraction(5): (5, 4),
    Fraction(6): (6, 4),
}


def _strip_ns(tag: str) -> str:
    return tag.split("}", 1)[1] if "}" in tag else tag


def _find_child(elem: ET.Element, name: str) -> ET.Element | None:
    for child in elem:
        if _strip_ns(child.tag) == name:
            return child
    return None


def _find_children(elem: ET.Element, name: str) -> list[ET.Element]:
    return [child for child in elem if _strip_ns(child.tag) == name]


def _child_text(elem: ET.Element, name: str) -> str | None:
    child = _find_child(elem, name)
    return child.text if child is not None else None


def _parse_int(text: str | None, default: int | None = None) -> int | None:
    if text is None:
        return default
    raw = text.strip()
    if not raw:
        return default
    try:
        return int(float(raw))
    except ValueError:
        return default


def _parse_beats_sum(text: str | None) -> int | None:
    if text is None:
        return None
    parts = [tok.strip() for tok in text.strip().split("+") if tok.strip()]
    if not parts:
        return None
    total = 0
    for tok in parts:
        val = _parse_int(tok)
        if val is None or val <= 0:
            return None
        total += val
    return total


def _parse_time_element(time_el: ET.Element) -> tuple[int, int] | None:
    b_el = _find_child(time_el, "beats")
    bt_el = _find_child(time_el, "beat-type")
    if b_el is None or bt_el is None:
        return None
    beats = _parse_beats_sum(b_el.text)
    beat_type = _parse_int(bt_el.text)
    if beats is None or beat_type is None or beat_type <= 0:
        return None
    return beats, beat_type


def _measure_expected_quarters(beats: int, beat_type: int) -> Fraction:
    return Fraction(beats * 4, beat_type)


def _measure_has_notes(measure: ET.Element) -> bool:
    return any(_strip_ns(ch.tag) == "note" for ch in measure)


def _measure_has_pitched_notes(measure: ET.Element) -> bool:
    for ch in measure:
        if _strip_ns(ch.tag) == "note" and _find_child(ch, "pitch") is not None:
            return True
    return False


def _is_whole_measure_rest_only(measure: ET.Element) -> bool:
    """Return True if all non grace notes in the measure are <rest measure='yes'/>."""
    saw_rest = False
    for ch in measure:
        if _strip_ns(ch.tag) != "note":
            continue
        if _find_child(ch, "grace") is not None:
            continue
        rest_el = _find_child(ch, "rest")
        if rest_el is None or (rest_el.get("measure") or "").lower() != "yes":
            return False
        saw_rest = True
    return saw_rest


def _primary_voice_quarters(measure: ET.Element, divisions: int) -> Fraction | None:
    """Compute the primary voice span in quarter notes for a measure."""
    if divisions <= 0:
        return None
    cursor = 0
    voice_max: dict[tuple[str, str], int] = {}
    first_key: tuple[str, str] | None = None
    for ch in measure:
        tag = _strip_ns(ch.tag)
        if tag == "backup":
            dur = _parse_int(_child_text(ch, "duration"), 0) or 0
            cursor = max(0, cursor - dur)
        elif tag == "forward":
            dur = _parse_int(_child_text(ch, "duration"), 0) or 0
            cursor += dur
        elif tag == "note":
            if _find_child(ch, "grace") is not None or _find_child(ch, "chord") is not None:
                continue
            d_el = _find_child(ch, "duration")
            dur = _parse_int(d_el.text if d_el is not None else None, 0) or 0
            v_el = _find_child(ch, "voice")
            s_el = _find_child(ch, "staff")
            voice = (v_el.text or "1").strip() if v_el is not None else "1"
            staff = (s_el.text or "1").strip() if s_el is not None else "1"
            end = cursor + dur
            cursor = end
            key = (voice, staff)
            if first_key is None:
                first_key = key
            voice_max[key] = max(voice_max.get(key, 0), end)
    if not voice_max:
        return None
    if ("1", "1") in voice_max:
        return Fraction(voice_max[("1", "1")], divisions)
    assert first_key is not None
    return Fraction(voice_max[first_key], divisions)


def _measure_max_staff_quarters(measure: ET.Element, divisions: int) -> Fraction | None:
    """Compute the maximum cursor end in quarter notes across all voices and staves."""
    if divisions <= 0:
        return None
    cursor = 0
    max_end = 0
    saw_event = False
    for ch in measure:
        tag = _strip_ns(ch.tag)
        if tag == "backup":
            dur = _parse_int(_child_text(ch, "duration"), 0) or 0
            cursor = max(0, cursor - dur)
        elif tag == "forward":
            dur = _parse_int(_child_text(ch, "duration"), 0) or 0
            cursor += dur
        elif tag == "note":
            if _find_child(ch, "grace") is not None or _find_child(ch, "chord") is not None:
                continue
            d_el = _find_child(ch, "duration")
            dur = _parse_int(d_el.text if d_el is not None else None, 0) or 0
            end = cursor + dur
            cursor = end
            max_end = max(max_end, end)
            saw_event = True
    if not saw_event:
        return None
    return Fraction(max_end, divisions)


def _measure_has_structural_barline(measure: ET.Element, *, location: str | None = None) -> bool:
    for bl in _find_children(measure, "barline"):
        bl_loc = (bl.get("location") or "right").strip().lower()
        if location is not None and bl_loc != location:
            continue
        style = (_child_text(bl, "bar-style") or "").strip().lower()
        if style in ("light-light", "light-heavy", "heavy-light"):
            return True
        if _find_child(bl, "repeat") is not None:
            return True
    return False


def _is_partial_bar_boundary(part_measures: list[list[ET.Element]], m_idx: int, common_len: int) -> bool:
    if m_idx == 0 or m_idx == common_len - 1:
        return True
    for ms in part_measures:
        if _measure_has_structural_barline(ms[m_idx]):
            return True
        if m_idx > 0 and _measure_has_structural_barline(ms[m_idx - 1], location="right"):
            return True
        if m_idx + 1 < common_len and _measure_has_structural_barline(ms[m_idx + 1], location="left"):
            return True
    return False


def _primary_voice_id(voices: set[str]) -> str | None:
    if not voices:
        return None
    return min(voices, key=lambda v: (0, int(v)) if v.isdigit() else (1, v))


def _merge_and_order_attributes(measure: ET.Element) -> None:
    """Merge leading <attributes> blocks and order child tags to match MusicXML schema."""
    leading_attrs: list[ET.Element] = []
    for ch in list(measure):
        tag = _strip_ns(ch.tag)
        if tag in ("note", "backup", "forward"):
            break
        if tag == "attributes":
            leading_attrs.append(ch)

    if len(leading_attrs) > 1:
        primary = leading_attrs[0]
        for extra in leading_attrs[1:]:
            for sub in list(extra):
                sub_tag = _strip_ns(sub.tag)
                if sub_tag in _SINGLETON_ATTR_TAGS:
                    old = _find_child(primary, sub_tag)
                    if old is not None:
                        primary.remove(old)
                elif sub_tag == "clef":
                    c_num = sub.get("number", "1")
                    for existing in _find_children(primary, "clef"):
                        if existing.get("number", "1") == c_num:
                            primary.remove(existing)
                primary.append(sub)
            measure.remove(extra)

    for attr in _find_children(measure, "attributes"):
        children = list(attr)
        indexed = list(enumerate(children))
        indexed.sort(key=lambda pair: (_ATTRIBUTES_ORDER.get(_strip_ns(pair[1].tag), 99), pair[0]))
        for c in children:
            attr.remove(c)
        for _, c in indexed:
            attr.append(c)


def _strip_stale_multiple_rest(measure: ET.Element) -> None:
    """Remove <multiple-rest> from non empty measures that contain pitched notes or multiple events."""
    note_count = sum(
        1
        for ch in measure
        if _strip_ns(ch.tag) == "note"
        and _find_child(ch, "grace") is None
        and _find_child(ch, "chord") is None
    )
    if not _measure_has_pitched_notes(measure) and note_count <= 1:
        return
    for attr in list(_find_children(measure, "attributes")):
        for ms in list(_find_children(attr, "measure-style")):
            for mr in list(_find_children(ms, "multiple-rest")):
                ms.remove(mr)
            if len(ms) == 0:
                attr.remove(ms)
        if len(attr) == 0:
            measure.remove(attr)


def _fold_empty_measures_in_part(part: ET.Element) -> None:
    """Fold empty barline or print only measures into adjacent measures."""
    measures = _find_children(part, "measure")
    if len(measures) <= 1:
        return

    idx = 0
    while idx < len(measures):
        m = measures[idx]
        if _measure_has_notes(m) or _find_child(m, "forward") is not None:
            idx += 1
            continue
        if len(measures) <= 1:
            break

        prev_m = measures[idx - 1] if idx > 0 else None
        next_m = measures[idx + 1] if idx + 1 < len(measures) else None

        carry_next: list[ET.Element] = []
        carry_prev: list[ET.Element] = []
        for ch in list(m):
            tag = _strip_ns(ch.tag)
            if tag == "barline":
                loc = (ch.get("location") or "right").strip().lower()
                if loc == "left" and next_m is not None:
                    carry_next.append(ch)
                elif prev_m is not None:
                    carry_prev.append(ch)
                elif next_m is not None:
                    carry_next.append(ch)
            elif tag in ("print", "attributes", "direction"):
                if next_m is not None:
                    carry_next.append(ch)
                elif prev_m is not None:
                    carry_prev.append(ch)

        if next_m is not None and carry_next:
            for offset, el in enumerate(carry_next):
                next_m.insert(offset, el)
            _merge_and_order_attributes(next_m)
        if prev_m is not None and carry_prev:
            for el in carry_prev:
                prev_m.append(el)

        part.remove(m)
        measures.pop(idx)


def _has_repeat_direction(measure: ET.Element, direction: str) -> bool:
    for bl in _find_children(measure, "barline"):
        rep = _find_child(bl, "repeat")
        if rep is not None and (rep.get("direction") or "").strip().lower() == direction:
            return True
    return False


def _normalize_right_forward_repeats(part: ET.Element) -> None:
    """Relocate misplaced right side forward repeats to the left barline of the next measure."""
    measures = _find_children(part, "measure")
    for idx in range(len(measures) - 1):
        cur_m = measures[idx]
        nxt_m = measures[idx + 1]
        for bl in list(_find_children(cur_m, "barline")):
            loc = (bl.get("location") or "right").strip().lower()
            if loc != "right":
                continue
            repeats = _find_children(bl, "repeat")
            fwd_reps = [r for r in repeats if (r.get("direction") or "").strip().lower() == "forward"]
            if not fwd_reps:
                continue
            bwd_reps = [r for r in repeats if (r.get("direction") or "").strip().lower() == "backward"]
            if not _has_repeat_direction(nxt_m, "forward"):
                left_bl = ET.Element("barline", {"location": "left"})
                bs = ET.SubElement(left_bl, "bar-style")
                bs.text = "heavy-light"
                rep_copy = copy.deepcopy(fwd_reps[0])
                left_bl.append(rep_copy)
                insert_at = 0
                for c_i, ch in enumerate(list(nxt_m)):
                    if _strip_ns(ch.tag) in ("print", "attributes"):
                        insert_at = c_i + 1
                    else:
                        break
                nxt_m.insert(insert_at, left_bl)
            for r in fwd_reps:
                bl.remove(r)
            if not bwd_reps and _find_child(bl, "ending") is None:
                cur_m.remove(bl)


def _deduplicate_volta_starts(part: ET.Element) -> None:
    """Remove duplicate consecutive volta ending start markers with the same ending number."""
    open_ending: str | None = None
    for m in _find_children(part, "measure"):
        seen_in_measure: set[tuple[str, str]] = set()
        for bl in list(_find_children(m, "barline")):
            for end_el in list(_find_children(bl, "ending")):
                e_type = (end_el.get("type") or "").strip().lower()
                e_num = (end_el.get("number") or "").strip()
                key = (e_num, e_type)
                if key in seen_in_measure:
                    bl.remove(end_el)
                    continue
                if e_type == "start":
                    if open_ending is not None and open_ending == e_num:
                        bl.remove(end_el)
                        continue
                    open_ending = e_num
                    seen_in_measure.add(key)
                elif e_type in ("stop", "discontinue"):
                    seen_in_measure.add(key)
                    if open_ending == e_num:
                        open_ending = None
            if len(bl) == 0:
                m.remove(bl)


def _repair_broken_opening_time(root: ET.Element) -> None:
    """Repair misread opening <time> when modal full measures strongly disagree with declared meter."""
    parts = _find_children(root, "part")
    if not parts:
        return

    declared_time: tuple[int, int] | None = None
    for part in parts:
        ms = _find_children(part, "measure")
        if not ms:
            continue
        attr = _find_child(ms[0], "attributes")
        if attr is not None:
            t_el = _find_child(attr, "time")
            if t_el is not None:
                declared_time = _parse_time_element(t_el)
                if declared_time is not None:
                    break
    if declared_time is None:
        return

    declared_beats, declared_type = declared_time
    declared_q = _measure_expected_quarters(declared_beats, declared_type)

    # Collect interior measure durations across all parts before the first mid page <time> change.
    segment_end_by_part: list[int] = []
    samples: list[Fraction] = []
    for part in parts:
        ms = _find_children(part, "measure")
        cur_div = 1
        seg_end = len(ms)
        for m_idx, m in enumerate(ms):
            attr = _find_child(m, "attributes")
            if attr is not None:
                d_el = _find_child(attr, "divisions")
                if d_el is not None:
                    d_val = _parse_int(d_el.text)
                    if d_val and d_val > 0:
                        cur_div = d_val
                if m_idx > 0 and _find_child(attr, "time") is not None:
                    seg_end = m_idx
                    break
        segment_end_by_part.append(seg_end)

        cur_div = 1
        for m_idx in range(seg_end):
            m = ms[m_idx]
            attr = _find_child(m, "attributes")
            if attr is not None:
                d_el = _find_child(attr, "divisions")
                if d_el is not None:
                    d_val = _parse_int(d_el.text)
                    if d_val and d_val > 0:
                        cur_div = d_val
            # Skip measure 0 (potential pickup) and last measure of segment (potential partial bar).
            if m_idx == 0 or m_idx == seg_end - 1:
                continue
            if _is_whole_measure_rest_only(m):
                continue
            dur_q = _primary_voice_quarters(m, cur_div)
            if dur_q is not None and dur_q > 0:
                samples.append(dur_q)

    if len(samples) < 4:
        return

    counts = Counter(samples)
    mode_q, mode_count = counts.most_common(1)[0]
    if mode_q == declared_q:
        return
    if mode_count / len(samples) < 0.70:
        return
    if counts.get(declared_q, 0) / len(samples) > 0.15:
        return

    # Map modal quarter length to a clean standard time signature.
    new_time: tuple[int, int] | None = None
    if declared_type == 8 and (mode_q * 2).denominator == 1:
        cand_beats = int(mode_q * 2)
        if cand_beats in (3, 6, 9, 12):
            new_time = (cand_beats, 8)
    if new_time is None:
        new_time = _CANONICAL_METERS_BY_QUARTERS.get(mode_q)
    if new_time is None:
        return

    new_beats, new_type = new_time
    new_q = _measure_expected_quarters(new_beats, new_type)

    for part, seg_end in zip(parts, segment_end_by_part):
        ms = _find_children(part, "measure")
        if not ms:
            continue
        attr = _find_child(ms[0], "attributes")
        if attr is not None:
            t_el = _find_child(attr, "time")
            if t_el is not None:
                b_el = _find_child(t_el, "beats")
                bt_el = _find_child(t_el, "beat-type")
                if b_el is not None and bt_el is not None:
                    b_el.text = str(new_beats)
                    bt_el.text = str(new_type)
                    if "symbol" in t_el.attrib:
                        del t_el.attrib["symbol"]

        # Update whole measure rests in the opening segment to match the repaired meter.
        cur_div = 1
        for m_idx in range(seg_end):
            m = ms[m_idx]
            m_attr = _find_child(m, "attributes")
            if m_attr is not None:
                d_el = _find_child(m_attr, "divisions")
                if d_el is not None:
                    d_val = _parse_int(d_el.text)
                    if d_val and d_val > 0:
                        cur_div = d_val
            if _is_whole_measure_rest_only(m) and m_idx > 0:
                target_ticks = new_q * cur_div
                if target_ticks.denominator == 1:
                    _set_whole_measure_rest_ticks(m, int(target_ticks))


def _set_whole_measure_rest_ticks(measure: ET.Element, ticks: int) -> None:
    if ticks <= 0:
        return
    for ch in measure:
        tag = _strip_ns(ch.tag)
        if tag == "note":
            rest_el = _find_child(ch, "rest")
            if rest_el is not None and (rest_el.get("measure") or "").lower() == "yes":
                d_el = _find_child(ch, "duration")
                if d_el is not None:
                    d_el.text = str(ticks)
        elif tag == "backup":
            d_el = _find_child(ch, "duration")
            if d_el is not None:
                d_el.text = str(ticks)


def _is_triplet_3_2(note_el: ET.Element) -> bool:
    tm_el = _find_child(note_el, "time-modification")
    if tm_el is None:
        return False
    act = _parse_int(_child_text(tm_el, "actual-notes"))
    norm = _parse_int(_child_text(tm_el, "normal-notes"))
    return act == 3 and norm == 2


def _strip_triplet_markup(note_el: ET.Element) -> None:
    for tm_el in list(_find_children(note_el, "time-modification")):
        note_el.remove(tm_el)
    for nots in list(_find_children(note_el, "notations")):
        for tup in list(_find_children(nots, "tuplet")):
            nots.remove(tup)
        if len(nots) == 0:
            note_el.remove(nots)


def _split_measure_runs(measure: ET.Element) -> list[tuple[list[ET.Element], ET.Element | None]]:
    runs: list[tuple[list[ET.Element], ET.Element | None]] = []
    cur_run: list[ET.Element] = []
    for ch in list(measure):
        if _strip_ns(ch.tag) == "backup":
            runs.append((cur_run, ch))
            cur_run = []
        else:
            cur_run.append(ch)
    runs.append((cur_run, None))
    return runs


def _scale_part_ticks(part: ET.Element, scale: int) -> None:
    if scale <= 1:
        return
    for el in part.iter():
        tag = _strip_ns(el.tag)
        if tag in ("divisions", "duration", "offset"):
            val = _parse_int(el.text)
            if val is not None:
                el.text = str(val * scale)


def _repair_false_compound_triplet_meter(root: ET.Element) -> None:
    """Undo system wide false 3:2 triplet compression when compound meter was misread as simple.

    When a page lacks a printed time signature, OMR can falsely label compound eighth note
    groups (9/8, 6/8, 12/8) as 3:2 triplets and infer a simple meter (3/4, 2/4, 4/4). Voices
    containing untupleted notes then exceed the guessed simple bar while matching the true
    compound bar exactly once the spurious 3:2 modifications are removed.
    """
    parts = _find_children(root, "part")
    if not parts:
        return

    declared_time: tuple[int, int] | None = None
    for part in parts:
        ms = _find_children(part, "measure")
        if not ms:
            continue
        attr = _find_child(ms[0], "attributes")
        if attr is not None:
            t_el = _find_child(attr, "time")
            if t_el is not None:
                declared_time = _parse_time_element(t_el)
                if declared_time is not None:
                    break
    if declared_time is None or declared_time not in _SIMPLE_TO_COMPOUND_TRIPLET_METER:
        return

    old_q = _measure_expected_quarters(*declared_time)
    new_time = _SIMPLE_TO_COMPOUND_TRIPLET_METER[declared_time]
    new_q = _measure_expected_quarters(*new_time)

    segment_end_by_part: list[int] = []
    non_rest_measures = 0
    measures_with_tm32 = 0
    measures_hitting_new = 0
    total_runs = 0
    old_valid_runs = 0
    new_valid_runs = 0
    broken_untupleted_rescued = 0

    for part in parts:
        ms = _find_children(part, "measure")
        seg_end = len(ms)
        for m_idx, m in enumerate(ms):
            attr = _find_child(m, "attributes")
            if m_idx > 0 and attr is not None and _find_child(attr, "time") is not None:
                seg_end = m_idx
                break
        segment_end_by_part.append(seg_end)

        cur_div = 1
        for m_idx in range(seg_end):
            m = ms[m_idx]
            attr = _find_child(m, "attributes")
            if attr is not None:
                d_el = _find_child(attr, "divisions")
                if d_el is not None:
                    d_val = _parse_int(d_el.text)
                    if d_val and d_val > 0:
                        cur_div = d_val
            if _is_whole_measure_rest_only(m):
                continue

            non_rest_measures += 1
            m_has_tm32 = False
            m_hits_new = False
            for run_elems, _ in _split_measure_runs(m):
                raw_note_q = Fraction(0)
                fwd_q = Fraction(0)
                untupleted_note_q = Fraction(0)
                timed_count = 0
                has_tm32 = False
                has_untupleted = False
                for el in run_elems:
                    tag = _strip_ns(el.tag)
                    if tag == "forward":
                        fd = _parse_int(_child_text(el, "duration"), 0) or 0
                        if fd > 0:
                            fwd_q += Fraction(fd, cur_div)
                    elif tag == "note":
                        if _find_child(el, "grace") is not None or _find_child(el, "chord") is not None:
                            continue
                        dur = _parse_int(_child_text(el, "duration"), 0) or 0
                        dur_q = Fraction(dur, cur_div)
                        timed_count += 1
                        raw_note_q += dur_q
                        if _is_triplet_3_2(el):
                            has_tm32 = True
                            untupleted_note_q += dur_q * Fraction(3, 2)
                        else:
                            has_untupleted = True
                            untupleted_note_q += dur_q
                if timed_count == 0:
                    continue
                total_runs += 1
                raw_span_q = raw_note_q + fwd_q
                if has_tm32:
                    m_has_tm32 = True
                if raw_note_q == old_q or raw_span_q == old_q:
                    old_valid_runs += 1
                if untupleted_note_q == new_q:
                    new_valid_runs += 1
                    m_hits_new = True
                if has_untupleted and raw_note_q != old_q and raw_span_q != old_q and untupleted_note_q == new_q:
                    broken_untupleted_rescued += 1

            if m_has_tm32:
                measures_with_tm32 += 1
            if m_hits_new:
                measures_hitting_new += 1

    if not (
        non_rest_measures >= 2
        and total_runs >= 2
        and measures_with_tm32 >= 2
        and measures_hitting_new / non_rest_measures >= 0.75
        and broken_untupleted_rescued >= 2
        and new_valid_runs > old_valid_runs
        and new_valid_runs / total_runs >= 0.60
    ):
        return

    new_beats, new_type = new_time
    for part, seg_end in zip(parts, segment_end_by_part):
        ms = _find_children(part, "measure")
        if not ms:
            continue

        scale = 1
        cur_div = 1
        for m_idx in range(seg_end):
            m = ms[m_idx]
            attr = _find_child(m, "attributes")
            if attr is not None:
                d_el = _find_child(attr, "divisions")
                if d_el is not None:
                    d_val = _parse_int(d_el.text)
                    if d_val and d_val > 0:
                        cur_div = d_val
            scale = math.lcm(scale, (new_q * cur_div).denominator)
            if _is_whole_measure_rest_only(m):
                continue
            for el in m:
                if _strip_ns(el.tag) == "note" and _is_triplet_3_2(el):
                    dur = _parse_int(_child_text(el, "duration"), 0) or 0
                    scale = math.lcm(scale, Fraction(dur * 3, 2).denominator)

        if scale > 1:
            _scale_part_ticks(part, scale)

        first_attr = _find_child(ms[0], "attributes")
        if first_attr is not None:
            t_el = _find_child(first_attr, "time")
            if t_el is not None:
                b_el = _find_child(t_el, "beats")
                bt_el = _find_child(t_el, "beat-type")
                if b_el is not None and bt_el is not None:
                    b_el.text = str(new_beats)
                    bt_el.text = str(new_type)
                    if "symbol" in t_el.attrib:
                        del t_el.attrib["symbol"]

        cur_div = 1
        for m_idx in range(seg_end):
            m = ms[m_idx]
            attr = _find_child(m, "attributes")
            if attr is not None:
                d_el = _find_child(attr, "divisions")
                if d_el is not None:
                    d_val = _parse_int(d_el.text)
                    if d_val and d_val > 0:
                        cur_div = d_val
            if _is_whole_measure_rest_only(m):
                target_ticks = new_q * cur_div
                if target_ticks.denominator == 1:
                    _set_whole_measure_rest_ticks(m, int(target_ticks))
                continue

            for run_elems, following_backup in _split_measure_runs(m):
                added_ticks = 0
                for el in run_elems:
                    if _strip_ns(el.tag) != "note" or not _is_triplet_3_2(el):
                        continue
                    is_main = _find_child(el, "grace") is None and _find_child(el, "chord") is None
                    d_el = _find_child(el, "duration")
                    if d_el is not None:
                        old_d = _parse_int(d_el.text, 0) or 0
                        new_d = (old_d * 3) // 2
                        d_el.text = str(new_d)
                        if is_main:
                            added_ticks += new_d - old_d
                    _strip_triplet_markup(el)
                if following_backup is not None and added_ticks > 0:
                    bd_el = _find_child(following_backup, "duration")
                    if bd_el is not None:
                        old_b = _parse_int(bd_el.text, 0) or 0
                        bd_el.text = str(old_b + added_ticks)


def _repair_spurious_voice_triplets_in_part(part: ET.Element) -> None:
    """Undo spurious whole voice 3:2 triplet compression when removing it matches the bar exactly."""
    cur_div = 1
    cur_time = (4, 4)
    qualifying: list[tuple[ET.Element, list[tuple[ET.Element, list[ET.Element], int]], list[ET.Element], ET.Element | None]] = []

    for m in _find_children(part, "measure"):
        attr = _find_child(m, "attributes")
        if attr is not None:
            d_el = _find_child(attr, "divisions")
            if d_el is not None:
                d_val = _parse_int(d_el.text)
                if d_val and d_val > 0:
                    cur_div = d_val
            t_el = _find_child(attr, "time")
            if t_el is not None:
                parsed_t = _parse_time_element(t_el)
                if parsed_t is not None:
                    cur_time = parsed_t

        expected_frac = _measure_expected_quarters(*cur_time) * cur_div
        if expected_frac.denominator != 1:
            continue
        expected_ticks = int(expected_frac)
        if expected_ticks <= 0:
            continue

        for run_elems, following_backup in _split_measure_runs(m):
            main_entries: list[tuple[ET.Element, list[ET.Element], int]] = []
            fwd_elems: list[ET.Element] = []
            note_ticks = 0
            fwd_ticks = 0
            last_entry: tuple[ET.Element, list[ET.Element], int] | None = None
            for el in run_elems:
                tag = _strip_ns(el.tag)
                if tag == "forward":
                    dur = _parse_int(_child_text(el, "duration"), 0) or 0
                    if dur > 0:
                        fwd_ticks += dur
                        fwd_elems.append(el)
                elif tag == "note":
                    if _find_child(el, "grace") is not None:
                        continue
                    if _find_child(el, "chord") is not None:
                        if last_entry is not None:
                            last_entry[1].append(el)
                        continue
                    dur = _parse_int(_child_text(el, "duration"), 0) or 0
                    note_ticks += dur
                    last_entry = (el, [], dur)
                    main_entries.append(last_entry)

            if len(main_entries) < 2:
                continue
            if not all(_is_triplet_3_2(me[0]) for me in main_entries):
                continue
            if note_ticks == expected_ticks or (note_ticks + fwd_ticks) == expected_ticks:
                continue
            if note_ticks * 3 != expected_ticks * 2:
                continue
            qualifying.append((m, main_entries, fwd_elems, following_backup))

    if not qualifying:
        return

    needs_double = any(
        dur % 2 != 0
        for _m, main_entries, _fwds, _bk in qualifying
        for _el, _chords, dur in main_entries
    )
    if needs_double:
        _scale_part_ticks(part, 2)

    for m, main_entries, fwd_elems, following_backup in qualifying:
        added_ticks = 0
        removed_fwd_ticks = 0
        for main_el, chords, _ in main_entries:
            d_el = _find_child(main_el, "duration")
            old_d = _parse_int(d_el.text if d_el is not None else None, 0) or 0
            new_d = (old_d * 3) // 2
            added_ticks += new_d - old_d
            for t_el in [main_el, *chords]:
                td_el = _find_child(t_el, "duration")
                if td_el is not None:
                    td_el.text = str(new_d)
                _strip_triplet_markup(t_el)
        for fe in fwd_elems:
            removed_fwd_ticks += _parse_int(_child_text(fe, "duration"), 0) or 0
            if fe in list(m):
                m.remove(fe)
        if following_backup is not None:
            bd_el = _find_child(following_backup, "duration")
            if bd_el is not None:
                old_b = _parse_int(bd_el.text, 0) or 0
                new_b = max(0, old_b + added_ticks - removed_fwd_ticks)
                if new_b == 0:
                    m.remove(following_backup)
                else:
                    bd_el.text = str(new_b)


_COMPOUND_TRIPLET_REPAIR_METERS = frozenset({
    (6, 8),
    (9, 8),
    (12, 8),
    (6, 4),
    (9, 4),
    (12, 4),
})


def _repair_partial_spurious_triplets_in_compound_part(part: ET.Element) -> None:
    """Undo spurious 3:2 triplets inside compound meter runs when untupling matches the bar exactly."""
    cur_div = 1
    cur_time = (4, 4)
    qualifying: list[tuple[ET.Element, list[tuple[ET.Element, list[ET.Element], int]], ET.Element | None]] = []

    for m in _find_children(part, "measure"):
        attr = _find_child(m, "attributes")
        if attr is not None:
            d_el = _find_child(attr, "divisions")
            if d_el is not None:
                d_val = _parse_int(d_el.text)
                if d_val and d_val > 0:
                    cur_div = d_val
            t_el = _find_child(attr, "time")
            if t_el is not None:
                parsed_t = _parse_time_element(t_el)
                if parsed_t is not None:
                    cur_time = parsed_t

        if cur_time not in _COMPOUND_TRIPLET_REPAIR_METERS:
            continue
        exp_q = _measure_expected_quarters(*cur_time)

        for run_elems, following_backup in _split_measure_runs(m):
            note_q = Fraction(0)
            fwd_q = Fraction(0)
            untup_q = Fraction(0)
            tm_entries: list[tuple[ET.Element, list[ET.Element], int]] = []
            last_tm_entry: tuple[ET.Element, list[ET.Element], int] | None = None

            for el in run_elems:
                tag = _strip_ns(el.tag)
                if tag == "forward":
                    fd = _parse_int(_child_text(el, "duration"), 0) or 0
                    if fd > 0:
                        fwd_q += Fraction(fd, cur_div)
                    last_tm_entry = None
                elif tag == "note":
                    if _find_child(el, "grace") is not None:
                        continue
                    if _find_child(el, "chord") is not None:
                        if last_tm_entry is not None:
                            last_tm_entry[1].append(el)
                        continue
                    dur = _parse_int(_child_text(el, "duration"), 0) or 0
                    dur_q = Fraction(dur, cur_div)
                    note_q += dur_q
                    if _is_triplet_3_2(el):
                        untup_q += dur_q * Fraction(3, 2)
                        last_tm_entry = (el, [], dur)
                        tm_entries.append(last_tm_entry)
                    else:
                        untup_q += dur_q
                        last_tm_entry = None

            if len(tm_entries) >= 3 and (note_q + fwd_q) < exp_q and untup_q == exp_q:
                qualifying.append((m, tm_entries, following_backup))

    if not qualifying:
        return

    needs_double = any(
        dur % 2 != 0
        for _m, tm_entries, _bk in qualifying
        for _el, _chords, dur in tm_entries
    )
    if needs_double:
        _scale_part_ticks(part, 2)

    for _m, tm_entries, following_backup in qualifying:
        added_ticks = 0
        for main_el, chords, _ in tm_entries:
            d_el = _find_child(main_el, "duration")
            old_d = _parse_int(d_el.text if d_el is not None else None, 0) or 0
            new_d = (old_d * 3) // 2
            added_ticks += new_d - old_d
            for t_el in [main_el, *chords]:
                td_el = _find_child(t_el, "duration")
                if td_el is not None:
                    td_el.text = str(new_d)
                _strip_triplet_markup(t_el)
        if following_backup is not None and added_ticks > 0:
            bd_el = _find_child(following_backup, "duration")
            if bd_el is not None:
                old_b = _parse_int(bd_el.text, 0) or 0
                bd_el.text = str(old_b + added_ticks)


def _sync_sibling_parts(root: ET.Element) -> None:
    """Sync whole measure rest durations (including pickups) and structural barlines across sibling parts."""
    parts = _find_children(root, "part")
    if len(parts) < 2:
        # Still fix whole measure rest durations on single part interior bars when mismatched.
        if len(parts) == 1:
            _repair_single_part_whole_rests(parts[0])
        return

    part_measures = [_find_children(p, "measure") for p in parts]
    common_len = min(len(ms) for ms in part_measures)
    if common_len == 0:
        return

    part_divs = [1 for _ in parts]
    part_times: list[tuple[int, int]] = [(4, 4) for _ in parts]

    for m_idx in range(common_len):
        for p_idx, ms in enumerate(part_measures):
            m = ms[m_idx]
            attr = _find_child(m, "attributes")
            if attr is not None:
                d_el = _find_child(attr, "divisions")
                if d_el is not None:
                    d_val = _parse_int(d_el.text)
                    if d_val and d_val > 0:
                        part_divs[p_idx] = d_val
                t_el = _find_child(attr, "time")
                if t_el is not None:
                    parsed_t = _parse_time_element(t_el)
                    if parsed_t is not None:
                        part_times[p_idx] = parsed_t

        expected_q = _measure_expected_quarters(*part_times[0])
        non_whole_durs: list[Fraction] = []
        for p_idx, ms in enumerate(part_measures):
            m = ms[m_idx]
            if not _is_whole_measure_rest_only(m):
                q = _measure_max_staff_quarters(m, part_divs[p_idx])
                if q is not None and q > 0:
                    non_whole_durs.append(q)

        # Pick canonical bar duration for whole measure rests: shrink only at a genuine
        # pickup, final bar, or structural barline boundary when every active sibling is short.
        target_q = expected_q
        underfull_durs = [q for q in non_whole_durs if q < expected_q]
        if (
            underfull_durs
            and len(underfull_durs) == len(non_whole_durs)
            and _is_partial_bar_boundary(part_measures, m_idx, common_len)
        ):
            target_q = Counter(underfull_durs).most_common(1)[0][0]

        for p_idx, ms in enumerate(part_measures):
            m = ms[m_idx]
            if _is_whole_measure_rest_only(m):
                ticks = target_q * part_divs[p_idx]
                if ticks.denominator == 1 and int(ticks) > 0:
                    _set_whole_measure_rest_ticks(m, int(ticks))

        # Sync right double barlines across sibling parts so split measure boundaries stay aligned.
        has_right_double = False
        for ms in part_measures:
            for bl in _find_children(ms[m_idx], "barline"):
                loc = (bl.get("location") or "right").strip().lower()
                style = (_child_text(bl, "bar-style") or "").strip().lower()
                if loc == "right" and style in ("light-light", "light-heavy"):
                    has_right_double = True
                    break
            if has_right_double:
                break

        if has_right_double:
            for ms in part_measures:
                m = ms[m_idx]
                already = any(
                    (bl.get("location") or "right").strip().lower() == "right"
                    and _find_child(bl, "bar-style") is not None
                    for bl in _find_children(m, "barline")
                )
                if not already:
                    bl = ET.SubElement(m, "barline", {"location": "right"})
                    bs = ET.SubElement(bl, "bar-style")
                    bs.text = "light-light"


def _repair_single_part_whole_rests(part: ET.Element) -> None:
    ms = _find_children(part, "measure")
    cur_div = 1
    cur_time = (4, 4)
    for m_idx, m in enumerate(ms):
        attr = _find_child(m, "attributes")
        if attr is not None:
            d_el = _find_child(attr, "divisions")
            if d_el is not None:
                d_val = _parse_int(d_el.text)
                if d_val and d_val > 0:
                    cur_div = d_val
            t_el = _find_child(attr, "time")
            if t_el is not None:
                parsed_t = _parse_time_element(t_el)
                if parsed_t is not None:
                    cur_time = parsed_t
        if 0 < m_idx < len(ms) - 1 and _is_whole_measure_rest_only(m):
            ticks = _measure_expected_quarters(*cur_time) * cur_div
            if ticks.denominator == 1 and int(ticks) > 0:
                _set_whole_measure_rest_ticks(m, int(ticks))


def _repair_spurious_forwards_in_part(part: ET.Element) -> None:
    """Remove provably spurious <forward> padding inside exact length polyphonic voice runs.

    When OMR aligns multiple staves horizontally, it occasionally injects a <forward> gap inside
    a voice run whose actual notes already sum to the exact bar duration, pushing that voice span
    past the barline. Removing those <forward> elements and adjusting the immediately following
    <backup> by the same tick count restores exact bar arithmetic without altering any note.
    """
    cur_div = 1
    cur_time = (4, 4)
    for m in _find_children(part, "measure"):
        attr = _find_child(m, "attributes")
        if attr is not None:
            d_el = _find_child(attr, "divisions")
            if d_el is not None:
                d_val = _parse_int(d_el.text)
                if d_val and d_val > 0:
                    cur_div = d_val
            t_el = _find_child(attr, "time")
            if t_el is not None:
                parsed_t = _parse_time_element(t_el)
                if parsed_t is not None:
                    cur_time = parsed_t

        expected_frac = _measure_expected_quarters(*cur_time) * cur_div
        if expected_frac.denominator != 1:
            continue
        expected_ticks = int(expected_frac)

        # Split measure children into runs separated by <backup>.
        runs: list[tuple[list[ET.Element], ET.Element | None]] = []
        cur_run: list[ET.Element] = []
        for ch in list(m):
            if _strip_ns(ch.tag) == "backup":
                runs.append((cur_run, ch))
                cur_run = []
            else:
                cur_run.append(ch)
        runs.append((cur_run, None))

        for run_elems, following_backup in runs:
            note_ticks = 0
            fwd_ticks = 0
            fwd_elems: list[ET.Element] = []
            for el in run_elems:
                tag = _strip_ns(el.tag)
                if tag == "note":
                    if _find_child(el, "grace") is not None or _find_child(el, "chord") is not None:
                        continue
                    d_el = _find_child(el, "duration")
                    note_ticks += _parse_int(d_el.text if d_el is not None else None, 0) or 0
                elif tag == "forward":
                    d_el = _find_child(el, "duration")
                    dur = _parse_int(d_el.text if d_el is not None else None, 0) or 0
                    if dur > 0:
                        fwd_ticks += dur
                        fwd_elems.append(el)

            if fwd_ticks > 0 and note_ticks == expected_ticks and (note_ticks + fwd_ticks) > expected_ticks:
                for fe in fwd_elems:
                    m.remove(fe)
                if following_backup is not None:
                    bd_el = _find_child(following_backup, "duration")
                    if bd_el is not None:
                        old_b = _parse_int(bd_el.text, 0) or 0
                        new_b = max(0, old_b - fwd_ticks)
                        if new_b == 0:
                            m.remove(following_backup)
                        else:
                            bd_el.text = str(new_b)


_STEP_TO_SEMITONE: dict[str, int] = {
    "C": 0,
    "D": 2,
    "E": 4,
    "F": 5,
    "G": 7,
    "A": 9,
    "B": 11,
}

_PROMOTE_NOTE_TYPE: dict[str, str] = {
    "16th": "eighth",
    "32nd": "16th",
    "64th": "32nd",
}


def _note_midi_approx(note_el: ET.Element) -> float | None:
    p_el = _find_child(note_el, "pitch")
    if p_el is None:
        return None
    step = (_child_text(p_el, "step") or "").strip().upper()
    octave = _parse_int(_child_text(p_el, "octave"))
    if step not in _STEP_TO_SEMITONE or octave is None:
        return None
    alter = _parse_int(_child_text(p_el, "alter"), 0) or 0
    return float((octave + 1) * 12 + _STEP_TO_SEMITONE[step] + alter)


@dataclass
class _AtomicEventGroup:
    graces: list[ET.Element]
    main_note: ET.Element
    chords: list[ET.Element]
    duration: int
    onset: int
    had_internal_backup_after: bool = False
    is_rest: bool = False
    mean_midi: float | None = None


def _build_event_group(
    graces: list[ET.Element],
    main_note: ET.Element,
    chords: list[ET.Element],
    duration: int,
    onset: int,
) -> _AtomicEventGroup:
    is_rest = _find_child(main_note, "rest") is not None
    midis: list[float] = []
    if not is_rest:
        for nel in [main_note, *chords]:
            m_val = _note_midi_approx(nel)
            if m_val is not None:
                midis.append(m_val)
    mean_midi = sum(midis) / len(midis) if midis else None
    return _AtomicEventGroup(
        graces=graces,
        main_note=main_note,
        chords=chords,
        duration=duration,
        onset=onset,
        is_rest=is_rest,
        mean_midi=mean_midi,
    )


def _voice_mean_midi(events: list[_AtomicEventGroup], *, exclude: _AtomicEventGroup | None = None) -> float | None:
    vals = [ev.mean_midi for ev in events if ev is not exclude and ev.mean_midi is not None]
    if not vals:
        return None
    return sum(vals) / len(vals)


def _strip_beams(note_el: ET.Element) -> None:
    for b in list(_find_children(note_el, "beam")):
        note_el.remove(b)


def _clean_orphaned_beams(events: list[_AtomicEventGroup]) -> None:
    """Drop broken level 1 beam states left after removing a note from a beamed group."""
    # Collect level 1 beam states for non rest events
    for idx, ev in enumerate(events):
        b1 = next((b for b in _find_children(ev.main_note, "beam") if b.get("number", "1") == "1"), None)
        if b1 is None:
            continue
        state = (b1.text or "").strip().lower()
        prev_b1 = None
        if idx > 0:
            prev_el = next((b for b in _find_children(events[idx - 1].main_note, "beam") if b.get("number", "1") == "1"), None)
            prev_b1 = (prev_el.text or "").strip().lower() if prev_el is not None else None
        next_b1 = None
        if idx + 1 < len(events):
            next_el = next((b for b in _find_children(events[idx + 1].main_note, "beam") if b.get("number", "1") == "1"), None)
            next_b1 = (next_el.text or "").strip().lower() if next_el is not None else None

        if state == "begin" and next_b1 not in ("continue", "end"):
            _strip_beams(ev.main_note)
        elif state == "end" and prev_b1 not in ("begin", "continue"):
            _strip_beams(ev.main_note)
        elif state == "continue":
            if prev_b1 not in ("begin", "continue") and next_b1 not in ("continue", "end"):
                _strip_beams(ev.main_note)
            elif prev_b1 not in ("begin", "continue"):
                b1.text = "begin"
            elif next_b1 not in ("continue", "end"):
                b1.text = "end"


def _set_note_voice(note_el: ET.Element, voice_id: str) -> None:
    v_el = _find_child(note_el, "voice")
    if v_el is None:
        v_el = ET.SubElement(note_el, "voice")
    v_el.text = voice_id


def _score_rebalance_candidate(
    pair: tuple[int, _AtomicEventGroup],
    *,
    expected_ticks: int,
    over_events: list[_AtomicEventGroup],
    over_fwds: list[tuple[int, int]],
    under_mean: float | None,
) -> tuple[float, int]:
    idx, ev = pair
    score = 0.0
    ev_end = ev.onset + ev.duration
    # Strongest signal: v_under has a <forward> gap overlapping or touching ev.onset.
    for f_start, f_dur in over_fwds:
        f_end = f_start + f_dur
        if ev.onset < f_end and ev_end > f_start:
            score += 100.0
            break
        if ev.onset == f_end or ev_end == f_start:
            score += 40.0
            break
    # Internal backup right after event strongly indicates overlapping voice assignment.
    if ev.had_internal_backup_after:
        score += 50.0
    # Event starting at or past expected_ticks overflows the bar tail.
    if ev.onset >= expected_ticks:
        score += 30.0
    elif ev_end > expected_ticks:
        score += 20.0
    # Pitch proximity to v_under vs remaining v_over notes.
    over_mean = _voice_mean_midi(over_events, exclude=ev)
    if ev.mean_midi is not None and under_mean is not None and over_mean is not None:
        d_under = abs(ev.mean_midi - under_mean)
        d_over = abs(ev.mean_midi - over_mean)
        score += max(-15.0, min(15.0, d_over - d_under))
    # Prefer pitched notes over rests on exact ties.
    if not ev.is_rest:
        score += 1.0
    return (score, idx)


def _flush_voice_run(
    elems: list[ET.Element],
    start_c: int,
    end_c: int,
    *,
    voice_order: list[tuple[str, str]],
    voice_events: dict[tuple[str, str], list[_AtomicEventGroup]],
    voice_forwards: dict[tuple[str, str], list[tuple[int, int]]],
    voice_raw_elems: dict[tuple[str, str], list[list[ET.Element]]],
    voice_raw_spans: dict[tuple[str, str], int],
) -> None:
    if not elems:
        return
    vs_counts: Counter[tuple[str, str]] = Counter()
    for el in elems:
        if _strip_ns(el.tag) == "note":
            v = (_child_text(el, "voice") or "1").strip()
            s = (_child_text(el, "staff") or "1").strip()
            vs_counts[(v, s)] += 1
    if not vs_counts:
        return
    run_vs = vs_counts.most_common(1)[0][0]
    if run_vs not in voice_order:
        voice_order.append(run_vs)
        voice_events[run_vs] = []
        voice_forwards[run_vs] = []
        voice_raw_elems[run_vs] = []
        voice_raw_spans[run_vs] = 0
    elif voice_events[run_vs]:
        voice_events[run_vs][-1].had_internal_backup_after = True

    voice_raw_elems[run_vs].append(elems)
    voice_raw_spans[run_vs] = max(voice_raw_spans[run_vs], end_c)

    local_c = start_c
    pending_graces: list[ET.Element] = []
    cur_group: _AtomicEventGroup | None = None
    for el in elems:
        tag = _strip_ns(el.tag)
        if tag == "forward":
            if cur_group is not None:
                voice_events[run_vs].append(cur_group)
                cur_group = None
            fd = _parse_int(_child_text(el, "duration"), 0) or 0
            if fd > 0:
                voice_forwards[run_vs].append((local_c, fd))
            local_c += fd
        elif tag == "note":
            if _find_child(el, "grace") is not None:
                pending_graces.append(el)
            elif _find_child(el, "chord") is not None:
                if cur_group is not None:
                    cur_group.chords.append(el)
                    if not cur_group.is_rest:
                        midis = [
                            mv
                            for nel in [cur_group.main_note, *cur_group.chords]
                            if (mv := _note_midi_approx(nel)) is not None
                        ]
                        cur_group.mean_midi = sum(midis) / len(midis) if midis else None
            else:
                if cur_group is not None:
                    voice_events[run_vs].append(cur_group)
                dur = _parse_int(_child_text(el, "duration"), 0) or 0
                cur_group = _build_event_group(pending_graces, el, [], dur, local_c)
                pending_graces = []
                local_c += dur
    if cur_group is not None:
        voice_events[run_vs].append(cur_group)


def _rebalance_same_staff_voices_in_part(part: ET.Element) -> None:
    """Rebalance complementary same staff voice pairs whose note sums equal 2 * expected_ticks.

    When homr assigns a note to the wrong voice on the same staff (for example v1 is over by
    one eighth note while v2 is short by one eighth note), moving that single matching atomic
    event group restores exact bar arithmetic across both voices without altering any pitch or
    written duration.
    """
    cur_div = 1
    cur_time = (4, 4)
    for m in _find_children(part, "measure"):
        attr = _find_child(m, "attributes")
        if attr is not None:
            d_el = _find_child(attr, "divisions")
            if d_el is not None:
                d_val = _parse_int(d_el.text)
                if d_val and d_val > 0:
                    cur_div = d_val
            t_el = _find_child(attr, "time")
            if t_el is not None:
                parsed_t = _parse_time_element(t_el)
                if parsed_t is not None:
                    cur_time = parsed_t

        expected_frac = _measure_expected_quarters(*cur_time) * cur_div
        if expected_frac.denominator != 1:
            continue
        expected_ticks = int(expected_frac)
        if expected_ticks <= 0:
            continue

        # Parse measure children into leading, trailing, floating annotations, and voice runs.
        children = list(m)
        leading: list[ET.Element] = []
        trailing: list[ET.Element] = []
        floating_meta: list[ET.Element] = []

        start_idx = 0
        while start_idx < len(children):
            tag = _strip_ns(children[start_idx].tag)
            if tag in ("note", "backup", "forward"):
                break
            leading.append(children[start_idx])
            start_idx += 1

        end_idx = len(children)
        while end_idx > start_idx:
            tag = _strip_ns(children[end_idx - 1].tag)
            if tag in ("note", "backup", "forward"):
                break
            if tag == "barline":
                trailing.insert(0, children[end_idx - 1])
                end_idx -= 1
            else:
                floating_meta.insert(0, children[end_idx - 1])
                end_idx -= 1

        raw_runs: list[tuple[list[ET.Element], bool]] = []
        cur_run: list[ET.Element] = []
        for ch in children[start_idx:end_idx]:
            tag = _strip_ns(ch.tag)
            if tag == "backup":
                raw_runs.append((cur_run, True))
                cur_run = []
            elif tag in ("note", "forward"):
                cur_run.append(ch)
            else:
                floating_meta.append(ch)
        if cur_run:
            raw_runs.append((cur_run, False))

        # Parse each raw run preserving exact original elements for untouched runs.
        cursor = 0
        voice_order: list[tuple[str, str]] = []
        voice_events: dict[tuple[str, str], list[_AtomicEventGroup]] = {}
        voice_forwards: dict[tuple[str, str], list[tuple[int, int]]] = {}
        voice_raw_elems: dict[tuple[str, str], list[list[ET.Element]]] = {}
        voice_raw_spans: dict[tuple[str, str], int] = {}

        # Track backup durations to compute accurate onsets across runs.
        body_elems = children[start_idx:end_idx]
        cursor = 0
        run_elems: list[ET.Element] = []
        run_start_cursor = 0

        for ch in body_elems:
            tag = _strip_ns(ch.tag)
            if tag == "backup":
                _flush_voice_run(
                    run_elems,
                    run_start_cursor,
                    cursor,
                    voice_order=voice_order,
                    voice_events=voice_events,
                    voice_forwards=voice_forwards,
                    voice_raw_elems=voice_raw_elems,
                    voice_raw_spans=voice_raw_spans,
                )
                run_elems = []
                bd = _parse_int(_child_text(ch, "duration"), 0) or 0
                cursor = max(0, cursor - bd)
                run_start_cursor = cursor
            elif tag == "forward":
                fd = _parse_int(_child_text(ch, "duration"), 0) or 0
                run_elems.append(ch)
                cursor += fd
            elif tag == "note":
                run_elems.append(ch)
                if _find_child(ch, "grace") is None and _find_child(ch, "chord") is None:
                    cursor += _parse_int(_child_text(ch, "duration"), 0) or 0
        _flush_voice_run(
            run_elems,
            run_start_cursor,
            cursor,
            voice_order=voice_order,
            voice_events=voice_events,
            voice_forwards=voice_forwards,
            voice_raw_elems=voice_raw_elems,
            voice_raw_spans=voice_raw_spans,
        )

        # Group voices by staff and search for strictly complementary (over, under) pairs.
        by_staff: dict[str, list[tuple[str, str]]] = {}
        for vs in voice_order:
            by_staff.setdefault(vs[1], []).append(vs)

        modified_voices: set[tuple[str, str]] = set()
        for _staff, staff_vs_list in by_staff.items():
            if len(staff_vs_list) < 2:
                continue
            note_sums = {vs: sum(ev.duration for ev in voice_events[vs]) for vs in staff_vs_list}
            # Skip any staff with non positive event sums or already balanced voices.
            over_vs = [vs for vs in staff_vs_list if note_sums[vs] > expected_ticks]
            under_vs = [vs for vs in staff_vs_list if 0 < note_sums[vs] < expected_ticks]
            if not over_vs or not under_vs:
                continue

            for v_over in over_vs:
                if v_over in modified_voices:
                    continue
                excess = note_sums[v_over] - expected_ticks
                for v_under in under_vs:
                    if v_under in modified_voices:
                        continue
                    deficit = expected_ticks - note_sums[v_under]
                    if excess != deficit:
                        continue
                    # Do not move notes if any note in v_over has a tie or tuplet time modification.
                    candidates = [
                        (idx, ev)
                        for idx, ev in enumerate(voice_events[v_over])
                        if ev.duration == excess
                        and _find_child(ev.main_note, "time-modification") is None
                        and not _find_children(ev.main_note, "tie")
                    ]
                    if not candidates:
                        continue

                    under_mean = _voice_mean_midi(voice_events[v_under])
                    over_fwds = voice_forwards[v_under]
                    best_idx, best_ev = max(
                        candidates,
                        key=lambda pair: _score_rebalance_candidate(
                            pair,
                            expected_ticks=expected_ticks,
                            over_events=voice_events[v_over],
                            over_fwds=over_fwds,
                            under_mean=under_mean,
                        ),
                    )
                    voice_events[v_over].pop(best_idx)
                    _clean_orphaned_beams(voice_events[v_over])

                    for nel in [*best_ev.graces, best_ev.main_note, *best_ev.chords]:
                        _set_note_voice(nel, v_under[0])
                        _strip_beams(nel)

                    # Insert moved event into v_under in chronological onset order.
                    insert_pos = len(voice_events[v_under])
                    for u_idx, u_ev in enumerate(voice_events[v_under]):
                        if u_ev.onset > best_ev.onset:
                            insert_pos = u_idx
                            break
                    voice_events[v_under].insert(insert_pos, best_ev)
                    modified_voices.add(v_over)
                    modified_voices.add(v_under)
                    break

        if not modified_voices:
            continue

        # Rebuild measure children cleanly with exact <backup> alignment between voice runs.
        for ch in list(m):
            m.remove(ch)
        for el in leading:
            m.append(el)
        for el in floating_meta:
            m.append(el)

        emitted_any = False
        prev_span = 0
        for vs in voice_order:
            if emitted_any and prev_span > 0:
                bk = ET.Element("backup")
                ET.SubElement(bk, "duration").text = str(prev_span)
                m.append(bk)

            if vs in modified_voices:
                run_span = 0
                for ev in voice_events[vs]:
                    for g in ev.graces:
                        m.append(g)
                    m.append(ev.main_note)
                    for ch_el in ev.chords:
                        m.append(ch_el)
                    run_span += ev.duration
                prev_span = run_span
                emitted_any = True
            else:
                segments = voice_raw_elems[vs]
                cur_c = 0
                max_c = 0
                for seg_idx, seg in enumerate(segments):
                    if seg_idx > 0 and cur_c > 0:
                        bk = ET.Element("backup")
                        ET.SubElement(bk, "duration").text = str(cur_c)
                        m.append(bk)
                        cur_c = 0
                    for el in seg:
                        m.append(el)
                        tag = _strip_ns(el.tag)
                        if tag == "forward":
                            cur_c += _parse_int(_child_text(el, "duration"), 0) or 0
                        elif tag == "note":
                            if _find_child(el, "grace") is None and _find_child(el, "chord") is None:
                                cur_c += _parse_int(_child_text(el, "duration"), 0) or 0
                    max_c = max(max_c, cur_c)
                # Return cursor to 0 relative to end of last segment: <backup> uses cur_c.
                prev_span = cur_c if cur_c > 0 else max_c
                emitted_any = True

        for el in trailing:
            m.append(el)


def _clamp_voice_forward_overflow_in_part(part: ET.Element) -> None:
    """Trim overflowing <forward> padding inside any voice run without altering note durations.

    Interior <forward> elements occurring after the first timed note are trimmed first so that
    leading voice entry offsets are preserved whenever possible.
    """
    cur_div = 1
    cur_time = (4, 4)
    for m in _find_children(part, "measure"):
        attr = _find_child(m, "attributes")
        if attr is not None:
            d_el = _find_child(attr, "divisions")
            if d_el is not None:
                d_val = _parse_int(d_el.text)
                if d_val and d_val > 0:
                    cur_div = d_val
            t_el = _find_child(attr, "time")
            if t_el is not None:
                parsed_t = _parse_time_element(t_el)
                if parsed_t is not None:
                    cur_time = parsed_t

        expected_frac = _measure_expected_quarters(*cur_time) * cur_div
        if expected_frac.denominator != 1:
            continue
        expected_ticks = int(expected_frac)
        if expected_ticks <= 0:
            continue

        for run_elems, following_backup in _split_measure_runs(m):
            note_ticks = 0
            fwd_ticks = 0
            seen_timed_note = False
            leading_fwds: list[ET.Element] = []
            interior_fwds: list[ET.Element] = []
            for el in run_elems:
                tag = _strip_ns(el.tag)
                if tag == "note":
                    if _find_child(el, "grace") is not None or _find_child(el, "chord") is not None:
                        continue
                    seen_timed_note = True
                    note_ticks += _parse_int(_child_text(el, "duration"), 0) or 0
                elif tag == "forward":
                    dur = _parse_int(_child_text(el, "duration"), 0) or 0
                    if dur > 0:
                        fwd_ticks += dur
                        if seen_timed_note:
                            interior_fwds.append(el)
                        else:
                            leading_fwds.append(el)

            if note_ticks <= 0 or fwd_ticks <= 0:
                continue
            span = note_ticks + fwd_ticks
            if note_ticks <= expected_ticks and span > expected_ticks:
                overflow = span - expected_ticks
                if overflow > fwd_ticks:
                    continue
                remaining = overflow
                for fe in interior_fwds + leading_fwds:
                    if remaining <= 0:
                        break
                    fd_el = _find_child(fe, "duration")
                    if fd_el is None:
                        continue
                    cur_fd = _parse_int(fd_el.text, 0) or 0
                    cut = min(cur_fd, remaining)
                    new_fd = cur_fd - cut
                    remaining -= cut
                    if new_fd == 0:
                        m.remove(fe)
                    else:
                        fd_el.text = str(new_fd)
                if following_backup is not None and overflow > 0:
                    bd_el = _find_child(following_backup, "duration")
                    if bd_el is not None:
                        old_b = _parse_int(bd_el.text, 0) or 0
                        new_b = max(0, old_b - overflow)
                        if new_b == 0:
                            m.remove(following_backup)
                        else:
                            bd_el.text = str(new_b)


def _clamp_secondary_voice_forward_overflow_in_part(part: ET.Element) -> None:
    """Backward compatible alias for _clamp_voice_forward_overflow_in_part."""
    _clamp_voice_forward_overflow_in_part(part)


def _repair_orphan_subbeam_notes_in_part(part: ET.Element) -> None:
    """Repair a single note misread one subdivision too short with an unclosed sub beam."""
    cur_div = 1
    cur_time = (4, 4)
    for m in _find_children(part, "measure"):
        attr = _find_child(m, "attributes")
        if attr is not None:
            d_el = _find_child(attr, "divisions")
            if d_el is not None:
                d_val = _parse_int(d_el.text)
                if d_val and d_val > 0:
                    cur_div = d_val
            t_el = _find_child(attr, "time")
            if t_el is not None:
                parsed_t = _parse_time_element(t_el)
                if parsed_t is not None:
                    cur_time = parsed_t

        expected_frac = _measure_expected_quarters(*cur_time) * cur_div
        if expected_frac.denominator != 1:
            continue
        expected_ticks = int(expected_frac)
        if expected_ticks <= 0:
            continue

        runs: list[tuple[list[ET.Element], ET.Element | None]] = []
        cur_run: list[ET.Element] = []
        for ch in list(m):
            if _strip_ns(ch.tag) == "backup":
                runs.append((cur_run, ch))
                cur_run = []
            else:
                cur_run.append(ch)
        runs.append((cur_run, None))

        for run_elems, following_backup in runs:
            note_ticks = 0
            fwd_ticks = 0
            main_notes: list[tuple[ET.Element, list[ET.Element], int]] = []
            last_entry: tuple[ET.Element, list[ET.Element], int] | None = None
            for el in run_elems:
                tag = _strip_ns(el.tag)
                if tag == "forward":
                    fwd_ticks += _parse_int(_child_text(el, "duration"), 0) or 0
                elif tag == "note":
                    if _find_child(el, "grace") is not None:
                        continue
                    if _find_child(el, "chord") is not None:
                        if last_entry is not None:
                            last_entry[1].append(el)
                        continue
                    dur = _parse_int(_child_text(el, "duration"), 0) or 0
                    note_ticks += dur
                    last_entry = (el, [], dur)
                    main_notes.append(last_entry)

            if note_ticks >= expected_ticks or (note_ticks + fwd_ticks) >= expected_ticks:
                continue
            deficit = expected_ticks - note_ticks

            # Segment main notes into level 1 beam groups (begin .. end).
            beam_groups: list[list[tuple[ET.Element, list[ET.Element], int]]] = []
            cur_group: list[tuple[ET.Element, list[ET.Element], int]] = []
            for entry in main_notes:
                b1 = next((b for b in _find_children(entry[0], "beam") if b.get("number", "1") == "1"), None)
                state = (b1.text or "").strip().lower() if b1 is not None else ""
                if state == "begin":
                    cur_group = [entry]
                elif state == "continue" and cur_group:
                    cur_group.append(entry)
                elif state == "end" and cur_group:
                    cur_group.append(entry)
                    beam_groups.append(cur_group)
                    cur_group = []
                else:
                    cur_group = []

            candidates: list[tuple[ET.Element, list[ET.Element], int, list[ET.Element]]] = []
            for grp in beam_groups:
                if len(grp) < 2:
                    continue
                for g_idx, (nel, chords, dur) in enumerate(grp):
                    if dur != deficit or dur <= 0:
                        continue
                    if _find_child(nel, "rest") is not None:
                        continue
                    if _find_child(nel, "time-modification") is not None:
                        continue
                    if _find_child(nel, "dot") is not None:
                        continue
                    t_el = _find_child(nel, "type")
                    t_text = (t_el.text or "").strip().lower() if t_el is not None else ""
                    if t_text not in _PROMOTE_NOTE_TYPE:
                        continue
                    # Require at least one immediate neighbor in the same group with duration 2 * dur.
                    has_double_neighbor = False
                    for nb_idx in (g_idx - 1, g_idx + 1):
                        if 0 <= nb_idx < len(grp) and grp[nb_idx][2] == 2 * dur:
                            has_double_neighbor = True
                            break
                    if not has_double_neighbor:
                        continue

                    # Require a dangling higher level beam (k >= 2) not matched in this beam group.
                    dangling: list[ET.Element] = []
                    for b in _find_children(nel, "beam"):
                        b_num = _parse_int(b.get("number"), 1) or 1
                        if b_num < 2:
                            continue
                        b_state = (b.text or "").strip().lower()
                        if b_state == "begin":
                            # Look ahead for continue/end at the same level.
                            matched = False
                            for j in range(g_idx + 1, len(grp)):
                                nb_b = next(
                                    (bb for bb in _find_children(grp[j][0], "beam") if (_parse_int(bb.get("number"), 1) or 1) == b_num),
                                    None,
                                )
                                if nb_b is not None and (nb_b.text or "").strip().lower() in ("continue", "end"):
                                    matched = True
                                    break
                            if not matched:
                                dangling.append(b)
                        elif b_state == "end":
                            matched = False
                            for j in range(g_idx - 1, -1, -1):
                                nb_b = next(
                                    (bb for bb in _find_children(grp[j][0], "beam") if (_parse_int(bb.get("number"), 1) or 1) == b_num),
                                    None,
                                )
                                if nb_b is not None and (nb_b.text or "").strip().lower() in ("begin", "continue"):
                                    matched = True
                                    break
                            if not matched:
                                dangling.append(b)

                    if dangling:
                        candidates.append((nel, chords, dur, dangling))

            if len(candidates) != 1:
                continue
            nel, chords, dur, dangling = candidates[0]
            new_dur = dur * 2
            for target in [nel, *chords]:
                d_el = _find_child(target, "duration")
                if d_el is not None:
                    d_el.text = str(new_dur)
                t_el = _find_child(target, "type")
                if t_el is not None:
                    old_t = (t_el.text or "").strip().lower()
                    if old_t in _PROMOTE_NOTE_TYPE:
                        t_el.text = _PROMOTE_NOTE_TYPE[old_t]
            for b in dangling:
                if b in list(nel):
                    nel.remove(b)
            if following_backup is not None:
                bd_el = _find_child(following_backup, "duration")
                if bd_el is not None:
                    old_b = _parse_int(bd_el.text, 0) or 0
                    bd_el.text = str(old_b + deficit)


def sanitize_musicxml_tree(root: ET.Element) -> ET.Element:
    """Apply clean room structural sanitization passes in place to a MusicXML Element tree."""
    for part in _find_children(root, "part"):
        for m in _find_children(part, "measure"):
            _merge_and_order_attributes(m)
            _strip_stale_multiple_rest(m)
        _fold_empty_measures_in_part(part)
        _normalize_right_forward_repeats(part)
        _deduplicate_volta_starts(part)

    _repair_broken_opening_time(root)
    _repair_false_compound_triplet_meter(root)
    _sync_sibling_parts(root)

    for part in _find_children(root, "part"):
        _repair_spurious_forwards_in_part(part)
        _repair_spurious_voice_triplets_in_part(part)
        _repair_partial_spurious_triplets_in_compound_part(part)
        _rebalance_same_staff_voices_in_part(part)
        _clamp_voice_forward_overflow_in_part(part)
        _repair_orphan_subbeam_notes_in_part(part)
        for idx, m in enumerate(_find_children(part, "measure"), start=1):
            m.set("number", str(idx))

    return root


def sanitize_musicxml(xml_str: str) -> str:
    """Sanitize a MusicXML document string and return serialized XML."""
    root = ET.fromstring(xml_str)
    sanitize_musicxml_tree(root)
    return ET.tostring(root, encoding="unicode", xml_declaration=True)


def postprocess_homr_musicxml(xml_str: str) -> str:
    """Run structural sanitization, compound duplet restoration, and beamed tuplet restoration."""
    from .homr_postprocess import restore_beamed_tuplets_xml

    sanitized = sanitize_musicxml(xml_str)
    with_duplets = restore_compound_duplets_xml(sanitized)
    with_tuplets = restore_beamed_tuplets_xml(with_duplets)
    if with_tuplets != with_duplets:
        root = ET.fromstring(with_tuplets)
        for part in _find_children(root, "part"):
            _repair_spurious_forwards_in_part(part)
            _clamp_voice_forward_overflow_in_part(part)
        return ET.tostring(root, encoding="unicode", xml_declaration=True)
    return with_tuplets


@dataclass
class _PartDescriptor:
    part_id: str
    staff_count: int
    score_part_el: ET.Element | None
    default_clefs: list[ET.Element]


def _detect_part_staff_count(part: ET.Element) -> int:
    max_staves = 1
    for attr in part.iter():
        tag = _strip_ns(attr.tag)
        if tag == "staves":
            val = _parse_int(attr.text)
            if val is not None:
                max_staves = max(max_staves, val)
        elif tag == "staff":
            val = _parse_int(attr.text)
            if val is not None:
                max_staves = max(max_staves, val)
    return max_staves


def _extract_initial_clefs(part: ET.Element) -> list[ET.Element]:
    ms = _find_children(part, "measure")
    if not ms:
        return []
    attr = _find_child(ms[0], "attributes")
    if attr is None:
        return []
    return [copy.deepcopy(c) for c in _find_children(attr, "clef")]


def _collect_page_part_descriptors(root: ET.Element) -> list[tuple[_PartDescriptor, ET.Element]]:
    part_list = _find_child(root, "part-list")
    score_parts: dict[str, ET.Element] = {}
    if part_list is not None:
        for sp in _find_children(part_list, "score-part"):
            pid = sp.get("id")
            if pid:
                score_parts[pid] = sp

    out: list[tuple[_PartDescriptor, ET.Element]] = []
    for idx, part in enumerate(_find_children(root, "part"), start=1):
        pid = part.get("id") or f"P{idx}"
        desc = _PartDescriptor(
            part_id=pid,
            staff_count=_detect_part_staff_count(part),
            score_part_el=copy.deepcopy(score_parts[pid]) if pid in score_parts else None,
            default_clefs=_extract_initial_clefs(part),
        )
        out.append((desc, part))
    return out


def _match_page_parts_to_canonical(
    canonical: list[_PartDescriptor],
    page_parts: list[tuple[_PartDescriptor, ET.Element]],
) -> dict[int, ET.Element]:
    """Match a page's parts to canonical slot indices by part ID and staff count."""
    matched: dict[int, ET.Element] = {}
    used_page_idxs: set[int] = set()

    # Exact (part_id, staff_count) match first.
    for c_idx, c_desc in enumerate(canonical):
        for p_idx, (p_desc, p_el) in enumerate(page_parts):
            if p_idx in used_page_idxs:
                continue
            if p_desc.part_id == c_desc.part_id and p_desc.staff_count == c_desc.staff_count:
                matched[c_idx] = p_el
                used_page_idxs.add(p_idx)
                break

    # Staff count match next (handles e.g. single part 2 staff piano intro page matching P2).
    for c_idx, c_desc in enumerate(canonical):
        if c_idx in matched:
            continue
        for p_idx, (p_desc, p_el) in enumerate(page_parts):
            if p_idx in used_page_idxs:
                continue
            if p_desc.staff_count == c_desc.staff_count:
                matched[c_idx] = p_el
                used_page_idxs.add(p_idx)
                break

    # Fallback by part_id match.
    for c_idx, c_desc in enumerate(canonical):
        if c_idx in matched:
            continue
        for p_idx, (p_desc, p_el) in enumerate(page_parts):
            if p_idx in used_page_idxs:
                continue
            if p_desc.part_id == c_desc.part_id:
                matched[c_idx] = p_el
                used_page_idxs.add(p_idx)
                break

    # Final positional fallback for any remaining unmatched parts.
    for c_idx in range(len(canonical)):
        if c_idx in matched:
            continue
        for p_idx, (_, p_el) in enumerate(page_parts):
            if p_idx not in used_page_idxs:
                matched[c_idx] = p_el
                used_page_idxs.add(p_idx)
                break

    return matched


def _rescale_measure_ticks(measure: ET.Element, scale: int) -> None:
    if scale == 1:
        return
    for el in measure.iter():
        tag = _strip_ns(el.tag)
        if tag in ("duration", "offset"):
            val = _parse_int(el.text)
            if val is not None:
                el.text = str(val * scale)


def _make_whole_rest_measure(
    *,
    divisions: int,
    time_sig: tuple[int, int],
    staff_count: int,
    include_header: bool,
    key_sig: tuple[int, str] | None,
    clefs: list[ET.Element],
) -> ET.Element:
    m = ET.Element("measure", {"number": "1"})
    if include_header:
        attr = ET.SubElement(m, "attributes")
        d_el = ET.SubElement(attr, "divisions")
        d_el.text = str(divisions)
        if key_sig is not None:
            k_el = ET.SubElement(attr, "key")
            ET.SubElement(k_el, "fifths").text = str(key_sig[0])
            if key_sig[1]:
                ET.SubElement(k_el, "mode").text = key_sig[1]
        t_el = ET.SubElement(attr, "time")
        ET.SubElement(t_el, "beats").text = str(time_sig[0])
        ET.SubElement(t_el, "beat-type").text = str(time_sig[1])
        if staff_count > 1:
            ET.SubElement(attr, "staves").text = str(staff_count)
            ET.SubElement(attr, "part-symbol").text = "brace"
        if clefs:
            for c in clefs:
                attr.append(copy.deepcopy(c))
        else:
            c1 = ET.SubElement(attr, "clef", {"number": "1"})
            ET.SubElement(c1, "sign").text = "G"
            ET.SubElement(c1, "line").text = "2"
            if staff_count > 1:
                c2 = ET.SubElement(attr, "clef", {"number": "2"})
                ET.SubElement(c2, "sign").text = "F"
                ET.SubElement(c2, "line").text = "4"

    ticks_frac = _measure_expected_quarters(*time_sig) * divisions
    ticks = max(1, int(round(float(ticks_frac))))
    for s_idx in range(1, staff_count + 1):
        if s_idx > 1:
            bk = ET.SubElement(m, "backup")
            ET.SubElement(bk, "duration").text = str(ticks)
        note = ET.SubElement(m, "note")
        ET.SubElement(note, "rest", {"measure": "yes"})
        ET.SubElement(note, "duration").text = str(ticks)
        ET.SubElement(note, "voice").text = "1" if s_idx == 1 else str(4 * s_idx - 3)
        ET.SubElement(note, "staff").text = str(s_idx)
    return m


def _extract_key_tuple(attr: ET.Element) -> tuple[int, str] | None:
    k_el = _find_child(attr, "key")
    if k_el is None:
        return None
    fifths = _parse_int(_child_text(k_el, "fifths"), 0) or 0
    mode_el = _find_child(k_el, "mode")
    mode = (mode_el.text or "").strip().lower() if mode_el is not None else ""
    return fifths, mode


def _extract_clef_map(attr: ET.Element) -> dict[str, tuple[str, str]]:
    clefs: dict[str, tuple[str, str]] = {}
    for c_el in _find_children(attr, "clef"):
        c_num = c_el.get("number", "1")
        sign_el = _find_child(c_el, "sign")
        line_el = _find_child(c_el, "line")
        sign = (sign_el.text or "").strip().upper() if sign_el is not None else ""
        line = (line_el.text or "").strip() if line_el is not None else ""
        clefs[c_num] = (sign, line)
    return clefs


def _set_or_update_divisions(measure: ET.Element, target_div: int) -> None:
    attr = _find_child(measure, "attributes")
    if attr is None:
        attr = ET.Element("attributes")
        insert_at = 1 if (len(measure) > 0 and _strip_ns(measure[0].tag) == "print") else 0
        measure.insert(insert_at, attr)
    d_el = _find_child(attr, "divisions")
    if d_el is None:
        d_el = ET.Element("divisions")
        attr.insert(0, d_el)
    d_el.text = str(target_div)
    _merge_and_order_attributes(measure)


def stitch_musicxml_trees(page_roots: list[ET.Element], *, title: str | None = None) -> ET.Element:
    """Stitch multiple MusicXML page trees into a single multi part MusicXML score tree.

    Preserves all parts across pages, pads missing parts with whole measure rests,
    harmonizes <divisions> via exact math.lcm integer scaling, deduplicates unchanged
    <attributes> on page breaks, preserves compound meters (such as 6/8) across page breaks,
    and never splits a single part, single staff solo score into multiple parts.
    """
    if not page_roots:
        raise ValueError("Cannot stitch an empty list of MusicXML pages.")
    if len(page_roots) == 1:
        single = copy.deepcopy(page_roots[0])
        if title and _find_child(single, "work") is None and _find_child(single, "movement-title") is None:
            work = ET.Element("work")
            ET.SubElement(work, "work-title").text = title
            single.insert(0, work)
        return single

    per_page_parts = [_collect_page_part_descriptors(r) for r in page_roots]
    non_empty_pages = [pp for pp in per_page_parts if pp]
    if not non_empty_pages:
        return copy.deepcopy(page_roots[0])

    # Choose canonical part schema from the first page with the maximum number of parts.
    canonical_source = max(non_empty_pages, key=lambda pp: len(pp))
    canonical: list[_PartDescriptor] = [copy.deepcopy(desc) for desc, _ in canonical_source]

    # Map each page's parts into canonical slots.
    page_slot_maps: list[dict[int, ET.Element]] = [
        _match_page_parts_to_canonical(canonical, pp) for pp in per_page_parts
    ]

    # Compute exact LCM divisions per canonical part across all pages.
    target_divs: list[int] = []
    for slot_idx in range(len(canonical)):
        divs: list[int] = [1]
        for slot_map in page_slot_maps:
            p_el = slot_map.get(slot_idx)
            if p_el is None:
                continue
            for m in _find_children(p_el, "measure"):
                attr = _find_child(m, "attributes")
                if attr is not None:
                    d_el = _find_child(attr, "divisions")
                    if d_el is not None:
                        d_val = _parse_int(d_el.text)
                        if d_val and d_val > 0:
                            divs.append(d_val)
        lcm_div = 1
        for d in divs:
            lcm_div = math.lcm(lcm_div, d)
        target_divs.append(max(1, lcm_div))

    # Build output document root.
    first_root = page_roots[0]
    out_root = ET.Element(first_root.tag, dict(first_root.attrib))
    work_el = _find_child(first_root, "work")
    if work_el is not None:
        out_root.append(copy.deepcopy(work_el))
    elif title:
        work_el = ET.SubElement(out_root, "work")
        ET.SubElement(work_el, "work-title").text = title
    mov_el = _find_child(first_root, "movement-title")
    if mov_el is not None:
        out_root.append(copy.deepcopy(mov_el))
    ident_el = _find_child(first_root, "identification")
    if ident_el is not None:
        out_root.append(copy.deepcopy(ident_el))

    part_list = ET.SubElement(out_root, "part-list")
    for idx, c_desc in enumerate(canonical, start=1):
        if c_desc.score_part_el is not None:
            sp = copy.deepcopy(c_desc.score_part_el)
            sp.set("id", c_desc.part_id)
            part_list.append(sp)
        else:
            sp = ET.SubElement(part_list, "score-part", {"id": c_desc.part_id})
            ET.SubElement(sp, "part-name").text = f"Part {idx}"

    out_parts: list[ET.Element] = [
        ET.SubElement(out_root, "part", {"id": c_desc.part_id}) for c_desc in canonical
    ]

    # Per canonical part active state tracked across page breaks.
    active_keys: list[tuple[int, str] | None] = [None for _ in canonical]
    active_times: list[tuple[int, int] | None] = [None for _ in canonical]
    active_staves: list[int | None] = [None for _ in canonical]
    active_clefs: list[dict[str, tuple[str, str]]] = [{} for _ in canonical]

    for page_idx, slot_map in enumerate(page_slot_maps):
        page_m_counts = [len(_find_children(p_el, "measure")) for p_el in slot_map.values()]
        page_len = max(page_m_counts, default=0)
        if page_len == 0:
            continue

        # Reference time/key per measure on this page from any present part (used if padding a missing part).
        ref_time_by_m: list[tuple[int, int]] = []
        ref_key_first: tuple[int, str] | None = None
        ref_part = next(iter(slot_map.values()))
        ref_t = active_times[next(iter(slot_map.keys()))] or (4, 4)
        for m_i, rm in enumerate(_find_children(ref_part, "measure")):
            r_attr = _find_child(rm, "attributes")
            if r_attr is not None:
                r_time_el = _find_child(r_attr, "time")
                parsed_t = _parse_time_element(r_time_el) if r_time_el is not None else None
                if parsed_t is not None:
                    ref_t = parsed_t
                if m_i == 0:
                    ref_key_first = _extract_key_tuple(r_attr)
            ref_time_by_m.append(ref_t)
        while len(ref_time_by_m) < page_len:
            ref_time_by_m.append(ref_t)

        for slot_idx, c_desc in enumerate(canonical):
            out_part = out_parts[slot_idx]
            target_div = target_divs[slot_idx]
            src_part = slot_map.get(slot_idx)
            src_measures = [copy.deepcopy(m) for m in _find_children(src_part, "measure")] if src_part is not None else []

            # Rescale ticks in every source measure of this page to target_div.
            cur_src_div = 1
            for m in src_measures:
                attr = _find_child(m, "attributes")
                if attr is not None:
                    d_el = _find_child(attr, "divisions")
                    if d_el is not None:
                        d_val = _parse_int(d_el.text)
                        if d_val and d_val > 0:
                            cur_src_div = d_val
                scale = target_div // cur_src_div
                _rescale_measure_ticks(m, scale)

            # Pad missing measures on this page with whole measure rests.
            if len(src_measures) < page_len:
                for pad_i in range(len(src_measures), page_len):
                    is_first_overall = len(out_part) == 0 and pad_i == 0
                    pad_time = active_times[slot_idx] or ref_time_by_m[pad_i]
                    pad_key = active_keys[slot_idx] or ref_key_first
                    src_measures.append(
                        _make_whole_rest_measure(
                            divisions=target_div,
                            time_sig=pad_time,
                            staff_count=c_desc.staff_count,
                            include_header=is_first_overall,
                            key_sig=pad_key,
                            clefs=c_desc.default_clefs,
                        )
                    )

            for local_idx, m in enumerate(src_measures):
                is_first_in_score = len(out_part) == 0
                is_page_break = (page_idx > 0 and local_idx == 0)

                if is_page_break:
                    pr = _find_child(m, "print")
                    if pr is None:
                        m.insert(0, ET.Element("print", {"new-page": "yes", "new-system": "yes"}))
                    else:
                        pr.set("new-page", "yes")

                attr = _find_child(m, "attributes")
                if is_first_in_score:
                    _set_or_update_divisions(m, target_div)
                    attr = _find_child(m, "attributes")
                elif attr is not None:
                    # Remove redundant <divisions> after measure 1 (all ticks already scaled to target_div).
                    d_el = _find_child(attr, "divisions")
                    if d_el is not None:
                        attr.remove(d_el)

                if attr is not None:
                    # Compound meter preservation & unchanged attribute deduplication on page 2+ starts.
                    t_el = _find_child(attr, "time")
                    if t_el is not None:
                        parsed_t = _parse_time_element(t_el)
                        prev_t = active_times[slot_idx]
                        if is_page_break and parsed_t is not None and prev_t is not None:
                            same_length = _measure_expected_quarters(*parsed_t) == _measure_expected_quarters(*prev_t)
                            if parsed_t == prev_t or (prev_t in _COMPOUND_METERS and same_length):
                                attr.remove(t_el)
                            else:
                                active_times[slot_idx] = parsed_t
                        elif parsed_t is not None:
                            active_times[slot_idx] = parsed_t

                    k_tuple = _extract_key_tuple(attr)
                    if k_tuple is not None:
                        if is_page_break and active_keys[slot_idx] == k_tuple:
                            k_el = _find_child(attr, "key")
                            if k_el is not None:
                                attr.remove(k_el)
                        else:
                            active_keys[slot_idx] = k_tuple

                    st_el = _find_child(attr, "staves")
                    if st_el is not None:
                        st_val = _parse_int(st_el.text)
                        if is_page_break and st_val is not None and active_staves[slot_idx] == st_val:
                            attr.remove(st_el)
                            ps_el = _find_child(attr, "part-symbol")
                            if ps_el is not None:
                                attr.remove(ps_el)
                        elif st_val is not None:
                            active_staves[slot_idx] = st_val

                    clef_map = _extract_clef_map(attr)
                    if clef_map:
                        if is_page_break and all(
                            active_clefs[slot_idx].get(c_num) == c_val for c_num, c_val in clef_map.items()
                        ):
                            for c_el in list(_find_children(attr, "clef")):
                                attr.remove(c_el)
                        else:
                            active_clefs[slot_idx].update(clef_map)

                    if len(attr) == 0:
                        m.remove(attr)

                out_part.append(m)

    # Run right forward repeat normalization across stitched page boundaries and renumber sequentially.
    for out_part in out_parts:
        _normalize_right_forward_repeats(out_part)
        _deduplicate_volta_starts(out_part)
        for m_num, m in enumerate(_find_children(out_part, "measure"), start=1):
            m.set("number", str(m_num))

    return out_root


def stitch_musicxml_strings(xml_pages: Sequence[str], *, title: str | None = None) -> str:
    """Stitch multiple MusicXML page strings into a single MusicXML string."""
    roots = [ET.fromstring(xml) for xml in xml_pages]
    stitched = stitch_musicxml_trees(roots, title=title)
    return ET.tostring(stitched, encoding="unicode", xml_declaration=True)


def stitch_musicxml_files(
    xml_paths: Sequence[Union[str, Path]],
    out_path: Union[str, Path],
    *,
    title: str | None = None,
) -> Path:
    """Stitch multiple MusicXML page files into a single output MusicXML file."""
    roots = [ET.parse(Path(p)).getroot() for p in xml_paths]
    stitched = stitch_musicxml_trees(roots, title=title)
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(ET.tostring(stitched, encoding="unicode", xml_declaration=True), encoding="utf-8")
    return dest
