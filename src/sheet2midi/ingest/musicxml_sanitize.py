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
                q = _primary_voice_quarters(m, part_divs[p_idx])
                if q is not None and q > 0:
                    non_whole_durs.append(q)

        # Pick canonical bar duration for whole measure rests: sibling pickup/split duration if underfull.
        target_q = expected_q
        underfull_durs = [q for q in non_whole_durs if q < expected_q]
        if underfull_durs and len(underfull_durs) == len(non_whole_durs):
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
    _sync_sibling_parts(root)

    for part in _find_children(root, "part"):
        _repair_spurious_forwards_in_part(part)
        for idx, m in enumerate(_find_children(part, "measure"), start=1):
            m.set("number", str(idx))

    return root


def sanitize_musicxml(xml_str: str) -> str:
    """Sanitize a MusicXML document string and return serialized XML."""
    root = ET.fromstring(xml_str)
    sanitize_musicxml_tree(root)
    return ET.tostring(root, encoding="unicode", xml_declaration=True)


def postprocess_homr_musicxml(xml_str: str) -> str:
    """Run structural sanitization followed by compound duplet restoration on homr MusicXML."""
    sanitized = sanitize_musicxml(xml_str)
    return restore_compound_duplets_xml(sanitized)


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
