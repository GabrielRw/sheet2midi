"""MusicXML round trip export and optional Verovio/MuseScore SVG audit renderer."""

from __future__ import annotations

import shutil
import subprocess
from fractions import Fraction
from math import gcd
from pathlib import Path
from typing import Union
from xml.etree import ElementTree as ET

from ..schema import ScoreIR


def _lcm(a: int, b: int) -> int:
    return abs(a * b) // gcd(a, b) if a and b else 1


def _compute_divisions(score: ScoreIR) -> int:
    div = 4
    for part in score.parts:
        for measure in part.measures:
            for ev in measure.events:
                div = _lcm(div, ev.duration.denominator)
                div = _lcm(div, ev.onset.denominator)
    return min(max(div, 4), 1920)


def _duration_type_and_dots(dur_q: Fraction) -> tuple[str | None, int]:
    mapping = {
        Fraction(4): ("whole", 0),
        Fraction(3): ("half", 1),
        Fraction(2): ("half", 0),
        Fraction(3, 2): ("quarter", 1),
        Fraction(1): ("quarter", 0),
        Fraction(3, 4): ("eighth", 1),
        Fraction(1, 2): ("eighth", 0),
        Fraction(3, 8): ("16th", 1),
        Fraction(1, 4): ("16th", 0),
        Fraction(3, 16): ("32nd", 1),
        Fraction(1, 8): ("32nd", 0),
        Fraction(1, 16): ("64th", 0),
    }
    return mapping.get(dur_q, (None, 0))


def _quantize_mei_duration(dur_q: Fraction, tuplet: tuple[int, int] | None = None) -> tuple[str, int, int]:
    """Return (mei_dur, dots, tuplet_num) where tuplet_num is 2 for duplet, 3 for triplet/sextuplet, else 1."""
    if tuplet == (2, 3):
        duplet_map: dict[Fraction, tuple[str, int, int]] = {
            Fraction(3): ("2", 0, 2),
            Fraction(3, 2): ("4", 0, 2),
            Fraction(3, 4): ("8", 0, 2),
            Fraction(3, 8): ("16", 0, 2),
            Fraction(3, 16): ("32", 0, 2),
        }
        if dur_q in duplet_map:
            return duplet_map[dur_q]
    exact_map: dict[Fraction, tuple[str, int, int]] = {
        Fraction(4): ("1", 0, 1),
        Fraction(3): ("2", 1, 1),
        Fraction(2): ("2", 0, 1),
        Fraction(3, 2): ("4", 1, 1),
        Fraction(1): ("4", 0, 1),
        Fraction(3, 4): ("8", 1, 1),
        Fraction(1, 2): ("8", 0, 1),
        Fraction(3, 8): ("16", 1, 1),
        Fraction(1, 4): ("16", 0, 1),
        Fraction(3, 16): ("32", 1, 1),
        Fraction(1, 8): ("32", 0, 1),
        Fraction(1, 16): ("64", 0, 1),
        Fraction(2, 3): ("4", 0, 3),
        Fraction(1, 3): ("8", 0, 3),
        Fraction(1, 6): ("16", 0, 3),
        Fraction(1, 12): ("32", 0, 3),
    }
    if dur_q in exact_map:
        return exact_map[dur_q]
    table = list(exact_map.items())
    best = ("4", 0, 1)
    best_err = float("inf")
    val = float(dur_q)
    for frac, spec in table:
        err = abs(val - float(frac))
        if err < best_err:
            best_err = err
            best = spec
    return best


def _mei_dur_and_dots(dur_q: Fraction) -> tuple[str, int]:
    dur_s, dots, _ = _quantize_mei_duration(dur_q)
    return dur_s, dots


def _build_mei_event_element(
    ev,
    ev_to_xmlid: dict[str, str],
    part_id: str,
    abs_st: int,
    pending_ctrls: list[ET.Element],
    mei_ns: str,
    xml_ns: str,
) -> tuple[ET.Element, int]:
    dur_s, dots, tup = _quantize_mei_duration(ev.duration, getattr(ev, "tuplet", None))
    if ev.is_rest:
        r_attrs = {"dur": dur_s}
        if dots:
            r_attrs["dots"] = str(dots)
        return ET.Element(f"{{{mei_ns}}}rest", r_attrs), tup

    xml_id = ev_to_xmlid.get(ev.id, f"s2m-{part_id}-{ev.id}")
    if len(ev.pitches) == 1:
        pitch = ev.pitches[0]
        n_attrs = {
            f"{{{xml_ns}}}id": xml_id,
            "pname": pitch.step.lower(),
            "oct": str(pitch.octave),
            "dur": dur_s,
        }
        if dots:
            n_attrs["dots"] = str(dots)
        if pitch.alter:
            n_attrs["accid.ges"] = _MEI_ACCID.get(pitch.alter, "")
        el = ET.Element(f"{{{mei_ns}}}note", n_attrs)
        for art in ev.articulations:
            code = _MEI_ARTIC.get(art)
            if code:
                ET.SubElement(el, f"{{{mei_ns}}}artic", {"artic": code})
    else:
        c_attrs = {f"{{{xml_ns}}}id": xml_id, "dur": dur_s}
        if dots:
            c_attrs["dots"] = str(dots)
        el = ET.Element(f"{{{mei_ns}}}chord", c_attrs)
        for pitch in ev.pitches:
            p_attrs = {"pname": pitch.step.lower(), "oct": str(pitch.octave)}
            if pitch.alter:
                p_attrs["accid.ges"] = _MEI_ACCID.get(pitch.alter, "")
            ET.SubElement(el, f"{{{mei_ns}}}note", p_attrs)

    for orn in ev.ornaments:
        if orn == "fermata":
            pending_ctrls.append(ET.Element(f"{{{mei_ns}}}fermata", {"staff": str(abs_st), "startid": f"#{xml_id}", "place": "above"}))
        elif orn == "trill":
            pending_ctrls.append(ET.Element(f"{{{mei_ns}}}trill", {"staff": str(abs_st), "startid": f"#{xml_id}", "place": "above"}))
        elif orn == "turn":
            pending_ctrls.append(ET.Element(f"{{{mei_ns}}}turn", {"staff": str(abs_st), "startid": f"#{xml_id}", "place": "above"}))

    return el, tup


def _flush_mei_beam(layer: ET.Element, beam_buf: list[tuple[ET.Element, int]], mei_ns: str) -> None:
    if not beam_buf:
        return
    if len(beam_buf) == 1:
        layer.append(beam_buf[0][0])
        beam_buf.clear()
        return
    if len(beam_buf) == 2 and all(t == 2 for _, t in beam_buf):
        beam_el = ET.SubElement(layer, f"{{{mei_ns}}}beam")
        tup_el = ET.SubElement(beam_el, f"{{{mei_ns}}}tuplet", {"num": "2", "numbase": "3", "bracket.visible": "true", "num.format": "count"})
        for elem, _ in beam_buf:
            tup_el.append(elem)
        beam_buf.clear()
        return
    if len(beam_buf) == 2 and all(t == 3 for _, t in beam_buf):
        tup_el = ET.SubElement(layer, f"{{{mei_ns}}}tuplet", {"num": "3", "numbase": "2", "bracket.visible": "false", "num.format": "count"})
        for elem, _ in beam_buf:
            tup_el.append(elem)
        beam_buf.clear()
        return

    beam_el = ET.SubElement(layer, f"{{{mei_ns}}}beam")
    if all(t == 3 for _, t in beam_buf) and len(beam_buf) in (3, 6):
        num = "6" if len(beam_buf) == 6 else "3"
        numbase = "4" if len(beam_buf) == 6 else "2"
        tup_el = ET.SubElement(beam_el, f"{{{mei_ns}}}tuplet", {"num": num, "numbase": numbase, "bracket.visible": "false", "num.format": "count"})
        for elem, _ in beam_buf:
            tup_el.append(elem)
    else:
        k = 0
        while k < len(beam_buf):
            if beam_buf[k][1] == 2 and k + 1 < len(beam_buf) and beam_buf[k + 1][1] == 2:
                tup_el = ET.SubElement(beam_el, f"{{{mei_ns}}}tuplet", {"num": "2", "numbase": "3", "bracket.visible": "true", "num.format": "count"})
                tup_el.append(beam_buf[k][0])
                tup_el.append(beam_buf[k + 1][0])
                k += 2
                continue
            if beam_buf[k][1] == 3:
                end = k
                while end < len(beam_buf) and beam_buf[end][1] == 3:
                    end += 1
                run_len = end - k
                if run_len in (3, 6):
                    num = "6" if run_len == 6 else "3"
                    numbase = "4" if run_len == 6 else "2"
                    tup_el = ET.SubElement(beam_el, f"{{{mei_ns}}}tuplet", {"num": num, "numbase": numbase, "bracket.visible": "false", "num.format": "count"})
                    for elem, _ in beam_buf[k:end]:
                        tup_el.append(elem)
                    k = end
                    continue
            beam_el.append(beam_buf[k][0])
            k += 1
    beam_buf.clear()


def export_musicxml(score: ScoreIR, out_path: Union[str, Path]) -> Path:
    """Export a clean MusicXML score from ScoreIR for round trip visual verification."""
    divisions = _compute_divisions(score)
    root = ET.Element("score-partwise", version="3.1")
    work = ET.SubElement(root, "work")
    ET.SubElement(work, "work-title").text = score.title
    if score.composer:
        ident = ET.SubElement(root, "identification")
        creator = ET.SubElement(ident, "creator", type="composer")
        creator.text = score.composer

    part_list = ET.SubElement(root, "part-list")
    for p in score.parts:
        sp = ET.SubElement(part_list, "score-part", id=p.id)
        ET.SubElement(sp, "part-name").text = p.name

    for p in score.parts:
        p_el = ET.SubElement(root, "part", id=p.id)
        slur_starts = {s.start_event_id for s in p.slurs}
        slur_stops = {s.end_event_id for s in p.slurs}
        dyn_by_m: dict[int, list] = {}
        for dm in p.dynamics:
            dyn_by_m.setdefault(dm.measure, []).append(dm)

        for m_idx, m in enumerate(p.measures):
            m_el = ET.SubElement(p_el, "measure", number=str(m.number))
            if m_idx == 0 or m.time_signature or m.key_signature:
                attrs = ET.SubElement(m_el, "attributes")
                if m_idx == 0:
                    ET.SubElement(attrs, "divisions").text = str(divisions)
                if m.key_signature is not None:
                    k_el = ET.SubElement(attrs, "key")
                    ET.SubElement(k_el, "fifths").text = str(m.key_signature.fifths)
                if m.time_signature is not None:
                    t_el = ET.SubElement(attrs, "time")
                    ET.SubElement(t_el, "beats").text = str(m.time_signature.numerator)
                    ET.SubElement(t_el, "beat-type").text = str(m.time_signature.denominator)
                if m_idx == 0:
                    if p.staves > 1:
                        ET.SubElement(attrs, "staves").text = str(p.staves)
                    clef = ET.SubElement(attrs, "clef")
                    ET.SubElement(clef, "sign").text = "G"
                    ET.SubElement(clef, "line").text = "2"

            for dm in dyn_by_m.get(m.number, []):
                d_el = ET.SubElement(m_el, "direction", placement="below")
                dt = ET.SubElement(d_el, "direction-type")
                dyns = ET.SubElement(dt, "dynamics")
                ET.SubElement(dyns, dm.mark)

            if m.repeat_start:
                bl = ET.SubElement(m_el, "barline", location="left")
                ET.SubElement(bl, "repeat", direction="forward")

            # Emit events grouped sequentially per voice/staff
            grouped: dict[tuple[str, int], list] = {}
            for ev in m.events:
                grouped.setdefault((ev.voice, ev.staff), []).append(ev)

            first_vs = True
            prev_end_ticks = 0
            for (voice, staff), evs in grouped.items():
                if not first_vs and prev_end_ticks > 0:
                    bk = ET.SubElement(m_el, "backup")
                    ET.SubElement(bk, "duration").text = str(prev_end_ticks)
                first_vs = False
                cur_ticks = 0
                for ev in sorted(evs, key=lambda e: e.onset):
                    ev_onset_ticks = int(round(ev.onset * divisions))
                    ev_dur_ticks = max(1, int(round(ev.duration * divisions)))
                    if ev_onset_ticks > cur_ticks:
                        fw = ET.SubElement(m_el, "forward")
                        ET.SubElement(fw, "duration").text = str(ev_onset_ticks - cur_ticks)
                        cur_ticks = ev_onset_ticks

                    if ev.is_rest:
                        n_el = ET.SubElement(m_el, "note")
                        ET.SubElement(n_el, "rest")
                        ET.SubElement(n_el, "duration").text = str(ev_dur_ticks)
                        ET.SubElement(n_el, "voice").text = voice
                        if getattr(ev, "tuplet", None) == (2, 3) and ev.duration in (Fraction(3), Fraction(3, 2), Fraction(3, 4), Fraction(3, 8)):
                            nt, ndots = _duration_type_and_dots(ev.duration * Fraction(2, 3))
                            if nt:
                                ET.SubElement(n_el, "type").text = nt
                            tm_el = ET.SubElement(n_el, "time-modification")
                            ET.SubElement(tm_el, "actual-notes").text = "2"
                            ET.SubElement(tm_el, "normal-notes").text = "3"
                        else:
                            nt, ndots = _duration_type_and_dots(ev.duration)
                            if nt:
                                ET.SubElement(n_el, "type").text = nt
                            for _ in range(ndots):
                                ET.SubElement(n_el, "dot")
                        ET.SubElement(n_el, "staff").text = str(staff)
                        if (ev.ornaments and "fermata" in ev.ornaments) or ev.caesura_after:
                            nots = ET.SubElement(n_el, "notations")
                            if ev.ornaments and "fermata" in ev.ornaments:
                                ET.SubElement(nots, "fermata")
                            if ev.caesura_after:
                                arts_el = ET.SubElement(nots, "articulations")
                                ET.SubElement(arts_el, "caesura")
                    else:
                        for p_i, pitch in enumerate(ev.pitches):
                            n_el = ET.SubElement(m_el, "note")
                            if p_i > 0:
                                ET.SubElement(n_el, "chord")
                            pel = ET.SubElement(n_el, "pitch")
                            ET.SubElement(pel, "step").text = pitch.step
                            if pitch.alter:
                                ET.SubElement(pel, "alter").text = str(pitch.alter)
                            ET.SubElement(pel, "octave").text = str(pitch.octave)
                            ET.SubElement(n_el, "duration").text = str(ev_dur_ticks)
                            if pitch.tie_stop or ev.tie_stop:
                                ET.SubElement(n_el, "tie", type="stop")
                            if pitch.tie_start or ev.tie_start:
                                ET.SubElement(n_el, "tie", type="start")
                            ET.SubElement(n_el, "voice").text = voice
                            if getattr(ev, "tuplet", None) == (2, 3) and ev.duration in (Fraction(3), Fraction(3, 2), Fraction(3, 4), Fraction(3, 8)):
                                nt, ndots = _duration_type_and_dots(ev.duration * Fraction(2, 3))
                                if nt:
                                    ET.SubElement(n_el, "type").text = nt
                                tm_el = ET.SubElement(n_el, "time-modification")
                                ET.SubElement(tm_el, "actual-notes").text = "2"
                                ET.SubElement(tm_el, "normal-notes").text = "3"
                            else:
                                nt, ndots = _duration_type_and_dots(ev.duration)
                                if nt:
                                    ET.SubElement(n_el, "type").text = nt
                                for _ in range(ndots):
                                    ET.SubElement(n_el, "dot")
                            ET.SubElement(n_el, "staff").text = str(staff)
                            has_nots = (
                                ev.id in slur_starts
                                or ev.id in slur_stops
                                or ev.articulations
                                or ev.ornaments
                                or ev.breath_after
                                or ev.caesura_after
                            )
                            if p_i == 0 and has_nots:
                                nots = ET.SubElement(n_el, "notations")
                                if ev.id in slur_stops:
                                    ET.SubElement(nots, "slur", type="stop", number="1")
                                if ev.id in slur_starts:
                                    ET.SubElement(nots, "slur", type="start", number="1")
                                if ev.articulations or ev.breath_after or ev.caesura_after:
                                    arts_el = ET.SubElement(nots, "articulations")
                                    for a in ev.articulations:
                                        tag = "strong-accent" if a == "marcato" else ("detached-legato" if a == "portato" else a)
                                        ET.SubElement(arts_el, tag)
                                    if ev.breath_after:
                                        ET.SubElement(arts_el, "breath-mark")
                                    if ev.caesura_after:
                                        ET.SubElement(arts_el, "caesura")
                                if ev.ornaments:
                                    orns_el = ET.SubElement(nots, "ornaments")
                                    for o in ev.ornaments:
                                        if o == "fermata":
                                            ET.SubElement(nots, "fermata")
                                        elif o == "trill":
                                            ET.SubElement(orns_el, "trill-mark")
                                        elif o == "turn":
                                            ET.SubElement(orns_el, "turn")
                                        elif o == "mordent":
                                            ET.SubElement(orns_el, "mordent")
                    cur_ticks += ev_dur_ticks
                prev_end_ticks = max(prev_end_ticks, cur_ticks)

            if m.repeat_end:
                bl = ET.SubElement(m_el, "barline", location="right")
                ET.SubElement(bl, "repeat", direction="backward", times=str(m.repeat_times))

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ") if hasattr(ET, "indent") else None
    tree.write(dest, encoding="utf-8", xml_declaration=True)
    return dest


_MEI_ACCID = {-2: "ff", -1: "f", 0: "n", 1: "s", 2: "ss"}
_MEI_ARTIC = {
    "staccato": "stacc",
    "tenuto": "ten",
    "accent": "acc",
    "marcato": "marc",
    "staccatissimo": "stacciss",
    "portato": "ten stacc",
}


def _fifths_to_mei_keysig(fifths: int) -> str:
    if fifths == 0:
        return "0"
    return f"{fifths}s" if fifths > 0 else f"{abs(fifths)}f"


def export_mei(
    score: ScoreIR,
    out_path: Union[str, Path],
    measure_range: tuple[int, int] | None = None,
) -> Path:
    """Export ScoreIR to Verovio-ready MEI 5 XML with beaming, tuplets, hairpins, and tstamp breaths."""
    MEI_NS = "http://www.music-encoding.org/ns/mei"
    XML_NS = "http://www.w3.org/XML/1998/namespace"
    ET.register_namespace("", MEI_NS)
    mei = ET.Element(f"{{{MEI_NS}}}mei", meiversion="5.0")
    head = ET.SubElement(mei, f"{{{MEI_NS}}}meiHead")
    fdesc = ET.SubElement(head, f"{{{MEI_NS}}}fileDesc")
    tstmt = ET.SubElement(fdesc, f"{{{MEI_NS}}}titleStmt")
    ET.SubElement(tstmt, f"{{{MEI_NS}}}title").text = score.title or "Untitled"
    ET.SubElement(fdesc, f"{{{MEI_NS}}}pubStmt")

    music = ET.SubElement(mei, f"{{{MEI_NS}}}music")
    body = ET.SubElement(music, f"{{{MEI_NS}}}body")
    mdiv = ET.SubElement(body, f"{{{MEI_NS}}}mdiv")
    sc_el = ET.SubElement(mdiv, f"{{{MEI_NS}}}score")

    first_part = score.parts[0] if score.parts else None
    all_first_measures = first_part.measures if first_part else []
    included_nums: set[int] | None = None
    if measure_range is not None:
        m_lo, m_hi = measure_range
        included_nums = {m.number for m in all_first_measures if m_lo <= m.number <= m_hi}
    active_ts_num = 4
    active_ts_den = 4
    active_ks_fifths = 0
    if first_part and first_part.measures:
        for m in first_part.measures:
            if m.time_signature is not None:
                if included_nums is None or m.number <= min(included_nums, default=m.number):
                    active_ts_num = m.time_signature.numerator
                    active_ts_den = m.time_signature.denominator
            if m.key_signature is not None:
                if included_nums is None or m.number <= min(included_nums, default=m.number):
                    active_ks_fifths = m.key_signature.fifths
            if included_nums is None:
                break
    meter_count = active_ts_num
    meter_unit = active_ts_den

    sdef = ET.SubElement(
        sc_el,
        f"{{{MEI_NS}}}scoreDef",
        {
            "meter.count": str(meter_count),
            "meter.unit": str(meter_unit),
            "key.sig": _fifths_to_mei_keysig(active_ks_fifths),
        },
    )
    sgrp = ET.SubElement(sdef, f"{{{MEI_NS}}}staffGrp")
    staff_n = 1
    part_staff_base: dict[str, int] = {}
    for p in score.parts:
        part_staff_base[p.id] = staff_n
        for st_idx in range(max(1, p.staves)):
            clef_shape = "F" if (p.staves > 1 and st_idx == 1) else "G"
            clef_line = "4" if clef_shape == "F" else "2"
            ET.SubElement(
                sgrp,
                f"{{{MEI_NS}}}staffDef",
                {
                    "n": str(staff_n),
                    "lines": "5",
                    "clef.shape": clef_shape,
                    "clef.line": clef_line,
                },
            )
            staff_n += 1

    section = ET.SubElement(sc_el, f"{{{MEI_NS}}}section")
    part_measures_map: dict[str, list] = {}
    for p in score.parts:
        if measure_range is None:
            part_measures_map[p.id] = list(p.measures)
        else:
            m_lo, m_hi = measure_range
            part_measures_map[p.id] = [m for m in p.measures if m_lo <= m.number <= m_hi]

    max_measures = max((len(ms) for ms in part_measures_map.values()), default=0)

    ev_to_xmlid: dict[str, str] = {}
    ev_to_measure: dict[str, int] = {}
    for p in score.parts:
        for m in part_measures_map[p.id]:
            for ev in m.events:
                if not ev.is_rest and ev.pitches:
                    xml_id = f"s2m-{p.id}-{ev.id}"
                    ev_to_xmlid[ev.id] = xml_id
                    ev_to_measure[ev.id] = m.number

    cur_meter_count = meter_count
    cur_meter_unit = meter_unit
    ref_measures = part_measures_map.get(first_part.id, []) if first_part else []
    measure_idx_by_num = {m.number: i for i, m in enumerate(ref_measures)}

    for m_idx in range(max_measures):
        ref_m = ref_measures[m_idx] if m_idx < len(ref_measures) else None
        m_num = ref_m.number if ref_m else m_idx + 1
        if ref_m and ref_m.time_signature:
            cur_meter_count = ref_m.time_signature.numerator
            cur_meter_unit = ref_m.time_signature.denominator
        if m_idx > 0 and ref_m and (ref_m.key_signature is not None or ref_m.time_signature is not None):
            sd_attrs: dict[str, str] = {}
            if ref_m.key_signature is not None:
                sd_attrs["key.sig"] = _fifths_to_mei_keysig(ref_m.key_signature.fifths)
            if ref_m.time_signature is not None:
                sd_attrs["meter.count"] = str(ref_m.time_signature.numerator)
                sd_attrs["meter.unit"] = str(ref_m.time_signature.denominator)
            ET.SubElement(section, f"{{{MEI_NS}}}scoreDef", sd_attrs)

        m_attrs: dict[str, str] = {f"{{{XML_NS}}}id": f"s2m-m-{m_num}", "n": str(m_num)}
        if ref_m and ref_m.repeat_start:
            m_attrs["left"] = "rptstart"
        if ref_m and ref_m.repeat_end:
            m_attrs["right"] = "rptend"
        elif m_idx == max_measures - 1:
            m_attrs["right"] = "end"
        m_el = ET.SubElement(section, f"{{{MEI_NS}}}measure", m_attrs)

        beat_q = Fraction(4, cur_meter_unit or 4)
        compound_meter = (cur_meter_unit == 8 and cur_meter_count % 3 == 0)
        beam_span = Fraction(3, 2) if compound_meter else (Fraction(2) if cur_meter_unit == 2 else Fraction(1))
        pending_ctrls: list[ET.Element] = []

        for p in score.parts:
            p_ms = part_measures_map[p.id]
            if m_idx >= len(p_ms):
                continue
            m = p_ms[m_idx]
            base_st = part_staff_base[p.id]
            by_staff: dict[int, list] = {}
            for ev in m.events:
                by_staff.setdefault(ev.staff, []).append(ev)

            for st_offset in range(max(1, p.staves)):
                abs_st = base_st + st_offset
                st_el = ET.SubElement(m_el, f"{{{MEI_NS}}}staff", {"n": str(abs_st)})
                evs = sorted(by_staff.get(st_offset + 1, []), key=lambda e: (e.voice, e.onset))
                by_voice: dict[str, list] = {}
                for ev in evs:
                    by_voice.setdefault(ev.voice, []).append(ev)
                if not by_voice:
                    layer = ET.SubElement(st_el, f"{{{MEI_NS}}}layer", {"n": "1"})
                    ET.SubElement(layer, f"{{{MEI_NS}}}mRest")
                    continue

                for v_i, (_v_key, v_evs) in enumerate(by_voice.items(), start=1):
                    layer = ET.SubElement(st_el, f"{{{MEI_NS}}}layer", {"n": str(v_i)})
                    if len(v_evs) == 1 and v_evs[0].is_rest:
                        mr_id = f"s2m-mr-{p.id}-{m.number}-{v_i}"
                        ET.SubElement(layer, f"{{{MEI_NS}}}mRest", {f"{{{XML_NS}}}id": mr_id})
                        if v_evs[0].ornaments and "fermata" in v_evs[0].ornaments:
                            pending_ctrls.append(
                                ET.Element(f"{{{MEI_NS}}}fermata", {"staff": str(abs_st), "startid": f"#{mr_id}", "place": "above"})
                            )
                        continue

                    beam_buf: list[tuple[ET.Element, int]] = []
                    duplet_buf: list[ET.Element] = []
                    for ev in v_evs:
                        elem, tup = _build_mei_event_element(ev, ev_to_xmlid, p.id, abs_st, pending_ctrls, MEI_NS, XML_NS)
                        if tup == 2:
                            _flush_mei_beam(layer, beam_buf, MEI_NS)
                            duplet_buf.append(elem)
                            if len(duplet_buf) == 2:
                                tup_el = ET.SubElement(
                                    layer,
                                    f"{{{MEI_NS}}}tuplet",
                                    {"num": "2", "numbase": "3", "bracket.visible": "true", "num.format": "count"},
                                )
                                if not any(e.tag.endswith("}rest") for e in duplet_buf):
                                    b_el = ET.SubElement(tup_el, f"{{{MEI_NS}}}beam")
                                    for d_el in duplet_buf:
                                        b_el.append(d_el)
                                else:
                                    for d_el in duplet_buf:
                                        tup_el.append(d_el)
                                duplet_buf.clear()
                        else:
                            if duplet_buf:
                                for d_el in duplet_buf:
                                    layer.append(d_el)
                                duplet_buf.clear()
                            if ev.is_rest or ev.duration >= Fraction(4, 5):
                                _flush_mei_beam(layer, beam_buf, MEI_NS)
                                layer.append(elem)
                            else:
                                beam_buf.append((elem, tup))
                            next_onset = ev.onset + ev.duration
                            if int((next_onset + Fraction(1, 1000)) // beam_span) > int((ev.onset + Fraction(1, 1000)) // beam_span):
                                _flush_mei_beam(layer, beam_buf, MEI_NS)

                        if not ev.is_rest and ev.breath_after:
                            end_tstamp = 1.0 + float((ev.onset + ev.duration) / beat_q)
                            tstamp = min(cur_meter_count + 0.85, max(1.25, end_tstamp - 0.18))
                            pending_ctrls.append(
                                ET.Element(f"{{{MEI_NS}}}breath", {"staff": str(abs_st), "tstamp": f"{tstamp:.2f}", "place": "above"})
                            )
                        if ev.caesura_after:
                            end_tstamp = 1.0 + float((ev.onset + ev.duration) / beat_q)
                            tstamp = min(cur_meter_count + 0.90, max(1.25, end_tstamp - 0.14))
                            pending_ctrls.append(
                                ET.Element(f"{{{MEI_NS}}}caesura", {"staff": str(abs_st), "tstamp": f"{tstamp:.2f}", "place": "above"})
                            )
                    if duplet_buf:
                        for d_el in duplet_buf:
                            layer.append(d_el)
                        duplet_buf.clear()
                    _flush_mei_beam(layer, beam_buf, MEI_NS)

            for dm in p.dynamics:
                if dm.measure == m.number:
                    dyn_el = ET.Element(
                        f"{{{MEI_NS}}}dynam",
                        {
                            "staff": str(base_st + max(0, (dm.staff or 1) - 1)),
                            "tstamp": f"{1.0 + float(dm.onset / beat_q):.2f}",
                            "place": "below",
                        },
                    )
                    dyn_el.text = dm.mark
                    pending_ctrls.append(dyn_el)

            for hp in p.hairpins:
                if hp.start_measure == m.number:
                    form = "cres" if hp.kind == "cresc" else "dim"
                    st_t = 1.0 + float(hp.start_onset / beat_q)
                    end_t = 1.0 + float(hp.end_onset / beat_q)
                    end_idx = measure_idx_by_num.get(hp.end_measure, m_idx)
                    m_diff = max(0, end_idx - m_idx)
                    hp_attrs = {
                        "staff": str(base_st + max(0, (hp.staff or 1) - 1)),
                        "form": form,
                        "place": "below",
                        "tstamp": f"{st_t:.2f}",
                        "tstamp2": f"{m_diff}m+{end_t:.2f}",
                    }
                    pending_ctrls.append(ET.Element(f"{{{MEI_NS}}}hairpin", hp_attrs))

            for sl in p.slurs:
                if ev_to_measure.get(sl.start_event_id) == m.number:
                    s_id = ev_to_xmlid.get(sl.start_event_id)
                    e_id = ev_to_xmlid.get(sl.end_event_id)
                    if s_id and e_id:
                        pending_ctrls.append(
                            ET.Element(f"{{{MEI_NS}}}slur", {"staff": str(base_st), "startid": f"#{s_id}", "endid": f"#{e_id}"})
                        )

        for ctrl in pending_ctrls:
            m_el.append(ctrl)

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tree = ET.ElementTree(mei)
    if hasattr(ET, "indent"):
        ET.indent(tree, space="  ")
    tree.write(dest, encoding="utf-8", xml_declaration=True)
    return dest


def build_visual_diff_strip(
    orig_image: Union[str, Path],
    draft_image: Union[str, Path],
    out_path: Union[str, Path],
    label: str = "",
) -> Path:
    """Stack original scan strip above draft ScoreIR render for Vision diff auditing."""
    try:
        from PIL import Image, ImageDraw  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Pillow is required to build visual diff strips. Install with: uv pip install -e '.[pdf]'"
        ) from exc

    orig = Image.open(orig_image).convert("RGB")
    draft = Image.open(draft_image).convert("RGB")
    target_w = max(orig.width, 640)
    if orig.width != target_w:
        orig = orig.resize((target_w, max(1, int(round(orig.height * (target_w / orig.width))))), Image.Resampling.LANCZOS)
    draft_h = max(1, int(round(draft.height * (target_w / max(1, draft.width)))))
    draft = draft.resize((target_w, draft_h), Image.Resampling.LANCZOS)

    header_h = 28
    divider_h = 12
    total_h = header_h + orig.height + divider_h + header_h + draft.height
    canvas = Image.new("RGB", (target_w, total_h), (245, 245, 245))
    draw = ImageDraw.Draw(canvas)

    top_label = f"ORIGINAL SCAN{(' | ' + label) if label else ''}"
    bot_label = f"DRAFT SCOREIR RENDER{(' | ' + label) if label else ''}"
    draw.rectangle((0, 0, target_w, header_h), fill=(28, 32, 38))
    draw.text((12, 8), top_label, fill=(255, 255, 255))
    canvas.paste(orig, (0, header_h))

    div_y = header_h + orig.height
    draw.rectangle((0, div_y, target_w, div_y + divider_h), fill=(210, 65, 50))

    bot_hdr_y = div_y + divider_h
    draw.rectangle((0, bot_hdr_y, target_w, bot_hdr_y + header_h), fill=(28, 60, 108))
    draw.text((12, bot_hdr_y + 8), bot_label, fill=(255, 255, 255))
    canvas.paste(draft, (0, bot_hdr_y + header_h))

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dest)
    return dest


def score_strip_density_mismatch(
    orig_image: Union[str, Path],
    draft_note_count: int,
    measure_count: int = 1,
    ink_threshold: int = 175,
) -> dict[str, object]:
    """Estimate vertical ink peak count in a staff strip and flag density mismatches."""
    try:
        from PIL import Image  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Pillow is required for density mismatch scoring. Install with: uv pip install -e '.[pdf]'"
        ) from exc

    img = Image.open(orig_image).convert("L")
    w, h = img.size
    px = img.load()

    # Locate the central staff band using horizontal ink projection
    row_counts = []
    for y in range(h):
        cnt = 0
        for x in range(0, w, 2):
            if px[x, y] < ink_threshold:
                cnt += 1
        row_counts.append(cnt)
    peak_row = max(row_counts) if row_counts else 0
    staff_rows = [y for y, c in enumerate(row_counts) if c >= peak_row * 0.12]
    if staff_rows:
        y0 = max(0, min(staff_rows))
        y1 = min(h, max(staff_rows) + 1)
    else:
        y0, y1 = int(h * 0.2), int(h * 0.8)

    band_h = max(1, y1 - y0)
    col_density: list[float] = []
    for x in range(w):
        dark = 0
        for y in range(y0, y1):
            if px[x, y] < ink_threshold:
                dark += 1
        col_density.append(dark / band_h)

    # Subtract baseline staff-line ink (estimated from low-percentile columns)
    sorted_d = sorted(col_density)
    baseline = sorted_d[min(len(sorted_d) - 1, int(len(sorted_d) * 0.35))] if sorted_d else 0.0
    above_base = [max(0.0, d - baseline) for d in col_density]
    thresh = max(0.06, (max(above_base) if above_base else 0.0) * 0.24)

    # Count distinct vertical ink clusters (noteheads/stems/accidentals/barlines)
    min_run = max(2, int(w * 0.0025))
    min_gap = max(2, int(w * 0.0035))
    clusters = 0
    x = 0
    while x < w:
        if above_base[x] < thresh:
            x += 1
            continue
        start = x
        gap = 0
        while x < w:
            if above_base[x] >= thresh:
                gap = 0
            else:
                gap += 1
                if gap >= min_gap:
                    break
            x += 1
        end = x - gap
        if end - start >= min_run:
            clusters += 1

    # Exclude approximate barlines from cluster estimate
    est_notes = max(0, clusters - max(0, measure_count - 1))
    draft_n = max(0, int(draft_note_count))
    ratio = round(est_notes / draft_n, 3) if draft_n > 0 else float(est_notes)
    flagged = False
    reason = "ok"
    if draft_n == 0 and est_notes >= 3:
        flagged = True
        reason = f"draft has 0 notes but image has ~{est_notes} ink columns"
    elif draft_n >= 6 and ratio >= 1.25:
        flagged = True
        reason = f"possible missing notes: est ~{est_notes} columns vs {draft_n} draft notes (ratio {ratio})"
    elif draft_n >= 6 and ratio <= 0.72:
        flagged = True
        reason = f"possible extra notes: est ~{est_notes} columns vs {draft_n} draft notes (ratio {ratio})"

    return {
        "estimated_columns": est_notes,
        "raw_clusters": clusters,
        "draft_notes": draft_n,
        "ratio": ratio,
        "flagged": flagged,
        "reason": reason,
    }


def render_audit_svg(score: ScoreIR, out_dir: Union[str, Path]) -> list[Path]:
    """Render ScoreIR to SVG pages via Verovio (Bravura, MEI 5) or MuseScore for visual audit."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mei_path = export_mei(score, out / "audit.mei")
    xml_path = export_musicxml(score, out / "audit.musicxml")

    try:
        import verovio  # type: ignore

        tk = verovio.toolkit()
        tk.setOptions({
            "font": "Bravura",
            "scale": 48,
            "pageWidth": 2166,
            "pageHeight": 60000,
            "adjustPageHeight": True,
            "breaks": "auto",
            "header": "none",
            "footer": "none",
            "spacingLinear": 0.30,
            "svgViewBox": True,
        })
        tk.loadFile(str(mei_path))
        pages: list[Path] = []
        for page_num in range(1, tk.getPageCount() + 1):
            svg = tk.renderToSVG(page_num)
            dest = out / f"audit-page-{page_num:03d}.svg"
            dest.write_text(svg, encoding="utf-8")
            pages.append(dest)
        return pages
    except ImportError:
        pass

    verovio_cli = shutil.which("verovio")
    if verovio_cli:
        dest = out / "audit-page.svg"
        subprocess.run([verovio_cli, "--font", "Bravura", "-o", str(dest), str(mei_path)], check=True)
        return sorted(out.glob("audit-page*.svg"))

    mscore_cli = shutil.which("mscore") or shutil.which("musescore")
    if mscore_cli:
        dest = out / "audit-page.svg"
        subprocess.run([mscore_cli, "-o", str(dest), str(xml_path)], check=True)
        return sorted(out.glob("audit-page*.svg"))

    raise RuntimeError(
        "No notation renderer available. Exported MEI to "
        f"{mei_path} and MusicXML to {xml_path}. Install Verovio (uv pip install -e '.[render]') to generate SVG pages."
    )
