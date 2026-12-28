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


def _mei_dur_and_dots(dur_q: Fraction) -> tuple[str, int]:
    table = [
        (Fraction(4), "1", 0),
        (Fraction(3), "2", 1),
        (Fraction(2), "2", 0),
        (Fraction(3, 2), "4", 1),
        (Fraction(1), "4", 0),
        (Fraction(3, 4), "8", 1),
        (Fraction(1, 2), "8", 0),
        (Fraction(3, 8), "16", 1),
        (Fraction(1, 4), "16", 0),
        (Fraction(3, 16), "32", 1),
        (Fraction(1, 8), "32", 0),
        (Fraction(1, 16), "64", 0),
    ]
    best = ("4", 0)
    best_err = float("inf")
    val = float(dur_q)
    for frac, dur_s, dots in table:
        err = abs(val - float(frac))
        if err < best_err:
            best_err = err
            best = (dur_s, dots)
    return best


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
                        nt, ndots = _duration_type_and_dots(ev.duration)
                        if nt:
                            ET.SubElement(n_el, "type").text = nt
                        for _ in range(ndots):
                            ET.SubElement(n_el, "dot")
                        ET.SubElement(n_el, "staff").text = str(staff)
                        if ev.ornaments and "fermata" in ev.ornaments:
                            nots = ET.SubElement(n_el, "notations")
                            ET.SubElement(nots, "fermata")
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
                            )
                            if p_i == 0 and has_nots:
                                nots = ET.SubElement(n_el, "notations")
                                if ev.id in slur_stops:
                                    ET.SubElement(nots, "slur", type="stop", number="1")
                                if ev.id in slur_starts:
                                    ET.SubElement(nots, "slur", type="start", number="1")
                                if ev.articulations or ev.breath_after:
                                    arts_el = ET.SubElement(nots, "articulations")
                                    for a in ev.articulations:
                                        tag = "strong-accent" if a == "marcato" else ("detached-legato" if a == "portato" else a)
                                        ET.SubElement(arts_el, tag)
                                    if ev.breath_after:
                                        ET.SubElement(arts_el, "breath-mark")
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


def export_mei(score: ScoreIR, out_path: Union[str, Path]) -> Path:
    """Export ScoreIR to Verovio-ready MEI 5 XML with stable xml:id hooks and tstamp breaths."""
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
    first_m = first_part.measures[0] if first_part and first_part.measures else None
    ts = first_m.time_signature if first_m and first_m.time_signature else None
    ks = first_m.key_signature if first_m and first_m.key_signature else None
    meter_count = ts.numerator if ts else 4
    meter_unit = ts.denominator if ts else 4

    sdef = ET.SubElement(
        sc_el,
        f"{{{MEI_NS}}}scoreDef",
        {
            "meter.count": str(meter_count),
            "meter.unit": str(meter_unit),
            "key.sig": _fifths_to_mei_keysig(ks.fifths if ks else 0),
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
    max_measures = max((len(p.measures) for p in score.parts), default=0)

    # Index event IDs to MEI xml:id and measure number
    ev_to_xmlid: dict[str, str] = {}
    ev_to_measure: dict[str, int] = {}
    for p in score.parts:
        for m in p.measures:
            for ev in m.events:
                if not ev.is_rest and ev.pitches:
                    xml_id = f"s2m-{p.id}-{ev.id}"
                    ev_to_xmlid[ev.id] = xml_id
                    ev_to_measure[ev.id] = m.number

    cur_meter_count = meter_count
    cur_meter_unit = meter_unit
    for m_idx in range(max_measures):
        ref_m = first_part.measures[m_idx] if first_part and m_idx < len(first_part.measures) else None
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
        pending_ctrls: list[ET.Element] = []

        for p in score.parts:
            if m_idx >= len(p.measures):
                continue
            m = p.measures[m_idx]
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
                    for ev in v_evs:
                        dur_s, dots = _mei_dur_and_dots(ev.duration)
                        if ev.is_rest:
                            r_attrs = {"dur": dur_s}
                            if dots:
                                r_attrs["dots"] = str(dots)
                            ET.SubElement(layer, f"{{{MEI_NS}}}rest", r_attrs)
                            continue
                        xml_id = ev_to_xmlid.get(ev.id, f"s2m-{p.id}-{ev.id}")
                        if len(ev.pitches) == 1:
                            pitch = ev.pitches[0]
                            n_attrs = {
                                f"{{{XML_NS}}}id": xml_id,
                                "pname": pitch.step.lower(),
                                "oct": str(pitch.octave),
                                "dur": dur_s,
                            }
                            if dots:
                                n_attrs["dots"] = str(dots)
                            if pitch.alter:
                                n_attrs["accid.ges"] = _MEI_ACCID.get(pitch.alter, "")
                            n_el = ET.SubElement(layer, f"{{{MEI_NS}}}note", n_attrs)
                            for art in ev.articulations:
                                code = _MEI_ARTIC.get(art)
                                if code:
                                    ET.SubElement(n_el, f"{{{MEI_NS}}}artic", {"artic": code})
                        else:
                            c_attrs = {f"{{{XML_NS}}}id": xml_id, "dur": dur_s}
                            if dots:
                                c_attrs["dots"] = str(dots)
                            c_el = ET.SubElement(layer, f"{{{MEI_NS}}}chord", c_attrs)
                            for pitch in ev.pitches:
                                p_attrs = {"pname": pitch.step.lower(), "oct": str(pitch.octave)}
                                if pitch.alter:
                                    p_attrs["accid.ges"] = _MEI_ACCID.get(pitch.alter, "")
                                ET.SubElement(c_el, f"{{{MEI_NS}}}note", p_attrs)

                        for orn in ev.ornaments:
                            if orn == "fermata":
                                pending_ctrls.append(ET.Element(f"{{{MEI_NS}}}fermata", {"staff": str(abs_st), "startid": f"#{xml_id}", "place": "above"}))
                            elif orn == "trill":
                                pending_ctrls.append(ET.Element(f"{{{MEI_NS}}}trill", {"staff": str(abs_st), "startid": f"#{xml_id}", "place": "above"}))
                            elif orn == "turn":
                                pending_ctrls.append(ET.Element(f"{{{MEI_NS}}}turn", {"staff": str(abs_st), "startid": f"#{xml_id}", "place": "above"}))

                        if ev.breath_after:
                            end_tstamp = 1.0 + float((ev.onset + ev.duration) / beat_q)
                            tstamp = min(cur_meter_count + 0.85, max(1.25, end_tstamp - 0.18))
                            pending_ctrls.append(
                                ET.Element(f"{{{MEI_NS}}}breath", {"staff": str(abs_st), "tstamp": f"{tstamp:.2f}", "place": "above"})
                            )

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
