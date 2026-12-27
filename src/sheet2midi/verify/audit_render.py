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


def _duration_type(dur_q: Fraction) -> str | None:
    mapping = {
        Fraction(4): "whole",
        Fraction(2): "half",
        Fraction(1): "quarter",
        Fraction(1, 2): "eighth",
        Fraction(1, 4): "16th",
        Fraction(1, 8): "32nd",
        Fraction(1, 16): "64th",
    }
    return mapping.get(dur_q)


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
                        nt = _duration_type(ev.duration)
                        if nt:
                            ET.SubElement(n_el, "type").text = nt
                        ET.SubElement(n_el, "staff").text = str(staff)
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
                            nt = _duration_type(ev.duration)
                            if nt:
                                ET.SubElement(n_el, "type").text = nt
                            ET.SubElement(n_el, "staff").text = str(staff)
                            if p_i == 0 and (ev.id in slur_starts or ev.id in slur_stops or ev.articulations or ev.ornaments):
                                nots = ET.SubElement(n_el, "notations")
                                if ev.id in slur_stops:
                                    ET.SubElement(nots, "slur", type="stop", number="1")
                                if ev.id in slur_starts:
                                    ET.SubElement(nots, "slur", type="start", number="1")
                                if ev.articulations:
                                    arts_el = ET.SubElement(nots, "articulations")
                                    for a in ev.articulations:
                                        tag = "strong-accent" if a == "marcato" else ("detached-legato" if a == "portato" else a)
                                        ET.SubElement(arts_el, tag)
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


def render_audit_svg(score: ScoreIR, out_dir: Union[str, Path]) -> list[Path]:
    """Render ScoreIR to SVG pages via Verovio or MuseScore for round trip visual audit."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    xml_path = export_musicxml(score, out / "audit.musicxml")

    try:
        import verovio  # type: ignore

        tk = verovio.toolkit()
        tk.loadFile(str(xml_path))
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
        subprocess.run([verovio_cli, "-o", str(dest), str(xml_path)], check=True)
        return sorted(out.glob("audit-page*.svg"))

    mscore_cli = shutil.which("mscore") or shutil.which("musescore")
    if mscore_cli:
        dest = out / "audit-page.svg"
        subprocess.run([mscore_cli, "-o", str(dest), str(xml_path)], check=True)
        return sorted(out.glob("audit-page*.svg"))

    raise RuntimeError(
        "No notation renderer available. Exported MusicXML to "
        f"{xml_path}. Install Verovio (uv pip install -e '.[render]') to generate SVG pages."
    )
