"""Pluggable OMR backend adapters and Vision LLM patch applier."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Union

from ..schema import (
    DynamicMark,
    ExpressionMark,
    GraceNote,
    HairpinSpan,
    KeySignature,
    NoteEvent,
    Pitch,
    ScoreIR,
    SlurSpan,
    TempoMark,
    TimeSignature,
    to_fraction,
)
from .homr_instrumented import is_homr_python_available, run_homr_with_diagnostics
from .musicxml import load_musicxml
from .musicxml_sanitize import postprocess_homr_musicxml, stitch_musicxml_files
from .pdf_render import render_pdf_pages
from .smt_omr import SmtBackend


class OMRBackend(ABC):
    name: str

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if the external OMR engine is installed locally."""

    @abstractmethod
    def recognize(self, image_paths: list[Path], out_dir: Path) -> Path:
        """Run OMR on page images and return the generated MusicXML (.xml/.mxl) path."""


class HomrBackend(OMRBackend):
    name = "homr"

    def _exe(self) -> str | None:
        found = shutil.which("homr")
        if found:
            return found
        # Do not resolve() sys.executable: venv python is often a symlink to the base interpreter
        venv_bin = Path(sys.executable).parent / "homr"
        if venv_bin.is_file():
            return str(venv_bin)
        return None

    def is_available(self) -> bool:
        return self._exe() is not None

    def recognize_pages(
        self,
        image_paths: list[Path],
        out_dir: Path,
        *,
        progress_cb: Callable[[str, int, int], None] | None = None,
    ) -> list[Path]:
        exe = self._exe()
        if not exe:
            raise RuntimeError(
                "homr is not installed. Install with: uv pip install -e '.[omr]'"
            )
        out_dir.mkdir(parents=True, exist_ok=True)
        work_dir = out_dir / "_homr_work"
        work_dir.mkdir(parents=True, exist_ok=True)
        collected: list[Path] = []
        total_pages = len(image_paths)
        for idx, img in enumerate(image_paths, start=1):
            if progress_cb is not None:
                progress_cb("recognizing", idx, total_pages)
            # Copy input into _homr_work so homr sidecar files never pollute source directories
            staged = work_dir / f"page-{idx:04d}_{img.name}"
            shutil.copy2(img, staged)
            subprocess.run([exe, str(staged)], cwd=str(work_dir), check=True)
            # homr writes <stem>.musicxml next to the input image
            found = None
            for cand in (
                staged.with_suffix(".musicxml"),
                staged.with_suffix(".xml"),
                work_dir / f"{staged.stem}.musicxml",
                work_dir / f"{staged.stem}.xml",
            ):
                if cand.exists():
                    found = cand
                    break
            if found is not None:
                dest = out_dir / f"page-{idx:04d}_{img.stem}{found.suffix}"
                if found.suffix.lower() in (".musicxml", ".xml"):
                    dest.write_text(
                        postprocess_homr_musicxml(found.read_text(encoding="utf-8")),
                        encoding="utf-8",
                    )
                elif found.resolve() != dest.resolve():
                    shutil.copy2(found, dest)
                collected.append(dest)
        if not collected:
            collected = sorted(
                list(out_dir.glob("*.musicxml"))
                + list(out_dir.glob("*.mxl"))
                + list(out_dir.glob("*.xml"))
            )
        if not collected:
            raise RuntimeError(f"homr completed without producing MusicXML in {out_dir}")
        return collected

    def recognize(self, image_paths: list[Path], out_dir: Path) -> Path:
        return self.recognize_pages(image_paths, out_dir)[0]


class AudiverisBackend(OMRBackend):
    name = "audiveris"

    def is_available(self) -> bool:
        return shutil.which("audiveris") is not None or Path("/Applications/Audiveris.app/Contents/MacOS/Audiveris").exists()

    def _exe(self) -> str:
        found = shutil.which("audiveris")
        if found:
            return found
        mac_app = Path("/Applications/Audiveris.app/Contents/MacOS/Audiveris")
        if mac_app.exists():
            return str(mac_app)
        raise RuntimeError(
            "Audiveris is not installed. Download Audiveris or install homr with: uv pip install -e '.[omr]'"
        )

    def recognize(self, image_paths: list[Path], out_dir: Path) -> Path:
        exe = self._exe()
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [exe, "-batch", "-export", "-output", str(out_dir), "--"] + [str(p) for p in image_paths]
        subprocess.run(cmd, check=True)
        candidates = sorted(list(out_dir.glob("*.mxl")) + list(out_dir.glob("*.musicxml")) + list(out_dir.glob("*.xml")))
        if not candidates:
            raise RuntimeError(f"Audiveris completed without producing MusicXML in {out_dir}")
        return candidates[0]


def detect_available_backends() -> list[str]:
    """Return names of OMR backends currently available on this machine."""
    backends: list[OMRBackend] = [HomrBackend(), AudiverisBackend()]
    names = [b.name for b in backends if b.is_available()]
    if SmtBackend().is_available():
        names.append("smt")
    return names


def run_omr(
    input_path: Union[str, Path],
    out_dir: Union[str, Path],
    backend: str = "auto",
    dpi: int = 300,
    *,
    confidence: bool = True,
    adaptive_slice: bool = False,
    solo_mode: bool = False,
    preprocess: bool = False,
    beat_constrained: bool | None = None,
    tromr_dir: Union[str, Path, None] = None,
    smt_checkpoint: Union[str, Path, None] = None,
    max_pages: int | None = None,
    progress_cb: Callable[[str, int, int], None] | None = None,
) -> ScoreIR:
    """Run OMR on a PDF or image and parse the resulting MusicXML into ScoreIR."""
    src = Path(input_path)
    work = Path(out_dir)
    work.mkdir(parents=True, exist_ok=True)

    if src.suffix.lower() == ".pdf":
        if progress_cb is not None:
            progress_cb("rendering", 0, max_pages if (max_pages is not None and max_pages > 0) else 1)
        page_list = list(range(1, max_pages + 1)) if (max_pages is not None and max_pages > 0) else None
        images = render_pdf_pages(src, work / "pages", dpi=dpi, pages=page_list)
    else:
        images = [src]

    if backend == "smt":
        smt = SmtBackend(checkpoint=Path(smt_checkpoint) if smt_checkpoint else None)
        if not smt.is_available():
            raise RuntimeError(
                f"Requested OMR backend 'smt' is not available (checkpoint: {smt.checkpoint})."
            )
        score = smt.recognize_to_score(images, work / "smt", title=src.stem, progress_cb=progress_cb)
        score.source["input"] = str(src)
        return score

    registry: dict[str, OMRBackend] = {
        "homr": HomrBackend(),
        "audiveris": AudiverisBackend(),
    }
    chosen: OMRBackend | None = None
    if backend == "auto":
        for name in ("homr", "audiveris"):
            if registry[name].is_available():
                chosen = registry[name]
                break
        if chosen is None:
            raise RuntimeError(
                "No OMR backend found. Install homr (uv pip install -e '.[omr]') "
                "or Audiveris, or pass an existing MusicXML/MXL file."
            )
    else:
        if backend not in registry:
            raise ValueError(f"Unknown OMR backend: {backend!r}. Expected auto, homr, audiveris, or smt.")
        chosen = registry[backend]
        if not chosen.is_available():
            raise RuntimeError(f"Requested OMR backend {backend!r} is not installed.")

    omr_conf: dict[str, Any] | None = None
    has_custom_tromr = tromr_dir is not None or bool((os.environ.get("SHEET2MIDI_TROMR_DIR") or "").strip())
    use_instrumented = (
        chosen.name == "homr"
        and (confidence or adaptive_slice or solo_mode or preprocess or beat_constrained is True or has_custom_tromr)
        and is_homr_python_available()
    )
    if use_instrumented:
        xml_paths, omr_conf = run_homr_with_diagnostics(
            images,
            work / "xml",
            adaptive_slice=adaptive_slice,
            solo_mode=solo_mode,
            preprocess=preprocess,
            beat_constrained=(beat_constrained is not False),
            tromr_dir=tromr_dir,
            progress_cb=progress_cb,
        )
    elif isinstance(chosen, HomrBackend):
        xml_paths = chosen.recognize_pages(images, work / "xml", progress_cb=progress_cb)
    else:
        if progress_cb is not None:
            progress_cb("recognizing", 1, len(images))
        xml_paths = [chosen.recognize(images, work / "xml")]

    stitched_xml: Path | None = None
    if len(xml_paths) > 1 and all(p.suffix.lower() in (".musicxml", ".xml") and p.exists() for p in xml_paths):
        stitched_xml = stitch_musicxml_files(
            xml_paths,
            work / "xml" / f"{src.stem}_stitched.musicxml",
            title=src.stem,
        )
        score = load_musicxml(stitched_xml)
    else:
        score = load_musicxml(xml_paths[0])
        if len(xml_paths) > 1 and score.parts:
            offset = max((m.number for p in score.parts for m in p.measures), default=0)
            for page_idx, xp in enumerate(xml_paths[1:], start=2):
                page_score = load_musicxml(xp)
                if not page_score.parts:
                    continue
                for p_idx, p in enumerate(page_score.parts):
                    if p_idx >= len(score.parts):
                        break
                    base_part = score.parts[p_idx]
                    id_map: dict[str, str] = {}
                    for m in p.measures:
                        m.number += offset
                        for ev in m.events:
                            new_id = f"p{page_idx}_{ev.id}"
                            id_map[ev.id] = new_id
                            ev.id = new_id
                        base_part.measures.append(m)
                    for s in p.slurs:
                        s.start_event_id = id_map.get(s.start_event_id, s.start_event_id)
                        s.end_event_id = id_map.get(s.end_event_id, s.end_event_id)
                        base_part.slurs.append(s)
                    for d in p.dynamics:
                        d.measure += offset
                        base_part.dynamics.append(d)
                    for h in p.hairpins:
                        h.start_measure += offset
                        h.end_measure += offset
                        base_part.hairpins.append(h)
                    for ex in p.expressions:
                        ex.measure += offset
                        base_part.expressions.append(ex)
                for tm in page_score.tempo_marks:
                    tm.measure += offset
                    score.tempo_marks.append(tm)
                offset = max((m.number for p in score.parts for m in p.measures), default=offset)

    score.source = {
        "format": "omr",
        "backend": chosen.name,
        "input": str(src),
        "musicxml": (
            str(stitched_xml)
            if stitched_xml is not None
            else (str(xml_paths[0]) if len(xml_paths) == 1 else [str(x) for x in xml_paths])
        ),
    }
    if stitched_xml is not None:
        score.source["page_musicxml"] = [str(x) for x in xml_paths]
    if omr_conf is not None:
        score.source["omr_confidence"] = omr_conf
        score.source["omr_options"] = {
            "confidence": confidence,
            "adaptive_slice": adaptive_slice,
            "solo_mode": solo_mode,
            "preprocess": preprocess,
        }
    return score


def apply_vision_patch(score: ScoreIR, patch: dict[str, Any]) -> ScoreIR:
    """Apply structured JSON corrections from a Vision LLM or human auditor to a ScoreIR."""
    parts_by_id = {p.id: p for p in score.parts}

    if "title" in patch:
        score.title = str(patch["title"])
    if "composer" in patch:
        score.composer = str(patch["composer"])
    for tm in patch.get("tempo_marks", []) or []:
        score.tempo_marks.append(TempoMark.from_dict(tm))

    for p_patch in patch.get("parts", []) or []:
        pid = str(p_patch.get("id", score.parts[0].id if score.parts else "P1"))
        if pid not in parts_by_id:
            continue
        part = parts_by_id[pid]
        if "instrument" in p_patch:
            part.instrument = str(p_patch["instrument"])
        if "transpose_semitones" in p_patch:
            part.transpose_semitones = int(p_patch["transpose_semitones"])
        if "midi_program" in p_patch:
            part.midi_program = int(p_patch["midi_program"])
        if "staves" in p_patch:
            part.staves = max(1, int(p_patch["staves"]))
        measures_by_num = {m.number: m for m in part.measures}
        event_to_measure = {ev.id: m.number for m in part.measures for ev in m.events}
        events_by_id = {ev.id: ev for m in part.measures for ev in m.events}
        patched_measure_nums: set[int] = {
            int(mn) for mn in (p_patch.get("replace_measures") or [])
        }

        for m_patch in p_patch.get("measures", []) or []:
            m_num = int(m_patch["number"])
            if m_num not in measures_by_num:
                continue
            measure = measures_by_num[m_num]
            if "events" in m_patch:
                old_ids = {ev.id for ev in measure.events}
                for oid in old_ids:
                    events_by_id.pop(oid, None)
                measure.events = [NoteEvent.from_dict(e) for e in m_patch["events"]]
                for ev in measure.events:
                    events_by_id[ev.id] = ev
                    event_to_measure[ev.id] = m_num
                patched_measure_nums.add(m_num)
                # Drop slurs orphaned by replaced measure events
                part.slurs = [
                    sl for sl in part.slurs
                    if sl.start_event_id not in old_ids and sl.end_event_id not in old_ids
                ]
            if "time_signature" in m_patch:
                ts = m_patch["time_signature"]
                measure.time_signature = TimeSignature.from_dict(ts) if ts else None
            if "key_signature" in m_patch:
                ks = m_patch["key_signature"]
                measure.key_signature = KeySignature.from_dict(ks) if ks else None
            for flag in ("repeat_start", "repeat_end", "implicit_pickup", "new_system", "double_barline"):
                if flag in m_patch:
                    setattr(measure, flag, bool(m_patch[flag]))
            if "repeat_times" in m_patch:
                measure.repeat_times = int(m_patch["repeat_times"])
            if "volta" in m_patch:
                measure.volta = [int(v) for v in m_patch["volta"]] if m_patch["volta"] is not None else None
            if "navigation" in m_patch:
                measure.navigation = [str(n) for n in m_patch["navigation"]]

        for ev_patch in p_patch.get("event_updates", []) or []:
            ev_id = str(ev_patch["id"])
            if ev_id not in events_by_id:
                continue
            ev = events_by_id[ev_id]
            if "pitches" in ev_patch:
                ev.pitches = [Pitch.from_dict(p) for p in ev_patch["pitches"]]
            if "articulations" in ev_patch:
                ev.articulations = [str(a) for a in ev_patch["articulations"]]
            if "ornaments" in ev_patch:
                ev.ornaments = [str(o) for o in ev_patch["ornaments"]]
            if "graces" in ev_patch:
                ev.graces = [GraceNote.from_dict(g) for g in ev_patch["graces"]]
            if "breath_after" in ev_patch:
                ev.breath_after = bool(ev_patch["breath_after"])
            if "duration" in ev_patch:
                ev.duration = to_fraction(ev_patch["duration"])
            if "onset" in ev_patch:
                ev.onset = to_fraction(ev_patch["onset"])

        replace_all_markings = bool(p_patch.get("replace_markings", False))

        if p_patch.get("slurs") is not None and (p_patch.get("replace_slurs") or replace_all_markings):
            target_slur_ms = patched_measure_nums
            if target_slur_ms:
                part.slurs = [
                    sl for sl in part.slurs
                    if event_to_measure.get(sl.start_event_id) not in target_slur_ms
                    and event_to_measure.get(sl.end_event_id) not in target_slur_ms
                ]
            else:
                part.slurs = []
        existing_slur_keys = {
            (sl.start_event_id, sl.end_event_id, sl.voice, sl.staff)
            for sl in part.slurs
        }
        for sl in p_patch.get("slurs", []) or []:
            new_sl = SlurSpan.from_dict(sl)
            key = (new_sl.start_event_id, new_sl.end_event_id, new_sl.voice, new_sl.staff)
            if key not in existing_slur_keys:
                part.slurs.append(new_sl)
                existing_slur_keys.add(key)

        new_dynamics = [DynamicMark.from_dict(dm) for dm in (p_patch.get("dynamics") or [])]
        if new_dynamics:
            dyn_replace_ms = (
                {dm.measure for dm in new_dynamics}
                if (p_patch.get("replace_dynamics") or replace_all_markings)
                else patched_measure_nums
            )
            if dyn_replace_ms:
                part.dynamics = [d for d in part.dynamics if d.measure not in dyn_replace_ms]
            part.dynamics.extend(new_dynamics)

        new_hairpins = [HairpinSpan.from_dict(hp) for hp in (p_patch.get("hairpins") or [])]
        if new_hairpins:
            hp_replace_ms = (
                {h.start_measure for h in new_hairpins} | {h.end_measure for h in new_hairpins}
                if (p_patch.get("replace_hairpins") or replace_all_markings)
                else patched_measure_nums
            )
            if hp_replace_ms:
                part.hairpins = [
                    h for h in part.hairpins
                    if h.start_measure not in hp_replace_ms and h.end_measure not in hp_replace_ms
                ]
            part.hairpins.extend(new_hairpins)

        new_expressions = [ExpressionMark.from_dict(ex) for ex in (p_patch.get("expressions") or [])]
        if new_expressions:
            ex_replace_ms = (
                {e.measure for e in new_expressions}
                if (p_patch.get("replace_expressions") or replace_all_markings)
                else patched_measure_nums
            )
            if ex_replace_ms:
                part.expressions = [e for e in part.expressions if e.measure not in ex_replace_ms]
            part.expressions.extend(new_expressions)

    return score
