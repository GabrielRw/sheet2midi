"""Pure stdlib bridge exposing sheet2midi conversion to Pyodide in the browser."""

from __future__ import annotations

import base64
import json
import tempfile
from pathlib import Path
from typing import Any

from . import __version__
from .ingest.musicxml import load_musicxml
from .ingest.smt_omr import ekern_to_score_ir
from .midi.smf import write_midi
from .profiles import PROFILES, resolve_profile
from .realize.performance import realize_score
from .schema import ScoreIR
from .verify.audit_render import export_mei, export_musicxml
from .verify.validator import validate_score

_SUPPORTED_XML_SUFFIXES = frozenset({".musicxml", ".xml", ".mxl"})
_SUPPORTED_JSON_SUFFIXES = frozenset({".json"})


def list_web_profiles() -> list[dict[str, Any]]:
    """Return profile metadata formatted for the browser UI selector."""
    return [
        {
            "name": p.name,
            "gm_program": p.gm_program,
            "transpose_semitones": p.transpose_semitones,
            "min_midi": p.min_midi,
            "max_midi": p.max_midi,
            "sustained": p.sustained,
            "supports_pedal": p.supports_pedal,
        }
        for p in PROFILES.values()
    ]


def _build_tempo_segments(
    ppq: int, tempo_events: list[tuple[int, float]]
) -> list[tuple[int, float, float]]:
    """Precompute (start_tick, start_seconds, seconds_per_tick) segments from sorted tempo events."""
    ordered = sorted(tempo_events, key=lambda item: item[0]) if tempo_events else [(0, 100.0)]
    if ordered[0][0] > 0:
        ordered = [(0, ordered[0][1])] + ordered

    segments: list[tuple[int, float, float]] = []
    cur_tick = 0
    cur_sec = 0.0
    cur_spt = (60.0 / max(10.0, float(ordered[0][1]))) / max(24, int(ppq))

    for tick, bpm in ordered:
        t = max(0, int(tick))
        if t > cur_tick:
            cur_sec += (t - cur_tick) * cur_spt
            cur_tick = t
        cur_spt = (60.0 / max(10.0, float(bpm))) / max(24, int(ppq))
        if segments and segments[-1][0] == cur_tick:
            segments[-1] = (cur_tick, cur_sec, cur_spt)
        else:
            segments.append((cur_tick, cur_sec, cur_spt))
    return segments


def _tick_to_seconds(tick: int, segments: list[tuple[int, float, float]]) -> float:
    """Convert an absolute SMF tick to elapsed seconds using precomputed tempo segments."""
    t = max(0, int(tick))
    active = segments[0]
    for seg in segments:
        if seg[0] <= t:
            active = seg
        else:
            break
    return active[1] + (t - active[0]) * active[2]


def convert_bytes_for_web(
    filename: str,
    data: bytes,
    *,
    profile: str | None = None,
    humanize: float = 0.0,
    piano_pedal: bool = True,
    default_bpm: float | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Convert uploaded MusicXML, MXL, or ScoreIR JSON bytes into MIDI, MEI 5, and playback events."""
    safe_name = Path(filename or "score.musicxml").name
    suffix = Path(safe_name).suffix.lower()

    if suffix not in _SUPPORTED_XML_SUFFIXES and suffix not in _SUPPORTED_JSON_SUFFIXES:
        raise ValueError(
            f"Unsupported browser file type {suffix or '(none)'}. "
            "The client side web app converts MusicXML (.musicxml, .xml), compressed MXL (.mxl), "
            "and ScoreIR JSON (.json). For PDF or image OMR, run locally with: "
            'pip install "sheet2midi[omr,pdf]" && sheet2midi convert score.pdf -o out.mid'
        )

    if not data:
        raise ValueError("Uploaded file is empty.")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        in_path = tmp_path / f"input{suffix}"
        in_path.write_bytes(data)

        if suffix in _SUPPORTED_XML_SUFFIXES:
            score = load_musicxml(in_path)
        else:
            payload = json.loads(data.decode("utf-8"))
            score = ScoreIR.from_dict(payload)

        report = validate_score(score)

        profile_overrides: dict[str, str] | None = None
        if profile and profile.strip() and profile.strip().lower() != "auto":
            chosen = profile.strip()
            if chosen not in PROFILES:
                raise ValueError(f"Unknown instrument profile: {chosen!r}")
            profile_overrides = {part.id: chosen for part in score.parts}

        has_piano = False
        has_score_pedals = False
        for part in score.parts:
            override = profile_overrides.get(part.id) if profile_overrides else None
            resolved = resolve_profile(override or part.instrument)
            if resolved.supports_pedal:
                has_piano = True
                if part.pedals:
                    has_score_pedals = True

        humanize_val = max(0.0, min(1.0, float(humanize)))
        effective_humanize = humanize_val if has_piano else 0.0
        use_pedal = bool(piano_pedal) if has_piano else False

        bpm_val: float | None = None
        if default_bpm is not None and float(default_bpm) > 0:
            bpm_val = max(20.0, min(320.0, float(default_bpm)))

        perf = realize_score(
            score,
            profile_overrides=profile_overrides,
            humanize=effective_humanize,
            default_bpm=bpm_val,
            seed=int(seed),
            piano_auto_pedal=use_pedal,
            suppress_pedal=has_piano and not use_pedal,
        )
        midi_bytes = write_midi(perf)

        mei_path = tmp_path / "score.mei"
        xml_path = tmp_path / "score.musicxml"
        export_mei(score, mei_path)
        export_musicxml(score, xml_path)
        mei_xml = mei_path.read_text(encoding="utf-8")
        musicxml = xml_path.read_text(encoding="utf-8")

    segments = _build_tempo_segments(perf.ppq, perf.tempo_events)
    playback_events: list[dict[str, Any]] = []
    pedal_events: list[dict[str, Any]] = []

    for track in perf.tracks:
        for note in track.notes:
            start_s = _tick_to_seconds(note.tick_on, segments)
            end_s = max(start_s + 0.03, _tick_to_seconds(note.tick_off, segments))
            playback_events.append(
                {
                    "start_s": round(start_s, 4),
                    "end_s": round(end_s, 4),
                    "pitch": int(note.pitch),
                    "velocity": int(note.velocity),
                    "channel": int(note.channel),
                    "program": int(track.program),
                }
            )
        for cc in track.ccs:
            if cc.controller == 64:
                pedal_events.append(
                    {
                        "time_s": round(_tick_to_seconds(cc.tick, segments), 4),
                        "value": int(cc.value),
                        "channel": int(track.channel),
                    }
                )

    playback_events.sort(key=lambda ev: (ev["start_s"], ev["pitch"], ev["channel"]))
    pedal_events.sort(key=lambda ev: (ev["time_s"], ev["channel"]))

    if not has_piano:
        pedal_source = "none"
    elif not use_pedal:
        pedal_source = "off"
    elif has_score_pedals:
        pedal_source = "score"
    elif pedal_events:
        pedal_source = "auto"
    else:
        pedal_source = "none"

    max_measure = max((len(p.measures) for p in score.parts), default=0)

    return {
        "version": __version__,
        "title": score.title or safe_name,
        "filename": safe_name,
        "parts_count": len(score.parts),
        "measure_count": max_measure,
        "note_count": len(playback_events),
        "duration_seconds": round(float(perf.duration_seconds), 3),
        "midi_size_bytes": len(midi_bytes),
        "has_piano": has_piano,
        "piano_humanize_applied": effective_humanize,
        "pedal_source": pedal_source,
        "pedal_event_count": len(pedal_events),
        "validation": {
            "ok": report.ok,
            "errors": [i.to_dict() for i in report.errors],
            "warnings": [i.to_dict() for i in report.warnings],
        },
        "midi_b64": base64.b64encode(midi_bytes).decode("ascii"),
        "mei_xml": mei_xml,
        "musicxml": musicxml,
        "playback_events": playback_events,
        "pedal_events": pedal_events,
    }


def convert_ekern_for_web(
    filename: str,
    system_texts: list[str],
    *,
    profile: str | None = None,
    humanize: float = 0.0,
    piano_pedal: bool = True,
    default_bpm: float | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Convert browser side SMT **ekern_1.0 strings into ScoreIR JSON, MIDI, MEI 5, and playback events."""
    safe_name = Path(filename or "omr_scan.ekern").name
    score = ekern_to_score_ir(system_texts, title=Path(safe_name).stem)
    score_json = json.dumps(score.to_dict(), ensure_ascii=False)
    json_name = f"{Path(safe_name).stem}.json"
    result = convert_bytes_for_web(
        json_name,
        score_json.encode("utf-8"),
        profile=profile,
        humanize=humanize,
        piano_pedal=piano_pedal,
        default_bpm=default_bpm,
        seed=seed,
    )
    result["score_json"] = score_json
    return result


def convert_musicxml_pages_for_web(
    filename: str,
    xml_pages: list[str],
    *,
    profile: str | None = None,
    humanize: float = 0.0,
    piano_pedal: bool = True,
    default_bpm: float | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Merge one or more MusicXML page strings and convert to MIDI, MEI 5, and playback events."""
    if not xml_pages:
        raise ValueError("No MusicXML pages were produced by the browser scanner.")

    safe_name = Path(filename or "score.musicxml").name
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        paths: list[Path] = []
        for idx, xml_str in enumerate(xml_pages, start=1):
            p = tmp / f"page-{idx:04d}.musicxml"
            p.write_text(xml_str, encoding="utf-8")
            paths.append(p)

        score = load_musicxml(paths[0])
        if len(paths) > 1 and score.parts:
            base_part = score.parts[0]
            offset = max((m.number for m in base_part.measures), default=0)
            for page_idx, xp in enumerate(paths[1:], start=2):
                page_score = load_musicxml(xp)
                if not page_score.parts:
                    continue
                part = page_score.parts[0]
                id_map: dict[str, str] = {}
                for m in part.measures:
                    m.number += offset
                    for ev in m.events:
                        new_id = f"p{page_idx}_{ev.id}"
                        id_map[ev.id] = new_id
                        ev.id = new_id
                    base_part.measures.append(m)
                for s in part.slurs:
                    s.start_event_id = id_map.get(s.start_event_id, s.start_event_id)
                    s.end_event_id = id_map.get(s.end_event_id, s.end_event_id)
                    base_part.slurs.append(s)
                for d in part.dynamics:
                    d.measure += offset
                    base_part.dynamics.append(d)
                for h in part.hairpins:
                    h.start_measure += offset
                    h.end_measure += offset
                    base_part.hairpins.append(h)
                for ex in part.expressions:
                    ex.measure += offset
                    base_part.expressions.append(ex)
                for tm in page_score.tempo_marks:
                    tm.measure += offset
                    score.tempo_marks.append(tm)
                offset = max((m.number for m in base_part.measures), default=offset)

        if not score.title or score.title == paths[0].stem:
            score.title = Path(safe_name).stem
        score_json = json.dumps(score.to_dict(), ensure_ascii=False)

    result = convert_bytes_for_web(
        f"{Path(safe_name).stem}.json",
        score_json.encode("utf-8"),
        profile=profile,
        humanize=humanize,
        piano_pedal=piano_pedal,
        default_bpm=default_bpm,
        seed=seed,
    )
    result["score_json"] = score_json
    return result
