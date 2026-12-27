"""Automated symbolic, round trip, golden snapshot, and OMR backtesting engine."""

from __future__ import annotations

import difflib
import hashlib
import json
import re
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Union

from ..ingest.musicxml import load_musicxml
from ..ingest.trompetbox import import_charlier_js, import_clarke_json
from ..midi.smf import decode_midi_notes, parse_midi, verify_midi, write_midi
from ..profiles import resolve_profile
from ..realize.dynamics import DYNAMIC_LEVEL, dynamic_to_level
from ..realize.performance import realize_score
from ..realize.timeline import build_play_notes, unroll_part_measures
from ..schema import ScoreIR
from .audit_render import export_musicxml
from .validator import validate_score

_EXPANDING_ORNAMENTS: frozenset[str] = frozenset(
    {"trill", "turn", "inverted_turn", "mordent", "inverted_mordent", "arpeggio"}
)
_SPIKE_MARKS: frozenset[str] = frozenset({"sf", "sfz", "fz", "rf", "rfz", "sffz"})


@dataclass
class ScoreBacktestResult:
    name: str
    source: str
    ok: bool
    midi_issues: list[str] = field(default_factory=list)
    expected_notes: int = 0
    decoded_notes: int = 0
    pitch_exact_rate: float = 1.0
    max_onset_tick_err: int = 0
    duration_err_ms: float = 0.0
    velocity_spread: int = 0
    cc_count: int = 0
    tempo_changes: int = 0
    roundtrip_pitch_match: float | None = None
    elapsed_ms: float = 0.0
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _load_score_file(path: Path) -> ScoreIR:
    suffix = path.suffix.lower()
    if suffix == ".json":
        return ScoreIR.load_json(path)
    if suffix in (".xml", ".musicxml", ".mxl"):
        return load_musicxml(path)
    raise ValueError(f"Unsupported backtest score format: {path.suffix!r}")


def _extract_written_pitches(score: ScoreIR, part_index: int | None = None) -> list[int]:
    pitches: list[int] = []
    parts = [score.parts[part_index]] if part_index is not None and part_index < len(score.parts) else score.parts
    for part in parts:
        for measure in part.measures:
            ordered = sorted(measure.events, key=lambda e: (e.staff, e.voice, e.onset))
            for ev in ordered:
                if ev.is_rest:
                    continue
                pitches.extend(sorted(p.midi for p in ev.pitches))
    return pitches


def _initial_fifths(score: ScoreIR) -> int:
    if not score.parts:
        return 0
    for m in score.parts[0].measures:
        if m.key_signature is not None:
            return m.key_signature.fifths
    return 0


def _part_has_dynamic_variation(part: Any) -> bool:
    if part.hairpins:
        return True
    levels: set[float] = set()
    for dm in part.dynamics:
        mark_low = dm.mark.strip().lower()
        if mark_low in _SPIKE_MARKS:
            continue
        levels.add(dynamic_to_level(mark_low, DYNAMIC_LEVEL["mf"]))
    return len(levels) >= 2


def backtest_score(
    score: ScoreIR,
    name: str,
    ppq: int = 960,
    check_roundtrip: bool = True,
) -> ScoreBacktestResult:
    """Verify symbolic MIDI fidelity, timing accuracy, dynamics, and optional XML round trip."""
    t0 = time.perf_counter()
    source = str(score.source.get("format", "score"))
    errors: list[str] = []

    perf = realize_score(score, ppq=ppq)
    midi_bytes = write_midi(perf)
    info = parse_midi(midi_bytes)
    decoded = decode_midi_notes(midi_bytes)
    midi_issues = verify_midi(info)

    # Build expected note stream across parts
    expected_all: list[tuple[int, int]] = []
    expected_unornamented: list[tuple[int, int]] = []
    seen_part_onsets: set[tuple[int, int, int]] = set()
    has_ornaments = False
    has_dyn_variation = False

    for part_idx, part in enumerate(score.parts):
        if _part_has_dynamic_variation(part):
            has_dyn_variation = True
        profile = resolve_profile(part.instrument)
        transpose = (
            profile.transpose_semitones
            if part.transpose_semitones == 0 and profile.transpose_semitones != 0
            else part.transpose_semitones
        )
        unrolled = unroll_part_measures(part.measures)
        play_notes, _ = build_play_notes(part, unrolled)
        for pn in play_notes:
            tick_on = max(0, int(round(float(pn.onset) * ppq)))
            concert_midi = max(0, min(127, pn.pitch.midi + transpose))
            dedup_key = (part_idx, tick_on, concert_midi)
            if dedup_key in seen_part_onsets:
                continue
            seen_part_onsets.add(dedup_key)
            expected_all.append((tick_on, concert_midi))
            is_pn_orn = bool(pn.graces) or any(o in _EXPANDING_ORNAMENTS for o in pn.ornaments)
            if is_pn_orn:
                has_ornaments = True
            else:
                expected_unornamented.append((tick_on, concert_midi))

    expected_all.sort(key=lambda pair: (pair[0], pair[1]))
    decoded_sorted = sorted(decoded, key=lambda n: (n["tick_on"], n["pitch"]))

    max_onset_tick_err = 0
    if not has_ornaments:
        exp_pitches = [p for _, p in expected_all]
        dec_pitches = [n["pitch"] for n in decoded_sorted]
        if not exp_pitches and not dec_pitches:
            pitch_exact_rate = 1.0
        else:
            pitch_exact_rate = round(difflib.SequenceMatcher(None, exp_pitches, dec_pitches).ratio(), 4)
        if len(decoded_sorted) == len(expected_all):
            for (e_tick, _), dn in zip(expected_all, decoded_sorted):
                err = abs(dn["tick_on"] - e_tick)
                if err > max_onset_tick_err:
                    max_onset_tick_err = err
        else:
            errors.append(f"Note count mismatch: expected {len(expected_all)}, decoded {len(decoded_sorted)}.")
            # Estimate nearest matching pitch onset error for diagnostics
            by_pitch: dict[int, list[int]] = {}
            for dn in decoded_sorted:
                by_pitch.setdefault(dn["pitch"], []).append(dn["tick_on"])
            for e_tick, e_pitch in expected_all:
                cands = by_pitch.get(e_pitch)
                if cands:
                    nearest = min(abs(c - e_tick) for c in cands)
                    if nearest > max_onset_tick_err:
                        max_onset_tick_err = nearest
        if pitch_exact_rate < 1.0:
            errors.append(f"Pitch sequence mismatch: exact rate {pitch_exact_rate}.")
        if max_onset_tick_err > 1:
            errors.append(f"Onset tick error too high: {max_onset_tick_err} ticks.")
    else:
        if len(decoded_sorted) < len(expected_all):
            errors.append(
                f"Ornamented score dropped notes: expected at least {len(expected_all)}, decoded {len(decoded_sorted)}."
            )
        by_pitch_dec: dict[int, list[int]] = {}
        for dn in decoded_sorted:
            by_pitch_dec.setdefault(dn["pitch"], []).append(dn["tick_on"])
        matched = 0
        for e_tick, e_pitch in expected_unornamented:
            cands = by_pitch_dec.get(e_pitch, [])
            best = min((abs(c - e_tick) for c in cands), default=None)
            if best is not None and best <= 2:
                matched += 1
                if best > max_onset_tick_err:
                    max_onset_tick_err = best
        pitch_exact_rate = (
            round(matched / len(expected_unornamented), 4) if expected_unornamented else 1.0
        )
        if pitch_exact_rate < 1.0:
            errors.append(
                f"Unornamented note anchor match incomplete: {matched}/{len(expected_unornamented)}."
            )

    duration_err_ms = round(abs(info["duration_seconds"] - perf.duration_seconds) * 1000.0, 3)
    if duration_err_ms > 25.0:
        errors.append(f"Duration discrepancy: {duration_err_ms} ms.")

    vel_mins = [tr["velocity_min"] for tr in info["tracks"] if tr["note_count"] > 0 and tr["velocity_min"] is not None]
    vel_maxs = [tr["velocity_max"] for tr in info["tracks"] if tr["note_count"] > 0 and tr["velocity_max"] is not None]
    velocity_spread = (max(vel_maxs) - min(vel_mins)) if vel_mins and vel_maxs else 0
    cc_count = sum(sum(tr["cc_counts"].values()) for tr in info["tracks"])

    if has_dyn_variation and len(decoded_sorted) >= 2 and cc_count == 0:
        errors.append("Expected CC automation events for score with dynamic variation.")

    roundtrip_pitch_match: float | None = None
    if check_roundtrip:
        with tempfile.TemporaryDirectory() as tmp:
            xml_path = Path(tmp) / "roundtrip.musicxml"
            export_musicxml(score, xml_path)
            reloaded = load_musicxml(xml_path)
            orig_pitches = _extract_written_pitches(score)
            rt_pitches = _extract_written_pitches(reloaded)
            if not orig_pitches and not rt_pitches:
                roundtrip_pitch_match = 1.0
            else:
                roundtrip_pitch_match = round(
                    difflib.SequenceMatcher(None, orig_pitches, rt_pitches).ratio(), 4
                )
            if roundtrip_pitch_match < 0.999:
                errors.append(
                    f"MusicXML round trip pitch mismatch: {roundtrip_pitch_match} "
                    f"(orig={len(orig_pitches)}, reloaded={len(rt_pitches)})."
                )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    ok = len(midi_issues) == 0 and len(errors) == 0
    return ScoreBacktestResult(
        name=name,
        source=source,
        ok=ok,
        midi_issues=midi_issues,
        expected_notes=len(expected_all),
        decoded_notes=len(decoded_sorted),
        pitch_exact_rate=pitch_exact_rate,
        max_onset_tick_err=max_onset_tick_err,
        duration_err_ms=duration_err_ms,
        velocity_spread=velocity_spread,
        cc_count=cc_count,
        tempo_changes=info["tempo_change_count"],
        roundtrip_pitch_match=roundtrip_pitch_match,
        elapsed_ms=elapsed_ms,
        errors=errors,
    )


def compare_omr_to_ground_truth(omr_score: ScoreIR, truth_score: ScoreIR, name: str) -> dict[str, Any]:
    """Compare an OMR extracted ScoreIR against a trusted ground truth ScoreIR."""
    omr_pitches = _extract_written_pitches(omr_score, part_index=0)
    truth_pitches = _extract_written_pitches(truth_score, part_index=0)
    if not omr_pitches and not truth_pitches:
        pitch_similarity = 1.0
    else:
        pitch_similarity = round(difflib.SequenceMatcher(None, omr_pitches, truth_pitches).ratio(), 4)
    omr_notes = len(omr_pitches)
    truth_notes = len(truth_pitches)
    note_count_ratio = round(omr_notes / max(1, truth_notes), 4)
    key_match = _initial_fifths(omr_score) == _initial_fifths(truth_score)
    val_report = validate_score(omr_score)
    validator_errors = len(val_report.errors)
    validator_warnings = len(val_report.warnings)
    return {
        "name": name,
        "omr_notes": omr_notes,
        "truth_notes": truth_notes,
        "note_count_ratio": note_count_ratio,
        "pitch_similarity": pitch_similarity,
        "key_match": key_match,
        "validator_errors": validator_errors,
        "validator_warnings": validator_warnings,
        "validator_flagged": (validator_errors + validator_warnings) > 0,
    }


def build_golden_entry(path: Path, repo_root: Path, ppq: int = 960) -> dict[str, Any]:
    """Realize a fixture deterministically and produce a golden regression snapshot entry."""
    score = _load_score_file(path)
    perf = realize_score(score, ppq=ppq)
    midi_bytes = write_midi(perf)
    info = parse_midi(midi_bytes)
    try:
        rel_path = str(path.resolve().relative_to(repo_root.resolve()))
    except ValueError:
        rel_path = str(path)
    tracks = [
        {
            "name": tr["name"],
            "programs": tr["programs"],
            "note_count": tr["note_count"],
            "pitch_min": tr["pitch_min"],
            "pitch_max": tr["pitch_max"],
            "velocity_min": tr["velocity_min"],
            "velocity_max": tr["velocity_max"],
            "cc_counts": tr["cc_counts"],
            "lyric_count": tr.get("lyric_count", 0),
        }
        for tr in info["tracks"]
    ]
    return {
        "file": rel_path,
        "sha256": hashlib.sha256(midi_bytes).hexdigest(),
        "total_notes": info["total_notes"],
        "unclosed_notes": info["unclosed_notes"],
        "duration_seconds": info["duration_seconds"],
        "tempo_change_count": info["tempo_change_count"],
        "tracks": tracks,
    }


def save_golden_snapshot(
    fixture_paths: list[Path],
    out_path: Union[str, Path],
    repo_root: Union[str, Path],
    ppq: int = 960,
) -> dict[str, Any]:
    """Generate and save a deterministic golden MIDI regression snapshot JSON."""
    root = Path(repo_root)
    entries = [build_golden_entry(p, root, ppq=ppq) for p in fixture_paths]
    snapshot: dict[str, Any] = {
        "version": "1.0",
        "ppq": ppq,
        "entries": entries,
    }
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")
    return snapshot


def verify_golden_snapshot(
    golden_path: Union[str, Path],
    repo_root: Union[str, Path],
) -> dict[str, Any]:
    """Verify current realization output against a saved golden regression snapshot."""
    g_path = Path(golden_path)
    root = Path(repo_root)
    snapshot = json.loads(g_path.read_text(encoding="utf-8"))
    ppq = int(snapshot.get("ppq", 960))
    results: list[dict[str, Any]] = []
    ok = True

    for expected in snapshot.get("entries", []):
        rel_file = expected["file"]
        src_path = Path(rel_file)
        if not src_path.is_absolute():
            src_path = root / rel_file
        if not src_path.exists():
            ok = False
            results.append({"file": rel_file, "ok": False, "diffs": [f"Missing fixture file: {src_path}"]})
            continue
        actual = build_golden_entry(src_path, root, ppq=ppq)
        diffs: list[str] = []
        for field_name in ("sha256", "total_notes", "unclosed_notes", "duration_seconds", "tempo_change_count"):
            if actual[field_name] != expected.get(field_name):
                diffs.append(f"{field_name}: expected {expected.get(field_name)!r}, got {actual[field_name]!r}")
        if actual["tracks"] != expected.get("tracks"):
            diffs.append("tracks metadata mismatch")
        entry_ok = len(diffs) == 0
        if not entry_ok:
            ok = False
        results.append({"file": rel_file, "ok": entry_ok, "sha256": actual["sha256"], "diffs": diffs})

    return {
        "ok": ok,
        "golden_path": str(g_path),
        "total": len(results),
        "passed": sum(1 for r in results if r["ok"]),
        "failed": sum(1 for r in results if not r["ok"]),
        "results": results,
    }


def _summarize_suite(results: list[ScoreBacktestResult]) -> dict[str, Any]:
    total = len(results)
    passed = sum(1 for r in results if r.ok)
    failed_items = [r.to_dict() for r in results if not r.ok]
    pitch_rates = [r.pitch_exact_rate for r in results]
    rt_rates = [r.roundtrip_pitch_match for r in results if r.roundtrip_pitch_match is not None]
    return {
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "pass_rate": round(passed / max(1, total), 4),
        "mean_pitch_exact_rate": round(sum(pitch_rates) / max(1, len(pitch_rates)), 4),
        "min_pitch_exact_rate": min(pitch_rates) if pitch_rates else 1.0,
        "max_onset_tick_err": max((r.max_onset_tick_err for r in results), default=0),
        "max_duration_err_ms": max((r.duration_err_ms for r in results), default=0.0),
        "midi_bug_count": sum(1 for r in results if r.midi_issues),
        "roundtrip_checked": len(rt_rates),
        "mean_roundtrip_pitch_match": round(sum(rt_rates) / len(rt_rates), 4) if rt_rates else None,
        "min_roundtrip_pitch_match": min(rt_rates) if rt_rates else None,
        "failures": failed_items[:25],
    }


def run_trompetbox_backtest(trompetbox_dir: Union[str, Path]) -> dict[str, Any]:
    """Run full symbolic, round trip, and OMR vs ground truth backtest across TrompetBox."""
    tb = Path(trompetbox_dir)
    t0 = time.perf_counter()

    # 1. Clarke exercises (round trip on first 20, symbolic MIDI fidelity on all)
    clarke_path = tb / "assets" / "clarke" / "exercises.json"
    clarke_catalog = json.loads(clarke_path.read_text(encoding="utf-8"))
    clarke_ids = sorted(clarke_catalog.keys())
    clarke_results: list[ScoreBacktestResult] = []
    clarke_scores: dict[str, ScoreIR] = {}
    for idx, eid in enumerate(clarke_ids):
        sc = import_clarke_json(clarke_path, eid)
        clarke_scores[eid] = sc
        clarke_results.append(backtest_score(sc, name=f"clarke:{eid}", check_roundtrip=(idx < 20)))

    # 2. Charlier studies (round trip on all)
    charlier_results: list[ScoreBacktestResult] = []
    for f in sorted((tb / "assets").glob("charlier*.js")):
        text = f.read_text(encoding="utf-8")
        if re.search(r"const\s+CHARLIER_STUDY_\d+_DATA\s*=", text):
            keys: list[str | None] = [None]
        else:
            m = re.search(r"const\s+CHARLIER_STUDIES_[0-9_]+\s*=", text)
            if not m:
                continue
            start = text.find("{", m.end())
            obj, _ = json.JSONDecoder().raw_decode(text, start)
            keys = sorted(obj.keys())
        for k in keys:
            sc = import_charlier_js(f, k)
            label = f"charlier:{f.stem}" if k is None else f"charlier:{k}"
            charlier_results.append(backtest_score(sc, name=label, check_roundtrip=True))

    # 3. All Audiveris MXL files
    mxl_results: list[ScoreBacktestResult] = []
    mxl_files = sorted(tb.rglob("*.mxl"))
    for f in mxl_files:
        sc = load_musicxml(f)
        if not sc.parts or not any(p.measures for p in sc.parts):
            continue
        mxl_results.append(backtest_score(sc, name=f"mxl:{f.name}", check_roundtrip=False))

    # 4. Paired Audiveris OMR vs Clarke Ground Truth
    omr_pairs: list[dict[str, Any]] = []
    row_xml_dir = tb / ".clarke-midi" / "row-xml"
    if row_xml_dir.is_dir():
        for f in sorted(row_xml_dir.glob("exercise-*.mxl")):
            m = re.match(r"exercise-(\d+)\.mxl$", f.name)
            if not m:
                continue
            eid = m.group(1)
            if eid not in clarke_scores:
                continue
            omr_sc = load_musicxml(f)
            omr_pairs.append(compare_omr_to_ground_truth(omr_sc, clarke_scores[eid], name=f"exercise-{eid}"))

    imperfect_omr = [p for p in omr_pairs if p["pitch_similarity"] < 0.999]
    flagged_imperfect = sum(1 for p in imperfect_omr if p["validator_flagged"])
    omr_summary: dict[str, Any] = {
        "pairs": len(omr_pairs),
        "mean_pitch_similarity": round(
            sum(p["pitch_similarity"] for p in omr_pairs) / max(1, len(omr_pairs)), 4
        )
        if omr_pairs
        else None,
        "min_pitch_similarity": min((p["pitch_similarity"] for p in omr_pairs), default=None),
        "max_pitch_similarity": max((p["pitch_similarity"] for p in omr_pairs), default=None),
        "key_match_rate": round(
            sum(1 for p in omr_pairs if p["key_match"]) / max(1, len(omr_pairs)), 4
        )
        if omr_pairs
        else None,
        "imperfect_pairs": len(imperfect_omr),
        "validator_flagged_imperfect": flagged_imperfect,
        "validator_catch_rate": round(flagged_imperfect / len(imperfect_omr), 4) if imperfect_omr else None,
        "details": omr_pairs,
    }

    clarke_sum = _summarize_suite(clarke_results)
    charlier_sum = _summarize_suite(charlier_results)
    mxl_sum = _summarize_suite(mxl_results)
    elapsed_seconds = round(time.perf_counter() - t0, 2)
    overall_ok = (clarke_sum["failed"] == 0 and charlier_sum["failed"] == 0 and mxl_sum["failed"] == 0)

    return {
        "ok": overall_ok,
        "trompetbox_dir": str(tb),
        "elapsed_seconds": elapsed_seconds,
        "suites": {
            "clarke": clarke_sum,
            "charlier": charlier_sum,
            "audiveris_mxl": mxl_sum,
        },
        "omr_vs_ground_truth": omr_summary,
    }
