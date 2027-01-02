"""Ground truth OMR accuracy metrics and multi engine consensus merger (pure stdlib)."""

from __future__ import annotations

import copy
import re
from difflib import SequenceMatcher
from typing import Any

from ..schema import ScoreIR
from .validator import validate_score

_SHARP_ORDER = ("F", "C", "G", "D", "A", "E", "B")
_FLAT_ORDER = ("B", "E", "A", "D", "G", "C", "F")
_MEASURE_LOC_RE = re.compile(r":m(\d+)(?:$|:)")


def _key_default_alter(step: str, fifths: int) -> int:
    s = step.upper()
    if fifths > 0 and s in _SHARP_ORDER[:fifths]:
        return 1
    if fifths < 0 and s in _FLAT_ORDER[:-fifths]:
        return -1
    return 0


def _extract_note_records(
    score: ScoreIR,
) -> list[tuple[int, float, float, int, bool]]:
    """Extract (rel_measure_idx, onset_q, dur_q, midi, is_accidental) across all parts."""
    records: list[tuple[int, float, float, int, bool]] = []
    for part in score.parts:
        active_fifths = 0
        for rel_idx, measure in enumerate(part.measures):
            if measure.key_signature is not None:
                active_fifths = int(measure.key_signature.fifths)
            for ev in measure.events:
                if ev.is_rest or not ev.pitches:
                    continue
                onset_f = float(ev.onset)
                dur_f = float(ev.duration)
                for p in ev.pitches:
                    is_acc = int(p.alter) != _key_default_alter(p.step, active_fifths)
                    records.append((rel_idx, onset_f, dur_f, int(p.midi), is_acc))
    records.sort(key=lambda r: (r[0], r[1], r[3], r[2]))
    return records


def _extract_rhythm_slots(score: ScoreIR) -> list[tuple[int, float, float]]:
    """Extract unique (rel_measure_idx, onset_q, dur_q) pitched event slots across all parts."""
    slots: list[tuple[int, float, float]] = []
    for part in score.parts:
        seen_in_part: set[tuple[int, int, int]] = set()
        for rel_idx, measure in enumerate(part.measures):
            for ev in measure.events:
                if ev.is_rest or not ev.pitches:
                    continue
                key = (rel_idx, round(float(ev.onset) * 96), round(float(ev.duration) * 96))
                if key in seen_in_part:
                    continue
                seen_in_part.add(key)
                slots.append((rel_idx, float(ev.onset), float(ev.duration)))
    slots.sort()
    return slots


def _prf(matched: int, pred_count: int, gt_count: int) -> tuple[float, float, float]:
    prec = matched / pred_count if pred_count > 0 else 0.0
    rec = matched / gt_count if gt_count > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return round(f1, 4), round(prec, 4), round(rec, 4)


def _match_strict_notes(
    pr_notes: list[tuple[int, float, float, int, bool]],
    gt_notes: list[tuple[int, float, float, int, bool]],
    onset_tol: float,
) -> int:
    used_gt: set[int] = set()
    matched = 0
    for pm, po, pd, pmid, _ in pr_notes:
        for gi, (gm, go, gd, gmid, _) in enumerate(gt_notes):
            if gi in used_gt:
                continue
            if pm == gm and pmid == gmid and abs(po - go) <= onset_tol and abs(pd - gd) <= onset_tol:
                used_gt.add(gi)
                matched += 1
                break
    return matched


def _match_measure_pitch(
    pr_notes: list[tuple[int, float, float, int, bool]],
    gt_notes: list[tuple[int, float, float, int, bool]],
) -> int:
    gt_counts: dict[tuple[int, int], int] = {}
    for gm, _, _, gmid, _ in gt_notes:
        gt_counts[(gm, gmid)] = gt_counts.get((gm, gmid), 0) + 1
    matched = 0
    for pm, _, _, pmid, _ in pr_notes:
        key = (pm, pmid)
        cnt = gt_counts.get(key, 0)
        if cnt > 0:
            matched += 1
            gt_counts[key] = cnt - 1
    return matched


def _match_rhythm_slots(
    pr_slots: list[tuple[int, float, float]],
    gt_slots: list[tuple[int, float, float]],
    onset_tol: float,
) -> int:
    used_gt: set[int] = set()
    matched = 0
    for pm, po, pd in pr_slots:
        for gi, (gm, go, gd) in enumerate(gt_slots):
            if gi in used_gt:
                continue
            if pm == gm and abs(po - go) <= onset_tol and abs(pd - gd) <= onset_tol:
                used_gt.add(gi)
                matched += 1
                break
    return matched


def _beat_sum_failed_by_part(score: ScoreIR) -> dict[str, set[int]]:
    report = validate_score(score)
    failed: dict[str, set[int]] = {}
    for err in report.errors:
        if err.code != "BEAT_SUM":
            continue
        loc = err.location or ""
        if ":" not in loc:
            continue
        pid = loc.split(":", 1)[0]
        m = _MEASURE_LOC_RE.search(loc)
        if m:
            failed.setdefault(pid, set()).add(int(m.group(1)))
    return failed


def evaluate_score_against_ground_truth(
    pred: ScoreIR,
    gt: ScoreIR,
    *,
    onset_tol: float = 1.0 / 32.0,
) -> dict[str, Any]:
    """Compute Note F1, Pitch F1, Accidental F1, Rhythm F1, and beat sum metrics vs ground truth."""
    pr_notes = _extract_note_records(pred)
    gt_notes = _extract_note_records(gt)

    strict_matched = _match_strict_notes(pr_notes, gt_notes, onset_tol)
    note_f1, note_prec, note_rec = _prf(strict_matched, len(pr_notes), len(gt_notes))

    pitch_matched = _match_measure_pitch(pr_notes, gt_notes)
    pitch_f1, pitch_prec, pitch_rec = _prf(pitch_matched, len(pr_notes), len(gt_notes))

    pr_acc = [r for r in pr_notes if r[4]]
    gt_acc = [r for r in gt_notes if r[4]]
    acc_f1: float | None
    acc_prec: float | None
    acc_rec: float | None
    if not gt_acc and not pr_acc:
        acc_f1, acc_prec, acc_rec = 1.0, 1.0, 1.0
    elif not gt_acc:
        acc_f1, acc_prec, acc_rec = None, 0.0, None
    else:
        acc_matched = _match_measure_pitch(pr_acc, gt_acc)
        acc_f1, acc_prec, acc_rec = _prf(acc_matched, len(pr_acc), len(gt_acc))

    pr_slots = _extract_rhythm_slots(pred)
    gt_slots = _extract_rhythm_slots(gt)
    rhy_matched = _match_rhythm_slots(pr_slots, gt_slots, onset_tol)
    rhy_f1, rhy_prec, rhy_rec = _prf(rhy_matched, len(pr_slots), len(gt_slots))

    seq_sim = SequenceMatcher(
        None,
        [n[3] for n in pr_notes],
        [n[3] for n in gt_notes],
    ).ratio()

    gt_pitch_bag = sorted(n[3] for n in gt_notes)
    pr_pitch_bag = sorted(n[3] for n in pr_notes)
    bag_sim = SequenceMatcher(None, pr_pitch_bag, gt_pitch_bag).ratio()

    val = validate_score(pred)
    beat_errs = sum(1 for i in val.errors if i.code == "BEAT_SUM")
    failed_by_part = _beat_sum_failed_by_part(pred)
    failed_measures = sum(len(s) for s in failed_by_part.values())
    pred_measures = sum(len(p.measures) for p in pred.parts)
    gt_measures = sum(len(p.measures) for p in gt.parts)
    beat_valid_rate = round((pred_measures - failed_measures) / pred_measures, 4) if pred_measures > 0 else 0.0

    return {
        "gt_measures": gt_measures,
        "pred_measures": pred_measures,
        "gt_notes": len(gt_notes),
        "pred_notes": len(pr_notes),
        "note_delta": len(pr_notes) - len(gt_notes),
        "matched_strict": strict_matched,
        "note_f1": note_f1,
        "note_precision": note_prec,
        "note_recall": note_rec,
        "pitch_f1": pitch_f1,
        "pitch_precision": pitch_prec,
        "pitch_recall": pitch_rec,
        "accidental_f1": acc_f1,
        "accidental_precision": acc_prec,
        "accidental_recall": acc_rec,
        "gt_accidentals": len(gt_acc),
        "pred_accidentals": len(pr_acc),
        "rhythm_f1": rhy_f1,
        "rhythm_precision": rhy_prec,
        "rhythm_recall": rhy_rec,
        "pitch_bag_similarity": round(bag_sim, 4),
        "pitch_sequence_similarity": round(seq_sim, 4),
        "beat_sum_valid_rate": beat_valid_rate,
        "beat_sum_errors": beat_errs,
        "failed_measures": failed_measures,
        "low_confidence_warnings": sum(1 for i in val.warnings if i.code == "OMR_LOW_CONFIDENCE"),
    }


def _sorted_measure_midis(measure: Any) -> list[int]:
    out: list[int] = []
    for ev in measure.events:
        if ev.is_rest:
            continue
        for p in ev.pitches:
            out.append(int(p.midi))
    out.sort()
    return out


def merge_homr_with_smt_fallback(
    homr_score: ScoreIR,
    smt_score: ScoreIR,
    *,
    min_pitch_sim: float = 0.45,
) -> tuple[ScoreIR, list[dict[str, Any]]]:
    """Replace failing homr BEAT_SUM measures with valid SMT measures when pitches agree."""
    merged = copy.deepcopy(homr_score)
    homr_failed = _beat_sum_failed_by_part(homr_score)
    smt_failed = _beat_sum_failed_by_part(smt_score)

    grafts: list[dict[str, Any]] = []
    for p_idx, h_part in enumerate(merged.parts):
        if p_idx >= len(smt_score.parts):
            break
        s_part = smt_score.parts[p_idx]
        if len(h_part.measures) != len(s_part.measures):
            continue
        h_fail_nums = homr_failed.get(h_part.id, set())
        if not h_fail_nums:
            continue
        s_fail_nums = smt_failed.get(s_part.id, set())

        dropped_event_ids: set[str] = set()
        for _m_idx, (h_m, s_m) in enumerate(zip(h_part.measures, s_part.measures)):
            if h_m.number not in h_fail_nums:
                continue
            if s_m.number in s_fail_nums:
                continue
            h_midis = _sorted_measure_midis(h_m)
            s_midis = _sorted_measure_midis(s_m)
            if not s_midis and h_midis:
                continue
            if not h_midis and not s_midis:
                sim = 1.0
            else:
                sim = SequenceMatcher(None, h_midis, s_midis).ratio()
            if sim < min_pitch_sim:
                continue

            for old_ev in h_m.events:
                dropped_event_ids.add(old_ev.id)
            new_events = copy.deepcopy(s_m.events)
            for e_idx, new_ev in enumerate(new_events, start=1):
                new_ev.id = f"smt_p{p_idx + 1}_m{h_m.number}_{e_idx}"
            h_m.events = new_events
            grafts.append({
                "part_id": h_part.id,
                "measure": h_m.number,
                "pitch_similarity": round(sim, 4),
                "homr_notes": len(h_midis),
                "smt_notes": len(s_midis),
            })

        if dropped_event_ids:
            h_part.slurs = [
                sl
                for sl in h_part.slurs
                if sl.start_event_id not in dropped_event_ids and sl.end_event_id not in dropped_event_ids
            ]

    return merged, grafts
