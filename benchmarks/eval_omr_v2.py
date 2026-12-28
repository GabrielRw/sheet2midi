#!/usr/bin/env python3
"""OMR v2 regression benchmark on Oskar Böhme Op. 18 Mvt I mm. 58 through 67."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from difflib import SequenceMatcher
from pathlib import Path
from xml.etree import ElementTree as ET

from sheet2midi.ingest.musicxml import load_musicxml
from sheet2midi.schema import ScoreIR
from sheet2midi.verify.audit_render import export_mei, score_strip_density_mismatch
from sheet2midi.verify.validator import flagged_measures_from_report, validate_score

REPO_ROOT = Path(__file__).resolve().parent.parent
GT_PATH = REPO_ROOT / "benchmarks" / "fixtures" / "bohme_mvt1_58_67_gt.json"
BUGGY_PATH = REPO_ROOT / "benchmarks" / "fixtures" / "bohme_mvt1_58_67_omr_buggy.json"


def _note_tuples(score: ScoreIR) -> list[tuple[int, float, float, int]]:
    out: list[tuple[int, float, float, int]] = []
    for m in score.parts[0].measures:
        for ev in m.events:
            if not ev.is_rest and ev.pitches:
                out.append((m.number, round(float(ev.onset), 3), round(float(ev.duration), 3), ev.pitches[0].midi))
    return out


def _slur_keys(score: ScoreIR) -> set[tuple[int, float, int, float]]:
    ev_pos: dict[str, tuple[int, float]] = {}
    for m in score.parts[0].measures:
        for ev in m.events:
            ev_pos[ev.id] = (m.number, round(float(ev.onset), 3))
    out: set[tuple[int, float, int, float]] = set()
    for sl in score.parts[0].slurs:
        if sl.start_event_id in ev_pos and sl.end_event_id in ev_pos:
            out.add((*ev_pos[sl.start_event_id], *ev_pos[sl.end_event_id]))
    return out


def _dyn_keys(score: ScoreIR) -> set[tuple[int, float, str]]:
    return {(d.measure, round(float(d.onset), 3), d.mark.lower()) for d in score.parts[0].dynamics}


def _f1(pred_set: set, gt_set: set) -> tuple[float, int, int, int]:
    tp = len(pred_set & gt_set)
    prec = tp / len(pred_set) if pred_set else 0.0
    rec = tp / len(gt_set) if gt_set else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return round(f1, 4), tp, len(pred_set), len(gt_set)


def compare_scores(pred: ScoreIR, gt: ScoreIR) -> dict:
    gt_notes = _note_tuples(gt)
    pr_notes = _note_tuples(pred)
    tol = 1.0 / 48.0

    matched = 0
    used_gt: set[int] = set()
    for pm, po, pd, pmid in pr_notes:
        for gi, (gm, go, gd, gmid) in enumerate(gt_notes):
            if gi in used_gt:
                continue
            if pm == gm and pmid == gmid and abs(po - go) <= tol and abs(pd - gd) <= tol:
                used_gt.add(gi)
                matched += 1
                break
    prec = matched / len(pr_notes) if pr_notes else 0.0
    rec = matched / len(gt_notes) if gt_notes else 0.0
    note_f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0

    pitch_sim = SequenceMatcher(None, [n[3] for n in pr_notes], [n[3] for n in gt_notes]).ratio()
    slur_f1, slur_tp, slur_p, slur_g = _f1(_slur_keys(pred), _slur_keys(gt))
    dyn_f1, dyn_tp, dyn_p, dyn_g = _f1(_dyn_keys(pred), _dyn_keys(gt))

    per_bar_delta = {}
    gt_by_m = {m.number: sum(1 for e in m.events if not e.is_rest) for m in gt.parts[0].measures}
    pr_by_m = {m.number: sum(1 for e in m.events if not e.is_rest) for m in pred.parts[0].measures}
    for bn in sorted(gt_by_m):
        per_bar_delta[bn] = {"pred": pr_by_m.get(bn, 0), "gt": gt_by_m[bn], "delta": pr_by_m.get(bn, 0) - gt_by_m[bn]}

    return {
        "pred_notes": len(pr_notes),
        "gt_notes": len(gt_notes),
        "note_delta": len(pr_notes) - len(gt_notes),
        "note_f1": round(note_f1, 4),
        "note_precision": round(prec, 4),
        "note_recall": round(rec, 4),
        "pitch_sequence_similarity": round(pitch_sim, 4),
        "slur_f1": slur_f1,
        "slur_counts": {"tp": slur_tp, "pred": slur_p, "gt": slur_g},
        "dynamic_f1": dyn_f1,
        "dynamic_counts": {"tp": dyn_tp, "pred": dyn_p, "gt": dyn_g},
        "per_bar_delta": per_bar_delta,
    }


def main() -> int:
    gt = ScoreIR.load_json(GT_PATH)
    buggy = ScoreIR.load_json(BUGGY_PATH)

    gt_val = validate_score(gt)
    buggy_val = validate_score(buggy)

    # Export GT to MEI 5 and verify tuplets + hairpins XML integrity
    with tempfile.TemporaryDirectory() as tmp:
        mei_path = export_mei(gt, Path(tmp) / "bohme_gt.mei")
        mei_text = mei_path.read_text(encoding="utf-8")
        ET.fromstring(mei_text)
        mei_stats = {
            "bytes": len(mei_text),
            "tuplet_3": mei_text.count('num="3"'),
            "tuplet_6": mei_text.count('num="6"'),
            "beams": mei_text.count("<beam"),
            "hairpins": mei_text.count("<hairpin"),
            "slurs": mei_text.count("<slur"),
        }

    # Optional visual density check on real 1899 Jurgenson crop
    density_check = None
    b61_crop = Path("/tmp/bohme_bar_b61.png")
    if b61_crop.exists():
        b61_buggy_n = sum(1 for e in buggy.parts[0].measures[3].events if not e.is_rest)
        b61_gt_n = sum(1 for e in gt.parts[0].measures[3].events if not e.is_rest)
        density_check = {
            "image": str(b61_crop),
            "buggy_bar61": score_strip_density_mismatch(b61_crop, b61_buggy_n, measure_count=1),
            "gt_bar61": score_strip_density_mismatch(b61_crop, b61_gt_n, measure_count=1),
        }

    # Optional live raw homr check on real 1899 Jurgenson strip
    homr_check = None
    homr_exe = REPO_ROOT / ".venv" / "bin" / "homr"
    strip_img = Path("/tmp/bohme_z_60_61.png")
    if homr_exe.exists() and strip_img.exists():
        out_dir = Path("/tmp/homr_bohme_bench")
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True)
        img_copy = out_dir / "bohme_60_61.png"
        shutil.copy2(strip_img, img_copy)
        try:
            proc = subprocess.run(
                [str(homr_exe), str(img_copy)],
                cwd=str(out_dir),
                capture_output=True,
                text=True,
                timeout=90,
            )
            xmls = list(out_dir.glob("*.musicxml")) + list(out_dir.glob("*.xml"))
            if proc.returncode == 0 and xmls:
                raw_score = load_musicxml(xmls[0])
                raw_notes = sum(1 for m in raw_score.parts[0].measures for e in m.events if not e.is_rest) if raw_score.parts else 0
                raw_measures = len(raw_score.parts[0].measures) if raw_score.parts else 0
                homr_check = {
                    "status": "ok",
                    "measures_detected": raw_measures,
                    "notes_detected": raw_notes,
                    "expected_notes_mm_60_61": 36,
                    "raw_validation_ok": validate_score(raw_score).ok,
                    "raw_error_codes": [i.code for i in validate_score(raw_score).errors],
                    "raw_warning_codes": sorted({i.code for i in validate_score(raw_score).warnings}),
                }
            else:
                homr_check = {
                    "status": "failed",
                    "returncode": proc.returncode,
                    "stderr_tail": (proc.stderr or proc.stdout)[-400:],
                }
        except Exception as exc:
            homr_check = {"status": "error", "error": str(exc)}

    report = {
        "benchmark": "bohme_op18_mvt1_mm_58_67",
        "gt_vs_gt": compare_scores(gt, gt),
        "buggy_vs_gt": compare_scores(buggy, gt),
        "validator": {
            "gt_ok": gt_val.ok,
            "gt_errors": len(gt_val.errors),
            "gt_warnings": [f"{i.code}@{i.location}" for i in gt_val.warnings],
            "buggy_ok": buggy_val.ok,
            "buggy_errors": len(buggy_val.errors),
            "buggy_warnings": [f"{i.code}@{i.location}" for i in buggy_val.warnings],
            "buggy_flagged_measures": sorted(flagged_measures_from_report(buggy_val)),
        },
        "mei_export_gt": mei_stats,
        "density_check_bar61": density_check,
        "raw_homr_strip_60_61": homr_check,
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
