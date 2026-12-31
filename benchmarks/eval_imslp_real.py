#!/usr/bin/env python3
"""Benchmark sheet2midi + homr Phase 1 on real scanned 19th century IMSLP systems (zzsi/olimpic)."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
import urllib.request
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from sheet2midi.ingest.musicxml import load_musicxml
from sheet2midi.ingest.omr import run_omr
from sheet2midi.schema import ScoreIR
from sheet2midi.verify.validator import validate_score

HF_ROWS_URL = "https://datasets-server.huggingface.co/rows"
DEFAULT_DATASET = "zzsi/olimpic"


def _fetch_json(url: str, timeout: float = 30.0) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "sheet2midi-bench/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download_file(url: str, dest: Path, timeout: float = 30.0) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "sheet2midi-bench/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        dest.write_bytes(resp.read())


def load_scanned_olimpic_from_parquet(
    parquet_path: Path,
    out_dir: Path,
    *,
    limit: int = 3,
) -> list[dict[str, Any]]:
    """Read real IMSLP scanned systems and aligned MusicXML directly from a local OLiMPiC parquet."""
    import pyarrow.parquet as pq

    out_dir.mkdir(parents=True, exist_ok=True)
    table = pq.read_table(parquet_path, columns=["image", "musicxml", "score_id", "page_system", "source", "split"])
    rows = table.to_pylist()
    samples: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    sources_seen: dict[str, int] = {}

    for row in rows:
        src = str(row.get("source") or "").strip().lower()
        sources_seen[src] = sources_seen.get(src, 0) + 1
        if "scanned" not in src and "imslp" not in src:
            continue
        score_id = str(row.get("score_id") or "")
        page_sys = str(row.get("page_system") or "")
        uid = f"{score_id}:{page_sys}"
        if uid in seen_ids:
            continue
        img_obj = row.get("image")
        xml_str = row.get("musicxml") or ""
        if not img_obj or not xml_str:
            continue
        img_bytes = img_obj.get("bytes") if isinstance(img_obj, dict) else None
        if not img_bytes:
            continue
        seen_ids.add(uid)
        idx = len(samples) + 1
        img_path = out_dir / f"sample_{idx:02d}_imslp.png"
        gt_path = out_dir / f"sample_{idx:02d}_gt.musicxml"
        img_path.write_bytes(img_bytes)
        gt_path.write_text(xml_str, encoding="utf-8")
        samples.append({
            "index": idx,
            "split": str(row.get("split") or "test"),
            "source": src,
            "score_id": score_id,
            "page_system": page_sys,
            "image_path": img_path,
            "gt_xml_path": gt_path,
        })
        if len(samples) >= limit:
            break

    print(f"Parquet source counts: {sources_seen} (extracted {len(samples)} scanned samples)")
    return samples


def fetch_scanned_olimpic_samples(
    out_dir: Path,
    *,
    limit: int = 3,
    splits: tuple[str, ...] = ("test", "dev"),
    max_pages_per_split: int = 12,
    dataset: str = DEFAULT_DATASET,
) -> list[dict[str, Any]]:
    """Fetch real IMSLP scanned grand staff systems and aligned MusicXML from Hugging Face."""
    out_dir.mkdir(parents=True, exist_ok=True)
    samples: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for split in splits:
        if len(samples) >= limit:
            break
        offset = 0
        for _ in range(max_pages_per_split):
            if len(samples) >= limit:
                break
            qs = urllib.parse.urlencode({
                "dataset": dataset,
                "config": "default",
                "split": split,
                "offset": offset,
                "length": 100,
            })
            data = _fetch_json(f"{HF_ROWS_URL}?{qs}")
            rows = data.get("rows") or []
            if not rows:
                break
            for item in rows:
                row = item.get("row") or {}
                src = str(row.get("source") or "").strip().lower()
                if "scanned" not in src and "imslp" not in src:
                    continue
                score_id = str(row.get("score_id") or "")
                page_sys = str(row.get("page_system") or "")
                uid = f"{score_id}:{page_sys}"
                if uid in seen_ids:
                    continue
                img_obj = row.get("image") or {}
                img_url = img_obj.get("src") if isinstance(img_obj, dict) else None
                xml_str = row.get("musicxml") or ""
                if not img_url or not xml_str:
                    continue
                seen_ids.add(uid)
                idx = len(samples) + 1
                img_path = out_dir / f"sample_{idx:02d}_imslp.png"
                gt_path = out_dir / f"sample_{idx:02d}_gt.musicxml"
                _download_file(img_url, img_path)
                gt_path.write_text(xml_str, encoding="utf-8")
                samples.append({
                    "index": idx,
                    "split": split,
                    "source": src,
                    "score_id": score_id,
                    "page_system": page_sys,
                    "image_path": img_path,
                    "gt_xml_path": gt_path,
                })
                if len(samples) >= limit:
                    break
            offset += len(rows)
            if len(rows) < 100:
                break

    return samples


def _extract_note_tuples(score: ScoreIR) -> list[tuple[int, float, float, int]]:
    out: list[tuple[int, float, float, int]] = []
    for part in score.parts:
        for rel_idx, m in enumerate(part.measures):
            for ev in m.events:
                if ev.is_rest:
                    continue
                for p in ev.pitches:
                    out.append((rel_idx, round(float(ev.onset), 3), round(float(ev.duration), 3), int(p.midi)))
    out.sort()
    return out


def _extract_pitch_sequence(score: ScoreIR) -> list[int]:
    return [t[3] for t in _extract_note_tuples(score)]


def compare_pred_to_gt(pred: ScoreIR, gt: ScoreIR) -> dict[str, Any]:
    gt_notes = _extract_note_tuples(gt)
    pr_notes = _extract_note_tuples(pred)
    tol = 1.0 / 32.0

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
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0

    # Also compute measure/pitch multiset match ignoring onset/duration drift
    gt_pitch_bag = sorted(n[3] for n in gt_notes)
    pr_pitch_bag = sorted(n[3] for n in pr_notes)
    pitch_sim = SequenceMatcher(None, pr_pitch_bag, gt_pitch_bag).ratio()
    seq_sim = SequenceMatcher(None, _extract_pitch_sequence(pred), _extract_pitch_sequence(gt)).ratio()

    return {
        "gt_notes": len(gt_notes),
        "pred_notes": len(pr_notes),
        "note_delta": len(pr_notes) - len(gt_notes),
        "matched_strict": matched,
        "note_precision": round(prec, 4),
        "note_recall": round(rec, 4),
        "note_f1": round(f1, 4),
        "pitch_bag_similarity": round(pitch_sim, 4),
        "pitch_sequence_similarity": round(seq_sim, 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark homr Phase 1 on real IMSLP scans from zzsi/olimpic.")
    parser.add_argument("--out-dir", default="/tmp/imslp_omr_bench", help="Output directory for downloaded scans and report.")
    parser.add_argument("--limit", type=int, default=3, help="Number of real scanned systems to evaluate (default 3).")
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="Hugging Face dataset ID (default zzsi/olimpic).")
    parser.add_argument("--parquet", default=None, help="Optional local OLiMPiC parquet path (avoids HF API rate limits).")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.parquet:
        samples = load_scanned_olimpic_from_parquet(Path(args.parquet), out_dir, limit=args.limit)
    else:
        samples = fetch_scanned_olimpic_samples(out_dir, limit=args.limit, dataset=args.dataset)
    if not samples:
        print("Error: No scanned samples found.", file=sys.stderr)
        return 1

    results: list[dict[str, Any]] = []
    for sample in samples:
        idx = sample["index"]
        img_path: Path = sample["image_path"]
        gt_path: Path = sample["gt_xml_path"]
        work_dir = out_dir / f"work_{idx:02d}"
        print(f"[{idx}/{len(samples)}] Evaluating score={sample['score_id']} sys={sample['page_system']} ({sample['split']})...")

        gt = load_musicxml(gt_path)
        pred = run_omr(img_path, work_dir, backend="homr", confidence=True, adaptive_slice=False)
        val = validate_score(pred)
        cmp = compare_pred_to_gt(pred, gt)

        beat_errs = sum(1 for i in val.errors if i.code == "BEAT_SUM")
        low_conf_warns = sum(1 for i in val.warnings if i.code == "OMR_LOW_CONFIDENCE")
        entry = {
            "index": idx,
            "split": sample["split"],
            "source": sample["source"],
            "score_id": sample["score_id"],
            "page_system": sample["page_system"],
            "gt_measures": sum(len(p.measures) for p in gt.parts),
            "pred_measures": sum(len(p.measures) for p in pred.parts),
            "beat_sum_errors": beat_errs,
            "omr_low_confidence_warnings": low_conf_warns,
            "total_errors": len(val.errors),
            "total_warnings": len(val.warnings),
            **cmp,
        }
        results.append(entry)
        print(
            f"  notes={cmp['pred_notes']}/{cmp['gt_notes']} "
            f"note_f1={cmp['note_f1']:.4f} "
            f"pitch_bag_sim={cmp['pitch_bag_similarity']:.4f} "
            f"beat_errs={beat_errs} low_conf={low_conf_warns}"
        )

    n = len(results)
    summary = {
        "dataset": args.dataset,
        "samples_evaluated": n,
        "mean_note_f1": round(sum(r["note_f1"] for r in results) / n, 4),
        "mean_note_precision": round(sum(r["note_precision"] for r in results) / n, 4),
        "mean_note_recall": round(sum(r["note_recall"] for r in results) / n, 4),
        "mean_pitch_bag_similarity": round(sum(r["pitch_bag_similarity"] for r in results) / n, 4),
        "mean_pitch_sequence_similarity": round(sum(r["pitch_sequence_similarity"] for r in results) / n, 4),
        "total_beat_sum_errors": sum(r["beat_sum_errors"] for r in results),
        "total_low_confidence_warnings": sum(r["omr_low_confidence_warnings"] for r in results),
        "samples": results,
    }
    report_path = out_dir / "imslp_benchmark_report.json"
    report_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== AGGREGATE IMSLP REAL SCAN BENCHMARK ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "samples"}, indent=2))
    print(f"Saved report to {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
