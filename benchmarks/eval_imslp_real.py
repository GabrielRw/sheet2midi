#!/usr/bin/env python3
"""Benchmark homr, SMT, and homr + SMT voting on real scanned 19th century IMSLP systems (zzsi/olimpic)."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from sheet2midi.ingest.musicxml import load_musicxml
from sheet2midi.ingest.omr import run_omr
from sheet2midi.ingest.smt_omr import SmtBackend
from sheet2midi.verify.omr_metrics import (
    evaluate_score_against_ground_truth,
    merge_homr_with_smt_fallback,
)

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
    limit: int = 15,
    distinct_scores: bool = True,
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
        uid = score_id if distinct_scores else f"{score_id}:{page_sys}"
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
    limit: int = 15,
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
                if score_id in seen_ids:
                    continue
                img_obj = row.get("image") or {}
                img_url = img_obj.get("src") if isinstance(img_obj, dict) else None
                xml_str = row.get("musicxml") or ""
                if not img_url or not xml_str:
                    continue
                seen_ids.add(score_id)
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


def _aggregate_engine(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {}
    acc_vals = [r["accidental_f1"] for r in rows if r["accidental_f1"] is not None]
    tot_m = sum(r["pred_measures"] for r in rows)
    tot_fail = sum(r["failed_measures"] for r in rows)
    return {
        "samples": n,
        "mean_note_f1": round(sum(r["note_f1"] for r in rows) / n, 4),
        "mean_pitch_f1": round(sum(r["pitch_f1"] for r in rows) / n, 4),
        "mean_accidental_f1": round(sum(acc_vals) / len(acc_vals), 4) if acc_vals else None,
        "mean_rhythm_f1": round(sum(r["rhythm_f1"] for r in rows) / n, 4),
        "mean_pitch_bag_similarity": round(sum(r["pitch_bag_similarity"] for r in rows) / n, 4),
        "mean_pitch_sequence_similarity": round(sum(r["pitch_sequence_similarity"] for r in rows) / n, 4),
        "total_pred_measures": tot_m,
        "total_failed_measures": tot_fail,
        "overall_beat_sum_valid_rate": round((tot_m - tot_fail) / tot_m, 4) if tot_m > 0 else 0.0,
        "total_beat_sum_errors": sum(r["beat_sum_errors"] for r in rows),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark homr, SMT, and voting on real IMSLP ground truth scans.")
    parser.add_argument("--out-dir", default="/tmp/imslp_gt_bench_15", help="Output directory for scans and report.")
    parser.add_argument("--limit", type=int, default=15, help="Number of distinct scanned scores (default 15).")
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="Hugging Face dataset ID (default zzsi/olimpic).")
    parser.add_argument("--parquet", default=None, help="Optional local OLiMPiC parquet path.")
    parser.add_argument("--engines", default="all", choices=("homr", "smt", "ensemble", "all"), help="Engines to run.")
    parser.add_argument("--tromr-dir", default=None, help="Optional custom TrOMR ONNX checkpoint directory.")
    parser.add_argument("--smt-checkpoint", default="checkpoints/smt_vintage_v1", help="SMT checkpoint directory.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.parquet:
        samples = load_scanned_olimpic_from_parquet(Path(args.parquet), out_dir, limit=args.limit, distinct_scores=True)
    else:
        samples = fetch_scanned_olimpic_samples(out_dir, limit=args.limit, dataset=args.dataset)
    if not samples:
        print("Error: No scanned samples found.", file=sys.stderr)
        return 1

    run_homr = args.engines in ("homr", "ensemble", "all")
    run_smt = args.engines in ("smt", "ensemble", "all")
    run_ens = args.engines in ("ensemble", "all")

    gt_scores = [load_musicxml(s["gt_xml_path"]) for s in samples]
    homr_scores: list[Any] = []
    smt_scores: list[Any] = []

    if run_homr:
        for s in samples:
            idx = s["index"]
            print(f"[homr {idx}/{len(samples)}] score={s['score_id']} sys={s['page_system']}...", flush=True)
            pred = run_omr(
                s["image_path"],
                out_dir / f"homr_{idx:02d}",
                backend="homr",
                confidence=True,
                adaptive_slice=False,
                beat_constrained=True,
                tromr_dir=args.tromr_dir,
            )
            homr_scores.append(pred)

    if run_smt:
        smt_backend = SmtBackend(checkpoint=Path(args.smt_checkpoint))
        if not smt_backend.is_available():
            print(f"Error: SMT backend unavailable at {args.smt_checkpoint}", file=sys.stderr)
            return 1
        print(f"[smt] Batch recognizing {len(samples)} pre cropped systems via {args.smt_checkpoint}...", flush=True)
        smt_scores = smt_backend.recognize_batch_systems(
            [s["image_path"] for s in samples],
            out_dir / "smt_batch",
            instrument="piano",
        )

    per_engine_rows: dict[str, list[dict[str, Any]]] = {}
    graft_log: list[dict[str, Any]] = []

    if run_homr:
        per_engine_rows["homr"] = []
    if run_smt:
        per_engine_rows["smt"] = []
    if run_ens:
        per_engine_rows["ensemble"] = []

    for i, s in enumerate(samples):
        gt = gt_scores[i]
        meta = {"index": s["index"], "score_id": s["score_id"], "page_system": s["page_system"]}
        if run_homr:
            m_h = evaluate_score_against_ground_truth(homr_scores[i], gt)
            per_engine_rows["homr"].append({**meta, **m_h})
        if run_smt:
            m_s = evaluate_score_against_ground_truth(smt_scores[i], gt)
            per_engine_rows["smt"].append({**meta, **m_s})
        if run_ens:
            merged, grafts = merge_homr_with_smt_fallback(homr_scores[i], smt_scores[i])
            if grafts:
                graft_log.append({**meta, "grafts": grafts})
            m_e = evaluate_score_against_ground_truth(merged, gt)
            per_engine_rows["ensemble"].append({**meta, "graft_count": len(grafts), **m_e})

    summary = {
        "dataset": args.dataset,
        "samples_evaluated": len(samples),
        "tromr_dir": args.tromr_dir if run_homr else None,
        "smt_checkpoint": args.smt_checkpoint if run_smt else None,
        "aggregates": {k: _aggregate_engine(v) for k, v in per_engine_rows.items()},
        "ensemble_graft_events": graft_log,
        "per_sample": per_engine_rows,
    }
    report_path = out_dir / "imslp_gt_benchmark_report.json"
    report_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n=== AGGREGATE REAL IMSLP GROUND TRUTH BENCHMARK ===")
    for eng, agg in summary["aggregates"].items():
        print(
            f"  {eng:10s} | NoteF1={agg['mean_note_f1']:.4f} | PitchF1={agg['mean_pitch_f1']:.4f} | "
            f"AccF1={agg['mean_accidental_f1']} | RhyF1={agg['mean_rhythm_f1']:.4f} | "
            f"BeatValid={agg['overall_beat_sum_valid_rate']*100:5.2f}% ({agg['total_beat_sum_errors']} errs, "
            f"{agg['total_failed_measures']}/{agg['total_pred_measures']} fail)"
        )
    print(f"Ensemble graft events: {sum(len(g['grafts']) for g in graft_log)} across {len(graft_log)} systems")
    print(f"Saved report to {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
