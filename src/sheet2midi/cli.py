"""Unified command line interface for sheet2midi."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import shutil
import sys
from pathlib import Path
from typing import Any, Sequence

from .ingest.musicxml import load_musicxml
from .ingest.omr import apply_vision_patch, detect_available_backends, run_omr
from .ingest.pdf_render import crop_system_strips, render_pdf_pages
from .ingest.trompetbox import import_charlier_js, import_clarke_json
from .ingest.vision_mistral import DEFAULT_MISTRAL_VISION_MODEL, repair_score_with_mistral
from .ingest.vision_repair import (
    DEFAULT_GEMINI_VISION_MODEL,
    infer_system_measure_ranges,
    repair_score_with_vision,
)
from .midi.smf import inspect_midi, verify_midi, write_midi
from .profiles import PROFILES
from .realize.performance import realize_score
from .schema import ScoreIR
from .train.dataset import build_dataset_from_manifest, generate_synthetic_human_dataset
from .train.finetune_timestral import evaluate_checkpoint, finetune_timestral
from .verify.audit_render import build_visual_diff_strip, export_mei, export_musicxml, render_audit_svg
from .verify.backtest import (
    backtest_score,
    run_trompetbox_backtest,
    save_golden_snapshot,
    verify_golden_snapshot,
)
from .verify.validator import validate_score


def _load_any_score(path: Path, omr_backend: str = "auto", dpi: int = 300) -> ScoreIR:
    suffix = path.suffix.lower()
    if suffix == ".json":
        return ScoreIR.load_json(path)
    if suffix in (".xml", ".musicxml", ".mxl"):
        return load_musicxml(path)
    if suffix in (".pdf", ".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"):
        work = path.parent / ".omr_work" / path.stem
        return run_omr(path, work, backend=omr_backend, dpi=dpi)
    raise ValueError(f"Unsupported input format: {path.suffix!r}")


def _cmd_convert(args: argparse.Namespace) -> int:
    src = Path(args.input)
    score = _load_any_score(src, omr_backend=args.backend, dpi=args.dpi)
    if args.save_ir:
        score.save_json(args.save_ir)
    report = validate_score(score)
    if args.strict and not report.ok:
        print(f"Validation failed with {len(report.errors)} error(s).", file=sys.stderr)
        for issue in report.errors[:20]:
            print(f"  [{issue.code}] {issue.location}: {issue.message}", file=sys.stderr)
        return 1

    overrides = {"*": args.profile} if args.profile else None
    perf = realize_score(
        score,
        ppq=args.ppq,
        profile_overrides=overrides,
        humanize=args.humanize,
        default_bpm=args.bpm,
        curve_model=args.curve_model,
        curve_strength=args.curve_strength,
        curve_quantile=args.curve_quantile,
        curve_device=args.curve_device,
        curve_style_id=args.curve_style,
        curve_anchor=args.curve_anchor,
        curve_temperature=args.curve_temperature,
        curve_rubato=args.curve_rubato,
        curve_bloom=args.curve_bloom,
        curve_breath=args.curve_breath,
    )
    out_path = Path(args.output)
    write_midi(perf, out_path)
    info = inspect_midi(out_path)
    midi_issues = verify_midi(info)
    if midi_issues:
        for msg in midi_issues:
            print(f"MIDI verify error: {msg}", file=sys.stderr)
        return 1
    print(
        f"Wrote {out_path} ({info['size_bytes']} bytes, SMF format {info['format']}, "
        f"{info['track_count']} tracks, {info['total_notes']} notes, "
        f"{info['duration_seconds']}s, {info['tempo_change_count']} tempo events)."
    )
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    src = Path(args.input)
    score = _load_any_score(src)
    report = validate_score(score)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(
            f"Validated {src.name}: {report.stats.get('parts', 0)} part(s), "
            f"{report.stats.get('measures', 0)} measure(s), "
            f"{report.stats.get('pitched_notes', 0)} pitched note(s)."
        )
        print(f"Errors: {len(report.errors)} | Warnings: {len(report.warnings)}")
        for issue in report.errors:
            print(f"  ERROR [{issue.code}] {issue.location}: {issue.message}")
        for issue in report.warnings[:30]:
            print(f"  WARN  [{issue.code}] {issue.location}: {issue.message}")
    return 0 if report.ok else 1


def _cmd_inspect(args: argparse.Namespace) -> int:
    info = inspect_midi(args.midi)
    if args.json:
        print(json.dumps(info, indent=2))
    else:
        print(f"File: {info['path']} ({info['size_bytes']} bytes)")
        print(
            f"SMF Format {info['format']} | Tracks: {info['track_count']} | "
            f"PPQ: {info['ppq']} | Duration: {info['duration_seconds']}s"
        )
        print(
            f"Total notes: {info['total_notes']} | Unclosed notes: {info['unclosed_notes']} | "
            f"Tempo events: {info['tempo_change_count']} | Markers: {len(info['markers'])} | "
            f"Lyrics: {info.get('lyric_count', 0)}"
        )
        for tr in info["tracks"]:
            if tr["index"] == 0 and tr["note_count"] == 0:
                print(f"  Track 0 ({tr['name']}): Conductor")
            else:
                cc_summary = ", ".join(f"CC{k}:{v}" for k, v in tr["cc_counts"].items()) or "none"
                print(
                    f"  Track {tr['index']} ({tr['name']}): ch={tr['channels']} prog={tr['programs']} "
                    f"notes={tr['note_count']} pitch={tr['pitch_min']}..{tr['pitch_max']} "
                    f"vel={tr['velocity_min']}..{tr['velocity_max']} cc=[{cc_summary}]"
                )
    return 0


def _cmd_import_trompetbox(args: argparse.Namespace) -> int:
    src = Path(args.input)
    if args.kind == "clarke":
        if not args.id:
            raise ValueError("--id is required when --kind clarke")
        score = import_clarke_json(src, args.id)
    elif args.kind == "charlier":
        score = import_charlier_js(src, args.id)
    else:
        raise ValueError(f"Unsupported kind: {args.kind}")
    out_path = score.save_json(args.output)
    print(f"Exported ScoreIR to {out_path}")
    return 0


def _cmd_patch(args: argparse.Namespace) -> int:
    score = ScoreIR.load_json(args.score)
    patch = json.loads(Path(args.patch).read_text(encoding="utf-8"))
    apply_vision_patch(score, patch)
    out_path = score.save_json(args.output)
    print(f"Applied patch and wrote {out_path}")
    return 0


def _cmd_render_pdf(args: argparse.Namespace) -> int:
    pages = render_pdf_pages(args.input, args.output, dpi=args.dpi)
    print(f"Rendered {len(pages)} page(s) to {args.output}")
    if args.crop_systems:
        total_strips = 0
        for page in pages:
            strips = crop_system_strips(page, Path(args.output) / "strips")
            total_strips += len(strips)
        print(f"Cropped {total_strips} system strip(s) to {Path(args.output) / 'strips'}")
    return 0


def _cmd_omr(args: argparse.Namespace) -> int:
    work = Path(args.output).parent / ".omr_work" / Path(args.input).stem
    score = run_omr(
        args.input,
        work,
        backend=args.backend,
        dpi=args.dpi,
        confidence=not args.no_confidence,
        adaptive_slice=bool(args.slice and not args.no_slice),
        solo_mode=bool(args.solo),
        preprocess=bool(args.preprocess),
        smt_checkpoint=args.smt_checkpoint,
    )
    out_path = score.save_json(args.output)
    omr_conf = (score.source or {}).get("omr_confidence") if isinstance(score.source, dict) else None
    if args.confidence_report and isinstance(omr_conf, dict):
        rep_path = Path(args.confidence_report)
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        rep_path.write_text(json.dumps(omr_conf, indent=2) + "\n", encoding="utf-8")
    print(f"Saved OMR ScoreIR to {out_path}")
    if isinstance(omr_conf, dict):
        diag = omr_conf.get("diagnostics") or {}
        print(
            f"Flagged {omr_conf.get('flagged_measure_count', 0)}/{omr_conf.get('total_measures', 0)} "
            f"measures for low OMR confidence; sliced {diag.get('sliced_staves', 0)} dense staves."
        )
    return 0


def _collect_image_paths(inputs: list[str]) -> list[Path]:
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    paths: list[Path] = []
    for raw in inputs:
        p = Path(raw)
        if p.is_dir():
            paths.extend(sorted(c for c in p.iterdir() if c.is_file() and c.suffix.lower() in exts))
        elif p.is_file():
            paths.append(p)
        else:
            raise ValueError(f"Image path does not exist: {p}")
    return paths


def _parse_measure_range(raw: str | None) -> tuple[int, int] | None:
    if not raw:
        return None
    parts = raw.split(":", 1)
    if len(parts) != 2:
        raise ValueError(f"Invalid --measure-range {raw!r}. Expected START:END (e.g. 58:67).")
    lo, hi = int(parts[0].strip()), int(parts[1].strip())
    if lo <= 0 or hi < lo:
        raise ValueError(f"Invalid --measure-range {raw!r}. Require 1 <= START <= END.")
    return (lo, hi)


def _cmd_repair(args: argparse.Namespace) -> int:
    score = _load_any_score(Path(args.score))
    images = _collect_image_paths(args.images)
    explicit_range = _parse_measure_range(args.measure_range)
    measure_ranges = [explicit_range] * len(images) if explicit_range else None

    always_diff = bool(args.always_visual_diff)
    use_visual_diff = bool(args.visual_diff or always_diff)
    use_audit_warnings = bool(args.audit_warnings or always_diff)
    strips_per_call = 1 if (always_diff and args.strips_per_call is None) else (args.strips_per_call or 4)

    diff_images: list[Path] | None = None
    if use_visual_diff:
        diff_dir = Path(args.output).parent / ".visual_diff"
        diff_dir.mkdir(parents=True, exist_ok=True)
        ranges = measure_ranges or infer_system_measure_ranges(score, len(images))
        built: list[Path] = []
        for idx, img in enumerate(images):
            m_range = ranges[idx] if idx < len(ranges) else None
            sub_dir = diff_dir / f"strip_{idx + 1:02d}"
            export_mei(score, sub_dir / "draft.mei", measure_range=m_range)
            try:
                svgs = render_audit_svg(score, sub_dir)
                draft_render = svgs[0] if svgs else None
                if draft_render and draft_render.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
                    lbl = f"mm. {m_range[0]}-{m_range[1]}" if m_range else ""
                    built.append(build_visual_diff_strip(img, draft_render, diff_dir / f"diff_{idx + 1:02d}.png", label=lbl))
            except RuntimeError:
                pass
        if built and len(built) == len(images):
            diff_images = built

    provider = args.provider or "mistral"
    if provider == "mistral" and not diff_images and explicit_range is None and not use_audit_warnings:
        repaired, summary = repair_score_with_mistral(
            score,
            images,
            model=args.model or DEFAULT_MISTRAL_VISION_MODEL,
            api_key=args.api_key,
            measure_ranges=measure_ranges,
            audit_warnings=use_audit_warnings,
            max_passes=args.max_passes,
            strips_per_call=strips_per_call,
        )
    else:
        repaired, summary = repair_score_with_vision(
            score,
            images,
            provider=provider,
            model=args.model,
            api_key=args.api_key,
            measure_ranges=measure_ranges,
            visual_diff_images=diff_images,
            audit_warnings=use_audit_warnings,
            audit_all_strips=always_diff,
            max_passes=args.max_passes,
            strips_per_call=strips_per_call,
        )
    out_path = repaired.save_json(args.output)
    if args.save_patch:
        patch_path = Path(args.save_patch)
        patch_path.parent.mkdir(parents=True, exist_ok=True)
        patch_path.write_text(json.dumps(summary["merged_patch"], indent=2) + "\n", encoding="utf-8")
    summary["output"] = str(out_path)
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"Repaired {out_path} with {summary['model']} ({summary['passes_run']} pass(es), "
            f"{summary['images_processed']} image(s)): errors {summary['before_errors']} -> {summary['after_errors']}, "
            f"warnings {summary['before_warnings']} -> {summary['after_warnings']}."
        )
    return 0 if summary["after_errors"] == 0 else 1


def _cmd_prepare_dataset(args: argparse.Namespace) -> int:
    if args.manifest:
        summary = build_dataset_from_manifest(
            args.manifest,
            args.output,
            context_len=args.context_len,
            horizon_len=args.horizon_len,
            stride=args.stride,
            val_ratio=args.val_ratio,
            seed=args.seed,
        )
    elif args.synthetic_from:
        src = Path(args.synthetic_from)
        if src.is_dir():
            files = sorted(
                p for p in src.iterdir()
                if p.is_file() and p.suffix.lower() in (".json", ".xml", ".musicxml", ".mxl")
            )
        elif src.is_file():
            files = [src]
        else:
            raise ValueError(f"Score path does not exist: {src}")
        summary = generate_synthetic_human_dataset(
            files,
            args.output,
            styles=args.styles,
            context_len=args.context_len,
            horizon_len=args.horizon_len,
            stride=args.stride,
            val_ratio=args.val_ratio,
            seed=args.seed,
        )
    else:
        raise ValueError("Specify either --manifest or --synthetic-from.")
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"Prepared dataset in {args.output}: train={summary['train_windows']} val={summary['val_windows']} "
            f"groups={summary['groups_train']}/{summary['groups_val']} "
            f"mean_align={summary['mean_alignment_rate']}"
        )
    return 0


def _cmd_finetune(args: argparse.Namespace) -> int:
    report = finetune_timestral(
        args.dataset,
        args.output,
        base_model=args.base_model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        smooth_weight=args.smooth_weight,
        style_dropout=args.style_dropout,
        context_noise=args.context_noise,
        warmup_epochs=args.warmup_epochs,
        patience=args.patience,
        device=args.device,
        seed=args.seed,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"Saved fine tuned checkpoint to {report['checkpoint_dir']} "
            f"(device={report['device']}, init_val={report['initial_val_loss']}, "
            f"best_val={report['best_val_loss']}, final_train={report['final_train_loss']})."
        )
    return 0


def _cmd_eval_curves(args: argparse.Namespace) -> int:
    report = evaluate_checkpoint(
        args.checkpoint,
        args.dataset,
        baseline=args.baseline,
        device=args.device,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        ck = report["checkpoint"]
        print(
            f"Checkpoint {ck['model']}: bal_pinball={ck['balanced_pinball_loss']} "
            f"raw_pinball={ck['raw_pinball_loss']} q10_q90_cov={ck['q10_q90_coverage']} "
            f"windows={ck['val_windows']}"
        )
        if "baseline" in report:
            bs = report["baseline"]
            print(
                f"Baseline   {bs['model']}: bal_pinball={bs['balanced_pinball_loss']} "
                f"raw_pinball={bs['raw_pinball_loss']} q10_q90_cov={bs['q10_q90_coverage']} "
                f"bal_delta={report['balanced_pinball_delta']:+.5f} raw_delta={report['raw_pinball_delta']:+.5f}"
            )
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    omr_backends = detect_available_backends()
    has_pypdfium2 = importlib.util.find_spec("pypdfium2") is not None
    has_pillow = importlib.util.find_spec("PIL") is not None
    has_verovio_py = importlib.util.find_spec("verovio") is not None
    has_numpy = importlib.util.find_spec("numpy") is not None
    has_torch = importlib.util.find_spec("torch") is not None
    has_timestral = importlib.util.find_spec("timestral") is not None
    mistral_key_set = bool(os.environ.get("MISTRAL_API_KEY"))
    gemini_key_set = bool(os.environ.get("GEMINI_API_KEY"))
    tools = {
        "pdftoppm": shutil.which("pdftoppm") is not None,
        "homr": "homr" in omr_backends,
        "audiveris": "audiveris" in omr_backends,
        "verovio_cli": shutil.which("verovio") is not None,
        "musescore": (shutil.which("mscore") or shutil.which("musescore")) is not None,
        "fluidsynth": shutil.which("fluidsynth") is not None,
    }
    report = {
        "python": platform.python_version(),
        "core_ready": True,
        "omr_backends": omr_backends,
        "python_extras": {
            "pypdfium2": has_pypdfium2,
            "pillow": has_pillow,
            "verovio": has_verovio_py,
            "numpy": has_numpy,
            "torch": has_torch,
            "timestral": has_timestral,
        },
        "cli_tools": tools,
        "mistral_api_key_set": mistral_key_set,
        "gemini_api_key_set": gemini_key_set,
        "vision_providers": ["mistral", "gemini"],
        "mistral_vision_ready": mistral_key_set,
        "gemini_vision_ready": gemini_key_set,
        "timestral_ready": has_timestral and has_torch,
        "pdf_render_ready": has_pypdfium2 or tools["pdftoppm"],
        "svg_audit_ready": has_verovio_py or tools["verovio_cli"] or tools["musescore"],
        "wav_preview_ready": tools["fluidsynth"],
    }
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"Python: {report['python']} (core ready: yes)")
        print(f"OMR backends: {', '.join(omr_backends) if omr_backends else 'none'}")
        print(f"Mistral Vision repair: {'ready' if mistral_key_set else 'missing (set MISTRAL_API_KEY)'}")
        print(f"Timestral 5M curves: {'ready' if report['timestral_ready'] else 'missing (install torch and timestral)'}")
        print(f"PDF rendering: {'ready' if report['pdf_render_ready'] else 'missing (install pypdfium2 or pdftoppm)'}")
        print(f"System cropping: {'ready' if has_pillow else 'missing (install Pillow)'}")
        print(f"SVG audit rendering: {'ready' if report['svg_audit_ready'] else 'missing (install verovio or MuseScore)'}")
        print(f"WAV preview: {'ready' if report['wav_preview_ready'] else 'missing (install fluidsynth)'}")
    return 0


def _cmd_profiles(args: argparse.Namespace) -> int:
    rows: list[dict[str, Any]] = [
        {
            "name": p.name,
            "gm_program": p.gm_program,
            "transpose_semitones": p.transpose_semitones,
            "min_midi": p.min_midi,
            "max_midi": p.max_midi,
            "sustained": p.sustained,
            "cc_dynamics": list(p.cc_dynamics),
            "use_cc68_legato": p.use_cc68_legato,
            "supports_pedal": p.supports_pedal,
        }
        for p in PROFILES.values()
    ]
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        for r in rows:
            cc_str = ",".join(str(c) for c in r["cc_dynamics"])
            print(
                f"{r['name']:12s} prog={r['gm_program']:2d} trans={r['transpose_semitones']:+2d} "
                f"range={r['min_midi']:2d}..{r['max_midi']:3d} cc=[{cc_str}] "
                f"legato68={int(r['use_cc68_legato'])} pedal={int(r['supports_pedal'])}"
            )
    return 0


def _cmd_export_xml(args: argparse.Namespace) -> int:
    score = _load_any_score(Path(args.input))
    out_path = export_musicxml(score, args.output)
    print(f"Exported MusicXML to {out_path}")
    return 0


def _cmd_export_mei(args: argparse.Namespace) -> int:
    score = _load_any_score(Path(args.input))
    out_path = export_mei(score, args.output)
    print(f"Exported MEI 5 to {out_path}")
    return 0


def _cmd_batch(args: argparse.Namespace) -> int:
    in_dir = Path(args.input_dir)
    if not in_dir.is_dir():
        raise ValueError(f"Input directory does not exist: {in_dir}")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in in_dir.glob(args.pattern) if p.is_file())
    overrides = {"*": args.profile} if args.profile else None

    results: list[dict] = []
    failed = 0
    for src in files:
        dest = out_dir / f"{src.stem}.mid"
        entry: dict = {"input": str(src), "output": str(dest), "ok": False}
        try:
            score = _load_any_score(src)
            report = validate_score(score)
            entry["validation_errors"] = len(report.errors)
            entry["validation_warnings"] = len(report.warnings)
            if args.strict and not report.ok:
                entry["error"] = f"Validation failed with {len(report.errors)} error(s)."
                failed += 1
                results.append(entry)
                continue
            perf = realize_score(score, ppq=args.ppq, profile_overrides=overrides)
            write_midi(perf, dest)
            info = inspect_midi(dest)
            midi_issues = verify_midi(info)
            entry["total_notes"] = info["total_notes"]
            entry["duration_seconds"] = info["duration_seconds"]
            entry["midi_issues"] = midi_issues
            if midi_issues:
                entry["error"] = "; ".join(midi_issues)
                failed += 1
            else:
                entry["ok"] = True
        except Exception as exc:
            entry["error"] = str(exc)
            failed += 1
        results.append(entry)

    summary = {
        "input_dir": str(in_dir),
        "output_dir": str(out_dir),
        "pattern": args.pattern,
        "total": len(files),
        "succeeded": len(files) - failed,
        "failed": failed,
        "results": results,
    }
    if args.report:
        rep_path = Path(args.report)
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        rep_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Batch complete: {summary['succeeded']}/{summary['total']} succeeded, {failed} failed.")
    return 0 if failed == 0 else 1


def _cmd_backtest(args: argparse.Namespace) -> int:
    repo_root = Path(__file__).resolve().parents[2]
    report: dict = {}
    ok = True
    ran_any = False

    if args.update_golden:
        ran_any = True
        if args.target:
            target_path = Path(args.target)
            fixtures = [target_path] if target_path.is_file() else sorted(target_path.glob(args.pattern))
        else:
            fixtures = [
                repo_root / "examples" / "solo_trumpet_expressive.json",
                repo_root / "examples" / "piano_polyphonic.musicxml",
            ]
        snap = save_golden_snapshot(fixtures, args.update_golden, repo_root)
        report["updated_golden"] = {"path": str(args.update_golden), "entries": len(snap["entries"])}
        if not args.json:
            print(f"Updated golden snapshot {args.update_golden} with {len(snap['entries'])} fixture(s).")

    if args.golden:
        ran_any = True
        g_res = verify_golden_snapshot(args.golden, repo_root)
        report["golden"] = g_res
        if not g_res["ok"]:
            ok = False
        if not args.json:
            print(f"Golden snapshot: {g_res['passed']}/{g_res['total']} passed.")
            for item in g_res["results"]:
                if not item["ok"]:
                    print(f"  FAIL {item['file']}: {'; '.join(item['diffs'])}")

    if args.target and not args.update_golden:
        ran_any = True
        t_path = Path(args.target)
        files = [t_path] if t_path.is_file() else sorted(p for p in t_path.glob(args.pattern) if p.is_file())
        items = []
        for f in files:
            sc = _load_any_score(f)
            res = backtest_score(sc, name=f.name, check_roundtrip=(not args.no_roundtrip))
            items.append(res.to_dict())
            if not res.ok:
                ok = False
        passed = sum(1 for it in items if it["ok"])
        report["target"] = {"total": len(items), "passed": passed, "failed": len(items) - passed, "results": items}
        if not args.json:
            print(f"Backtest target: {passed}/{len(items)} passed.")
            for it in items:
                if not it["ok"]:
                    print(f"  FAIL {it['name']}: {'; '.join(it['midi_issues'] + it['errors'])}")

    if args.trompetbox:
        ran_any = True
        tb_res = run_trompetbox_backtest(args.trompetbox)
        report["trompetbox"] = tb_res
        if not tb_res["ok"]:
            ok = False
        if not args.json:
            print(f"TrompetBox backtest finished in {tb_res['elapsed_seconds']}s (ok={tb_res['ok']}):")
            for s_name, s_data in tb_res["suites"].items():
                rt_str = (
                    f" rt_mean={s_data['mean_roundtrip_pitch_match']} rt_min={s_data['min_roundtrip_pitch_match']}"
                    if s_data["mean_roundtrip_pitch_match"] is not None
                    else ""
                )
                print(
                    f"  {s_name}: {s_data['passed']}/{s_data['total']} passed "
                    f"pitch_mean={s_data['mean_pitch_exact_rate']} max_tick_err={s_data['max_onset_tick_err']} "
                    f"max_dur_err_ms={s_data['max_duration_err_ms']} midi_bugs={s_data['midi_bug_count']}{rt_str}"
                )
            omr = tb_res["omr_vs_ground_truth"]
            print(
                f"  omr_vs_ground_truth: pairs={omr['pairs']} mean_sim={omr['mean_pitch_similarity']} "
                f"min_sim={omr['min_pitch_similarity']} max_sim={omr['max_pitch_similarity']} "
                f"key_match={omr['key_match_rate']} catch_rate={omr['validator_catch_rate']}"
            )

    if not ran_any:
        raise ValueError("Provide a target path, --golden, --update-golden, or --trompetbox.")

    report["ok"] = ok
    if args.report:
        rep_path = Path(args.report)
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(report, indent=2))
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sheet2midi",
        description="Convert sheet music into expressive SMF Type 1 MIDI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_conv = sub.add_parser("convert", help="Convert score input to rich SMF Type 1 MIDI.")
    p_conv.add_argument("input", help="Input file (.json, .musicxml, .mxl, .xml, .pdf, image).")
    p_conv.add_argument("-o", "--output", required=True, help="Output .mid file path.")
    p_conv.add_argument("--profile", default=None, help="Override instrument profile for all parts.")
    p_conv.add_argument("--bpm", type=float, default=None, help="Override initial tempo in BPM.")
    p_conv.add_argument("--humanize", type=float, default=0.0, help="Humanization amount from 0.0 to 1.0.")
    p_conv.add_argument("--ppq", type=int, default=960, help="MIDI ticks per quarter note (default 960).")
    p_conv.add_argument("--strict", action="store_true", help="Abort export if validation reports errors.")
    p_conv.add_argument("--save-ir", default=None, help="Optional path to save intermediate ScoreIR JSON.")
    p_conv.add_argument("--backend", default="auto", help="OMR backend for PDF/image input (auto, homr, audiveris).")
    p_conv.add_argument("--dpi", type=int, default=300, help="DPI when rendering PDF input.")
    p_conv.add_argument("--curve-model", default=None, help="Optional expressive curve model (for example timestral-5m).")
    p_conv.add_argument("--curve-strength", type=float, default=0.5, help="Expressive curve strength from 0.0 to 1.0.")
    p_conv.add_argument("--curve-quantile", type=float, default=0.5, help="Timestral quantile from 0.01 to 0.99 (default 0.5).")
    p_conv.add_argument("--curve-device", default="cpu", help="Device for Timestral inference (cpu or cuda).")
    p_conv.add_argument("--curve-style", type=int, default=0, help="Performer style ID for fine tuned Timestral models.")
    p_conv.add_argument("--curve-anchor", type=float, default=0.65, help="Context anchor blend against score prior (0.0 to 1.0).")
    p_conv.add_argument("--curve-temperature", type=float, default=0.0, help="Correlated Timestral quantile sampling randomness from 0.0 to 1.0.")
    p_conv.add_argument("--curve-rubato", type=float, default=1.0, help="Phrase tempo rubato multiplier from 0.5 to 2.5 (values above 1.0 animate tempo track).")
    p_conv.add_argument("--curve-bloom", type=float, default=0.0, help="Sustained note CC11 onset bloom strength from 0.0 to 1.0.")
    p_conv.add_argument("--curve-breath", type=float, default=0.0, help="Automatic phrase end breath trim in quarters (for example 0.14).")
    p_conv.set_defaults(func=_cmd_convert)

    p_val = sub.add_parser("validate", help="Validate ScoreIR or MusicXML invariants.")
    p_val.add_argument("input", help="Input ScoreIR JSON or MusicXML/MXL file.")
    p_val.add_argument("--json", action="store_true", help="Emit JSON report.")
    p_val.set_defaults(func=_cmd_validate)

    p_ins = sub.add_parser("inspect", help="Inspect an SMF MIDI file.")
    p_ins.add_argument("midi", help="Path to .mid file.")
    p_ins.add_argument("--json", action="store_true", help="Emit JSON report.")
    p_ins.set_defaults(func=_cmd_inspect)

    p_tb = sub.add_parser("import-trompetbox", help="Import Clarke JSON or Charlier JS from TrompetBox.")
    p_tb.add_argument("--kind", required=True, choices=("clarke", "charlier"), help="Catalog format.")
    p_tb.add_argument("--input", required=True, help="Path to exercises.json or charlier JS file.")
    p_tb.add_argument("--id", default=None, help="Exercise number or study key.")
    p_tb.add_argument("-o", "--output", required=True, help="Output ScoreIR JSON path.")
    p_tb.set_defaults(func=_cmd_import_trompetbox)

    p_patch = sub.add_parser("patch", help="Apply a Vision LLM or manual JSON patch to a ScoreIR.")
    p_patch.add_argument("score", help="Path to input ScoreIR JSON.")
    p_patch.add_argument("--patch", required=True, help="Path to patch JSON.")
    p_patch.add_argument("-o", "--output", required=True, help="Output ScoreIR JSON path.")
    p_patch.set_defaults(func=_cmd_patch)

    p_rep = sub.add_parser("repair", help="Audit and patch a draft ScoreIR using Gemini or Pixtral Vision.")
    p_rep.add_argument("score", help="Input ScoreIR JSON or MusicXML/MXL file.")
    p_rep.add_argument("--images", nargs="+", required=True, help="One or more page/strip image paths or directories.")
    p_rep.add_argument("-o", "--output", required=True, help="Output repaired ScoreIR JSON path.")
    p_rep.add_argument("--provider", default="mistral", choices=("auto", "mistral", "gemini"), help="Vision provider (auto, mistral, gemini).")
    p_rep.add_argument("--model", default=None, help=f"Vision model name (defaults: {DEFAULT_MISTRAL_VISION_MODEL} or {DEFAULT_GEMINI_VISION_MODEL}).")
    p_rep.add_argument("--api-key", default=None, help="Optional API key (defaults to provider env var).")
    p_rep.add_argument("--measure-range", default=None, help="Optional explicit measure range START:END (e.g. 58:67).")
    p_rep.add_argument("--audit-warnings", action="store_true", help="Continue auditing measures flagged by validator warnings even when BEAT_SUM passes.")
    p_rep.add_argument("--visual-diff", action="store_true", help="Export draft MEI/SVG and build stacked original vs draft comparison strips when possible.")
    p_rep.add_argument("--always-visual-diff", action="store_true", help="Always run stacked visual diff across every strip on pass 1 (implies --visual-diff and --audit-warnings).")
    p_rep.add_argument("--save-patch", default=None, help="Optional path to save merged patch JSON.")
    p_rep.add_argument("--max-passes", type=int, default=2, help="Maximum Vision repair passes (default 2).")
    p_rep.add_argument("--strips-per-call", type=int, default=None, help="Images sent per Vision API call (default 4, or 1 with --always-visual-diff).")
    p_rep.add_argument("--json", action="store_true", help="Emit JSON summary to stdout.")
    p_rep.set_defaults(func=_cmd_repair)

    p_rpdf = sub.add_parser("render-pdf", help="Render PDF pages to PNG and optionally crop system strips.")
    p_rpdf.add_argument("input", help="Input PDF path.")
    p_rpdf.add_argument("-o", "--output", required=True, help="Output directory for PNG images.")
    p_rpdf.add_argument("--dpi", type=int, default=300, help="Render DPI (default 300).")
    p_rpdf.add_argument("--crop-systems", action="store_true", help="Also crop horizontal system strips.")
    p_rpdf.set_defaults(func=_cmd_render_pdf)

    p_omr = sub.add_parser("omr", help="Run OMR on a PDF or image and save ScoreIR JSON.")
    p_omr.add_argument("input", help="Input PDF or image file.")
    p_omr.add_argument("-o", "--output", required=True, help="Output ScoreIR JSON path.")
    p_omr.add_argument("--backend", default="auto", help="OMR backend (auto, homr, audiveris, smt).")
    p_omr.add_argument("--smt-checkpoint", default=None, help="Optional SMT checkpoint directory for --backend smt.")
    p_omr.add_argument("--dpi", type=int, default=300, help="Render DPI for PDF input.")
    p_omr.add_argument("--no-confidence", action="store_true", help="Disable homr logit confidence extraction.")
    p_omr.add_argument("--slice", action="store_true", help="Enable experimental adaptive overlapping staff crop slicing.")
    p_omr.add_argument("--no-slice", action="store_true", help="Disable adaptive overlapping staff crop slicing.")
    p_omr.add_argument("--solo", action="store_true", help="Enable solo part protection against Ossia/grandstaff misclassification.")
    p_omr.add_argument("--preprocess", action="store_true", help="Enhance scan contrast and sharpness before OMR.")
    p_omr.add_argument("--confidence-report", default=None, help="Optional path to save OMR confidence diagnostics JSON.")
    p_omr.set_defaults(func=_cmd_omr)

    p_doc = sub.add_parser("doctor", help="Check installed Python extras, OMR engines, and audio tools.")
    p_doc.add_argument("--json", action="store_true", help="Emit JSON report.")
    p_doc.set_defaults(func=_cmd_doctor)

    p_prof = sub.add_parser("profiles", help="List built in instrument profiles.")
    p_prof.add_argument("--json", action="store_true", help="Emit JSON list.")
    p_prof.set_defaults(func=_cmd_profiles)

    p_xml = sub.add_parser("export-xml", help="Export ScoreIR JSON or MusicXML to clean MusicXML.")
    p_xml.add_argument("input", help="Input ScoreIR JSON or MusicXML/MXL file.")
    p_xml.add_argument("-o", "--output", required=True, help="Output .musicxml file path.")
    p_xml.set_defaults(func=_cmd_export_xml)

    p_mei = sub.add_parser("export-mei", help="Export ScoreIR JSON or MusicXML to Verovio-ready MEI 5 XML.")
    p_mei.add_argument("input", help="Input ScoreIR JSON or MusicXML/MXL file.")
    p_mei.add_argument("-o", "--output", required=True, help="Output .mei file path.")
    p_mei.set_defaults(func=_cmd_export_mei)

    p_batch = sub.add_parser("batch", help="Convert all matching scores in a directory to MIDI.")
    p_batch.add_argument("input_dir", help="Input directory containing score files.")
    p_batch.add_argument("-o", "--output-dir", required=True, help="Output directory for .mid files.")
    p_batch.add_argument("--pattern", default="*.musicxml", help="Glob pattern (default *.musicxml).")
    p_batch.add_argument("--profile", default=None, help="Override instrument profile for all parts.")
    p_batch.add_argument("--ppq", type=int, default=960, help="MIDI ticks per quarter note (default 960).")
    p_batch.add_argument("--strict", action="store_true", help="Fail files with validation errors.")
    p_batch.add_argument("--report", default=None, help="Optional path to write JSON batch summary.")
    p_batch.set_defaults(func=_cmd_batch)

    p_bt = sub.add_parser("backtest", help="Run symbolic, round trip, golden snapshot, and OMR backtests.")
    p_bt.add_argument("target", nargs="?", default=None, help="Optional score file or directory.")
    p_bt.add_argument("--pattern", default="*.musicxml", help="Glob pattern when target is a directory.")
    p_bt.add_argument("--no-roundtrip", action="store_true", help="Skip MusicXML round trip check.")
    p_bt.add_argument("--golden", default=None, help="Verify realization output against golden snapshot JSON.")
    p_bt.add_argument("--update-golden", default=None, help="Create or update golden snapshot JSON.")
    p_bt.add_argument("--trompetbox", default=None, help="Run full TrompetBox corpus and OMR backtest.")
    p_bt.add_argument("--report", default=None, help="Optional path to write JSON backtest report.")
    p_bt.add_argument("--json", action="store_true", help="Emit JSON summary to stdout.")
    p_bt.set_defaults(func=_cmd_backtest)

    p_ds = sub.add_parser("prepare-dataset", help="Align score and MIDI pairs into windowed JSONL training data.")
    p_ds.add_argument("--manifest", default=None, help="CSV or JSON manifest of score_path and midi_path pairs.")
    p_ds.add_argument("--synthetic-from", default=None, help="Score file or directory to synthesize multi style training pairs.")
    p_ds.add_argument("-o", "--output", required=True, help="Output directory for train.jsonl and val.jsonl.")
    p_ds.add_argument("--styles", type=int, default=3, help="Number of synthetic styles per score (default 3).")
    p_ds.add_argument("--context-len", type=int, default=48, help="Window context length in eighth notes.")
    p_ds.add_argument("--horizon-len", type=int, default=24, help="Window horizon length in eighth notes.")
    p_ds.add_argument("--stride", type=int, default=12, help="Window stride in eighth notes.")
    p_ds.add_argument("--val-ratio", type=float, default=0.15, help="Fraction of piece groups held out for validation.")
    p_ds.add_argument("--seed", type=int, default=42, help="Random seed.")
    p_ds.add_argument("--json", action="store_true", help="Emit JSON summary.")
    p_ds.set_defaults(func=_cmd_prepare_dataset)

    p_ft = sub.add_parser("finetune", help="Fine tune Timestral on aligned expressive performance windows.")
    p_ft.add_argument("--dataset", required=True, help="Dataset directory containing train.jsonl and val.jsonl.")
    p_ft.add_argument("-o", "--output", required=True, help="Output checkpoint directory.")
    p_ft.add_argument("--base-model", default="timestral-5m", help="Base Timestral alias or local checkpoint path.")
    p_ft.add_argument("--epochs", type=int, default=10, help="Training epochs (default 10).")
    p_ft.add_argument("--batch-size", type=int, default=8, help="Batch size (default 8).")
    p_ft.add_argument("--lr", type=float, default=3e-4, help="Learning rate (default 3e-4).")
    p_ft.add_argument("--weight-decay", type=float, default=1e-2, help="Weight decay (default 1e-2).")
    p_ft.add_argument("--smooth-weight", type=float, default=0.2, help="Smoothness loss weight (default 0.2).")
    p_ft.add_argument("--style-dropout", type=float, default=0.15, help="Style token dropout probability.")
    p_ft.add_argument("--context-noise", type=float, default=0.03, help="Gaussian context noise scale relative to channel scale.")
    p_ft.add_argument("--warmup-epochs", type=int, default=1, help="Linear LR warmup epochs (default 1).")
    p_ft.add_argument("--patience", type=int, default=4, help="Early stopping patience on validation loss (default 4).")
    p_ft.add_argument("--device", default="auto", help="Training device (auto, cpu, mps, cuda).")
    p_ft.add_argument("--seed", type=int, default=42, help="Random seed.")
    p_ft.add_argument("--json", action="store_true", help="Emit JSON summary.")
    p_ft.set_defaults(func=_cmd_finetune)

    p_ec = sub.add_parser("eval-curves", help="Evaluate a Timestral checkpoint against held out val.jsonl.")
    p_ec.add_argument("--checkpoint", required=True, help="Checkpoint directory or Hugging Face repo ID.")
    p_ec.add_argument("--dataset", required=True, help="Dataset directory containing val.jsonl.")
    p_ec.add_argument("--baseline", default=None, help="Optional baseline model alias or checkpoint to compare against.")
    p_ec.add_argument("--device", default="auto", help="Inference device (auto, cpu, mps, cuda).")
    p_ec.add_argument("--json", action="store_true", help="Emit JSON summary.")
    p_ec.set_defaults(func=_cmd_eval_curves)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except Exception as exc:  # pragma: no cover
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
