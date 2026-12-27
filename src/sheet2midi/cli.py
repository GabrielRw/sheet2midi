"""Unified command line interface for sheet2midi."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .ingest.musicxml import load_musicxml
from .ingest.omr import apply_vision_patch, run_omr
from .ingest.pdf_render import crop_system_strips, render_pdf_pages
from .ingest.trompetbox import import_charlier_js, import_clarke_json
from .midi.smf import inspect_midi, write_midi
from .realize.performance import realize_score
from .schema import ScoreIR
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
    )
    out_path = Path(args.output)
    write_midi(perf, out_path)
    info = inspect_midi(out_path)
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
            f"Tempo events: {info['tempo_change_count']} | Markers: {len(info['markers'])}"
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
    score = run_omr(args.input, work, backend=args.backend, dpi=args.dpi)
    out_path = score.save_json(args.output)
    print(f"Saved OMR ScoreIR to {out_path}")
    return 0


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

    p_rpdf = sub.add_parser("render-pdf", help="Render PDF pages to PNG and optionally crop system strips.")
    p_rpdf.add_argument("input", help="Input PDF path.")
    p_rpdf.add_argument("-o", "--output", required=True, help="Output directory for PNG images.")
    p_rpdf.add_argument("--dpi", type=int, default=300, help="Render DPI (default 300).")
    p_rpdf.add_argument("--crop-systems", action="store_true", help="Also crop horizontal system strips.")
    p_rpdf.set_defaults(func=_cmd_render_pdf)

    p_omr = sub.add_parser("omr", help="Run OMR on a PDF or image and save ScoreIR JSON.")
    p_omr.add_argument("input", help="Input PDF or image file.")
    p_omr.add_argument("-o", "--output", required=True, help="Output ScoreIR JSON path.")
    p_omr.add_argument("--backend", default="auto", help="OMR backend (auto, homr, audiveris).")
    p_omr.add_argument("--dpi", type=int, default=300, help="Render DPI for PDF input.")
    p_omr.set_defaults(func=_cmd_omr)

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
