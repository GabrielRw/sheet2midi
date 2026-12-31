"""Assemble the static GitHub Pages site for the client side sheet2midi studio."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _read_version() -> str:
    text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^version\s*=\s*"([^"]+)"', text, re.MULTILINE)
    if not match:
        raise SystemExit("Could not find version in pyproject.toml")
    return match.group(1)


def _build_wheel(out_dir: Path) -> Path:
    cmd = [sys.executable, "-m", "build", "--wheel", "--outdir", str(out_dir)]
    subprocess.run(cmd, cwd=REPO_ROOT, check=True)
    wheels = sorted(out_dir.glob("sheet2midi-*.whl"))
    if not wheels:
        raise SystemExit("Wheel build produced no .whl file")
    return wheels[-1]


def build_site(out_dir: Path, wheel_path: Path | None = None) -> Path:
    version = _read_version()
    web_dir = REPO_ROOT / "web"
    examples_dir = REPO_ROOT / "examples"

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Copy static web assets
    for item in web_dir.iterdir():
        dest = out_dir / item.name
        if item.is_dir():
            shutil.copytree(item, dest)
        else:
            shutil.copy2(item, dest)

    # Copy example fixtures for one click browser demos
    site_examples = out_dir / "examples"
    site_examples.mkdir(parents=True, exist_ok=True)
    for ex_file in sorted(examples_dir.iterdir()):
        if ex_file.is_file() and ex_file.suffix.lower() in {".json", ".musicxml", ".xml", ".mxl"}:
            shutil.copy2(ex_file, site_examples / ex_file.name)

    # Build or copy wheel to pkg/sheet2midi.whl
    site_pkg = out_dir / "pkg"
    site_pkg.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        resolved_wheel = wheel_path.resolve() if wheel_path else _build_wheel(Path(tmpdir))
        target_wheel = site_pkg / "sheet2midi.whl"
        shutil.copy2(resolved_wheel, target_wheel)
        manifest = {
            "name": "sheet2midi",
            "version": version,
            "wheel": "sheet2midi.whl",
            "source_wheel": resolved_wheel.name,
        }
        (site_pkg / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Disable Jekyll so GitHub Pages serves everything verbatim
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")
    return out_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="Build static GitHub Pages bundle for sheet2midi.")
    parser.add_argument("--out", default="_site", help="Output directory (default: _site)")
    parser.add_argument("--wheel", default=None, help="Optional prebuilt wheel path")
    args = parser.parse_args()

    out = build_site(Path(args.out), Path(args.wheel) if args.wheel else None)
    print(f"Built static site in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
