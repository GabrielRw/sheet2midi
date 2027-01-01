"""Stage and optionally deploy the sheet2midi OMR API to a Hugging Face Docker Space."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SPACE_REPO = "GabrielRw/sheet2midi-omr"


def stage_space_bundle(out_dir: Path) -> Path:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    space_dir = REPO_ROOT / "space"
    for item in space_dir.iterdir():
        dest = out_dir / item.name
        if item.is_dir():
            shutil.copytree(item, dest)
        else:
            shutil.copy2(item, dest)

    for rel in ("pyproject.toml", "LICENSE"):
        shutil.copy2(REPO_ROOT / rel, out_dir / rel)

    shutil.copytree(
        REPO_ROOT / "src",
        out_dir / "src",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
    )
    return out_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage or deploy sheet2midi OMR Hugging Face Space.")
    parser.add_argument("--repo-id", default="", help="Target HF Space repo ID (auto detects from token if omitted)")
    parser.add_argument("--out", default="/tmp/hf_sheet2midi_space", help="Staging directory")
    parser.add_argument("--dry-run", action="store_true", help="Only stage files without uploading")
    args = parser.parse_args()

    staged = stage_space_bundle(Path(args.out))
    print(f"Staged Space bundle in {staged}")
    if args.dry_run:
        return 0

    token = os.environ.get("HF_TOKEN") or None
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise SystemExit(
            "Install huggingface_hub first: pip install huggingface_hub"
        ) from exc

    api = HfApi(token=token)
    repo_id = args.repo_id.strip()
    if not repo_id:
        try:
            username = str(api.whoami().get("name") or "").strip()
        except Exception:
            username = ""
        repo_id = f"{username}/sheet2midi-omr" if username else DEFAULT_SPACE_REPO
    api.create_repo(repo_id=repo_id, repo_type="space", space_sdk="docker", exist_ok=True)
    api.upload_folder(
        repo_id=repo_id,
        repo_type="space",
        folder_path=str(staged),
        commit_message="Sync sheet2midi OMR Space bundle",
    )
    space_host = repo_id.replace("/", "-").lower()
    print(f"Uploaded Space bundle to https://huggingface.co/spaces/{repo_id}")
    print(f"Space API URL: https://{space_host}.hf.space")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
