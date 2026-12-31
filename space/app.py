"""FastAPI OMR microservice for the free Hugging Face Docker Space."""

from __future__ import annotations

import asyncio
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

import sheet2midi
from sheet2midi.ingest.omr import detect_available_backends, run_omr
from sheet2midi.verify.validator import flagged_measures_from_report, validate_score

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_PAGES = 5
ALLOWED_SUFFIXES = frozenset({".pdf", ".png", ".jpg", ".jpeg", ".webp"})

_DEFAULT_ORIGINS = [
    "https://gabrielrw.github.io",
    "http://127.0.0.1:8765",
    "http://127.0.0.1:8766",
    "http://127.0.0.1:8767",
    "http://localhost:8765",
    "http://localhost:8766",
    "http://localhost:8767",
]


def _allowed_origins() -> list[str]:
    env = os.environ.get("OMR_ALLOWED_ORIGINS", "").strip()
    if env:
        return [item.strip() for item in env.split(",") if item.strip()]
    return _DEFAULT_ORIGINS


app = FastAPI(title="sheet2midi OMR API", version=sheet2midi.__version__)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins(),
    allow_origin_regex=r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$",
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

_omr_semaphore = asyncio.Semaphore(2)


@app.get("/")
@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "sheet2midi-omr",
        "version": sheet2midi.__version__,
        "backends": detect_available_backends(),
        "limits": {
            "max_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
            "max_pages": MAX_PAGES,
        },
    }


def _run_omr_sync(
    filename: str,
    payload: bytes,
    solo: bool,
    preprocess: bool,
    pages_cap: int,
) -> dict[str, Any]:
    suffix = Path(filename).suffix.lower()
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        in_path = tmp / f"upload{suffix}"
        out_dir = tmp / "work"
        in_path.write_bytes(payload)

        score = run_omr(
            in_path,
            out_dir,
            backend="homr",
            confidence=True,
            solo_mode=solo,
            preprocess=preprocess,
            max_pages=pages_cap,
        )
        report = validate_score(score)
        flagged = sorted(flagged_measures_from_report(report))

    elapsed_s = round(time.perf_counter() - t0, 2)
    return {
        "title": score.title or Path(filename).stem,
        "filename": Path(filename).name,
        "elapsed_s": elapsed_s,
        "pages_cap": pages_cap,
        "solo": solo,
        "preprocess": preprocess,
        "score": score.to_dict(),
        "validation": report.to_dict(),
        "flagged_measures": flagged,
    }


@app.post("/api/omr")
async def recognize_sheet(
    file: UploadFile = File(...),  # noqa: B008
    solo: bool = Form(False),
    preprocess: bool = Form(True),
    max_pages: int = Form(MAX_PAGES),
) -> dict[str, Any]:
    safe_name = Path(file.filename or "upload.png").name
    suffix = Path(safe_name).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        allowed_list = ", ".join(sorted(ALLOWED_SUFFIXES))
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type {suffix or '(none)'}. Allowed: {allowed_list}",
        )

    payload = await file.read(MAX_UPLOAD_BYTES + 1)
    if not payload:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(payload) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB free tier limit.",
        )

    pages_cap = max(1, min(MAX_PAGES, int(max_pages)))

    async with _omr_semaphore:
        try:
            return await asyncio.to_thread(
                _run_omr_sync, safe_name, payload, bool(solo), bool(preprocess), pages_cap
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"OMR processing failed: {exc}") from exc
