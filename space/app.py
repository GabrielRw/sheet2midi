"""FastAPI OMR microservice for the free Hugging Face Docker Space."""

from __future__ import annotations

import asyncio
import os
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

import sheet2midi
from sheet2midi.ingest.omr import detect_available_backends, run_omr
from sheet2midi.verify.validator import flagged_measures_from_report, validate_score

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_PAGES = 5
MAX_CONCURRENT_JOBS = 2
MAX_JOBS = 50
JOB_TTL_SECONDS = 900
POLL_INTERVAL_MS = 1500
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

_omr_semaphore = asyncio.Semaphore(MAX_CONCURRENT_JOBS)
_jobs_lock = threading.Lock()
_jobs: dict[str, dict[str, Any]] = {}
_queued_order: list[str] = []


def _prune_jobs_locked(now: float) -> None:
    expired = [
        jid
        for jid, job in _jobs.items()
        if job["status"] in ("done", "error") and (now - float(job["updated_at"])) > JOB_TTL_SECONDS
    ]
    for jid in expired:
        _jobs.pop(jid, None)
        if jid in _queued_order:
            _queued_order.remove(jid)


def _active_job_counts_locked() -> tuple[int, int]:
    queued = sum(1 for j in _jobs.values() if j["status"] == "queued")
    processing = sum(1 for j in _jobs.values() if j["status"] == "processing")
    return queued, processing


def _queue_position_locked(job_id: str) -> int:
    try:
        return _queued_order.index(job_id) + 1
    except ValueError:
        return 0


def _job_snapshot_locked(job: dict[str, Any], now: float) -> dict[str, Any]:
    created_at = float(job["created_at"])
    finished_at = job.get("finished_at")
    elapsed_s = round((float(finished_at) if finished_at is not None else now) - created_at, 2)
    return {
        "job_id": job["job_id"],
        "filename": job["filename"],
        "status": job["status"],
        "stage": job["stage"],
        "page_current": int(job["page_current"]),
        "page_total": int(job["page_total"]),
        "queue_position": _queue_position_locked(job["job_id"]) if job["status"] == "queued" else 0,
        "elapsed_s": max(0.0, elapsed_s),
        "result": job["result"],
        "error": job["error"],
    }


async def _validate_upload(file: UploadFile, max_pages: int) -> tuple[str, bytes, int]:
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
    return safe_name, payload, pages_cap


@app.get("/")
@app.get("/health")
def health() -> dict[str, Any]:
    now = time.monotonic()
    with _jobs_lock:
        _prune_jobs_locked(now)
        queued, processing = _active_job_counts_locked()
    return {
        "status": "ok",
        "service": "sheet2midi-omr",
        "version": sheet2midi.__version__,
        "async_jobs": True,
        "backends": detect_available_backends(),
        "jobs": {
            "queued": queued,
            "processing": processing,
            "max_concurrent": MAX_CONCURRENT_JOBS,
            "max_jobs": MAX_JOBS,
        },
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
    progress_cb: Callable[[str, int, int], None] | None = None,
) -> dict[str, Any]:
    suffix = Path(filename).suffix.lower()
    t0 = time.perf_counter()
    last_page_total = 1

    def _wrapped_progress(stage: str, page_current: int, page_total: int) -> None:
        nonlocal last_page_total
        last_page_total = max(1, int(page_total))
        if progress_cb is not None:
            progress_cb(stage, int(page_current), last_page_total)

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
            progress_cb=_wrapped_progress,
        )
        if progress_cb is not None:
            progress_cb("validating", last_page_total, last_page_total)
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


async def _run_job_worker(
    job_id: str,
    filename: str,
    payload: bytes,
    solo: bool,
    preprocess: bool,
    pages_cap: int,
) -> None:
    def _update_progress(stage: str, page_current: int, page_total: int) -> None:
        with _jobs_lock:
            job = _jobs.get(job_id)
            if job is None:
                return
            job["stage"] = stage
            job["page_current"] = page_current
            job["page_total"] = max(1, page_total)
            job["updated_at"] = time.monotonic()

    async with _omr_semaphore:
        with _jobs_lock:
            job = _jobs.get(job_id)
            if job is None:
                return
            if job_id in _queued_order:
                _queued_order.remove(job_id)
            job["status"] = "processing"
            job["stage"] = "rendering" if Path(filename).suffix.lower() == ".pdf" else "recognizing"
            job["page_current"] = 0 if Path(filename).suffix.lower() == ".pdf" else 1
            job["page_total"] = pages_cap if Path(filename).suffix.lower() == ".pdf" else 1
            job["updated_at"] = time.monotonic()

        try:
            result = await asyncio.to_thread(
                _run_omr_sync,
                filename,
                payload,
                solo,
                preprocess,
                pages_cap,
                _update_progress,
            )
            now = time.monotonic()
            with _jobs_lock:
                job = _jobs.get(job_id)
                if job is not None:
                    job["status"] = "done"
                    job["stage"] = "done"
                    job["page_current"] = max(1, int(job["page_total"]))
                    job["result"] = result
                    job["updated_at"] = now
                    job["finished_at"] = now
        except Exception as exc:
            now = time.monotonic()
            with _jobs_lock:
                job = _jobs.get(job_id)
                if job is not None:
                    job["status"] = "error"
                    job["stage"] = "error"
                    job["error"] = f"OMR processing failed: {exc}"
                    job["updated_at"] = now
                    job["finished_at"] = now


@app.post("/api/jobs", status_code=202)
async def create_omr_job(
    file: UploadFile = File(...),  # noqa: B008
    solo: bool = Form(False),
    preprocess: bool = Form(True),
    max_pages: int = Form(MAX_PAGES),
) -> JSONResponse:
    safe_name, payload, pages_cap = await _validate_upload(file, max_pages)
    now = time.monotonic()
    with _jobs_lock:
        _prune_jobs_locked(now)
        active_queued, active_processing = _active_job_counts_locked()
        if (active_queued + active_processing) >= MAX_JOBS:
            raise HTTPException(
                status_code=503,
                detail="The free OMR queue is currently full. Please try again shortly.",
            )
        # Evict oldest finished jobs if total stored count reaches cap
        if len(_jobs) >= MAX_JOBS:
            finished = sorted(
                (j for j in _jobs.values() if j["status"] in ("done", "error")),
                key=lambda item: float(item["updated_at"]),
            )
            for old in finished[: len(_jobs) - MAX_JOBS + 1]:
                _jobs.pop(old["job_id"], None)

        job_id = uuid.uuid4().hex
        _jobs[job_id] = {
            "job_id": job_id,
            "filename": safe_name,
            "status": "queued",
            "stage": "queued",
            "page_current": 0,
            "page_total": pages_cap if Path(safe_name).suffix.lower() == ".pdf" else 1,
            "created_at": now,
            "updated_at": now,
            "finished_at": None,
            "result": None,
            "error": None,
        }
        _queued_order.append(job_id)
        queue_pos = _queue_position_locked(job_id)

    asyncio.create_task(
        _run_job_worker(job_id, safe_name, payload, bool(solo), bool(preprocess), pages_cap)
    )
    return JSONResponse(
        status_code=202,
        content={
            "job_id": job_id,
            "status": "queued",
            "stage": "queued",
            "queue_position": queue_pos,
            "pages_cap": pages_cap,
            "poll_interval_ms": POLL_INTERVAL_MS,
        },
    )


@app.get("/api/jobs/{job_id}")
def get_omr_job(job_id: str) -> dict[str, Any]:
    now = time.monotonic()
    with _jobs_lock:
        _prune_jobs_locked(now)
        job = _jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="OMR job not found or expired.")
        return _job_snapshot_locked(job, now)


@app.post("/api/omr")
async def recognize_sheet(
    file: UploadFile = File(...),  # noqa: B008
    solo: bool = Form(False),
    preprocess: bool = Form(True),
    max_pages: int = Form(MAX_PAGES),
) -> dict[str, Any]:
    safe_name, payload, pages_cap = await _validate_upload(file, max_pages)

    async with _omr_semaphore:
        try:
            return await asyncio.to_thread(
                _run_omr_sync, safe_name, payload, bool(solo), bool(preprocess), pages_cap
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"OMR processing failed: {exc}") from exc
