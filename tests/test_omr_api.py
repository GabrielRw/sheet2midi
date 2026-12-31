"""Unit tests for the FastAPI Hugging Face OMR microservice and run_omr page capping."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from sheet2midi.ingest.omr import run_omr
from sheet2midi.schema import ScoreIR

REPO_ROOT = Path(__file__).resolve().parent.parent
HAS_FASTAPI = bool(
    importlib.util.find_spec("fastapi")
    and importlib.util.find_spec("httpx")
    and importlib.util.find_spec("multipart")
)


class TestOmrMaxPagesAndApi(unittest.TestCase):
    def test_run_omr_passes_max_pages_and_progress_cb(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            pdf_path = tmp / "multi.pdf"
            pdf_path.write_bytes(b"%PDF-1.4 dummy")
            fake_img = tmp / "page-001.png"
            fake_img.write_bytes(b"png")
            fake_xml = tmp / "page-001.musicxml"
            fake_xml.write_text("<score-partwise/>", encoding="utf-8")

            sample = ScoreIR.from_dict(
                json.loads((REPO_ROOT / "examples" / "solo_trumpet_expressive.json").read_text(encoding="utf-8"))
            )
            progress_events: list[tuple[str, int, int]] = []

            def _cb(stage: str, cur: int, total: int) -> None:
                progress_events.append((stage, cur, total))

            def _fake_recognize(images: list[Path], out_dir: Path, *, progress_cb=None) -> list[Path]:
                if progress_cb is not None:
                    progress_cb("recognizing", 1, len(images))
                return [fake_xml]

            with (
                mock.patch("sheet2midi.ingest.omr.render_pdf_pages", return_value=[fake_img]) as mock_render,
                mock.patch("sheet2midi.ingest.omr.is_homr_python_available", return_value=False),
                mock.patch("sheet2midi.ingest.omr.HomrBackend.is_available", return_value=True),
                mock.patch("sheet2midi.ingest.omr.HomrBackend.recognize_pages", side_effect=_fake_recognize),
                mock.patch("sheet2midi.ingest.omr.load_musicxml", return_value=sample),
            ):
                run_omr(pdf_path, tmp / "out", backend="homr", max_pages=2, progress_cb=_cb)
                mock_render.assert_called_once()
                self.assertEqual(mock_render.call_args.kwargs.get("pages"), [1, 2])
                self.assertEqual(progress_events[0], ("rendering", 0, 2))
                self.assertEqual(progress_events[1], ("recognizing", 1, 1))

    @unittest.skipUnless(HAS_FASTAPI, "fastapi/httpx/python-multipart not installed")
    def test_space_api_health_validation_and_omr_mock(self) -> None:
        space_dir = str(REPO_ROOT / "space")
        if space_dir not in sys.path:
            sys.path.insert(0, space_dir)
        import app as omr_app
        from fastapi.testclient import TestClient

        client = TestClient(omr_app.app)

        r_health = client.get("/health")
        self.assertEqual(r_health.status_code, 200)
        body = r_health.json()
        self.assertEqual(body["status"], "ok")
        self.assertTrue(body["async_jobs"])
        self.assertEqual(body["limits"]["max_pages"], 5)

        r_bad = client.post(
            "/api/omr",
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        self.assertEqual(r_bad.status_code, 400)

        r_big = client.post(
            "/api/omr",
            files={"file": ("huge.pdf", b"0" * (10 * 1024 * 1024 + 5), "application/pdf")},
        )
        self.assertEqual(r_big.status_code, 413)

        sample = ScoreIR.from_dict(
            json.loads((REPO_ROOT / "examples" / "solo_trumpet_expressive.json").read_text(encoding="utf-8"))
        )
        with mock.patch.object(omr_app, "run_omr", return_value=sample) as mock_omr:
            r_ok = client.post(
                "/api/omr",
                files={"file": ("study.png", b"\x89PNG\r\n\x1a\nfake", "image/png")},
                data={"solo": "true", "preprocess": "true", "max_pages": "99"},
            )
            self.assertEqual(r_ok.status_code, 200)
            res = r_ok.json()
            self.assertEqual(res["pages_cap"], 5)
            self.assertTrue(res["solo"])
            self.assertTrue(res["validation"]["ok"])
            self.assertEqual(res["score"]["title"], sample.title)
            self.assertEqual(mock_omr.call_args.kwargs["max_pages"], 5)
            self.assertTrue(mock_omr.call_args.kwargs["solo_mode"])

    @unittest.skipUnless(HAS_FASTAPI, "fastapi/httpx/python-multipart not installed")
    def test_space_async_jobs_lifecycle_and_404(self) -> None:
        space_dir = str(REPO_ROOT / "space")
        if space_dir not in sys.path:
            sys.path.insert(0, space_dir)
        import app as omr_app
        from fastapi.testclient import TestClient

        sample = ScoreIR.from_dict(
            json.loads((REPO_ROOT / "examples" / "solo_trumpet_expressive.json").read_text(encoding="utf-8"))
        )

        def _fake_run_omr(*args, progress_cb=None, **kwargs) -> ScoreIR:
            if progress_cb is not None:
                progress_cb("rendering", 0, 2)
                progress_cb("recognizing", 1, 2)
                progress_cb("recognizing", 2, 2)
            return sample

        with TestClient(omr_app.app) as client:
            r_missing = client.get("/api/jobs/nonexistent123")
            self.assertEqual(r_missing.status_code, 404)

            with mock.patch.object(omr_app, "run_omr", side_effect=_fake_run_omr):
                r_submit = client.post(
                    "/api/jobs",
                    files={"file": ("etude.pdf", b"%PDF-1.4 fake", "application/pdf")},
                    data={"solo": "true", "preprocess": "true", "max_pages": "2"},
                )
                self.assertEqual(r_submit.status_code, 202)
                ticket = r_submit.json()
                self.assertEqual(ticket["status"], "queued")
                self.assertEqual(ticket["pages_cap"], 2)
                job_id = ticket["job_id"]

                final_job = None
                for _ in range(40):
                    r_poll = client.get(f"/api/jobs/{job_id}")
                    self.assertEqual(r_poll.status_code, 200)
                    snap = r_poll.json()
                    if snap["status"] in ("done", "error"):
                        final_job = snap
                        break
                    time.sleep(0.05)

                self.assertIsNotNone(final_job)
                assert final_job is not None
                self.assertEqual(final_job["status"], "done")
                self.assertEqual(final_job["page_current"], 2)
                self.assertEqual(final_job["page_total"], 2)
                self.assertEqual(final_job["result"]["score"]["title"], sample.title)
                self.assertTrue(final_job["result"]["validation"]["ok"])


if __name__ == "__main__":
    unittest.main()
