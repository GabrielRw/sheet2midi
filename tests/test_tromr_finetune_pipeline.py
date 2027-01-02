"""Unit tests for custom TrOMR ONNX checkpoint loading and Colab fine tuning pipeline helpers."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from dataclasses import dataclass
from pathlib import Path
from unittest import mock

from sheet2midi.ingest.homr_instrumented import (
    resolve_tromr_onnx_paths,
    run_homr_with_diagnostics,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "colab_train_tromr.py"
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "colab_omr_tromr_finetune.ipynb"
BENCH_SCRIPT = REPO_ROOT / "benchmarks" / "eval_imslp_real.py"


def _load_colab_module() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location("colab_train_tromr", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@dataclass
class _DummySym:
    rhythm: str
    articulation: str


class TestTrOMRFinetunePipeline(unittest.TestCase):
    def test_resolve_tromr_onnx_paths_both_conventions_and_missing_errors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d1 = Path(td) / "tromr_named"
            d1.mkdir()
            (d1 / "encoder_tromr.onnx").write_bytes(b"enc")
            (d1 / "decoder_tromr.onnx").write_bytes(b"dec")
            (d1 / "encoder_tromr_fp16.onnx").write_bytes(b"enc16")
            (d1 / "decoder_tromr_fp16.onnx").write_bytes(b"dec16")

            resolved1 = resolve_tromr_onnx_paths(d1)
            self.assertEqual(resolved1["encoder_path"], d1 / "encoder_tromr.onnx")
            self.assertEqual(resolved1["decoder_path"], d1 / "decoder_tromr.onnx")
            self.assertEqual(resolved1["encoder_path_fp16"], d1 / "encoder_tromr_fp16.onnx")
            self.assertEqual(resolved1["decoder_path_fp16"], d1 / "decoder_tromr_fp16.onnx")

            d2 = Path(td) / "upstream_named"
            d2.mkdir()
            (d2 / "encoder_pytorch_model_617-abc.onnx").write_bytes(b"enc")
            (d2 / "decoder_pytorch_model_617-abc.onnx").write_bytes(b"dec")
            resolved2 = resolve_tromr_onnx_paths(d2)
            self.assertEqual(resolved2["encoder_path"], d2 / "encoder_pytorch_model_617-abc.onnx")
            self.assertEqual(resolved2["decoder_path"], d2 / "decoder_pytorch_model_617-abc.onnx")
            self.assertNotIn("encoder_path_fp16", resolved2)

            d_bad = Path(td) / "incomplete"
            d_bad.mkdir()
            (d_bad / "encoder_tromr.onnx").write_bytes(b"enc_only")
            with self.assertRaises(FileNotFoundError):
                resolve_tromr_onnx_paths(d_bad)

            with self.assertRaises(FileNotFoundError):
                resolve_tromr_onnx_paths(Path(td) / "nonexistent_dir")

    def test_run_homr_with_diagnostics_tromr_dir_env_and_singleton_restore(self) -> None:
        if importlib.util.find_spec("homr") is None or importlib.util.find_spec("numpy") is None:
            self.skipTest("homr or numpy not installed")

        from homr import main as homr_main
        from homr import staff_parsing_tromr as homr_spt

        orig_config_cls = homr_main.Config
        orig_inference = homr_spt.inference
        sentinel_inference = object()
        observed_paths: list[tuple[str, str, object]] = []

        sample_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<score-partwise version="4.0">'
            '<part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>'
            '<part id="P1"><measure number="1">'
            "<attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>"
            "<note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>whole</type></note>"
            "</measure></part></score-partwise>"
        )

        def fake_process_image(staged_path: str, proc_cfg: object, xml_args: object) -> str:
            cfg = homr_main.Config()
            observed_paths.append(
                (cfg.filepaths.encoder_path, cfg.filepaths.decoder_path, homr_spt.inference)
            )
            xml_path = Path(staged_path).with_suffix(".musicxml")
            xml_path.write_text(sample_xml, encoding="utf-8")
            return str(xml_path)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ckpt_dir = root / "custom_tromr"
            ckpt_dir.mkdir()
            (ckpt_dir / "encoder_tromr.onnx").write_bytes(b"enc")
            (ckpt_dir / "decoder_tromr.onnx").write_bytes(b"dec")
            img_path = root / "page.png"
            img_path.write_bytes(b"\x89PNG\r\n\x1a\n")

            homr_spt.inference = sentinel_inference  # type: ignore[assignment]
            try:
                with (
                    mock.patch.dict(os.environ, {"SHEET2MIDI_TROMR_DIR": str(ckpt_dir)}, clear=False),
                    mock.patch.object(homr_main, "process_image", side_effect=fake_process_image),
                ):
                    xml_paths, report = run_homr_with_diagnostics(
                        [img_path],
                        root / "out",
                        adaptive_slice=False,
                        beat_constrained=False,
                        segnet_oracle=False,
                    )
                self.assertEqual(len(xml_paths), 1)
                self.assertEqual(report["diagnostics"]["tromr_dir"], str(ckpt_dir))
                self.assertEqual(len(observed_paths), 1)
                self.assertEqual(observed_paths[0][0], str(ckpt_dir / "encoder_tromr.onnx"))
                self.assertEqual(observed_paths[0][1], str(ckpt_dir / "decoder_tromr.onnx"))
                # Singleton must be cleared during run and restored afterwards.
                self.assertIsNone(observed_paths[0][2])
                self.assertIs(homr_main.Config, orig_config_cls)
                self.assertIs(homr_spt.inference, sentinel_inference)
            finally:
                homr_main.Config = orig_config_cls
                homr_spt.inference = orig_inference

    def test_validate_disjoint_score_ids(self) -> None:
        mod = _load_colab_module()
        mod.validate_disjoint_score_ids(["s1", "s2"], ["s3", "s4"], ["s5", "s6"])

        with self.assertRaises(ValueError):
            mod.validate_disjoint_score_ids(["s1", "s5"], ["s3"], ["s5", "s6"])
        with self.assertRaises(ValueError):
            mod.validate_disjoint_score_ids(["s1"], ["s3", "s6"], ["s5", "s6"])
        with self.assertRaises(ValueError):
            mod.validate_disjoint_score_ids(["s1", "s3"], ["s3", "s4"], ["s5", "s6"])

    def test_partition_dev_score_ids_determinism_and_counts(self) -> None:
        mod = _load_colab_module()
        all_ids = [f"score_{i:03d}" for i in range(100)]
        tr1, va1 = mod.partition_dev_score_ids(all_ids, val_scores=15, seed=42)
        tr2, va2 = mod.partition_dev_score_ids(list(reversed(all_ids)), val_scores=15, seed=42)
        self.assertEqual(len(tr1), 85)
        self.assertEqual(len(va1), 15)
        self.assertEqual(tr1, tr2)
        self.assertEqual(va1, va2)
        self.assertEqual(set(tr1) & set(va1), set())

    def test_normalize_olimpic_articulation_tokens(self) -> None:
        mod = _load_colab_module()
        str_in = [
            "detachedLegato",
            "accent_detachedLegato",
            "arpeggiate_detachedLegato",
            "staccato",
            "dynamic_dolce",
            "_",
            ".",
        ]
        str_out = mod.normalize_olimpic_articulation_tokens(str_in)
        self.assertEqual(
            str_out,
            [
                "staccato_tenuto",
                "accent_staccato_tenuto",
                "arpeggiate_staccato_tenuto",
                "staccato",
                "dynamic_dolce",
                "_",
                ".",
            ],
        )

        sym_in = [
            _DummySym("note_4", "accent_detachedLegato"),
            _DummySym("note_8", "tenuto"),
        ]
        sym_out = mod.normalize_olimpic_articulation_tokens(sym_in)
        self.assertEqual(sym_out[0].articulation, "accent_staccato_tenuto")
        self.assertEqual(sym_out[1].articulation, "tenuto")

    def test_colab_notebook_json_and_required_cells(self) -> None:
        nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        cells = nb["cells"]
        code_sources = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
        md_sources = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown")
        self.assertIn("colab_train_tromr.py", code_sources)
        self.assertIn("--prepare-only", code_sources)
        self.assertIn("--train", code_sources)
        self.assertIn("--export-onnx", code_sources)
        self.assertIn("torch.cuda.is_available()", code_sources)
        # Ensure zero em dashes or en dashes in notebook markdown prose.
        self.assertNotIn("\u2014", md_sources)
        self.assertNotIn("\u2013", md_sources)

    def test_eval_imslp_real_help_exposes_tromr_dir(self) -> None:
        res = subprocess.run(
            [sys.executable, str(BENCH_SCRIPT), "--help"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("--tromr-dir", res.stdout)

    def test_build_tromr_canvas_array_shape_and_normalization(self) -> None:
        if importlib.util.find_spec("numpy") is None or importlib.util.find_spec("cv2") is None:
            self.skipTest("numpy or cv2 not installed")
        import numpy as np

        mod = _load_colab_module()
        white = np.full((600, 2400), 255, dtype=np.uint8)
        arr = mod.build_tromr_canvas_array(white)
        self.assertEqual(arr.shape, (1, 256, 1280))
        self.assertEqual(arr.dtype, np.float32)
        expected_white = (1.0 - 0.7931) / 0.1738
        self.assertAlmostEqual(float(arr[0, 0, 0]), expected_white, places=4)


if __name__ == "__main__":
    unittest.main()
