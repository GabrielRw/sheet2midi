"""Export the homr Python package and fp16w ONNX models into a browser ready bundle.

Compresses large FP32 ONNX models using FP16 weight storage + Cast(FLOAT) at load time so
every model runs on onnxruntime-web WASM with Float32Array I/O and ~100% exact greedy parity.
Packs homr's pure Python sources plus AGPL-3.0 license files into homr_py.zip.

Usage:
  .venv/bin/python scripts/export_homr_web_bundle.py --out /tmp/homr_web_bundle
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as md
import json
import shutil
import zipfile
from pathlib import Path
from typing import Any

import numpy as np


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _compress_fp16w(src_path: Path, dst_path: Path, min_elems: int = 1024) -> None:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(str(src_path))
    graph = model.graph
    new_inits = []
    cast_nodes = []
    for init in graph.initializer:
        arr = numpy_helper.to_array(init)
        if arr.dtype == np.float32 and arr.size >= min_elems:
            fp16_name = f"{init.name}__fp16"
            new_inits.append(numpy_helper.from_array(arr.astype(np.float16), name=fp16_name))
            cast_nodes.append(
                helper.make_node(
                    "Cast",
                    inputs=[fp16_name],
                    outputs=[init.name],
                    to=TensorProto.FLOAT,
                    name=f"cast_{init.name}",
                )
            )
        else:
            new_inits.append(init)
    del graph.initializer[:]
    graph.initializer.extend(new_inits)
    for idx, node in enumerate(cast_nodes):
        graph.node.insert(idx, node)
    onnx.save(model, str(dst_path))


def _build_homr_zip(homr_root: Path, dest_zip: Path) -> None:
    with zipfile.ZipFile(dest_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for p in sorted(homr_root.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(homr_root)
            rel_str = rel.as_posix()
            if "__pycache__" in rel.parts or "training" in rel.parts or "coreml_cache" in rel_str:
                continue
            if p.suffix not in (".py", ".json"):
                continue
            zf.write(p, f"homr/{rel_str}")

        # Include AGPL-3.0 license and exception from dist-info
        dist = md.distribution("homr")
        dist_files = dist.files or []
        for f in dist_files:
            if f.name in ("LICENSE", "LICENSE_EXCEPTION.md"):
                fp = Path(str(dist.locate_file(f)))
                if fp.is_file():
                    zf.write(fp, f"homr_license/{f.name}")


def export_bundle(out_dir: Path) -> dict[str, Any]:
    import homr
    from homr import number_recognition, staff_relations
    from homr.main import download_weights
    from homr.segmentation.config import segnet_path_onnx
    from homr.transformer.configs import default_config

    out_dir.mkdir(parents=True, exist_ok=True)
    homr_root = Path(homr.__file__).parent

    # Ensure all 6 CPU FP32 ONNX files are downloaded locally
    print("Ensuring homr CPU FP32 models are available...")
    download_weights(segnet_use_gpu=False, transformer_use_gpu=False, coreml_encoder=False)

    compress_specs = [
        (Path(segnet_path_onnx), "segnet.onnx"),
        (Path(number_recognition.model_path), "numbers.onnx"),
        (Path(default_config.filepaths.encoder_path), "encoder.onnx"),
        (Path(default_config.filepaths.decoder_path), "decoder.onnx"),
    ]
    copy_specs = [
        (Path(staff_relations.horizontal_model_path), "staff_pieces.onnx"),
        (Path(staff_relations.model_path), "staff_relations.onnx"),
    ]

    for src, dst_name in compress_specs:
        dst = out_dir / dst_name
        print(f"Compressing {src.name} -> {dst_name} (fp16w)...")
        _compress_fp16w(src, dst)

    for src, dst_name in copy_specs:
        dst = out_dir / dst_name
        print(f"Copying {src.name} -> {dst_name}...")
        shutil.copy2(src, dst)

    zip_path = out_dir / "homr_py.zip"
    print(f"Packing homr pure Python package -> {zip_path.name}...")
    _build_homr_zip(homr_root, zip_path)

    file_names = [
        "homr_py.zip",
        "segnet.onnx",
        "staff_pieces.onnx",
        "staff_relations.onnx",
        "numbers.onnx",
        "encoder.onnx",
        "decoder.onnx",
    ]
    files_meta: list[dict[str, Any]] = []
    for name in file_names:
        p = out_dir / name
        files_meta.append({
            "name": name,
            "bytes": p.stat().st_size,
            "sha256": _sha256(p),
        })

    total_bytes = sum(item["bytes"] for item in files_meta)
    homr_ver = md.version("homr")
    manifest: dict[str, Any] = {
        "engine": "homr",
        "homr_version": homr_ver,
        "license": "AGPL-3.0",
        "source": "https://github.com/liebharc/homr",
        "compression": "fp16w",
        "total_bytes": total_bytes,
        "files": files_meta,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print("\nBundle summary:")
    for item in files_meta:
        print(f"  {item['name']:22s} {item['bytes'] / (1024 * 1024):6.2f} MB")
    print(f"  TOTAL:                 {total_bytes / (1024 * 1024):6.2f} MB")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Export homr browser ONNX + Python bundle.")
    parser.add_argument("--out", default="/tmp/homr_web_bundle", help="Output directory")
    args = parser.parse_args()
    export_bundle(Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
