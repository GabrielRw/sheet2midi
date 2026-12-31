"""Publish an exported SMT ONNX bundle to Hugging Face Hub for free browser loading.

Usage:
  HF_TOKEN=hf_... python scripts/publish_hf_models.py --dir models/smt-onnx --repo GabrielRw/sheet2midi-smt-onnx
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

MODEL_CARD = """---
license: mit
tags:
  - omr
  - sheet-music
  - onnx
  - onnxruntime-web
  - smt
---

# sheet2midi SMT ONNX Bundle

Quantized KV cached ONNX weights for 100% client side single staff optical music recognition inside [sheet2midi Studio](https://gabrielrw.github.io/sheet2midi/).

Files:
* `smt_encoder.onnx`: ConvNeXt encoder with precomputed cross attention keys and values
* `smt_decoder_step.onnx`: 1 step autoregressive decoder with self attention KV cache
* `vocab.json`: `**ekern_1.0` tokenizer vocabulary and configuration
* `manifest.json`: checksums, byte sizes, and PyTorch parity checks
"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Upload SMT ONNX model bundle to Hugging Face Hub.")
    parser.add_argument("--dir", required=True, help="Local directory containing exported ONNX files")
    parser.add_argument("--repo", default="GabrielRw/sheet2midi-smt-onnx", help="HF Hub model repo ID")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN") or None
    if not token:
        raise SystemExit("HF_TOKEN environment variable is required to publish to Hugging Face Hub.")

    from huggingface_hub import HfApi

    src = Path(args.dir)
    for req in ("smt_encoder.onnx", "smt_decoder_step.onnx", "vocab.json", "manifest.json"):
        if not (src / req).is_file():
            raise SystemExit(f"Missing required bundle file: {src / req}")

    readme = src / "README.md"
    readme.write_text(MODEL_CARD, encoding="utf-8")

    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo, repo_type="model", exist_ok=True)
    for fname in ("README.md", "smt_encoder.onnx", "smt_decoder_step.onnx", "vocab.json", "manifest.json"):
        api.upload_file(
            path_or_fileobj=str(src / fname),
            path_in_repo=fname,
            repo_id=args.repo,
            repo_type="model",
        )
    print(f"Published SMT ONNX bundle to https://huggingface.co/{args.repo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
