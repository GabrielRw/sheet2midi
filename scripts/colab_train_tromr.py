#!/usr/bin/env python3
"""Turnkey Google Colab fine tuning and ONNX export script for homr TrOMR on zzsi/olimpic.

Trains from upstream liebharc/homr pytorch_model_617 checkpoint on real 19th century IMSLP
scans from the zzsi/olimpic dev split (strictly partitioned by score_id into train and val)
mixed with vintage degraded synthetic systems from the train split, while enforcing a hard
disjointness check against the held out test split score_id set.

Usage examples:
  python scripts/colab_train_tromr.py --prepare-only --output-dir /content/tromr_run
  python scripts/colab_train_tromr.py --train --resume --output-dir /content/tromr_run
  python scripts/colab_train_tromr.py --export-onnx --output-dir /content/tromr_run
  python scripts/colab_train_tromr.py --smoke-test --output-dir /content/tromr_smoke
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

UPSTREAM_HOMR_REPO = "https://github.com/liebharc/homr.git"
CHECKPOINT_COMMIT = "b37c78a93962ecd3b4d64c17c1e4e9452e695497"
CHECKPOINT_NAME = f"pytorch_model_617-{CHECKPOINT_COMMIT}"
CHECKPOINT_ZIP_URL = (
    f"https://github.com/liebharc/homr/releases/download/checkpoints/{CHECKPOINT_NAME}.zip"
)

TROMR_CANVAS_HEIGHT = 256
TROMR_CANVAS_WIDTH = 1280
TROMR_NORM_MEAN = 0.7931
TROMR_NORM_STD = 0.1738
TROMR_MAX_SEQ_LEN = 608

EXPECTED_DECODER_INPUTS = (
    "rhythms",
    "pitchs",
    "lifts",
    "articulations",
    "slurs",
    "context",
    "cache_len",
    *(f"cache_in{i}" for i in range(32)),
)
EXPECTED_DECODER_OUTPUTS = (
    "out_rhythms",
    "out_pitchs",
    "out_lifts",
    "out_positions",
    "out_articulations",
    "out_slurs",
    "attention",
    *(f"cache_out{i}" for i in range(32)),
)


def log(msg: str) -> None:
    print(f"[colab_train_tromr] {msg}", flush=True)


def _normalize_single_articulation(value: str) -> str:
    """Map detachedLegato tokens to canonical staccato_tenuto inside homr articulation strings."""
    if not value or "detachedLegato" not in value:
        return value
    raw_parts = [part for part in value.split("_") if part]
    expanded: list[str] = []
    idx = 0
    while idx < len(raw_parts):
        if raw_parts[idx] == "dynamic" and idx + 1 < len(raw_parts):
            expanded.append(f"dynamic_{raw_parts[idx + 1]}")
            idx += 2
        elif raw_parts[idx] == "detachedLegato":
            expanded.extend(["staccato", "tenuto"])
            idx += 1
        else:
            expanded.append(raw_parts[idx])
            idx += 1
    return "_".join(sorted(set(expanded)))


def normalize_olimpic_articulation_tokens(tokens: Sequence[Any]) -> list[Any]:
    """Normalize detachedLegato articulation tokens across strings, symbols, or token lines.

    Preserves compound articulation prefixes such as accent_detachedLegato and
    arpeggiate_detachedLegato by expanding detachedLegato into sorted staccato and tenuto
    tokens matching homr's vocabulary.
    """
    out: list[Any] = []
    for item in tokens:
        if isinstance(item, str):
            out.append(_normalize_single_articulation(item))
        elif isinstance(item, list):
            out.append(normalize_olimpic_articulation_tokens(item))
        elif hasattr(item, "articulation"):
            art = item.articulation
            if isinstance(art, str) and "detachedLegato" in art:
                cloned = copy.copy(item)
                cloned.articulation = _normalize_single_articulation(art)
                out.append(cloned)
            else:
                out.append(item)
        else:
            out.append(item)
    return out


def validate_disjoint_score_ids(
    train_ids: Iterable[str],
    val_ids: Iterable[str],
    test_ids: Iterable[str],
) -> None:
    """Verify strict zero overlap across train, val, and held out test score_id sets."""
    tr = {str(s) for s in train_ids if str(s)}
    va = {str(s) for s in val_ids if str(s)}
    te = {str(s) for s in test_ids if str(s)}

    tr_te = sorted(tr & te)
    if tr_te:
        raise ValueError(f"Data leakage detected between train and test score_ids: {tr_te[:10]}")
    va_te = sorted(va & te)
    if va_te:
        raise ValueError(f"Data leakage detected between val and test score_ids: {va_te[:10]}")
    tr_va = sorted(tr & va)
    if tr_va:
        raise ValueError(f"Data leakage detected between train and val score_ids: {tr_va[:10]}")


def partition_dev_score_ids(
    score_ids: Iterable[str],
    *,
    val_scores: int = 15,
    seed: int = 42,
) -> tuple[list[str], list[str]]:
    """Deterministically split unique dev score_ids into (train_ids, val_ids)."""
    unique = sorted({str(s) for s in score_ids if str(s)})
    if val_scores <= 0 or val_scores >= len(unique):
        raise ValueError(
            f"val_scores ({val_scores}) must be strictly between 0 and unique score count ({len(unique)})."
        )
    shuffled = list(unique)
    rng = random.Random(int(seed))
    rng.shuffle(shuffled)
    val_ids = sorted(shuffled[:val_scores])
    train_ids = sorted(shuffled[val_scores:])
    return train_ids, val_ids


def build_tromr_canvas_array(
    gray: Any,
    *,
    margin_top: int = 0,
    margin_bottom: int = 0,
) -> Any:
    """Fit a grayscale staff crop onto homr's 1280x256 canvas and normalize like Staff2Score.

    Returns a float32 numpy array of shape (1, 256, 1280).
    """
    import cv2
    import numpy as np

    arr = np.asarray(gray)
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY) if arr.shape[2] == 3 else arr[:, :, 0]
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError("Expected non empty 2D grayscale image for TrOMR canvas.")
    arr = arr.astype(np.uint8)

    mt = max(0, int(margin_top))
    mb = max(0, int(margin_bottom))
    avail_h = max(16, TROMR_CANVAS_HEIGHT - mt - mb)
    h, w = arr.shape[:2]
    target_ratio = float(avail_h) / float(TROMR_CANVAS_WIDTH)
    if (float(h) / float(w)) > target_ratio:
        new_h = avail_h
        new_w = max(1, int(float(w) / float(h) * avail_h))
    else:
        new_w = TROMR_CANVAS_WIDTH
        new_h = max(1, int(float(h) / float(w) * TROMR_CANVAS_WIDTH))

    interp = cv2.INTER_AREA if (new_w < w or new_h < h) else cv2.INTER_LINEAR
    resized = cv2.resize(arr, (new_w, new_h), interpolation=interp)

    canvas = np.full((TROMR_CANVAS_HEIGHT, TROMR_CANVAS_WIDTH), 255, dtype=np.uint8)
    y_off = (avail_h - new_h) // 2 + mt
    canvas[y_off : y_off + new_h, 0:new_w] = resized

    norm = ((canvas.astype(np.float32) / 255.0) - TROMR_NORM_MEAN) / TROMR_NORM_STD
    return norm[np.newaxis, :, :].astype(np.float32)


def convert_musicxml_to_tromr_symbols(
    xml_str: str,
    *,
    max_seq_len: int = TROMR_MAX_SEQ_LEN,
) -> tuple[list[Any] | None, str | None]:
    """Convert a MusicXML string into validated homr EncodedSymbol tokens.

    Requires upstream liebharc/homr `training` modules on sys.path. Returns (symbols, None)
    on success or (None, skip_reason) when the MusicXML uses unsupported constructs such as
    compound 2:3 duplets, malformed backups, or sequence length overflow.
    """
    from homr.transformer.vocabulary import Vocabulary
    from training.omr_datasets.music_xml_parser import (
        check_token_lines,
        music_xml_string_to_tokens,
        normalize_barlines_and_repeats,
        read_tokens,
        token_lines_to_str,
    )

    try:
        from training.validate_music_xml_conversion import close_octave_shifts
    except ImportError:
        close_octave_shifts = None

    try:
        token_lines = music_xml_string_to_tokens(xml_str)
    except Exception as exc:
        return None, f"parse_error:{type(exc).__name__}:{exc}"

    if not token_lines:
        return None, "empty_tokens"

    try:
        if close_octave_shifts is not None:
            token_lines = close_octave_shifts(token_lines)
        token_lines = normalize_barlines_and_repeats(token_lines)
        token_lines = normalize_olimpic_articulation_tokens(token_lines)
        canonical_text = token_lines_to_str(token_lines)
        canonical_lines = read_tokens(canonical_text)
        check_token_lines(canonical_lines, Vocabulary())
    except Exception as exc:
        return None, f"vocab_or_canon_error:{type(exc).__name__}:{exc}"

    flat_symbols = [sym for line in canonical_lines for sym in line]
    if not flat_symbols:
        return None, "empty_flat_symbols"
    if len(flat_symbols) > (max_seq_len - 2):
        return None, f"seq_too_long:{len(flat_symbols)}"
    return flat_symbols, None


def ensure_upstream_homr(homr_dir: Path) -> Path:
    """Clone liebharc/homr if missing and put it on sys.path."""
    if not (homr_dir / "training").is_dir():
        homr_dir.parent.mkdir(parents=True, exist_ok=True)
        log(f"Cloning {UPSTREAM_HOMR_REPO} into {homr_dir}...")
        subprocess.run(
            ["git", "clone", "--depth", "1", UPSTREAM_HOMR_REPO, str(homr_dir)],
            check=True,
        )
    homr_str = str(homr_dir.resolve())
    if homr_str not in sys.path:
        sys.path.insert(0, homr_str)
    return homr_dir


def download_pretrained_tromr_checkpoint(cache_dir: Path) -> Path:
    """Download and unzip upstream pytorch_model_617 checkpoint if not cached."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    pth_path = cache_dir / f"{CHECKPOINT_NAME}.pth"
    if pth_path.is_file() and pth_path.stat().st_size > 1_000_000:
        return pth_path

    zip_path = cache_dir / f"{CHECKPOINT_NAME}.zip"
    if not zip_path.is_file():
        log(f"Downloading {CHECKPOINT_ZIP_URL}...")
        urllib.request.urlretrieve(CHECKPOINT_ZIP_URL, zip_path)

    log(f"Extracting {zip_path.name}...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            if member.endswith(".pth"):
                with zf.open(member) as src, open(pth_path, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                break
    if not pth_path.is_file():
        raise FileNotFoundError(f"No .pth checkpoint found inside {zip_path}")
    return pth_path


def _serialize_symbols(symbols: Sequence[Any]) -> list[dict[str, str]]:
    return [
        {
            "rhythm": str(s.rhythm),
            "pitch": str(s.pitch),
            "lift": str(s.lift),
            "articulation": str(s.articulation),
            "slur": str(s.slur),
            "position": str(s.position),
        }
        for s in symbols
    ]


def apply_vintage_scan_degradation(gray: Any, rng: random.Random) -> Any:
    """Apply gentle 19th century scan degradation to synthetic OLiMPiC staff crops."""
    import cv2
    import numpy as np

    img = np.asarray(gray, dtype=np.float32)
    h, w = img.shape[:2]

    # Aged paper tint and smooth horizontal illumination gradient.
    paper_base = rng.uniform(222.0, 248.0)
    grad_amp = rng.uniform(-16.0, 16.0)
    x_lin = np.linspace(-0.5, 0.5, w, dtype=np.float32)[None, :]
    bg_scale = np.clip((paper_base + grad_amp * x_lin) / 255.0, 0.72, 1.0)
    img = img * bg_scale

    # Mild Gaussian blur or ink thickening.
    if rng.random() < 0.55:
        sigma = rng.uniform(0.35, 0.95)
        img = cv2.GaussianBlur(img, (3, 3), sigmaX=sigma)
    if rng.random() < 0.35:
        kernel = np.ones((2, 2), dtype=np.uint8)
        img = cv2.erode(img.astype(np.uint8), kernel, iterations=1).astype(np.float32)

    # Fine grain paper speckle noise.
    noise_std = rng.uniform(2.0, 7.0)
    noise = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0.0, noise_std, size=(h, w)).astype(np.float32)
    img = np.clip(img + noise, 0.0, 255.0).astype(np.uint8)

    # Small rotation jitter within +-0.6 degrees.
    angle = rng.uniform(-0.6, 0.6)
    if abs(angle) > 0.08:
        mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, 1.0)
        img = cv2.warpAffine(img, mat, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    return img


def apply_light_real_scan_jitter(gray: Any, rng: random.Random) -> Any:
    """Apply subtle photometric contrast and brightness jitter to real IMSLP scans."""
    import numpy as np

    img = np.asarray(gray, dtype=np.float32)
    alpha = rng.uniform(0.92, 1.08)
    beta = rng.uniform(-8.0, 8.0)
    return np.clip(img * alpha + beta, 0.0, 255.0).astype(np.uint8)


def prepare_olimpic_dataset(
    output_dir: Path,
    homr_dir: Path,
    *,
    val_scores: int = 15,
    max_synth: int = 4000,
    seed: int = 42,
    smoke_test: bool = False,
) -> Path:
    """Build leak checked zzsi/olimpic dataset caches for real dev_train, real dev_val, and synthetic train."""
    from datasets import load_dataset

    ensure_upstream_homr(homr_dir)
    prep_dir = output_dir / "prepared_dataset"
    manifest_path = prep_dir / "dataset_manifest.json"
    if manifest_path.is_file():
        log(f"Reusing existing prepared dataset manifest: {manifest_path}")
        return manifest_path

    img_dir = prep_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    log("Loading zzsi/olimpic test split score_id set exclusively for leak guard verification...")
    test_ds = load_dataset("zzsi/olimpic", split="test")
    test_score_ids = {str(s) for s in test_ds["score_id"] if s}
    log(f"Locked {len(test_score_ids)} held out test score_ids (never read into training).")

    log("Loading zzsi/olimpic dev split (real IMSLP scans)...")
    dev_ds = load_dataset("zzsi/olimpic", split="dev")
    dev_scanned_indices = [
        i for i, src in enumerate(dev_ds["source"]) if "scanned" in str(src).lower()
    ]
    dev_scanned_score_ids = [str(dev_ds[i]["score_id"]) for i in dev_scanned_indices]
    eff_val_scores = min(val_scores, max(2, len(set(dev_scanned_score_ids)) // 5)) if smoke_test else val_scores
    dev_train_ids, dev_val_ids = partition_dev_score_ids(
        dev_scanned_score_ids,
        val_scores=eff_val_scores,
        seed=seed,
    )
    dev_train_set = set(dev_train_ids)
    dev_val_set = set(dev_val_ids)

    log("Loading zzsi/olimpic train split (synthetic systems)...")
    train_ds = load_dataset("zzsi/olimpic", split="train")
    train_score_ids = {str(s) for s in train_ds["score_id"] if s}

    # Enforce strict zero overlap across all three partitions before touching pixels.
    validate_disjoint_score_ids(dev_train_set | train_score_ids, dev_val_set, test_score_ids)
    log(
        f"Leak guard passed: dev_train={len(dev_train_set)} real scores, "
        f"dev_val={len(dev_val_set)} real scores, synth_pool={len(train_score_ids)} scores, "
        f"held_out_test={len(test_score_ids)} scores (0 overlaps)."
    )

    skip_counts: dict[str, int] = {}
    dev_train_records: list[dict[str, Any]] = []
    dev_val_records: list[dict[str, Any]] = []
    synth_records: list[dict[str, Any]] = []

    max_dev_train = 24 if smoke_test else 10**9
    max_dev_val = 12 if smoke_test else 10**9
    eff_max_synth = 24 if smoke_test else max_synth

    for idx in dev_scanned_indices:
        row = dev_ds[idx]
        sid = str(row["score_id"])
        is_val = sid in dev_val_set
        if is_val and len(dev_val_records) >= max_dev_val:
            continue
        if (not is_val) and len(dev_train_records) >= max_dev_train:
            continue
        if smoke_test and len(dev_train_records) >= max_dev_train and len(dev_val_records) >= max_dev_val:
            break

        xml_str = str(row.get("musicxml") or "")
        syms, err = convert_musicxml_to_tromr_symbols(xml_str)
        if syms is None:
            key = (err or "unknown").split(":")[0]
            skip_counts[key] = skip_counts.get(key, 0) + 1
            continue

        split_tag = "dev_val" if is_val else "dev_train"
        rec_id = f"{split_tag}_{idx:05d}"
        png_path = img_dir / f"{rec_id}.png"
        row["image"].convert("L").save(png_path)
        rec = {
            "id": rec_id,
            "score_id": sid,
            "page_system": str(row.get("page_system") or ""),
            "is_real": True,
            "image_path": str(png_path),
            "symbols": _serialize_symbols(syms),
            "musicxml": xml_str if is_val else "",
        }
        if is_val:
            dev_val_records.append(rec)
        else:
            dev_train_records.append(rec)

    rng = random.Random(seed)
    synth_indices = list(range(len(train_ds)))
    rng.shuffle(synth_indices)
    for idx in synth_indices:
        if len(synth_records) >= eff_max_synth:
            break
        row = train_ds[idx]
        xml_str = str(row.get("musicxml") or "")
        syms, err = convert_musicxml_to_tromr_symbols(xml_str)
        if syms is None:
            key = (err or "unknown").split(":")[0]
            skip_counts[key] = skip_counts.get(key, 0) + 1
            continue
        rec_id = f"synth_{idx:05d}"
        png_path = img_dir / f"{rec_id}.png"
        row["image"].convert("L").save(png_path)
        synth_records.append({
            "id": rec_id,
            "score_id": str(row["score_id"]),
            "page_system": str(row.get("page_system") or ""),
            "is_real": False,
            "image_path": str(png_path),
            "symbols": _serialize_symbols(syms),
        })

    def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")

    _write_jsonl(prep_dir / "dev_train.jsonl", dev_train_records)
    _write_jsonl(prep_dir / "dev_val.jsonl", dev_val_records)
    _write_jsonl(prep_dir / "synth_train.jsonl", synth_records)

    manifest = {
        "seed": seed,
        "smoke_test": smoke_test,
        "dev_train_score_ids": dev_train_ids,
        "dev_val_score_ids": dev_val_ids,
        "held_out_test_score_count": len(test_score_ids),
        "counts": {
            "dev_train_real": len(dev_train_records),
            "dev_val_real": len(dev_val_records),
            "synth_train": len(synth_records),
            "skipped": skip_counts,
        },
        "files": {
            "dev_train": str(prep_dir / "dev_train.jsonl"),
            "dev_val": str(prep_dir / "dev_val.jsonl"),
            "synth_train": str(prep_dir / "synth_train.jsonl"),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    log(f"Prepared dataset saved to {manifest_path}: {manifest['counts']}")
    return manifest_path


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _encode_symbol_record(rec: dict[str, Any], cfg: Any) -> dict[str, list[int]]:
    bos = int(cfg.bos_token)
    eos = int(cfg.eos_token)
    nonote = int(cfg.nonote_token)

    r_ids = [bos]
    p_ids = [nonote]
    l_ids = [nonote]
    pos_ids = [nonote]
    a_ids = [nonote]
    s_ids = [nonote]

    for sym in rec["symbols"]:
        r_ids.append(cfg.rhythm_vocab[sym["rhythm"]])
        p_ids.append(cfg.pitch_vocab[sym["pitch"]])
        l_ids.append(cfg.lift_vocab[sym["lift"]])
        pos_ids.append(cfg.position_vocab[sym["position"]])
        a_ids.append(cfg.articulation_vocab[sym["articulation"]])
        s_ids.append(cfg.slur_vocab[sym["slur"]])

    r_ids.append(eos)
    p_ids.append(nonote)
    l_ids.append(nonote)
    pos_ids.append(nonote)
    a_ids.append(nonote)
    s_ids.append(nonote)

    return {
        "rhythms": r_ids,
        "pitchs": p_ids,
        "lifts": l_ids,
        "positions": pos_ids,
        "articulations": a_ids,
        "slurs": s_ids,
    }


def _make_collate_trimmed(pad_token: int) -> Any:
    import torch

    def collate_trimmed(batch: list[dict[str, Any]]) -> dict[str, Any]:
        imgs = torch.stack([item["image"] for item in batch], dim=0)
        max_len = max(len(item["rhythms"]) for item in batch)
        # Pad sequence length up to nearest multiple of 64 (halving attention VRAM vs 608).
        padded_len = min(TROMR_MAX_SEQ_LEN, ((max_len + 63) // 64) * 64)
        bsz = len(batch)
        out: dict[str, Any] = {"image": imgs}
        for key in ("rhythms", "pitchs", "lifts", "positions", "articulations", "slurs"):
            t = torch.full((bsz, padded_len), pad_token, dtype=torch.long)
            for i, item in enumerate(batch):
                seq = item[key][:padded_len]
                t[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            out[key] = t
        mask = out["rhythms"] != pad_token
        out["mask"] = mask
        return out

    return collate_trimmed


def _select_batch_and_accum(device: Any) -> tuple[int, int, bool]:
    import torch

    if device.type != "cuda":
        return 2, 1, False
    props = torch.cuda.get_device_properties(device)
    vram_gb = float(props.total_memory) / (1024.0**3)
    use_bf16 = bool(torch.cuda.is_bf16_supported())
    if vram_gb >= 35.0:
        return 16, 1, use_bf16
    if vram_gb >= 20.0:
        return 8, 2, use_bf16
    return 4, 4, use_bf16


_TROMR_LOGIT_HEAD_ORDER = ("rhythm", "pitch", "lift", "position", "articulation", "slur")


def _split_backbone_and_other_params(model: Any) -> tuple[list[Any], list[Any]]:
    """Split TrOMR parameters into ConvNeXt backbone (`encoder.model.*`) and remaining modules."""
    backbone_params: list[Any] = []
    other_params: list[Any] = []
    for name, param in model.named_parameters():
        if name.startswith("encoder.model.") or "backbone" in name or "convnext" in name:
            backbone_params.append(param)
        else:
            other_params.append(param)
    return backbone_params, other_params


def _evaluate_teacher_forced(model: Any, loader: Any, device: Any, amp_dtype: Any) -> dict[str, float]:
    import torch

    model.eval()
    totals: dict[str, int] = {k: 0 for k in _TROMR_LOGIT_HEAD_ORDER}
    correct: dict[str, int] = {k: 0 for k in totals}
    total_loss = 0.0
    steps = 0

    with torch.no_grad():
        for batch in loader:
            imgs = batch["image"].to(device, non_blocking=True)
            rhythms = batch["rhythms"].to(device, non_blocking=True)
            pitchs = batch["pitchs"].to(device, non_blocking=True)
            lifts = batch["lifts"].to(device, non_blocking=True)
            positions = batch["positions"].to(device, non_blocking=True)
            articulations = batch["articulations"].to(device, non_blocking=True)
            slurs = batch["slurs"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                out = model(
                    imgs,
                    rhythms=rhythms,
                    pitchs=pitchs,
                    lifts=lifts,
                    articulations=articulations,
                    slurs=slurs,
                    positions=positions,
                    mask=mask,
                    sampling_prob=1.0,
                )
            loss = out["loss"] if isinstance(out, dict) else out[0]
            logits = out.get("logits") if isinstance(out, dict) else None
            total_loss += float(loss.item())
            steps += 1

            target_mask = mask[:, 1:]
            targets = {
                "rhythm": rhythms[:, 1:],
                "pitch": pitchs[:, 1:],
                "lift": lifts[:, 1:],
                "position": positions[:, 1:],
                "articulation": articulations[:, 1:],
                "slur": slurs[:, 1:],
            }
            if isinstance(logits, (tuple, list)) and len(logits) >= len(_TROMR_LOGIT_HEAD_ORDER):
                logits_by_head = dict(zip(_TROMR_LOGIT_HEAD_ORDER, logits))
            elif isinstance(logits, dict):
                logits_by_head = logits
            else:
                logits_by_head = {}

            for head, tgt in targets.items():
                head_logits = logits_by_head.get(head)
                if head_logits is None:
                    continue
                pred = head_logits.argmax(dim=-1)
                t_len = min(int(pred.shape[1]), int(tgt.shape[1]), int(target_mask.shape[1]))
                valid = target_mask[:, :t_len]
                correct[head] += int(((pred[:, :t_len] == tgt[:, :t_len]) & valid).sum().item())
                totals[head] += int(valid.sum().item())

    metrics: dict[str, float] = {
        "eval_loss": round(total_loss / max(1, steps), 5),
    }
    acc_vals: list[float] = []
    for head in totals:
        acc = float(correct[head]) / float(totals[head]) if totals[head] > 0 else 0.0
        metrics[f"eval_{head}_accuracy"] = round(acc, 5)
        if totals[head] > 0:
            acc_vals.append(acc)
    metrics["eval_accuracy"] = round(sum(acc_vals) / len(acc_vals), 5) if acc_vals else 0.0
    return metrics


def _evaluate_greedy_f1_subset(
    model: Any,
    val_rows: list[dict[str, Any]],
    cfg: Any,
    device: Any,
    *,
    max_systems: int = 30,
) -> dict[str, float]:
    """Run greedy autoregressive decoding on a fixed dev_val subset and score Note/Pitch/Acc/Rhythm F1."""
    import tempfile
    import xml.etree.ElementTree as ET

    import cv2
    import torch
    from homr.music_xml_generator import XmlGeneratorArguments, generate_xml
    from homr.transformer.vocabulary import EncodedSymbol

    try:
        from sheet2midi.ingest.musicxml import load_musicxml
        from sheet2midi.ingest.musicxml_sanitize import postprocess_homr_musicxml
        from sheet2midi.verify.omr_metrics import evaluate_score_against_ground_truth
    except ImportError:
        return {}

    inv_r = {v: k for k, v in cfg.rhythm_vocab.items()}
    inv_p = {v: k for k, v in cfg.pitch_vocab.items()}
    inv_l = {v: k for k, v in cfg.lift_vocab.items()}
    inv_pos = {v: k for k, v in cfg.position_vocab.items()}
    inv_a = {v: k for k, v in cfg.articulation_vocab.items()}
    inv_s = {v: k for k, v in cfg.slur_vocab.items()}

    subset = [r for r in val_rows if r.get("musicxml")][:max_systems]
    if not subset:
        return {}

    model.eval()
    note_f1s: list[float] = []
    pitch_f1s: list[float] = []
    acc_f1s: list[float] = []
    rhy_f1s: list[float] = []

    with torch.no_grad(), tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        for idx, rec in enumerate(subset):
            gray = cv2.imread(rec["image_path"], cv2.IMREAD_GRAYSCALE)
            if gray is None:
                continue
            arr = build_tromr_canvas_array(gray)
            x = torch.from_numpy(arr).unsqueeze(0).to(device)
            try:
                gen = model.generate(x)
            except Exception:
                continue

            if not gen:
                continue
            if isinstance(gen, list) and hasattr(gen[0], "rhythm"):
                syms = list(gen)
            elif isinstance(gen, (tuple, list)) and len(gen) >= 6:
                r_seq, p_seq, l_seq, pos_seq, a_seq, s_seq = [g[0].detach().cpu().tolist() for g in gen[:6]]
                syms = []
                for r_id, p_id, l_id, pos_id, a_id, s_id in zip(r_seq, p_seq, l_seq, pos_seq, a_seq, s_seq):
                    if r_id == cfg.eos_token:
                        break
                    if r_id in (cfg.pad_token, cfg.bos_token):
                        continue
                    syms.append(
                        EncodedSymbol(
                            rhythm=inv_r.get(r_id, "."),
                            pitch=inv_p.get(p_id, "."),
                            lift=inv_l.get(l_id, "."),
                            articulation=inv_a.get(a_id, "."),
                            slur=inv_s.get(s_id, "."),
                            position=inv_pos.get(pos_id, "."),
                        )
                    )
            else:
                continue
            if not syms:
                continue
            try:
                xml_el = generate_xml(XmlGeneratorArguments(), [syms], "", None)
                pred_xml = postprocess_homr_musicxml(ET.tostring(xml_el, encoding="unicode", xml_declaration=True))
                pred_p = td_path / f"pred_{idx}.musicxml"
                gt_p = td_path / f"gt_{idx}.musicxml"
                pred_p.write_text(pred_xml, encoding="utf-8")
                gt_p.write_text(rec["musicxml"], encoding="utf-8")
                m = evaluate_score_against_ground_truth(load_musicxml(pred_p), load_musicxml(gt_p))
                note_f1s.append(float(m["note_f1"]))
                pitch_f1s.append(float(m["pitch_f1"]))
                rhy_f1s.append(float(m["rhythm_f1"]))
                if m.get("accidental_f1") is not None:
                    acc_f1s.append(float(m["accidental_f1"]))
            except Exception:
                continue

    if not note_f1s:
        return {}
    return {
        "greedy_eval_systems": float(len(note_f1s)),
        "greedy_note_f1": round(sum(note_f1s) / len(note_f1s), 4),
        "greedy_pitch_f1": round(sum(pitch_f1s) / len(pitch_f1s), 4),
        "greedy_accidental_f1": round(sum(acc_f1s) / len(acc_f1s), 4) if acc_f1s else 0.0,
        "greedy_rhythm_f1": round(sum(rhy_f1s) / len(rhy_f1s), 4),
    }


def _sync_to_drive(src: Path, drive_dir: Path | None) -> None:
    if drive_dir is None or not src.exists():
        return
    drive_dir.mkdir(parents=True, exist_ok=True)
    dest = drive_dir / src.name
    if src.is_dir():
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(src, dest)
    else:
        shutil.copy2(src, dest)


def train_tromr(
    manifest_path: Path,
    output_dir: Path,
    homr_dir: Path,
    *,
    drive_dir: Path | None = None,
    epochs: int = 12,
    warmup_epochs: int = 2,
    real_upsample: int = 5,
    seed: int = 42,
    resume: bool = False,
    smoke_test: bool = False,
) -> Path:
    """Run two stage discriminative LR fine tuning of TrOMR with EMA and early stopping."""
    import cv2
    import torch
    from torch.utils.data import DataLoader, Dataset

    ensure_upstream_homr(homr_dir)
    from homr.transformer.configs import Config
    from training.architecture.transformer.tromr_arch import TrOMR

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    dev_train_rows = _load_jsonl(Path(manifest["files"]["dev_train"]))
    dev_val_rows = _load_jsonl(Path(manifest["files"]["dev_val"]))
    synth_rows = _load_jsonl(Path(manifest["files"]["synth_train"]))

    cfg = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size, grad_accum, use_bf16 = _select_batch_and_accum(device)
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = (device.type == "cuda") and (not use_bf16)

    eff_epochs = 2 if smoke_test else int(epochs)
    eff_warmup = 1 if smoke_test else int(warmup_epochs)
    eff_upsample = 1 if smoke_test else max(1, int(real_upsample))
    train_pool = (dev_train_rows * eff_upsample) + synth_rows
    log(
        f"Training pool: {len(dev_train_rows)}x{eff_upsample} real + {len(synth_rows)} synth "
        f"= {len(train_pool)} samples/epoch; val={len(dev_val_rows)} real; "
        f"device={device}, batch={batch_size}x{grad_accum}, dtype={amp_dtype}"
    )

    class _OlimpicTromrDataset(Dataset):
        def __init__(self, rows: list[dict[str, Any]], *, augment: bool, base_seed: int) -> None:
            self.rows = rows
            self.augment = augment
            self.base_seed = base_seed
            self.encoded = [_encode_symbol_record(r, cfg) for r in rows]

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, index: int) -> dict[str, Any]:
            rec = self.rows[index]
            gray = cv2.imread(rec["image_path"], cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise FileNotFoundError(f"Missing prepared image: {rec['image_path']}")
            mt = 0
            mb = 0
            if self.augment:
                rng = random.Random(self.base_seed + index + int(time.time_ns() % 100_000))
                if rec.get("is_real"):
                    gray = apply_light_real_scan_jitter(gray, rng)
                    mt = rng.randint(0, 6)
                    mb = rng.randint(0, 6)
                else:
                    gray = apply_vintage_scan_degradation(gray, rng)
                    mt = rng.randint(0, 8)
                    mb = rng.randint(0, 8)
            arr = build_tromr_canvas_array(gray, margin_top=mt, margin_bottom=mb)
            item = dict(self.encoded[index])
            item["image"] = torch.from_numpy(arr)
            return item

    train_ds = _OlimpicTromrDataset(train_pool, augment=True, base_seed=seed)
    val_ds = _OlimpicTromrDataset(dev_val_rows, augment=False, base_seed=seed + 1000)

    collate_fn = _make_collate_trimmed(int(cfg.pad_token))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, collate_fn=collate_fn, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, collate_fn=collate_fn, pin_memory=(device.type == "cuda"))

    ckpt_cache = output_dir / "pretrained_cache"
    pretrained_pth = download_pretrained_tromr_checkpoint(ckpt_cache)
    model = TrOMR(cfg)
    raw_state = torch.load(pretrained_pth, map_location="cpu")
    state_dict = raw_state.get("state_dict", raw_state) if isinstance(raw_state, dict) else raw_state
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    log(f"Loaded pretrained checkpoint with strict=True: {pretrained_pth.name}")

    ema_state: dict[str, Any] = {k: v.detach().clone() for k, v in model.state_dict().items()}
    ema_decay = 0.999

    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt_path = ckpt_dir / "last_checkpoint.pt"
    best_ckpt_path = ckpt_dir / "best_checkpoint.pt"
    summary_path = output_dir / "training_summary.json"

    start_epoch = 1
    best_score = -1.0
    no_improve_epochs = 0
    saved_stage2_step: int | None = None
    history: list[dict[str, Any]] = []

    if resume and last_ckpt_path.is_file():
        saved = torch.load(last_ckpt_path, map_location=device)
        model.load_state_dict(saved["model_state_dict"], strict=True)
        ema_state = {k: v.to(device) for k, v in saved["ema_state_dict"].items()}
        start_epoch = int(saved["epoch"]) + 1
        best_score = float(saved.get("best_score", -1.0))
        no_improve_epochs = int(saved.get("no_improve_epochs", 0))
        if saved.get("stage2_step") is not None:
            saved_stage2_step = int(saved["stage2_step"])
        history = list(saved.get("history", []))
        log(f"Resumed from epoch {start_epoch - 1} (best_score={best_score:.5f}).")

    def _build_optimizer_for_stage(stage: int) -> Any:
        if stage == 1:
            if hasattr(model, "freeze_backbone"):
                model.freeze_backbone()
            trainable = [p for p in model.parameters() if p.requires_grad]
            return torch.optim.AdamW(trainable, lr=3e-5, weight_decay=0.05)
        if hasattr(model, "unfreeze_backbone"):
            model.unfreeze_backbone()
        for p in model.parameters():
            p.requires_grad = True
        backbone_params, other_params = _split_backbone_and_other_params(model)
        groups = []
        if backbone_params:
            groups.append({"params": backbone_params, "lr": 5e-6, "base_lr": 5e-6})
        if other_params:
            groups.append({"params": other_params, "lr": 1.5e-5, "base_lr": 1.5e-5})
        return torch.optim.AdamW(groups, weight_decay=0.05)

    scaler = torch.amp.GradScaler(device.type, enabled=use_scaler)
    cur_stage = 0
    optimizer: Any = None
    steps_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum))
    stage2_total_steps = max(1, (eff_epochs - eff_warmup) * steps_per_epoch)
    stage2_step = (
        saved_stage2_step
        if saved_stage2_step is not None
        else max(0, (start_epoch - 1 - eff_warmup) * steps_per_epoch)
    )

    for epoch in range(start_epoch, eff_epochs + 1):
        desired_stage = 1 if epoch <= eff_warmup else 2
        if desired_stage != cur_stage or optimizer is None:
            cur_stage = desired_stage
            optimizer = _build_optimizer_for_stage(cur_stage)
            log(f"Epoch {epoch}: entering Stage {cur_stage} optimizer schedule.")

        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        steps_seen = 0
        opt_steps = 0
        t0 = time.perf_counter()

        for step_idx, batch in enumerate(train_loader, start=1):
            imgs = batch["image"].to(device, non_blocking=True)
            rhythms = batch["rhythms"].to(device, non_blocking=True)
            pitchs = batch["pitchs"].to(device, non_blocking=True)
            lifts = batch["lifts"].to(device, non_blocking=True)
            positions = batch["positions"].to(device, non_blocking=True)
            articulations = batch["articulations"].to(device, non_blocking=True)
            slurs = batch["slurs"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                out = model(
                    imgs,
                    rhythms=rhythms,
                    pitchs=pitchs,
                    lifts=lifts,
                    articulations=articulations,
                    slurs=slurs,
                    positions=positions,
                    mask=mask,
                    sampling_prob=1.0,
                )
                loss = out["loss"] if isinstance(out, dict) else (out[0] if isinstance(out, tuple) else out)
                scaled_loss = loss / float(grad_accum)

            scaler.scale(scaled_loss).backward()
            running_loss += float(loss.item())
            steps_seen = step_idx

            if step_idx % grad_accum == 0 or step_idx == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                if cur_stage == 1:
                    warmup_steps = max(1, int(0.10 * eff_warmup * steps_per_epoch))
                    global_s1 = (epoch - 1) * steps_per_epoch + opt_steps + 1
                    lr_mult = min(1.0, float(global_s1) / float(warmup_steps))
                    for pg in optimizer.param_groups:
                        pg["lr"] = 3e-5 * lr_mult
                else:
                    stage2_step += 1
                    prog = min(1.0, float(stage2_step) / float(stage2_total_steps))
                    cos_mult = 0.5 * (1.0 + math.cos(math.pi * prog))
                    for pg in optimizer.param_groups:
                        base_lr = float(pg.get("base_lr", 1.5e-5))
                        pg["lr"] = 1e-6 + (base_lr - 1e-6) * cos_mult

                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                opt_steps += 1

                # Update EMA weights.
                with torch.no_grad():
                    for k, v in model.state_dict().items():
                        if v.is_floating_point():
                            ema_state[k].mul_(ema_decay).add_(v.detach(), alpha=(1.0 - ema_decay))
                        else:
                            ema_state[k].copy_(v.detach())

            if smoke_test and opt_steps >= 2:
                break

        # Evaluate EMA weights on validation set.
        live_backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(ema_state, strict=True)
        eval_metrics = _evaluate_teacher_forced(model, val_loader, device, amp_dtype)
        greedy_metrics = _evaluate_greedy_f1_subset(
            model,
            dev_val_rows,
            cfg,
            device,
            max_systems=(4 if smoke_test else 30),
        )
        model.load_state_dict(live_backup, strict=True)

        epoch_record = {
            "epoch": epoch,
            "stage": cur_stage,
            "train_loss": round(running_loss / max(1, steps_seen), 5),
            "elapsed_sec": round(time.perf_counter() - t0, 1),
            **eval_metrics,
            **greedy_metrics,
        }
        history.append(epoch_record)
        log(f"Epoch {epoch}/{eff_epochs}: {json.dumps(epoch_record)}")

        selection_metric = float(
            greedy_metrics.get("greedy_note_f1", eval_metrics.get("eval_accuracy", 0.0))
        )
        if selection_metric > best_score:
            best_score = selection_metric
            no_improve_epochs = 0
            torch.save(ema_state, best_ckpt_path)
            _sync_to_drive(best_ckpt_path, drive_dir)
            log(f"New best EMA checkpoint saved (score={best_score:.5f}).")
        else:
            no_improve_epochs += 1

        torch.save(
            {
                "epoch": epoch,
                "best_score": best_score,
                "no_improve_epochs": no_improve_epochs,
                "stage2_step": stage2_step,
                "model_state_dict": model.state_dict(),
                "ema_state_dict": ema_state,
                "history": history,
            },
            last_ckpt_path,
        )
        _sync_to_drive(last_ckpt_path, drive_dir)

        summary_payload = {
            "checkpoint_base": CHECKPOINT_NAME,
            "checkpoint_url": CHECKPOINT_ZIP_URL,
            "seed": seed,
            "epochs_completed": epoch,
            "best_selection_score": best_score,
            "best_checkpoint_pth": str(best_ckpt_path),
            "dataset_counts": manifest["counts"],
            "history": history,
        }
        summary_path.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
        _sync_to_drive(summary_path, drive_dir)

        if no_improve_epochs >= 3 and not smoke_test:
            log(f"Early stopping triggered after {no_improve_epochs} epochs without improvement.")
            break

    return best_ckpt_path


def verify_exported_tromr_onnx(export_dir: Path) -> dict[str, Any]:
    """Verify exported TrOMR ONNX tensor names and shapes via onnxruntime."""
    import onnxruntime as ort

    enc_path = export_dir / "encoder_tromr.onnx"
    dec_path = export_dir / "decoder_tromr.onnx"
    if not enc_path.is_file() or not dec_path.is_file():
        raise FileNotFoundError(f"Expected encoder_tromr.onnx and decoder_tromr.onnx inside {export_dir}")

    enc_sess = ort.InferenceSession(str(enc_path), providers=["CPUExecutionProvider"])
    dec_sess = ort.InferenceSession(str(dec_path), providers=["CPUExecutionProvider"])

    enc_in = [i.name for i in enc_sess.get_inputs()]
    enc_out = [o.name for o in enc_sess.get_outputs()]
    dec_in = [i.name for i in dec_sess.get_inputs()]
    dec_out = [o.name for o in dec_sess.get_outputs()]

    if enc_in != ["input"] or enc_out != ["output"]:
        raise ValueError(f"Encoder ONNX signature mismatch: inputs={enc_in}, outputs={enc_out}")
    if tuple(dec_in) != EXPECTED_DECODER_INPUTS:
        raise ValueError(f"Decoder ONNX input mismatch: got {len(dec_in)} inputs ({dec_in[:8]}...)")
    if tuple(dec_out) != EXPECTED_DECODER_OUTPUTS:
        raise ValueError(f"Decoder ONNX output mismatch: got {len(dec_out)} outputs ({dec_out[:8]}...)")

    report = {
        "encoder_path": str(enc_path),
        "decoder_path": str(dec_path),
        "encoder_fp16_present": (export_dir / "encoder_tromr_fp16.onnx").is_file(),
        "decoder_fp16_present": (export_dir / "decoder_tromr_fp16.onnx").is_file(),
        "encoder_inputs": [{"name": i.name, "shape": i.shape, "type": i.type} for i in enc_sess.get_inputs()],
        "encoder_outputs": [{"name": o.name, "shape": o.shape, "type": o.type} for o in enc_sess.get_outputs()],
        "decoder_input_count": len(dec_in),
        "decoder_output_count": len(dec_out),
        "verified": True,
    }
    log(f"ONNX contract verified cleanly: {export_dir}")
    return report


def export_tromr_onnx(
    checkpoint_pth: Path,
    output_dir: Path,
    homr_dir: Path,
    *,
    drive_dir: Path | None = None,
) -> Path:
    """Export fine tuned TrOMR checkpoint to fp32 and fp16 ONNX files matching homr's runtime contract."""
    import torch

    ensure_upstream_homr(homr_dir)
    export_dir = output_dir / "onnx_export"
    work_dir = export_dir / "_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    from homr.transformer.configs import Config
    from training.onnx.convert import DecoderWrapper, get_encoder, get_score_wrapper, init_cache
    from training.onnx.fuse import fuse_decoder
    from training.onnx.quantization import quantization_fp16
    from training.onnx.simplify import main as simplify_onnx_model
    from training.onnx.split_weights import remove_score_decoder_weights

    cfg = Config()
    raw_ckpt = torch.load(checkpoint_pth, map_location="cpu")
    raw_state = raw_ckpt.get("state_dict", raw_ckpt) if isinstance(raw_ckpt, dict) else raw_ckpt
    if isinstance(raw_state, dict) and "ema_state_dict" in raw_state:
        raw_state = raw_state["ema_state_dict"]

    encoder_state: dict[str, Any] = {}
    decoder_raw_state: dict[str, Any] = {}
    for key, value in raw_state.items():
        clean_key = key[len("module.") :] if key.startswith("module.") else key
        if clean_key.startswith("encoder."):
            encoder_state[clean_key[len("encoder.") :]] = value
        elif clean_key.startswith("decoder."):
            decoder_raw_state[clean_key[len("decoder.") :]] = value
    if not encoder_state or not decoder_raw_state:
        raise ValueError(f"Checkpoint {checkpoint_pth} missing encoder. or decoder. weights.")
    decoder_state = remove_score_decoder_weights(decoder_raw_state)

    # Export encoder (opset 17, input [1, 1, 256, 1280] float32, output [1, 1280, 512] float32).
    enc_raw = work_dir / "encoder_raw.onnx"
    enc_model = get_encoder(cfg)
    enc_model.load_state_dict(encoder_state, strict=True)
    enc_model.eval()
    enc_dummy = torch.randn(1, 1, cfg.max_height, cfg.max_width).float()
    torch.onnx.export(
        enc_model,
        enc_dummy,  # type: ignore[arg-type]
        str(enc_raw),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
    )

    # Export decoder (opset 18, dynamo=False, attn_flash=False, 32 KV cache tensors).
    dec_raw = work_dir / "decoder_raw.onnx"
    dec_model = get_score_wrapper(cfg, attn_flash=False)
    dec_model.load_state_dict(decoder_state, strict=True)
    dec_model.eval()
    wrapped_dec = DecoderWrapper(dec_model)
    wrapped_dec.eval()

    kv_cache, kv_input_names, kv_output_names, dynamic_axes, cache_length = init_cache(
        0, torch.device("cpu")
    )
    rhythms = torch.randint(0, cfg.num_rhythm_tokens, (1, 1)).long()
    pitchs = torch.randint(0, cfg.num_pitch_tokens, (1, 1)).long()
    lifts = torch.randint(0, cfg.num_lift_tokens, (1, 1)).long()
    articulations = torch.randint(0, cfg.num_articulation_tokens, (1, 1)).long()
    slurs = torch.randint(0, cfg.num_slur_tokens, (1, 1)).long()
    cache_len = torch.tensor([cache_length]).long()
    context = torch.randn((1, 1280, cfg.encoder_dim)).float()
    dynamic_axes["context"] = {1: "cache_exists"}

    torch.onnx.export(
        wrapped_dec,
        (rhythms, pitchs, lifts, articulations, slurs, context, cache_len, *kv_cache),
        str(dec_raw),
        input_names=[
            "rhythms",
            "pitchs",
            "lifts",
            "articulations",
            "slurs",
            "context",
            "cache_len",
            *kv_input_names,
        ],
        output_names=[
            "out_rhythms",
            "out_pitchs",
            "out_lifts",
            "out_positions",
            "out_articulations",
            "out_slurs",
            "attention",
            *kv_output_names,
        ],
        dynamic_axes=dynamic_axes,
        opset_version=18,
        do_constant_folding=True,
        export_params=True,
        dynamo=False,
    )

    enc_simp = export_dir / "encoder_tromr.onnx"
    dec_simp = work_dir / "decoder_simp.onnx"
    dec_fused = export_dir / "decoder_tromr.onnx"
    simplify_onnx_model(str(enc_raw), str(enc_simp))
    simplify_onnx_model(str(dec_raw), str(dec_simp))
    fuse_decoder(str(dec_simp), str(dec_fused))

    enc_fp16 = export_dir / "encoder_tromr_fp16.onnx"
    dec_fp16_raw = work_dir / "decoder_fp16_raw.onnx"
    dec_fp16 = export_dir / "decoder_tromr_fp16.onnx"
    try:
        quantization_fp16(str(enc_simp), str(enc_fp16))
        quantization_fp16(str(dec_simp), str(dec_fp16_raw))
        fuse_decoder(str(dec_fp16_raw), str(dec_fp16))
    except Exception as exc:
        log(f"Optional fp16 export skipped due to environment error: {exc}")

    onnx_report = verify_exported_tromr_onnx(export_dir)
    summary_path = output_dir / "training_summary.json"
    summary: dict[str, Any] = {}
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["onnx_export"] = onnx_report
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    _sync_to_drive(export_dir, drive_dir)
    _sync_to_drive(summary_path, drive_dir)
    return export_dir


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fine tune homr TrOMR (pytorch_model_617) on real IMSLP scans from zzsi/olimpic."
    )
    parser.add_argument("--prepare-only", action="store_true", help="Prepare and validate dataset splits only.")
    parser.add_argument("--train", action="store_true", help="Run two stage discriminative LR fine tuning.")
    parser.add_argument("--export-onnx", action="store_true", help="Export best checkpoint to fp32 and fp16 ONNX.")
    parser.add_argument("--smoke-test", action="store_true", help="Run tiny end to end smoke test on a few samples.")
    parser.add_argument("--output-dir", type=Path, default=Path("/content/tromr_imslp_v1"), help="Working output directory.")
    parser.add_argument("--drive-dir", type=Path, default=None, help="Optional Google Drive sync directory.")
    parser.add_argument("--homr-dir", type=Path, default=Path("/content/homr"), help="Upstream liebharc/homr clone path.")
    parser.add_argument("--epochs", type=int, default=12, help="Total training epochs (default 12).")
    parser.add_argument("--warmup-epochs", type=int, default=2, help="Stage 1 frozen backbone epochs (default 2).")
    parser.add_argument("--real-upsample", type=int, default=5, help="Upsample factor for real dev_train scans (default 5).")
    parser.add_argument("--max-synth", type=int, default=4000, help="Max synthetic train systems (default 4000).")
    parser.add_argument("--val-scores", type=int, default=15, help="Number of dev scores reserved for validation (default 15).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default 42).")
    parser.add_argument("--resume", action="store_true", help="Resume training from last_checkpoint.pt if present.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    run_prepare = args.prepare_only or args.train or args.smoke_test or (not args.export_onnx)
    run_train = args.train or args.smoke_test
    run_export = args.export_onnx

    manifest_path = args.output_dir / "prepared_dataset" / "dataset_manifest.json"
    if run_prepare:
        manifest_path = prepare_olimpic_dataset(
            args.output_dir,
            args.homr_dir,
            val_scores=args.val_scores,
            max_synth=args.max_synth,
            seed=args.seed,
            smoke_test=args.smoke_test,
        )
        if args.prepare_only and not (run_train or run_export):
            return 0

    best_ckpt = args.output_dir / "checkpoints" / "best_checkpoint.pt"
    if run_train:
        best_ckpt = train_tromr(
            manifest_path,
            args.output_dir,
            args.homr_dir,
            drive_dir=args.drive_dir,
            epochs=args.epochs,
            warmup_epochs=args.warmup_epochs,
            real_upsample=args.real_upsample,
            seed=args.seed,
            resume=args.resume,
            smoke_test=args.smoke_test,
        )

    if run_export:
        if not best_ckpt.is_file():
            raise FileNotFoundError(f"Cannot export ONNX: missing checkpoint {best_ckpt}")
        export_tromr_onnx(best_ckpt, args.output_dir, args.homr_dir, drive_dir=args.drive_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
