"""Colab GPU experiment:
Part A: Test smt_vintage_v1 (grandstaff) out of the box on single staff systems
        (JAZZMUS_staffLevel test, PRAIG/SMB Monophonic test, and Brandt Op. 12 strips).
Part B: Fine tune smt_monophonic_vintage_v1 on clean public single staff datasets
        (JAZZMUS_staffLevel train + 70% piece-disjoint PRAIG/SMB Monophonic),
        then re-evaluate on the exact same held out test sets and Brandt Op. 12 strips.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import subprocess
import sys
import time
from collections import defaultdict

import torch


def log(msg: str) -> None:
    print(msg, flush=True)


KEY_NAME_RE = re.compile(r"^\*[A-Ga-g][-#]*:$")
BARNUM_RE = re.compile(r"^(=+)([^0-9]*)\d*(.*)$")
STRIP_CHARS_TRANS = str.maketrans("", "", "·()'\\/;~^")


def normalize_kern_token(tok: str, w2i: dict[str, int]) -> str | None:
    t = tok.translate(STRIP_CHARS_TRANS).strip()
    if not t or t == ".":
        return None
    if t.startswith("qq") or "qq" in t:
        t = t.replace("qq", "q")
    # smt-grandstaff uses trailing "[" for tie start rather than leading "["
    if t.startswith("[") and len(t) > 1:
        t = t[1:] + "["
    if t in w2i:
        return t
    # Try stripping trailing articulation/beam suffixes until matching w2i
    cand = t
    for _ in range(4):
        if not cand:
            break
        if cand in w2i:
            return cand
        if cand[-1] in ">LJKk[]_":
            cand = cand[:-1]
        else:
            break
    return None


def kern_to_ekern1_tokens(text: str, w2i: dict[str, int]) -> tuple[list[str], int, int]:
    """Normalize a single staff **kern transcription into smt-grandstaff **ekern_1.0 tokens."""
    out_lines: list[list[str]] = []
    kept = 0
    dropped = 0
    saw_header = False

    for raw_line in text.replace("\r\n", "\n").splitlines():
        spine0 = raw_line.split("\t")[0].strip()
        if not spine0:
            continue
        if spine0.startswith("!"):
            continue
        if spine0 == "*-":
            continue
        if spine0.startswith("**"):
            if not saw_header and "**ekern_1.0" in w2i:
                out_lines.append(["**ekern_1.0"])
                kept += 1
                saw_header = True
            continue
        if spine0.startswith("*"):
            if (
                spine0.startswith(("*I", "*Trd", "*MM", "*staff", "*X", "*oclef"))
                or KEY_NAME_RE.match(spine0)
                or spine0 in ("*", "*^", "*v")
            ):
                continue
            if spine0 in w2i:
                out_lines.append([spine0])
                kept += 1
            else:
                dropped += 1
            continue
        if spine0.startswith("="):
            m = re.match(r"^(=+|==)([|!:\-]*)", spine0)
            bar_tok = (m.group(1) + m.group(2)) if m else "="
            # Remove measure digits/labels if any slipped into group 2
            bar_tok = re.sub(r"\d+", "", bar_tok)
            if bar_tok not in w2i:
                bar_tok = "=" if "=" in w2i else bar_tok
            if bar_tok in w2i:
                out_lines.append([bar_tok])
                kept += 1
            else:
                dropped += 1
            continue

        # Data line (note(s) / rest)
        line_toks: list[str] = []
        for piece in spine0.split(" "):
            piece = piece.strip()
            if not piece:
                continue
            norm = normalize_kern_token(piece, w2i)
            if norm is not None:
                line_toks.append(norm)
                kept += 1
            else:
                dropped += 1
        if line_toks:
            out_lines.append(line_toks)

    if not saw_header and "**ekern_1.0" in w2i:
        out_lines.insert(0, ["**ekern_1.0"])

    flat: list[str] = []
    for i, ltoks in enumerate(out_lines):
        if i > 0:
            flat.append("<b>")
        for j, t in enumerate(ltoks):
            if j > 0:
                flat.append("<s>")
            flat.append(t)
    return flat, kept, dropped


def crop_bbox_safe(pil_img, bbox: dict):
    w, h = pil_img.size
    x = float(bbox.get("x", 0.0))
    y = float(bbox.get("y", 0.0))
    bw = float(bbox.get("width", 0.0))
    bh = float(bbox.get("height", 0.0))
    if max(abs(x), abs(y), abs(bw), abs(bh)) <= 1.05:
        x0 = int(round(x * w))
        y0 = int(round(y * h))
        x1 = int(round((x + bw) * w))
        y1 = int(round((y + bh) * h))
    elif max(abs(x + bw), abs(y + bh)) <= 105.0 and min(w, h) > 200:
        # Label Studio percentage coordinates (0..100), used by PRAIG/SMB
        x0 = int(round((x / 100.0) * w))
        y0 = int(round((y / 100.0) * h))
        x1 = int(round(((x + bw) / 100.0) * w))
        y1 = int(round(((y + bh) / 100.0) * h))
    else:
        x0 = int(round(x))
        y0 = int(round(y))
        x1 = int(round(x + bw))
        y1 = int(round(y + bh))
    pad_x = max(8, int(round((x1 - x0) * 0.01)))
    pad_y = max(8, int(round((y1 - y0) * 0.08)))
    x0 = max(0, x0 - pad_x)
    y0 = max(0, y0 - pad_y)
    x1 = min(w, x1 + pad_x)
    y1 = min(h, y1 + pad_y)
    if x1 - x0 < 120 or y1 - y0 < 40:
        return None
    return pil_img.crop((x0, y0, x1, y1)).convert("L")


def main() -> None:
    log(f"PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        log(f"GPU: {torch.cuda.get_device_name(0)} | cap={torch.cuda.get_device_capability(0)}")

    smt_dir = "/content/SMT"
    if not os.path.exists(smt_dir):
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/antoniorv6/SMT.git", smt_dir],
            check=True,
        )
    if smt_dir not in sys.path:
        sys.path.insert(0, smt_dir)

    subprocess.run(
        [
            sys.executable, "-m", "pip", "install", "-q",
            "transformers>=4.49.0,<5.0.0", "datasets", "huggingface_hub",
            "loguru", "opencv-python-headless", "editdistance", "pillow",
        ],
        check=True,
    )
    log("Dependencies ready.")

    import cv2
    import editdistance
    import numpy as np
    from datasets import load_dataset
    from PIL import Image
    from transformers import PretrainedConfig
    from smt_model.configuration_smt import SMTConfig

    _orig_smt_cfg_init = SMTConfig.__init__

    def _patched_smt_cfg_init(self, *args, **kwargs):
        PretrainedConfig.__init__(self)
        _orig_smt_cfg_init(self, *args, **kwargs)
        self.is_encoder_decoder = False
        self.tie_word_embeddings = False

    SMTConfig.__init__ = _patched_smt_cfg_init
    from smt_model import SMTModelForCausalLM

    SEED = 42
    EPOCHS = 3
    LR = 5e-5
    WEIGHT_DECAY = 1e-2
    GRAD_ACCUM_STEPS = 8
    WARMUP_RATIO = 0.08
    MAX_JAZZ_TRAIN = 1000
    MAX_JAZZ_EVAL = 40
    MAX_SMB_EVAL = 40
    SMB_UPSAMPLE = 2

    START_MODEL = "/content/smt_vintage_v1" if os.path.exists("/content/smt_vintage_v1/model.safetensors") else "PRAIG/smt-grandstaff"
    SAVE_DIR = "/content/smt_monophonic_vintage_v1"
    os.makedirs(SAVE_DIR, exist_ok=True)
    BRANDT_DIR = "/content/brandt_strips"

    random.seed(SEED)
    torch.manual_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Loading starting model from {START_MODEL}...")
    model = SMTModelForCausalLM.from_pretrained(START_MODEL).to(device)

    w2i = dict(model.config.w2i)
    i2w_int = {int(k): v for k, v in dict(model.config.i2w).items()}
    first_i2w_key = next(iter(model.i2w.keys()))
    PREDICT_CONVERT_TO_STR = isinstance(first_i2w_key, str)

    BOS_ID = int(w2i.get("<bos>", 1))
    EOS_ID = int(w2i.get("<eos>", 2))
    MAX_H = int(model.config.maxh)
    MAX_W = int(model.config.maxw)
    MAX_LEN = int(model.config.maxlen)

    def encode_sample(kern_text: str) -> tuple[list[int], list[str], int, int]:
        toks, kept, dropped = kern_to_ekern1_tokens(kern_text, w2i)
        ids = [BOS_ID] + [int(w2i[t]) for t in toks if t in w2i] + [EOS_ID]
        if len(ids) > MAX_LEN:
            ids = ids[: MAX_LEN - 1] + [EOS_ID]
        return ids, toks, kept, dropped

    def detokenize_tokens(tokens: list[str]) -> str:
        toks = [t for t in tokens if t not in ("<bos>", "<eos>", "<pad>", "")]
        return "".join(toks).replace("<b>", "\n").replace("<s>", " ").replace("<t>", "\t")

    def apply_vintage_plate_augmentation(gray: np.ndarray) -> np.ndarray:
        img = gray.astype(np.float32)
        h, w = img.shape[:2]
        mode = random.random()
        if mode < 0.35:
            img = cv2.erode(img.astype(np.uint8), np.ones((2, 2), np.uint8), iterations=1).astype(np.float32)
        elif mode < 0.55:
            img = cv2.dilate(img.astype(np.uint8), np.ones((2, 2), np.uint8), iterations=1).astype(np.float32)
        if random.random() < 0.65:
            angle = random.uniform(-1.6, 1.6)
            mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
            img = cv2.warpAffine(img, mat, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=255.0)
        if random.random() < 0.70:
            gx = np.linspace(random.uniform(0.82, 1.0), random.uniform(0.82, 1.0), w, dtype=np.float32)
            gy = np.linspace(random.uniform(0.88, 1.0), random.uniform(0.88, 1.0), h, dtype=np.float32)
            img = img * np.outer(gy, gx)
        if random.random() < 0.75:
            img = img + np.random.normal(0.0, random.uniform(3.0, 10.0), size=img.shape).astype(np.float32)
        out = np.clip(img, 0, 255).astype(np.uint8)
        if random.random() < 0.50:
            ok, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), random.randint(45, 84)])
            if ok:
                dec = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
                if dec is not None:
                    out = dec
        return out

    def pil_to_smt_tensor(pil_img: Image.Image, augment: bool = False) -> torch.Tensor:
        gray = np.array(pil_img.convert("L"))
        if augment:
            gray = apply_vintage_plate_augmentation(gray)
        h, w = gray.shape[:2]
        scale = min(MAX_H / max(1, h), MAX_W / max(1, w), 1.0)
        new_w = max(16, int(round(w * scale)))
        new_h = max(16, int(round(h * scale)))
        if (new_w, new_h) != (w, h):
            gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA)
        pad_h = (16 - (new_h % 16)) % 16
        pad_w = (16 - (new_w % 16)) % 16
        if pad_h or pad_w:
            gray = cv2.copyMakeBorder(gray, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=255)
        return torch.from_numpy(gray).float().div(255.0).unsqueeze(0).unsqueeze(0)

    # ---- Load PRAIG/JAZZMUS_staffLevel ----
    log("Loading PRAIG/JAZZMUS_staffLevel train and test...")
    jazz_train_raw = load_dataset("PRAIG/JAZZMUS_staffLevel", split="train", streaming=True)
    jazz_train = []
    jk, jd = 0, 0
    for row in jazz_train_raw:
        img = row.get("image")
        txt = row.get("transcription") or ""
        if img is None or not txt:
            continue
        ids, _, k, d = encode_sample(txt)
        jk += k
        jd += d
        if len(ids) >= 5 and k >= 3:
            jazz_train.append({"image": img.convert("L"), "kern": txt, "source": "jazzmus"})
        if len(jazz_train) >= MAX_JAZZ_TRAIN:
            break

    jazz_test_raw = load_dataset("PRAIG/JAZZMUS_staffLevel", split="test", streaming=True)
    jazz_test = []
    for row in jazz_test_raw:
        img = row.get("image")
        txt = row.get("transcription") or ""
        if img is None or not txt:
            continue
        ids, _, k, _ = encode_sample(txt)
        if len(ids) >= 5 and k >= 3:
            jazz_test.append({"image": img.convert("L"), "kern": txt, "source": "jazzmus"})
        if len(jazz_test) >= MAX_JAZZ_EVAL:
            break

    jazz_cov = jk / max(1, jk + jd)
    log(f"JAZZMUS_staffLevel: train={len(jazz_train)}, test={len(jazz_test)}, vocab_cov={jazz_cov:.2%} ({jk}/{jk+jd})")

    # ---- Load PRAIG/SMB Monophonic crops (piece-disjoint 70/30 split) ----
    log("Streaming PRAIG/SMB Monophonic pages and cropping staff regions...")
    smb_raw = load_dataset("PRAIG/SMB", split="test", streaming=True)
    smb_by_piece: dict[str, list[dict]] = defaultdict(list)
    sk, sd = 0, 0
    smb_pages = 0
    for row in smb_raw:
        if str(row.get("page_texture") or "").strip().lower() != "monophonic":
            continue
        img = row.get("image")
        regions = row.get("regions") or []
        if img is None or not regions:
            continue
        smb_pages += 1
        piece_id = str(row.get("original_score") or row.get("id") or f"smb_{smb_pages}")
        # Check bbox format once for logging
        if smb_pages == 1 and regions:
            log(f"SMB sample bbox format: {regions[0].get('bbox')} on page size {img.size}")
        for reg in regions:
            kern_str = str(reg.get("kern") or "")
            bbox = reg.get("bbox")
            if not kern_str or not isinstance(bbox, dict):
                continue
            crop = crop_bbox_safe(img, bbox)
            if crop is None:
                continue
            if smb_pages == 1 and len(smb_by_piece[piece_id]) == 0:
                log(f"SMB first cropped staff size: {crop.size}")
            ids, _, k, d = encode_sample(kern_str)
            sk += k
            sd += d
            if len(ids) >= 5 and k >= 3:
                smb_by_piece[piece_id].append({"image": crop, "kern": kern_str, "source": "smb_mono", "piece_id": piece_id})

    piece_ids = sorted(smb_by_piece.keys())
    random.shuffle(piece_ids)
    split_idx = max(1, int(round(len(piece_ids) * 0.70)))
    smb_train_pieces = set(piece_ids[:split_idx])
    smb_train = [item for pid in piece_ids[:split_idx] for item in smb_by_piece[pid]]
    smb_test = [item for pid in piece_ids[split_idx:] for item in smb_by_piece[pid]]
    smb_cov = sk / max(1, sk + sd)
    log(
        f"SMB Monophonic: pages={smb_pages}, pieces={len(piece_ids)} "
        f"(train={len(smb_train_pieces)} pieces / {len(smb_train)} staves, "
        f"test={len(piece_ids)-len(smb_train_pieces)} pieces / {len(smb_test)} staves), "
        f"vocab_cov={smb_cov:.2%} ({sk}/{sk+sd})"
    )

    if len(smb_test) > MAX_SMB_EVAL:
        smb_test = smb_test[:MAX_SMB_EVAL]

    @torch.no_grad()
    def evaluate_set(eval_model, samples: list[dict], label: str) -> dict:
        eval_model.eval()
        cer_num, cer_den = 0, 0
        ser_num, ser_den = 0, 0
        losses = []
        tab_count = 0
        evaluated = 0
        for row in samples:
            ids, _, _, _ = encode_sample(row["kern"])
            if len(ids) < 3:
                continue
            x = pil_to_smt_tensor(row["image"], augment=False).to(device)
            dec_in = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
            labels = torch.tensor([ids[1:]], dtype=torch.long, device=device)
            out = eval_model(encoder_input=x, decoder_input=dec_in, labels=labels)
            if out.loss is not None and torch.isfinite(out.loss):
                losses.append(float(out.loss.item()))

            pred_tokens, _ = eval_model.predict(x, convert_to_str=PREDICT_CONVERT_TO_STR)
            pred_seq = [t for t in pred_tokens if t not in ("<bos>", "<eos>", "<pad>", "")]
            if "<t>" in pred_seq:
                tab_count += 1
            gt_seq = [i2w_int.get(int(tid), "") for tid in ids[1:-1]]
            pred_str = detokenize_tokens(pred_seq)
            gt_str = detokenize_tokens(gt_seq)

            cer_num += editdistance.eval(pred_str, gt_str)
            cer_den += max(1, len(gt_str))
            ser_num += editdistance.eval(pred_seq, gt_seq)
            ser_den += max(1, len(gt_seq))
            evaluated += 1

        res = {
            "label": label,
            "samples": evaluated,
            "val_loss": round(sum(losses) / max(1, len(losses)), 4),
            "cer_pct": round(100.0 * cer_num / max(1, cer_den), 2),
            "ser_pct": round(100.0 * ser_num / max(1, ser_den), 2),
            "tab_spine_hallucination_pct": round(100.0 * tab_count / max(1, evaluated), 1),
        }
        return res

    @torch.no_grad()
    def predict_brandt_strips(eval_model, tag: str) -> list[dict]:
        eval_model.eval()
        outs = []
        if not os.path.isdir(BRANDT_DIR):
            return outs
        for fname in sorted(os.listdir(BRANDT_DIR)):
            if not fname.endswith(".png") or not fname.startswith("brandt_sys_"):
                continue
            fpath = os.path.join(BRANDT_DIR, fname)
            img = Image.open(fpath).convert("L")
            x = pil_to_smt_tensor(img, augment=False).to(device)
            pred_tokens, _ = eval_model.predict(x, convert_to_str=PREDICT_CONVERT_TO_STR)
            pred_seq = [t for t in pred_tokens if t not in ("<bos>", "<eos>", "<pad>", "")]
            text = detokenize_tokens(pred_seq)
            has_tab = "\t" in text
            preview = text[:360].replace("\n", " | ")
            log(f"{tag}_{fname} tab={has_tab} tokens={len(pred_seq)} preview={preview}")
            outs.append({"file": fname, "has_tab": has_tab, "tokens": len(pred_seq), "text": text[:1200]})
        return outs

    # ---- Part A: Out of the Box Evaluation of smt_vintage_v1 ----
    log("=== PART A: OUT OF THE BOX EVALUATION OF smt_vintage_v1 ===")
    oob_jazz = evaluate_set(model, jazz_test, "oob_jazzmus")
    oob_smb = evaluate_set(model, smb_test, "oob_smb_mono") if smb_test else {}
    log(f"OOB_JAZZMUS {json.dumps(oob_jazz)}")
    log(f"OOB_SMB_MONO {json.dumps(oob_smb)}")
    oob_brandt = predict_brandt_strips(model, "OOB_BRANDT")

    # ---- Part B: Fine Tune Dedicated Single Staff Model ----
    log("=== PART B: FINE TUNING smt_monophonic_vintage_v1 ===")
    train_pool = list(jazz_train) + (list(smb_train) * SMB_UPSAMPLE)
    random.shuffle(train_pool)
    log(f"Combined mono train pool: {len(train_pool)} (jazz={len(jazz_train)}, smb={len(smb_train)}x{SMB_UPSAMPLE})")

    has_native_bf16 = (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability(0)[0] >= 8
        and torch.cuda.is_bf16_supported()
    )
    use_amp = has_native_bf16
    amp_dtype = torch.bfloat16
    log(f"Precision mode: {'bfloat16 AMP' if use_amp else 'fp32'}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    total_opt_steps = max(1, (len(train_pool) * EPOCHS) // GRAD_ACCUM_STEPS)
    warmup_steps = max(1, int(total_opt_steps * WARMUP_RATIO))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    history = []
    best_score = float("inf")

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        model.train()
        random.shuffle(train_pool)
        optimizer.zero_grad(set_to_none=True)
        running_loss = []
        micro_steps = 0

        for idx, row in enumerate(train_pool, start=1):
            ids, _, k, _ = encode_sample(row["kern"])
            if len(ids) < 3 or k == 0:
                continue
            x = pil_to_smt_tensor(row["image"], augment=True).to(device)
            dec_in = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
            labels = torch.tensor([ids[1:]], dtype=torch.long, device=device)

            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                out = model(encoder_input=x, decoder_input=dec_in, labels=labels)
                loss = out.loss / GRAD_ACCUM_STEPS

            if not torch.isfinite(loss):
                continue
            loss.backward()
            running_loss.append(float(out.loss.item()))
            micro_steps += 1

            if micro_steps % GRAD_ACCUM_STEPS == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if idx % 400 == 0:
                avg = sum(running_loss[-100:]) / max(1, len(running_loss[-100:]))
                log(f"  epoch {epoch} [{idx}/{len(train_pool)}] recent_loss={avg:.4f} lr={scheduler.get_last_lr()[0]:.2e}")

        train_loss = round(sum(running_loss) / max(1, len(running_loss)), 4)
        ev_jazz = evaluate_set(model, jazz_test, f"ep{epoch}_jazzmus")
        ev_smb = evaluate_set(model, smb_test, f"ep{epoch}_smb_mono") if smb_test else {}
        elapsed = round(time.time() - t0, 1)
        rec = {
            "epoch": epoch,
            "train_loss": train_loss,
            "jazzmus": ev_jazz,
            "smb_mono": ev_smb,
            "elapsed_s": elapsed,
        }
        history.append(rec)
        log(f"MONO_EPOCH_RESULT {json.dumps(rec)}")

        target_ser = ev_smb["ser_pct"] if ev_smb else ev_jazz["ser_pct"]
        if target_ser < best_score:
            best_score = target_ser
            model.save_pretrained(SAVE_DIR)
            log(f"SAVED_BEST_MONO {SAVE_DIR} score={best_score:.2f}%")

    # ---- Part C: Reload Best Mono Checkpoint and Re-test Brandt Op. 12 ----
    log("=== PART C: RE-TESTING BEST MONO CHECKPOINT ON BRANDT OP. 12 ===")
    best_model = SMTModelForCausalLM.from_pretrained(SAVE_DIR).to(device).eval()
    mono_brandt = predict_brandt_strips(best_model, "MONO_BRANDT")

    best_ep = min(history, key=lambda r: r["smb_mono"]["ser_pct"] if r["smb_mono"] else r["jazzmus"]["ser_pct"])
    summary = {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "start_model": START_MODEL,
        "vocab_coverage": {
            "jazzmus": round(jazz_cov, 4),
            "smb_mono": round(smb_cov, 4),
        },
        "dataset_counts": {
            "jazzmus_train": len(jazz_train),
            "jazzmus_test": len(jazz_test),
            "smb_pages": smb_pages,
            "smb_pieces_total": len(piece_ids),
            "smb_train_staves": len(smb_train),
            "smb_test_staves": len(smb_test),
            "combined_train_pool": len(train_pool),
        },
        "oob_jazzmus": oob_jazz,
        "oob_smb_mono": oob_smb,
        "oob_brandt": oob_brandt,
        "best_epoch": best_ep,
        "mono_brandt": mono_brandt,
        "history": history,
    }
    with open(os.path.join(SAVE_DIR, "mono_experiment_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    log("FINAL_MONO_METRICS_BEGIN")
    log(json.dumps(summary, indent=2))
    log("FINAL_MONO_METRICS_END")


if __name__ == "__main__":
    main()
