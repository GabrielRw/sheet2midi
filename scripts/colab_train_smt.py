"""Standalone Google Colab GPU training script for PRAIG SMT fine tuning.

Generated from notebooks/colab_omr_smt_finetune.ipynb with exact **ekern_1.0 parity.
Run on Colab Pro+ via:
    colab run --gpu L4 --timeout 600 --keep -s smt-vintage-omr scripts/colab_train_smt.py
"""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
import time

import torch


def log(msg: str) -> None:
    print(msg, flush=True)


def main() -> None:
    log(f"PyTorch: {torch.__version__}")
    log(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        log(f"GPU: {torch.cuda.get_device_name(0)}")
        log(f"BF16 supported: {torch.cuda.is_bf16_supported()}")
    else:
        log("WARNING: No GPU detected.")

    smt_dir = "/content/SMT"
    if not os.path.exists(smt_dir):
        log("Cloning antoniorv6/SMT...")
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/antoniorv6/SMT.git", smt_dir],
            check=True,
        )
    if smt_dir not in sys.path:
        sys.path.insert(0, smt_dir)

    log("Installing dependencies...")
    subprocess.run(
        [
            sys.executable, "-m", "pip", "install", "-q",
            "transformers>=4.49.0,<5.0.0", "datasets", "huggingface_hub", "loguru",
            "opencv-python-headless", "editdistance", "pillow",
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

    BASE_MODEL = "PRAIG/smt-grandstaff"
    TRAIN_DATASET = "PRAIG/camera-grandstaff"
    EVAL_DATASET = "PRAIG/camera-grandstaff"

    MAX_TRAIN_SAMPLES = 1200
    MAX_VAL_SAMPLES = 40
    EPOCHS = 3
    LR = 5e-5
    WEIGHT_DECAY = 1e-2
    GRAD_ACCUM_STEPS = 8
    WARMUP_RATIO = 0.08
    SEED = 42
    SAVE_DIR = "/content/smt_vintage_v1"
    os.makedirs(SAVE_DIR, exist_ok=True)

    random.seed(SEED)
    torch.manual_seed(SEED)

    log(f"Streaming {MAX_TRAIN_SAMPLES} train samples from {TRAIN_DATASET}[train]...")
    train_ds = load_dataset(TRAIN_DATASET, split="train", streaming=True)
    train_pool = []
    for row in train_ds:
        img = row.get("image")
        txt = row.get("transcription") or ""
        if img is None or not txt:
            continue
        train_pool.append({"image": img.convert("L"), "transcription": str(txt), "source": TRAIN_DATASET})
        if len(train_pool) >= MAX_TRAIN_SAMPLES:
            break

    log(f"Streaming {MAX_VAL_SAMPLES} eval samples from {EVAL_DATASET}[test]...")
    test_ds = load_dataset(EVAL_DATASET, split="test", streaming=True)
    eval_clean_pool = []
    for row in test_ds:
        img = row.get("image")
        txt = row.get("transcription") or ""
        if img is None or not txt:
            continue
        eval_clean_pool.append({"image": img.convert("L"), "transcription": str(txt), "source": EVAL_DATASET})
        if len(eval_clean_pool) >= MAX_VAL_SAMPLES:
            break

    random.shuffle(train_pool)
    log(f"Loaded train={len(train_pool)}, eval={len(eval_clean_pool)}")

    def apply_vintage_plate_augmentation(gray: np.ndarray, rng=None) -> np.ndarray:
        r = rng if rng is not None else random
        np_rng = np.random.default_rng(r.randint(0, 2**31 - 1)) if rng is not None else np.random
        img = gray.astype(np.float32)
        h, w = img.shape[:2]

        mode = r.random()
        if mode < 0.35:
            kernel = np.ones((2, 2), np.uint8)
            img = cv2.erode(img.astype(np.uint8), kernel, iterations=1).astype(np.float32)
        elif mode < 0.55:
            kernel = np.ones((2, 2), np.uint8)
            img = cv2.dilate(img.astype(np.uint8), kernel, iterations=1).astype(np.float32)

        if r.random() < 0.65:
            angle = r.uniform(-1.8, 1.8)
            mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
            img = cv2.warpAffine(img, mat, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=255.0)

        if r.random() < 0.70:
            gx = np.linspace(r.uniform(0.80, 1.0), r.uniform(0.80, 1.0), w, dtype=np.float32)
            gy = np.linspace(r.uniform(0.86, 1.0), r.uniform(0.86, 1.0), h, dtype=np.float32)
            img = img * np.outer(gy, gx)

        if r.random() < 0.75:
            sigma = r.uniform(3.0, 11.0)
            img = img + np_rng.normal(0.0, sigma, size=img.shape).astype(np.float32)

        out = np.clip(img, 0, 255).astype(np.uint8)
        if r.random() < 0.55:
            quality = r.randint(40, 82)
            ok, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
            if ok:
                dec = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
                if dec is not None:
                    out = dec
        return out

    def pil_to_smt_tensor(pil_img: Image.Image, maxh: int, maxw: int, augment: bool = False) -> torch.Tensor:
        gray = np.array(pil_img.convert("L"))
        if augment:
            gray = apply_vintage_plate_augmentation(gray)

        h, w = gray.shape[:2]
        scale = min(maxh / max(1, h), maxw / max(1, w), 1.0)
        new_w = max(16, int(round(w * scale)))
        new_h = max(16, int(round(h * scale)))
        if (new_w, new_h) != (w, h):
            gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA)

        pad_h = (16 - (new_h % 16)) % 16
        pad_w = (16 - (new_w % 16)) % 16
        if pad_h or pad_w:
            gray = cv2.copyMakeBorder(gray, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=255)

        return torch.from_numpy(gray).float().div(255.0).unsqueeze(0).unsqueeze(0)

    eval_rng = random.Random(12345)
    eval_vintage_pool = []
    for row in eval_clean_pool:
        aug_arr = apply_vintage_plate_augmentation(np.array(row["image"].convert("L")), rng=eval_rng)
        eval_vintage_pool.append({
            "image": Image.fromarray(aug_arr),
            "transcription": row["transcription"],
            "source": row["source"] + "+vintage",
        })
    log(f"Prepared fixed eval sets: clean={len(eval_clean_pool)}, vintage={len(eval_vintage_pool)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Loading pretrained model {BASE_MODEL}...")
    model = SMTModelForCausalLM.from_pretrained(BASE_MODEL).to(device)

    w2i = dict(model.config.w2i)
    raw_i2w = dict(model.config.i2w)
    i2w_int = {int(k): v for k, v in raw_i2w.items()}
    first_i2w_key = next(iter(model.i2w.keys()))
    PREDICT_CONVERT_TO_STR = isinstance(first_i2w_key, str)

    BOS_ID = int(w2i.get("<bos>", 1))
    EOS_ID = int(w2i.get("<eos>", 2))
    PAD_ID = int(model.config.padding_token)
    MAX_H = int(model.config.maxh)
    MAX_W = int(model.config.maxw)
    MAX_LEN = int(model.config.maxlen)

    def tokenize_kern(text: str):
        gt = text.replace("\r\n", "\n").strip()
        gt = gt.replace("·", "")
        gt = gt.replace("\t", " <t> ")
        gt = gt.replace("\n", " <b> ")
        raw_tokens = [tok for tok in gt.split(" ") if tok != ""]
        ids = [BOS_ID]
        kept = 0
        dropped = 0
        for tok in raw_tokens:
            if tok in w2i:
                ids.append(int(w2i[tok]))
                kept += 1
            else:
                dropped += 1
        ids.append(EOS_ID)
        if len(ids) > MAX_LEN:
            ids = ids[:MAX_LEN - 1] + [EOS_ID]
        return ids, kept, dropped

    def detokenize_tokens(tokens):
        toks = [t for t in tokens if t not in ("<bos>", "<eos>", "<pad>", "")]
        return "".join(toks).replace("<b>", "\n").replace("<s>", " ").replace("<t>", "\t")

    total_kept, total_dropped = 0, 0
    for row in train_pool[:200]:
        _, k, d = tokenize_kern(row["transcription"])
        total_kept += k
        total_dropped += d

    cov = total_kept / max(1, total_kept + total_dropped)
    log(
        f"Model: {BASE_MODEL} | maxh={MAX_H} maxw={MAX_W} maxlen={MAX_LEN} "
        f"vocab={len(w2i)} pad={PAD_ID} convert_to_str={PREDICT_CONVERT_TO_STR}"
    )
    log(f"VOCAB_COVERAGE {cov:.4f} ({cov:.2%}) kept={total_kept} dropped={total_dropped}")

    @torch.no_grad()
    def evaluate_model(eval_model, samples, max_eval: int = 40):
        eval_model.eval()
        subset = samples[:max_eval]
        cer_num, cer_den = 0, 0
        ser_num, ser_den = 0, 0
        losses = []

        for row in subset:
            x = pil_to_smt_tensor(row["image"], MAX_H, MAX_W, augment=False).to(device)
            ids, _, _ = tokenize_kern(row["transcription"])
            if len(ids) < 3:
                continue
            dec_in = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
            labels = torch.tensor([ids[1:]], dtype=torch.long, device=device)
            out = eval_model(encoder_input=x, decoder_input=dec_in, labels=labels)
            if out.loss is not None and torch.isfinite(out.loss):
                losses.append(float(out.loss.item()))

            pred_tokens, _ = eval_model.predict(x, convert_to_str=PREDICT_CONVERT_TO_STR)
            pred_seq = [t for t in pred_tokens if t not in ("<bos>", "<eos>", "<pad>", "")]
            gt_seq = [i2w_int.get(int(tid), "") for tid in ids[1:-1]]

            pred_str = detokenize_tokens(pred_seq)
            gt_str = detokenize_tokens(gt_seq)

            cer_num += editdistance.eval(pred_str, gt_str)
            cer_den += max(1, len(gt_str))
            ser_num += editdistance.eval(pred_seq, gt_seq)
            ser_den += max(1, len(gt_seq))

        return {
            "val_loss": round(sum(losses) / max(1, len(losses)), 4),
            "cer_pct": round(100.0 * cer_num / max(1, cer_den), 2),
            "ser_pct": round(100.0 * ser_num / max(1, ser_den), 2),
            "samples": len(subset),
        }

    log("Running zero shot baseline evaluation...")
    baseline_clean = evaluate_model(model, eval_clean_pool, max_eval=MAX_VAL_SAMPLES)
    baseline_vintage = evaluate_model(model, eval_vintage_pool, max_eval=MAX_VAL_SAMPLES)
    log(f"ZERO_SHOT_CLEAN {json.dumps(baseline_clean)}")
    log(f"ZERO_SHOT_VINTAGE {json.dumps(baseline_vintage)}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    total_opt_steps = max(1, (len(train_pool) * EPOCHS) // GRAD_ACCUM_STEPS)
    warmup_steps = max(1, int(total_opt_steps * WARMUP_RATIO))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    has_native_bf16 = (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability(0)[0] >= 8
        and torch.cuda.is_bf16_supported()
    )
    use_amp = has_native_bf16
    amp_dtype = torch.bfloat16
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    log(f"Precision mode: {'bfloat16 AMP' if use_amp else 'fp32'}")

    history = []
    best_vintage_ser = float("inf")

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        model.train()
        random.shuffle(train_pool)
        optimizer.zero_grad(set_to_none=True)
        running_loss = []
        micro_steps = 0

        for idx, row in enumerate(train_pool, start=1):
            ids, kept, _ = tokenize_kern(row["transcription"])
            if len(ids) < 3 or kept == 0:
                continue

            x = pil_to_smt_tensor(row["image"], MAX_H, MAX_W, augment=True).to(device)
            dec_in = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
            labels = torch.tensor([ids[1:]], dtype=torch.long, device=device)

            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                out = model(encoder_input=x, decoder_input=dec_in, labels=labels)
                loss = out.loss / GRAD_ACCUM_STEPS

            if not torch.isfinite(loss):
                continue

            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

            running_loss.append(float(out.loss.item()))
            micro_steps += 1

            if micro_steps % GRAD_ACCUM_STEPS == 0:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if idx % 300 == 0:
                avg = sum(running_loss[-100:]) / max(1, len(running_loss[-100:]))
                log(f"  epoch {epoch} [{idx}/{len(train_pool)}] recent_loss={avg:.4f} lr={scheduler.get_last_lr()[0]:.2e}")

        train_loss = round(sum(running_loss) / max(1, len(running_loss)), 4)
        val_clean = evaluate_model(model, eval_clean_pool, max_eval=MAX_VAL_SAMPLES)
        val_vintage = evaluate_model(model, eval_vintage_pool, max_eval=MAX_VAL_SAMPLES)
        elapsed = round(time.time() - t0, 1)

        rec = {
            "epoch": epoch,
            "train_loss": train_loss,
            "clean": val_clean,
            "vintage": val_vintage,
            "elapsed_s": elapsed,
        }
        history.append(rec)
        log(f"EPOCH_RESULT {json.dumps(rec)}")

        if val_vintage["ser_pct"] < best_vintage_ser:
            best_vintage_ser = val_vintage["ser_pct"]
            model.save_pretrained(SAVE_DIR)
            log(f"SAVED_BEST {SAVE_DIR} vintage_ser={best_vintage_ser:.2f}%")

        payload = {
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "base_model": BASE_MODEL,
            "train_dataset": TRAIN_DATASET,
            "train_samples": len(train_pool),
            "val_samples": len(eval_clean_pool),
            "vocab_coverage": round(cov, 4),
            "baseline_clean": baseline_clean,
            "baseline_vintage": baseline_vintage,
            "history": history,
        }
        with open(os.path.join(SAVE_DIR, "training_metrics.json"), "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    best_ep = min(history, key=lambda r: r["vintage"]["ser_pct"])
    summary = {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "base_model": BASE_MODEL,
        "train_dataset": TRAIN_DATASET,
        "train_samples": len(train_pool),
        "val_samples": len(eval_clean_pool),
        "vocab_coverage": round(cov, 4),
        "baseline_clean": baseline_clean,
        "baseline_vintage": baseline_vintage,
        "best_epoch": best_ep,
        "clean_cer_delta": round(best_ep["clean"]["cer_pct"] - baseline_clean["cer_pct"], 2),
        "clean_ser_delta": round(best_ep["clean"]["ser_pct"] - baseline_clean["ser_pct"], 2),
        "vintage_cer_delta": round(best_ep["vintage"]["cer_pct"] - baseline_vintage["cer_pct"], 2),
        "vintage_ser_delta": round(best_ep["vintage"]["ser_pct"] - baseline_vintage["ser_pct"], 2),
        "history": history,
    }
    log("FINAL_METRICS_BEGIN")
    log(json.dumps(summary, indent=2))
    log("FINAL_METRICS_END")


if __name__ == "__main__":
    main()
