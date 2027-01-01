"""Colab GPU training script for smt_monophonic_vintage_v2 (Issue #3).

Expands the classical single staff training corpus strictly without any TrumpetRank scores:
  1. PRAIG/SMB Monophonic (exact same piece disjoint 70/30 split with SEED=42 as v1, 3x upsampled)
  2. PRAIG/SMB single spine regions from non monophonic pages (excluding held out test pieces)
  3. PRAIG/grandstaff-ekern monophonic treble staff crops (spine 1, clefG2, @/. normalized)
  4. Synthetic classical single staff strips rendered via Verovio (scales, runs, dotted, triplets, ties)
  5. PRAIG/JAZZMUS_staffLevel (downweighted to 400 train strips; exact same 40 test strips)

Reproduction:
  colab new -s smt-v2 --gpu L4
  colab upload -s smt-v2 checkpoints/smt_monophonic_vintage_v1/config.json /content/smt_monophonic_vintage_v1/config.json
  colab upload -s smt-v2 checkpoints/smt_monophonic_vintage_v1/model.safetensors /content/smt_monophonic_vintage_v1/model.safetensors
  colab exec -s smt-v2 -f scripts/colab_train_smt_v2.py
"""

from __future__ import annotations

import io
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
STRIP_CHARS_TRANS = str.maketrans("", "", "·@()'\\/;~^")
STEP_LIST = ("C", "D", "E", "F", "G", "A", "B")
STEP_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
SHARP_ORDER = ("F", "C", "G", "D", "A", "E", "B")
FLAT_ORDER = ("B", "E", "A", "D", "G", "C", "F")


def normalize_kern_token(tok: str, w2i: dict[str, int]) -> str | None:
    t = tok.translate(STRIP_CHARS_TRANS).strip()
    if not t or t == ".":
        return None
    if t.startswith("qq") or "qq" in t:
        t = t.replace("qq", "q")
    if t.startswith("[") and len(t) > 1:
        t = t[1:] + "["
    if t in w2i:
        return t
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
    """Normalize a single staff **kern or **ekern transcription into smt-grandstaff **ekern_1.0 tokens."""
    out_lines: list[list[str]] = []
    kept = 0
    dropped = 0
    saw_header = False

    for raw_line in text.replace("\r\n", "\n").splitlines():
        spine0 = raw_line.split("\t")[0].strip()
        if not spine0 or spine0.startswith("!") or spine0 == "*-":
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
            bar_tok = re.sub(r"\d+", "", bar_tok)
            if bar_tok not in w2i:
                bar_tok = "=" if "=" in w2i else bar_tok
            if bar_tok in w2i:
                out_lines.append([bar_tok])
                kept += 1
            else:
                dropped += 1
            continue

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


def extract_grandstaff_treble_kern(tx: str) -> str | None:
    """Extract upper treble staff (spine 1) from PRAIG/grandstaff-ekern if strictly single voice."""
    lines = tx.replace("\r\n", "\n").splitlines()
    treble_lines: list[str] = []
    saw_clef_g = False
    note_count = 0

    for raw in lines:
        if not raw.strip() or raw.startswith("!"):
            continue
        cols = raw.split("\t")
        if len(cols) != 2:
            # Reject split spine polyphony (*^) for clean single voice training
            return None
        c = cols[1].strip()
        if not c or c == ".":
            continue
        if c.startswith("**"):
            treble_lines.append("**ekern_1.0")
            continue
        if c.startswith("*"):
            if c == "*clefG2":
                saw_clef_g = True
            if c in ("*^", "*v"):
                return None
            treble_lines.append(c)
            continue
        if c.startswith("="):
            treble_lines.append(c)
            continue
        # Reject chords (space separated simultaneous notes)
        if " " in c:
            return None
        note_count += 1
        treble_lines.append(c)

    if not saw_clef_g or note_count < 6 or note_count > 96:
        return None
    return "\n".join(treble_lines)


def crop_grandstaff_treble(pil_img, np_mod):
    """Crop only the upper treble staff from a two staff grandstaff system image."""
    gray = pil_img.convert("L")
    arr = np_mod.asarray(gray, dtype=np_mod.uint8)
    h, w = arr.shape[:2]
    if h < 120 or w < 240:
        return None

    row_dark = (arr < 190).mean(axis=1)
    y_lo = int(h * 0.30)
    y_hi = int(h * 0.72)
    if y_hi <= y_lo + 10:
        return None

    # Find the cleanest low ink split row between treble and bass staves
    mid_band = row_dark[y_lo:y_hi]
    min_val = float(mid_band.min())
    if min_val > 0.08:
        # Staves overlap too heavily with beams/slurs to split cleanly
        return None
    # Pick midpoint of the widest quiet valley
    quiet = mid_band <= (min_val + 0.015)
    best_s, best_len = 0, 0
    cur_s, cur_len = 0, 0
    for idx, q in enumerate(quiet):
        if q:
            if cur_len == 0:
                cur_s = idx
            cur_len += 1
            if cur_len > best_len:
                best_s, best_len = cur_s, cur_len
        else:
            cur_len = 0
    split_y = y_lo + best_s + (best_len // 2)
    if split_y < 60 or (h - split_y) < 60:
        return None

    top_arr = arr[:split_y, :]
    # Verify upper crop actually contains a 5 line staff
    if int(((top_arr < 185).mean(axis=1) >= 0.35).sum()) < 3:
        return None
    # Also ensure tight bottom crop stops below treble notes cleanly
    return gray.crop((0, 0, w, min(h, split_y + 6)))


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


def _diatonic_to_kern_pitch(step_idx: int, alter: int) -> str:
    # step_idx 0 = C4 (midi 60 diatonic)
    octave = 4 + (step_idx // 7)
    step = STEP_LIST[step_idx % 7]
    if octave >= 4:
        letters = step.lower() * (octave - 3)
    else:
        letters = step.upper() * (4 - octave)
    acc = "#" * alter if alter > 0 else "-" * (-alter) if alter < 0 else ""
    return letters + acc


def _key_alter(step: str, fifths: int) -> int:
    if fifths > 0 and step in SHARP_ORDER[:fifths]:
        return 1
    if fifths < 0 and step in FLAT_ORDER[:-fifths]:
        return -1
    return 0


def generate_synthetic_classical_system(rng: random.Random) -> tuple[str, str]:
    """Generate a single staff classical melody returning (ekern_text, humdrum_kern_for_verovio)."""
    fifths = rng.choice([-4, -3, -2, -1, 0, 1, 2, 3, 4])
    if fifths > 0:
        ks_spec = "".join(f"{s.lower()}#" for s in SHARP_ORDER[:fifths])
    elif fifths < 0:
        ks_spec = "".join(f"{s.lower()}-" for s in FLAT_ORDER[:-fifths])
    else:
        ks_spec = ""

    meter_num, meter_den, bar_sixteenths = rng.choice([
        (4, 4, 16),
        (3, 4, 12),
        (2, 4, 8),
        (6, 8, 12),
        (2, 2, 16),
    ])
    n_bars = rng.randint(3, 5)
    # Diatonic range relative to C4: -3 (G3) .. +14 (C6)
    cur_deg = rng.randint(2, 9)

    header = [
        "**kern",
        "*clefG2",
        f"*k[{ks_spec}]",
        f"*M{meter_num}/{meter_den}",
    ]
    ekern_lines = ["**ekern_1.0", "*clefG2", f"*k[{ks_spec}]", f"*M{meter_num}/{meter_den}"]
    kern_lines = list(header)

    for b in range(n_bars):
        if b > 0:
            ekern_lines.append("=")
            kern_lines.append("=")
        else:
            ekern_lines.append("=")
            kern_lines.append("=1-")

        rem = bar_sixteenths
        while rem > 0:
            # Choose a classical rhythmic cell fitting remaining sixteenth units
            choices = []
            if rem >= 4:
                choices.extend(["4", "88", "16161616", "8.16", "121212"])
            if rem >= 8:
                choices.extend(["2", "4."])
            if rem >= 2 and meter_num == 6:
                choices.extend(["8", "1616"])
            if not choices:
                if rem >= 2:
                    choices.append("8")
                else:
                    choices.append("16")
            pat = rng.choice(choices)

            if pat == "4":
                seq = [("4", 4)]
            elif pat == "2":
                seq = [("2", 8)]
            elif pat == "4.":
                seq = [("4.", 6), ("8", 2)]
            elif pat == "8":
                seq = [("8", 2)]
            elif pat == "16":
                seq = [("16", 1)]
            elif pat == "88":
                seq = [("8", 2), ("8", 2)]
            elif pat == "1616":
                seq = [("16", 1), ("16", 1)]
            elif pat == "8.16":
                seq = [("8.", 3), ("16", 1)]
            elif pat == "16161616":
                seq = [("16", 1), ("16", 1), ("16", 1), ("16", 1)]
            elif pat == "121212":
                seq = [("12", 4 // 3), ("12", 4 // 3), ("12", 4 // 3)]
            else:
                seq = [("4", 4)]

            # Stepwise, arpeggio, or occasional rest
            is_arpeggio = rng.random() < 0.25
            direction = rng.choice([-1, 1])
            for idx_n, (dur_str, _) in enumerate(seq):
                if rng.random() < 0.08 and len(seq) == 1:
                    ekern_lines.append(f"{dur_str}r")
                    kern_lines.append(f"{dur_str}r")
                    continue
                if is_arpeggio:
                    step_delta = direction * rng.choice([2, 2, 3])
                else:
                    step_delta = direction * rng.choice([-1, 1, 1, 2])
                cur_deg = max(-3, min(14, cur_deg + step_delta))
                if cur_deg in (-3, 14):
                    direction = -direction
                step_name = STEP_LIST[cur_deg % 7]
                default_alt = _key_alter(step_name, fifths)
                alt = default_alt
                explicit_acc = ""
                if rng.random() < 0.14:
                    alt = rng.choice([-1, 0, 1])
                    explicit_acc = "#" if alt == 1 else "-" if alt == -1 else "n"

                base_p = _diatonic_to_kern_pitch(cur_deg, alt)
                # For Verovio kern, always include explicit accidental when overriding key sig
                if alt != default_alt:
                    k_tok = f"{dur_str}{base_p}" if "#" in base_p or "-" in base_p else f"{dur_str}{base_p}n"
                    e_tok = f"{dur_str}{base_p}" if "#" in base_p or "-" in base_p else f"{dur_str}{base_p}{explicit_acc}"
                else:
                    k_tok = f"{dur_str}{base_p}"
                    e_tok = f"{dur_str}{base_p}"

                # Add beam letters on multi note 8th/16th/triplet cells for natural engraving
                if len(seq) >= 2 and dur_str in ("8", "16", "12", "8."):
                    if idx_n == 0:
                        k_tok += "L"
                        e_tok += "L"
                    elif idx_n == len(seq) - 1:
                        k_tok += "J"
                        e_tok += "J"

                ekern_lines.append(e_tok)
                kern_lines.append(k_tok)

            if pat == "121212":
                rem -= 4
            elif pat == "4.":
                rem -= 8
            elif pat in ("4", "88", "16161616", "8.16"):
                rem -= 4
            elif pat == "2":
                rem -= 8
            elif pat in ("8", "1616"):
                rem -= 2
            else:
                rem -= 1

    ekern_lines.append("==")
    kern_lines.append("==")
    kern_lines.append("*-")
    return "\n".join(ekern_lines), "\n".join(kern_lines)


def build_synthetic_samples(count: int, seed: int, w2i: dict[str, int], encode_fn) -> list[dict]:
    try:
        import cairosvg
        import numpy as np
        import verovio
        from PIL import Image
    except Exception as exc:
        log(f"Synthetic Verovio generation unavailable ({exc}); skipping.")
        return []

    rng = random.Random(seed)
    tk = verovio.toolkit()
    tk.setOptions({
        "pageWidth": 2200,
        "pageHeight": 420,
        "scale": 40,
        "adjustPageHeight": True,
        "header": "none",
        "footer": "none",
        "breaks": "none",
        "pageMarginTop": 18,
        "pageMarginBottom": 18,
        "pageMarginLeft": 18,
        "pageMarginRight": 18,
    })

    samples: list[dict] = []
    attempts = 0
    while len(samples) < count and attempts < count * 2:
        attempts += 1
        ekern_txt, humdrum_txt = generate_synthetic_classical_system(rng)
        ids, _, k, _ = encode_fn(ekern_txt)
        if len(ids) < 8 or k < 6:
            continue
        try:
            ok = tk.loadData(humdrum_txt)
            if not ok:
                continue
            svg = tk.renderToSVG(1)
            # Pick varied font feel via stroke width/scale occasionally
            png_bytes = cairosvg.svg2png(bytestring=svg.encode("utf-8"), background_color="white")
            im = Image.open(io.BytesIO(png_bytes)).convert("L")
            arr = np.asarray(im, dtype=np.uint8)
            ys = np.flatnonzero((arr < 245).any(axis=1))
            if ys.size == 0:
                continue
            y0 = max(0, int(ys[0]) - 18)
            y1 = min(arr.shape[0], int(ys[-1]) + 18)
            crop = im.crop((0, y0, arr.shape[1], y1))
            if crop.size[0] < 300 or crop.size[1] < 50:
                continue
            samples.append({"image": crop, "kern": ekern_txt, "source": "synthetic_verovio"})
        except Exception:
            continue

    log(f"Generated {len(samples)} synthetic Verovio classical single staff strips (attempts={attempts}).")
    return samples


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
            "verovio", "cairosvg",
        ],
        check=True,
    )
    log("Dependencies ready.")

    import cv2
    import editdistance
    import numpy as np
    from datasets import load_dataset
    from PIL import Image
    from smt_model.configuration_smt import SMTConfig
    from transformers import PretrainedConfig

    _orig_smt_cfg_init = SMTConfig.__init__

    def _patched_smt_cfg_init(self, *args, **kwargs):
        PretrainedConfig.__init__(self)
        _orig_smt_cfg_init(self, *args, **kwargs)
        self.is_encoder_decoder = False
        self.tie_word_embeddings = False

    SMTConfig.__init__ = _patched_smt_cfg_init
    from smt_model import SMTModelForCausalLM

    SEED = 42
    EPOCHS = 4
    LR = 4e-5
    WEIGHT_DECAY = 1e-2
    GRAD_ACCUM_STEPS = 8
    WARMUP_RATIO = 0.08
    MAX_JAZZ_TRAIN = 400
    MAX_JAZZ_EVAL = 40
    MAX_SMB_EVAL = 40
    SMB_MONO_UPSAMPLE = 3
    MAX_GRANDSTAFF_TREBLE = 1800
    MAX_SYNTHETIC_VEROVIO = 1000

    START_MODEL = (
        "/content/smt_monophonic_vintage_v1"
        if os.path.exists("/content/smt_monophonic_vintage_v1/model.safetensors")
        else "PRAIG/smt-grandstaff"
    )
    SAVE_DIR = "/content/smt_monophonic_vintage_v2"
    os.makedirs(SAVE_DIR, exist_ok=True)

    random.seed(SEED)
    torch.manual_seed(SEED)
    np.random.seed(SEED)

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

    # ---- 1. PRAIG/SMB Monophonic (exact same piece disjoint split as v1!) + non mono single spine ----
    log("Streaming PRAIG/SMB pages...")
    smb_raw = load_dataset("PRAIG/SMB", split="test", streaming=True)
    smb_by_piece: dict[str, list[dict]] = defaultdict(list)
    smb_extra_candidates: list[dict] = []
    smb_pages = 0
    for row in smb_raw:
        texture = str(row.get("page_texture") or "").strip().lower()
        img = row.get("image")
        regions = row.get("regions") or []
        if img is None or not regions:
            continue
        smb_pages += 1
        piece_id = str(row.get("original_score") or row.get("id") or f"smb_{smb_pages}")
        for reg in regions:
            kern_str = str(reg.get("kern") or "")
            bbox = reg.get("bbox")
            if not kern_str or not isinstance(bbox, dict):
                continue
            if texture == "monophonic":
                crop = crop_bbox_safe(img, bbox)
                if crop is None:
                    continue
                ids, _, k, _ = encode_sample(kern_str)
                if len(ids) >= 5 and k >= 3:
                    smb_by_piece[piece_id].append(
                        {"image": crop, "kern": kern_str, "source": "smb_mono", "piece_id": piece_id}
                    )
            else:
                # Non monophonic page: harvest ONLY strictly single spine single voice regions
                if "\t" in kern_str or "*^" in kern_str:
                    continue
                crop = crop_bbox_safe(img, bbox)
                if crop is None:
                    continue
                ids, _, k, _ = encode_sample(kern_str)
                if len(ids) >= 6 and k >= 4:
                    smb_extra_candidates.append(
                        {"image": crop, "kern": kern_str, "source": "smb_single_extra", "piece_id": piece_id}
                    )

    # Exact v1 split order with fresh SEED=42 so held out smb_mono test set matches v1!
    split_rng = random.Random(SEED)
    piece_ids = sorted(smb_by_piece.keys())
    split_rng.shuffle(piece_ids)
    split_idx = max(1, int(round(len(piece_ids) * 0.70)))
    smb_test_pieces = set(piece_ids[split_idx:])
    smb_train = [item for pid in piece_ids[:split_idx] for item in smb_by_piece[pid]]
    smb_test = [item for pid in piece_ids[split_idx:] for item in smb_by_piece[pid]][:MAX_SMB_EVAL]
    smb_extra_train = [item for item in smb_extra_candidates if item["piece_id"] not in smb_test_pieces]
    log(
        f"SMB: pages={smb_pages}, mono_pieces={len(piece_ids)}, "
        f"mono_train={len(smb_train)}, mono_test={len(smb_test)}, extra_single_train={len(smb_extra_train)}"
    )

    # ---- 2. PRAIG/grandstaff-ekern monophonic treble crops ----
    log("Streaming PRAIG/grandstaff-ekern for monophonic treble staff crops...")
    gs_raw = load_dataset("PRAIG/grandstaff-ekern", split="train", streaming=True)
    gs_train: list[dict] = []
    gs_scanned = 0
    for row in gs_raw:
        gs_scanned += 1
        if gs_scanned > 20000 or len(gs_train) >= MAX_GRANDSTAFF_TREBLE:
            break
        tx = str(row.get("transcription") or "")
        if not tx:
            continue
        treble_tx = extract_grandstaff_treble_kern(tx)
        if treble_tx is None:
            continue
        img = row.get("image")
        if img is None:
            continue
        crop = crop_grandstaff_treble(img, np)
        if crop is None:
            continue
        ids, _, k, d = encode_sample(treble_tx)
        if len(ids) >= 8 and k >= 6 and (k / max(1, k + d)) >= 0.85:
            gs_train.append({"image": crop, "kern": treble_tx, "source": "grandstaff_treble"})
    log(f"GrandStaff treble: scanned={gs_scanned}, kept={len(gs_train)}")

    # ---- 3. Synthetic Verovio classical single staff strips ----
    synth_train = build_synthetic_samples(MAX_SYNTHETIC_VEROVIO, SEED + 7, w2i, encode_sample)

    # ---- 4. PRAIG/JAZZMUS_staffLevel (400 train, exact same 40 test) ----
    log("Loading PRAIG/JAZZMUS_staffLevel...")
    jazz_train_raw = load_dataset("PRAIG/JAZZMUS_staffLevel", split="train", streaming=True)
    jazz_train: list[dict] = []
    for row in jazz_train_raw:
        img = row.get("image")
        txt = row.get("transcription") or ""
        if img is None or not txt:
            continue
        ids, _, k, _ = encode_sample(txt)
        if len(ids) >= 5 and k >= 3:
            jazz_train.append({"image": img.convert("L"), "kern": txt, "source": "jazzmus"})
        if len(jazz_train) >= MAX_JAZZ_TRAIN:
            break

    jazz_test_raw = load_dataset("PRAIG/JAZZMUS_staffLevel", split="test", streaming=True)
    jazz_test: list[dict] = []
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
    log(f"JAZZMUS: train={len(jazz_train)}, test={len(jazz_test)}")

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

        return {
            "label": label,
            "samples": evaluated,
            "val_loss": round(sum(losses) / max(1, len(losses)), 4),
            "cer_pct": round(100.0 * cer_num / max(1, cer_den), 2),
            "ser_pct": round(100.0 * ser_num / max(1, ser_den), 2),
            "tab_spine_hallucination_pct": round(100.0 * tab_count / max(1, evaluated), 1),
        }

    # Baseline evaluation of starting v1 checkpoint
    log("=== BASELINE EVALUATION (STARTING MODEL) ===")
    base_smb = evaluate_set(model, smb_test, "base_smb_mono")
    base_jazz = evaluate_set(model, jazz_test, "base_jazzmus")
    log(f"BASE_SMB_MONO {json.dumps(base_smb)}")
    log(f"BASE_JAZZMUS {json.dumps(base_jazz)}")

    train_pool = (
        (list(smb_train) * SMB_MONO_UPSAMPLE)
        + list(smb_extra_train)
        + list(gs_train)
        + list(synth_train)
        + list(jazz_train)
    )
    random.shuffle(train_pool)
    classical_count = len(train_pool) - len(jazz_train)
    log(
        f"Combined v2 train pool: {len(train_pool)} "
        f"(classical={classical_count} [{100.0*classical_count/max(1,len(train_pool)):.1f}%], "
        f"smb_mono={len(smb_train)}x{SMB_MONO_UPSAMPLE}, smb_extra={len(smb_extra_train)}, "
        f"gs_treble={len(gs_train)}, synth_verovio={len(synth_train)}, jazz={len(jazz_train)})"
    )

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
    best_ser = base_smb["ser_pct"]
    # Always save at least epoch 1 if nothing beats baseline later
    saved_any = False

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

            if idx % 800 == 0:
                avg = sum(running_loss[-150:]) / max(1, len(running_loss[-150:]))
                log(f"  epoch {epoch} [{idx}/{len(train_pool)}] recent_loss={avg:.4f} lr={scheduler.get_last_lr()[0]:.2e}")

        if micro_steps % GRAD_ACCUM_STEPS != 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        train_loss = round(sum(running_loss) / max(1, len(running_loss)), 4)
        ev_smb = evaluate_set(model, smb_test, f"ep{epoch}_smb_mono")
        ev_jazz = evaluate_set(model, jazz_test, f"ep{epoch}_jazzmus")
        elapsed = round(time.time() - t0, 1)
        rec = {
            "epoch": epoch,
            "train_loss": train_loss,
            "smb_mono": ev_smb,
            "jazzmus": ev_jazz,
            "elapsed_s": elapsed,
        }
        history.append(rec)
        log(f"V2_EPOCH_RESULT {json.dumps(rec)}")

        if ev_smb["ser_pct"] < best_ser or (not saved_any and epoch == EPOCHS):
            best_ser = min(best_ser, ev_smb["ser_pct"])
            model.save_pretrained(SAVE_DIR)
            saved_any = True
            log(f"SAVED_BEST_V2 {SAVE_DIR} smb_ser={ev_smb['ser_pct']:.2f}%")

    best_ep = min(history, key=lambda r: r["smb_mono"]["ser_pct"])
    summary = {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "precision": "bfloat16" if use_amp else "fp32",
        "seed": SEED,
        "start_model": START_MODEL,
        "dataset_counts": {
            "smb_pages": smb_pages,
            "smb_mono_pieces": len(piece_ids),
            "smb_mono_train_staves": len(smb_train),
            "smb_mono_test_staves": len(smb_test),
            "smb_extra_single_train": len(smb_extra_train),
            "grandstaff_treble_train": len(gs_train),
            "synthetic_verovio_train": len(synth_train),
            "jazzmus_train": len(jazz_train),
            "jazzmus_test": len(jazz_test),
            "combined_train_pool": len(train_pool),
            "classical_share_pct": round(100.0 * classical_count / max(1, len(train_pool)), 1),
        },
        "base_smb_mono": base_smb,
        "base_jazzmus": base_jazz,
        "best_epoch": best_ep,
        "improved_over_base": best_ep["smb_mono"]["ser_pct"] < base_smb["ser_pct"],
        "history": history,
    }
    with open(os.path.join(SAVE_DIR, "v2_experiment_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    log("FINAL_V2_METRICS_BEGIN")
    log(json.dumps(summary, indent=2))
    log("FINAL_V2_METRICS_END")


if __name__ == "__main__":
    main()
