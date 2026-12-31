"""Single staff Sheet Music Transformer (SMT) OMR backend and **ekern_1.0 -> ScoreIR parser."""

from __future__ import annotations

import json
import re
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable

from ..schema import (
    KeySignature,
    Measure,
    NoteEvent,
    Part,
    Pitch,
    ScoreIR,
    TimeSignature,
)
from .pdf_render import crop_system_strips

DEFAULT_SMT_CHECKPOINT = (
    Path(__file__).resolve().parents[3] / "checkpoints" / "smt_monophonic_vintage_v1"
)

STEP_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
KERN_TOKEN_RE = re.compile(r"^([\[\(]*?)(\d*)(\.*)([A-Ga-gr]+)((?:##|--|#|-|n)*)(.*)$")
KEY_SIG_RE = re.compile(r"^\*k\[([^\]]*)\]$")
TIME_SIG_RE = re.compile(r"^\*M(\d+)/(\d+)$")


def parse_kern_pitch(pitch_str: str, alter_str: str = "") -> Pitch:
    """Convert a Humdrum **kern pitch token (letters + accidentals) into Pitch."""
    letters = "".join(ch for ch in pitch_str if ch.isalpha())
    if not letters:
        raise ValueError(f"Empty kern pitch: {pitch_str!r}")
    base = letters[0]
    if base.isupper():
        octave = 4 - len(letters)
        step = base
    else:
        octave = 3 + len(letters)
        step = base.upper()

    if step not in STEP_PC:
        raise ValueError(f"Unsupported kern step: {pitch_str!r}")

    alter = 0
    if "##" in alter_str:
        alter = 2
    elif "#" in alter_str:
        alter = 1
    elif "--" in alter_str:
        alter = -2
    elif "-" in alter_str:
        alter = -1
    elif "n" in alter_str:
        alter = 0

    midi = STEP_PC[step] + (octave + 1) * 12 + alter
    return Pitch(midi=midi, step=step, alter=alter, octave=octave)


def parse_kern_duration(num_str: str, dots_str: str = "") -> Fraction:
    """Convert a Humdrum reciprocal duration (e.g. '4', '8.', '12', '24') into quarter beats."""
    if not num_str:
        return Fraction(1, 1)
    n = int(num_str)
    if n == 0:
        # Breve
        dur = Fraction(8, 1)
    else:
        dur = Fraction(4, n)
    dots = dots_str.count(".")
    if dots == 1:
        dur *= Fraction(3, 2)
    elif dots == 2:
        dur *= Fraction(7, 4)
    elif dots >= 3:
        dur *= Fraction(15, 8)
    return dur


def parse_kern_key_fifths(spec: str) -> int:
    """Parse inner content of *k[...] into fifths (-7..7)."""
    if not spec:
        return 0
    sharps = spec.count("#")
    flats = spec.count("-")
    if sharps and not flats:
        return sharps
    if flats and not sharps:
        return -flats
    return 0


def _apply_key_default_alter(p: Pitch, active_fifths: int, alter_str: str) -> Pitch:
    """If no explicit accidental appears in **kern token, apply key signature alteration."""
    if any(ch in alter_str for ch in ("#", "-", "n")):
        return p
    sharp_order = ("F", "C", "G", "D", "A", "E", "B")
    flat_order = ("B", "E", "A", "D", "G", "C", "F")
    alter = 0
    if active_fifths > 0 and p.step in sharp_order[:active_fifths]:
        alter = 1
    elif active_fifths < 0 and p.step in flat_order[:-active_fifths]:
        alter = -1
    if alter == p.alter:
        return p
    midi = STEP_PC[p.step] + (p.octave + 1) * 12 + alter
    return Pitch(midi=midi, step=p.step, alter=alter, octave=p.octave)


def ekern_to_score_ir(
    system_texts: list[str],
    *,
    title: str = "SMT OMR",
    instrument: str = "trumpet_bb",
) -> ScoreIR:
    """Convert sequential single staff **ekern_1.0 system outputs into a ScoreIR."""
    measures: list[Measure] = []
    active_fifths = 0
    active_ts: TimeSignature | None = None
    measure_num = 1
    ev_counter = 1

    for sys_idx, raw_sys in enumerate(system_texts):
        if not raw_sys or not raw_sys.strip():
            continue

        cur_events: list[NoteEvent] = []
        cur_onset = Fraction(0)
        pending_ts: TimeSignature | None = None
        pending_ks: KeySignature | None = None
        is_sys_first_measure = sys_idx > 0
        saw_barline_after_content = False

        def flush_measure() -> None:
            nonlocal cur_events, cur_onset, pending_ts, pending_ks, measure_num, is_sys_first_measure
            if not cur_events:
                return
            m = Measure(
                number=measure_num,
                time_signature=pending_ts,
                key_signature=pending_ks,
                events=cur_events,
                new_system=is_sys_first_measure,
            )
            measures.append(m)
            measure_num += 1
            cur_events = []
            cur_onset = Fraction(0)
            pending_ts = None
            pending_ks = None
            is_sys_first_measure = False

        for raw_line in raw_sys.replace("\r\n", "\n").splitlines():
            tok_line = raw_line.split("\t")[0].strip()
            if not tok_line or tok_line.startswith(("!", "**", "*-")):
                continue
            if tok_line.startswith("*"):
                km = KEY_SIG_RE.match(tok_line)
                if km:
                    fifths = parse_kern_key_fifths(km.group(1))
                    active_fifths = fifths
                    pending_ks = KeySignature(fifths=fifths)
                    continue
                tm = TIME_SIG_RE.match(tok_line)
                if tm:
                    ts = TimeSignature(int(tm.group(1)), int(tm.group(2)))
                    if active_ts is None or (ts.numerator, ts.denominator) != (active_ts.numerator, active_ts.denominator):
                        pending_ts = ts
                        active_ts = ts
                    continue
                continue
            if tok_line.startswith("="):
                if cur_events:
                    flush_measure()
                    saw_barline_after_content = True
                continue

            # Data token(s) on this line (single voice; space separated if multiple)
            for piece in tok_line.split():
                piece = piece.strip()
                if not piece or piece == ".":
                    continue
                # Skip grace notes marked with 'q' (do not consume metrical beats)
                if "q" in piece:
                    continue
                m = KERN_TOKEN_RE.match(piece)
                if not m:
                    continue
                prefix, num_str, dots_str, letters, alter_str, suffix = m.groups()
                if not num_str:
                    continue
                # Handle measure rest encoded as e.g. 1r / 2r / 4r
                dur = parse_kern_duration(num_str, dots_str)
                combined_flags = prefix + suffix
                tie_start = "[" in combined_flags or "_" in combined_flags
                tie_stop = "]" in combined_flags or "_" in combined_flags

                if "r" in letters.lower():
                    pitches: list[Pitch] = []
                else:
                    try:
                        p = parse_kern_pitch(letters, alter_str)
                        p = _apply_key_default_alter(p, active_fifths, alter_str)
                        pitches = [p]
                    except ValueError:
                        continue

                ev = NoteEvent(
                    id=f"smt_{ev_counter}",
                    voice="1",
                    staff=1,
                    onset=cur_onset,
                    duration=dur,
                    pitches=pitches,
                    tie_start=tie_start,
                    tie_stop=tie_stop,
                )
                ev_counter += 1
                cur_events.append(ev)
                cur_onset += dur
                saw_barline_after_content = False

        if cur_events and not saw_barline_after_content:
            flush_measure()
        elif cur_events:
            flush_measure()

    part = Part(
        id="P1",
        name="Bb Trumpet",
        instrument=instrument,
        transpose_semitones=-2 if instrument in ("trumpet_bb", "cornet_bb") else 0,
        measures=measures,
    )
    return ScoreIR(title=title, parts=[part])


def cluster_staff_mask_bands(
    staff_mask: Any,
    *,
    min_line_width_frac: float = 0.25,
    max_line_gap_px: int = 25,
    min_core_height: int = 15,
    pad_ratio: float = 1.2,
) -> list[tuple[int, int]]:
    """Cluster horizontal staff line rows from a binary SegNet staff mask into padded bands."""
    import numpy as np

    mask = np.asarray(staff_mask)
    if mask.ndim != 2 or mask.shape[0] < 20 or mask.shape[1] < 50:
        return []
    h, w = mask.shape
    row_sum = (mask > 0).sum(axis=1)
    thr = max(50, int(round(w * min_line_width_frac)))
    active = row_sum >= thr

    cores: list[tuple[int, int]] = []
    y = 0
    while y < h:
        if not active[y]:
            y += 1
            continue
        y0 = y
        gap = 0
        while y < h:
            if active[y]:
                gap = 0
            else:
                gap += 1
                if gap > max_line_gap_px:
                    break
            y += 1
        y1 = min(h, y - gap)
        if (y1 - y0) >= min_core_height:
            cores.append((y0, y1))

    if not cores:
        return []

    bands: list[tuple[int, int]] = []
    for idx, (c0, c1) in enumerate(cores):
        ch = max(1, c1 - c0)
        pad = max(24, int(round(ch * pad_ratio)))
        top = max(0, c0 - pad)
        bot = min(h, c1 + pad)
        if idx > 0:
            prev_mid = (cores[idx - 1][1] + c0) // 2
            top = max(top, prev_mid)
        if idx + 1 < len(cores):
            next_mid = (c1 + cores[idx + 1][0]) // 2
            bot = min(bot, next_mid)
        if bot > top:
            bands.append((top, bot))
    return bands


def crop_staff_strips_segnet(image_path: Path, out_dir: Path) -> list[Path]:
    """Use homr's SegNet staff line segmentation mask to crop clean 300 DPI single staff strips."""
    import os

    from homr.main import load_and_preprocess_predictions
    from homr.segmentation.config import segnet_path_onnx, segnet_path_onnx_fp16
    from PIL import Image

    out_dir.mkdir(parents=True, exist_ok=True)
    use_gpu = os.path.exists(segnet_path_onnx_fp16) and not os.path.exists(segnet_path_onnx)
    preds, debug, to_input_image = load_and_preprocess_predictions(
        str(image_path), False, False, use_gpu
    )
    try:
        mask_bands = cluster_staff_mask_bands(preds.staff)
        if not mask_bands:
            return []

        orig = Image.open(image_path).convert("L")
        ow, oh = orig.size
        mh, mw = preds.staff.shape[:2]

        strips: list[Path] = []
        for idx, (my0, my1) in enumerate(mask_bands, start=1):
            try:
                _, oy0 = to_input_image.map_point(mw * 0.5, float(my0))
                _, oy1 = to_input_image.map_point(mw * 0.5, float(my1))
                top = max(0, min(oh - 1, int(round(oy0))))
                bot = max(top + 1, min(oh, int(round(oy1))))
            except Exception:
                scale_y = float(oh) / max(1.0, float(mh))
                top = max(0, min(oh - 1, int(round(my0 * scale_y))))
                bot = max(top + 1, min(oh, int(round(my1 * scale_y))))

            dest = out_dir / f"{image_path.stem}-sys-{idx:02d}.png"
            orig.crop((0, top, ow, bot)).save(dest)
            strips.append(dest)
        return strips
    finally:
        if hasattr(debug, "clean_debug_files_from_previous_runs"):
            debug.clean_debug_files_from_previous_runs()


def filter_musical_staff_strips(strip_paths: list[Path]) -> list[Path]:
    """Filter out page titles, headers, and tiny artifacts leaving real musical staff strips."""
    import numpy as np
    from PIL import Image

    kept: list[Path] = []
    for sp in strip_paths:
        im = Image.open(sp).convert("L")
        w, h = im.size
        if w < 400 or h < 55 or (w / max(1, h)) < 2.5:
            continue
        arr = np.asarray(im)
        # Musical staves have at least 3 dark horizontal rows (staff lines) spanning >= 35% width
        row_dark_frac = (arr < 185).mean(axis=1)
        staff_rows = int((row_dark_frac >= 0.35).sum())
        if staff_rows >= 3:
            kept.append(sp)
    return kept


def _pil_to_smt_tensor(pil_img: Any, maxh: int, maxw: int) -> Any:
    import cv2
    import numpy as np
    import torch

    gray = np.array(pil_img.convert("L"))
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


class SmtBackend:
    """Single staff Sheet Music Transformer OMR backend."""

    name = "smt"

    def __init__(self, checkpoint: Path | None = None, device: str = "auto") -> None:
        self.checkpoint = Path(checkpoint) if checkpoint else DEFAULT_SMT_CHECKPOINT
        self.device_pref = device

    def is_available(self) -> bool:
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except ImportError:
            return False
        return (self.checkpoint / "model.safetensors").is_file()

    def _select_device(self) -> str:
        import torch

        if self.device_pref != "auto":
            return self.device_pref
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def recognize_to_score(
        self,
        image_paths: list[Path],
        out_dir: Path,
        *,
        title: str = "SMT OMR",
        instrument: str = "trumpet_bb",
        progress_cb: Callable[[str, int, int], None] | None = None,
    ) -> ScoreIR:
        import torch
        from PIL import Image

        from ._smt_arch import SMTModelForCausalLM

        if not self.is_available():
            raise RuntimeError(
                f"SMT backend is not available. Ensure torch, transformers, and {self.checkpoint / 'model.safetensors'} exist."
            )

        out_dir.mkdir(parents=True, exist_ok=True)
        strips_dir = out_dir / "strips"
        device_name = self._select_device()
        device = torch.device(device_name)

        model = SMTModelForCausalLM.from_pretrained(str(self.checkpoint)).to(device).eval()
        max_h = int(model.config.maxh)
        max_w = int(model.config.maxw)
        first_key = next(iter(model.i2w.keys()))
        convert_to_str = isinstance(first_key, str)

        system_texts: list[str] = []
        system_records: list[dict[str, Any]] = []

        total_pages = len(image_paths)
        cropper_used = "projection"
        for page_idx, img_path in enumerate(image_paths, start=1):
            if progress_cb is not None:
                progress_cb("recognizing", page_idx, total_pages)
            page_strip_dir = strips_dir / f"p{page_idx:03d}"
            strips: list[Path] = []
            try:
                from .homr_instrumented import is_homr_python_available

                if is_homr_python_available():
                    strips = crop_staff_strips_segnet(img_path, page_strip_dir)
                    if strips:
                        cropper_used = "segnet"
            except Exception:
                strips = []
            if not strips:
                raw_strips = crop_system_strips(img_path, page_strip_dir)
                strips = filter_musical_staff_strips(raw_strips)
            if not strips:
                # If caller already passed a cropped single staff image, use it directly
                strips = [img_path]

            for s_idx, sp in enumerate(strips, start=1):
                pil_img = Image.open(sp).convert("L")
                x = _pil_to_smt_tensor(pil_img, max_h, max_w).to(device)
                try:
                    with torch.no_grad():
                        pred_tokens, _ = model.predict(x, convert_to_str=convert_to_str)
                except RuntimeError:
                    # Clean fallback to CPU if MPS hits an unsupported op
                    if device_name != "cpu":
                        device_name = "cpu"
                        device = torch.device("cpu")
                        model = model.to(device)
                        with torch.no_grad():
                            pred_tokens, _ = model.predict(x.to(device), convert_to_str=convert_to_str)
                    else:
                        raise

                clean_toks = [t for t in pred_tokens if t not in ("<bos>", "<eos>", "<pad>", "")]
                text = "".join(clean_toks).replace("<b>", "\n").replace("<s>", " ").replace("<t>", "\t")
                system_texts.append(text)
                system_records.append({
                    "page": page_idx,
                    "system": s_idx,
                    "strip": str(sp),
                    "size": list(pil_img.size),
                    "tokens": len(clean_toks),
                    "ekern": text,
                })

        (out_dir / "smt_systems.json").write_text(
            json.dumps(system_records, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        score = ekern_to_score_ir(system_texts, title=title, instrument=instrument)
        score.source = {
            "format": "omr",
            "backend": "smt",
            "cropper": cropper_used,
            "checkpoint": str(self.checkpoint),
            "device": device_name,
            "system_count": len(system_records),
            "smt_systems": system_records,
        }
        return score
