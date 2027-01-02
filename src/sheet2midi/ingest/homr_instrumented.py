"""Instrumented in process homr wrapper: logit confidence extraction, adaptive crop slicing, and solo mode."""

from __future__ import annotations

import contextlib
import importlib.util
import json
import math
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from .musicxml_sanitize import postprocess_homr_musicxml
from .pdf_render import preprocess_scan_image

BARLINE_TOKENS = frozenset({
    "barline",
    "doublebarline",
    "bolddoublebarline",
    "repeatStart",
    "repeatEnd",
    "repeatEndStart",
})
EXPLICIT_ACCIDENTALS = frozenset({"#", "##", "b", "bb", "N"})


@dataclass
class SymbolConfidence:
    rhythm: str
    pitch: str
    lift: str
    rhythm_prob: float
    rhythm_margin: float
    pitch_prob: float
    pitch_margin: float
    pitch_entropy: float
    top2_pitch: str
    lift_prob: float
    lift_margin: float
    lift_entropy: float
    top2_lift: str

    @property
    def is_note(self) -> bool:
        return self.rhythm.startswith("note")

    @property
    def is_rest(self) -> bool:
        return self.rhythm.startswith("rest")

    @property
    def is_barline(self) -> bool:
        return self.rhythm in BARLINE_TOKENS

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MeasureConfidence:
    measure: int
    staff_index: int
    note_count: int
    accidental_count: int
    min_pitch_prob: float
    min_pitch_margin: float
    mean_pitch_entropy: float
    min_lift_prob: float
    min_lift_margin: float
    min_rhythm_prob: float
    min_rhythm_margin: float
    flagged_reasons: list[str] = field(default_factory=list)
    uncertain_tokens: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def is_homr_python_available() -> bool:
    """Return True if homr can be imported directly in this Python interpreter."""
    return importlib.util.find_spec("homr") is not None


def compute_head_confidence(logits_1d: Any, inv_vocab: dict[int, str] | None = None) -> dict[str, Any]:
    """Compute top 1/top 2 probabilities, margins, and entropy from a 1D logit vector."""
    import numpy as np

    z = np.asarray(logits_1d, dtype=np.float64).reshape(-1)
    if z.size == 0:
        return {
            "top1_idx": 0,
            "top1_prob": 0.0,
            "top2_idx": 0,
            "top2_prob": 0.0,
            "prob_margin": 0.0,
            "logit_margin": 0.0,
            "entropy": 0.0,
            "norm_entropy": 0.0,
            "top1_token": "",
            "top2_token": "",
        }

    z_max = float(np.max(z))
    exp_z = np.exp(z - z_max)
    probs = exp_z / float(np.sum(exp_z))

    if z.size == 1:
        top1_idx, top2_idx = 0, 0
        top1_prob, top2_prob = 1.0, 0.0
        logit_margin = float("inf")
    else:
        top_two = np.argpartition(z, -2)[-2:]
        top_two = top_two[np.argsort(z[top_two])[::-1]]
        top1_idx = int(top_two[0])
        top2_idx = int(top_two[1])
        top1_prob = float(probs[top1_idx])
        top2_prob = float(probs[top2_idx])
        logit_margin = float(z[top1_idx] - z[top2_idx])

    entropy = float(-np.sum(probs * np.log(probs + 1e-12)))
    norm_entropy = float(entropy / math.log(z.size)) if z.size > 1 else 0.0

    top1_token = inv_vocab.get(top1_idx, str(top1_idx)) if inv_vocab is not None else str(top1_idx)
    top2_token = inv_vocab.get(top2_idx, str(top2_idx)) if inv_vocab is not None else str(top2_idx)
    return {
        "top1_idx": top1_idx,
        "top1_prob": round(top1_prob, 6),
        "top2_idx": top2_idx,
        "top2_prob": round(top2_prob, 6),
        "prob_margin": round(top1_prob - top2_prob, 6),
        "logit_margin": round(logit_margin, 6) if math.isfinite(logit_margin) else 999.0,
        "entropy": round(entropy, 6),
        "norm_entropy": round(norm_entropy, 6),
        "top1_token": top1_token,
        "top2_token": top2_token,
    }


def _split_confs_into_bars(confs: list[SymbolConfidence]) -> list[list[SymbolConfidence]]:
    bars: list[list[SymbolConfidence]] = []
    cur: list[SymbolConfidence] = []
    has_content = False
    for item in confs:
        if item.is_barline:
            if has_content:
                bars.append(cur)
                cur = []
                has_content = False
            continue
        if item.is_note or item.is_rest:
            has_content = True
        cur.append(item)
    if has_content and cur:
        bars.append(cur)
    return bars


def aggregate_measure_confidence(
    staff_symbol_runs: list[tuple[int, list[SymbolConfidence]]],
    *,
    start_measure: int = 1,
    pitch_margin_threshold: float = 0.25,
    lift_margin_threshold: float = 0.35,
    rhythm_margin_threshold: float = 0.25,
    min_prob_threshold: float = 0.68,
    high_accidental_count: int = 4,
) -> dict[str, Any]:
    """Aggregate per symbol confidences into per measure diagnostics and uncertain token hints."""
    measures: list[MeasureConfidence] = []
    cur_measure = int(start_measure)

    for staff_index, confs in staff_symbol_runs:
        bars = _split_confs_into_bars(confs)
        for bar_tokens in bars:
            note_tokens = [(idx, tok) for idx, tok in enumerate(bar_tokens) if tok.is_note]
            rhythm_tokens = [tok for tok in bar_tokens if tok.is_note or tok.is_rest]
            if not rhythm_tokens:
                continue

            if note_tokens:
                min_pitch_prob = min(t.pitch_prob for _, t in note_tokens)
                min_pitch_margin = min(t.pitch_margin for _, t in note_tokens)
                mean_pitch_entropy = sum(t.pitch_entropy for _, t in note_tokens) / len(note_tokens)
                min_lift_prob = min(t.lift_prob for _, t in note_tokens)
                min_lift_margin = min(t.lift_margin for _, t in note_tokens)
                acc_count = sum(1 for _, t in note_tokens if t.lift in EXPLICIT_ACCIDENTALS)
            else:
                min_pitch_prob = 1.0
                min_pitch_margin = 1.0
                mean_pitch_entropy = 0.0
                min_lift_prob = 1.0
                min_lift_margin = 1.0
                acc_count = 0

            min_rhythm_prob = min(t.rhythm_prob for t in rhythm_tokens)
            min_rhythm_margin = min(t.rhythm_margin for t in rhythm_tokens)

            reasons: list[str] = []
            if note_tokens and (min_pitch_margin < pitch_margin_threshold or min_pitch_prob < min_prob_threshold):
                reasons.append("LOW_PITCH_CONFIDENCE")
            if note_tokens and (min_lift_margin < lift_margin_threshold or min_lift_prob < min_prob_threshold):
                reasons.append("LOW_ACCIDENTAL_CONFIDENCE")
            if min_rhythm_margin < rhythm_margin_threshold or min_rhythm_prob < min_prob_threshold:
                reasons.append("LOW_RHYTHM_CONFIDENCE")
            if acc_count >= high_accidental_count:
                reasons.append("HIGH_ACCIDENTAL_DENSITY")

            ranked = sorted(
                note_tokens,
                key=lambda pair: (min(pair[1].pitch_margin, pair[1].lift_margin), min(pair[1].pitch_prob, pair[1].lift_prob)),
            )
            uncertain: list[dict[str, Any]] = []
            for tok_idx, tok in ranked[:5]:
                if (
                    tok.pitch_margin < pitch_margin_threshold
                    or tok.lift_margin < lift_margin_threshold
                    or tok.pitch_prob < min_prob_threshold
                    or tok.lift_prob < min_prob_threshold
                ):
                    uncertain.append({
                        "token_index": tok_idx,
                        "rhythm": tok.rhythm,
                        "pitch": tok.pitch,
                        "top2_pitch": tok.top2_pitch,
                        "pitch_prob": round(tok.pitch_prob, 4),
                        "pitch_margin": round(tok.pitch_margin, 4),
                        "lift": tok.lift,
                        "top2_lift": tok.top2_lift,
                        "lift_prob": round(tok.lift_prob, 4),
                        "lift_margin": round(tok.lift_margin, 4),
                    })

            measures.append(
                MeasureConfidence(
                    measure=cur_measure,
                    staff_index=int(staff_index),
                    note_count=len(note_tokens),
                    accidental_count=acc_count,
                    min_pitch_prob=round(min_pitch_prob, 4),
                    min_pitch_margin=round(min_pitch_margin, 4),
                    mean_pitch_entropy=round(mean_pitch_entropy, 4),
                    min_lift_prob=round(min_lift_prob, 4),
                    min_lift_margin=round(min_lift_margin, 4),
                    min_rhythm_prob=round(min_rhythm_prob, 4),
                    min_rhythm_margin=round(min_rhythm_margin, 4),
                    flagged_reasons=reasons,
                    uncertain_tokens=uncertain,
                )
            )
            cur_measure += 1

    flagged = [m.measure for m in measures if m.flagged_reasons]
    return {
        "version": 1,
        "total_measures": len(measures),
        "flagged_measure_count": len(flagged),
        "flagged_measures": flagged,
        "measures": [m.to_dict() for m in measures],
    }


def _vertical_ink_profile(gray_staff: Any) -> Any:
    import numpy as np

    arr = np.asarray(gray_staff)
    if arr.ndim == 3:
        arr = arr.mean(axis=2)
    h, w = arr.shape[:2]
    y0 = max(0, int(h * 0.25))
    y1 = min(h, max(y0 + 1, int(h * 0.75)))
    band = arr[y0:y1, :] < 185
    profile = band.mean(axis=0).astype(np.float64)
    if w >= 5:
        kernel = np.ones(5, dtype=np.float64) / 5.0
        profile = np.convolve(profile, kernel, mode="same")
    return profile


def find_staff_split_columns(
    gray_staff: Any,
    *,
    target_slices: int = 2,
    header_ratio: float = 0.11,
    overlap_ratio: float = 0.16,
) -> tuple[int, list[tuple[int, int]]]:
    """Compute a clef/key header boundary and overlapping horizontal slice spans."""
    import numpy as np

    arr = np.asarray(gray_staff)
    _, w = arr.shape[:2]
    n_slices = max(2, int(target_slices))
    if w < 120:
        return 0, [(0, w)]

    profile = _vertical_ink_profile(arr)
    base_header = max(24, min(int(w * header_ratio), int(w * 0.18)))
    # Refine header_end_x slightly rightward into the nearest low ink gap
    hdr_hi = min(int(w * 0.22), base_header + max(16, int(w * 0.04)))
    if hdr_hi > base_header:
        header_end_x = base_header + int(np.argmin(profile[base_header:hdr_hi]))
    else:
        header_end_x = base_header

    overlap_px = max(24, int(w * overlap_ratio))
    interior_cuts: list[int] = []
    search_radius = max(24, int(w * 0.07))
    for i in range(1, n_slices):
        ideal = int((w * i) / n_slices)
        lo = max(header_end_x + 20, ideal - search_radius)
        hi = min(w - 20, ideal + search_radius)
        if hi <= lo:
            cut_x = max(header_end_x + 20, min(w - 20, ideal))
        else:
            cut_x = lo + int(np.argmin(profile[lo:hi]))
        interior_cuts.append(cut_x)

    slices: list[tuple[int, int]] = []
    for idx in range(n_slices):
        if idx == 0:
            x0 = 0
        else:
            x0 = max(header_end_x, interior_cuts[idx - 1] - overlap_px // 2)
        if idx == n_slices - 1:
            x1 = w
        else:
            x1 = min(w, interior_cuts[idx] + overlap_px // 2)
        if x1 > x0:
            slices.append((x0, x1))

    return header_end_x, slices


def build_prefixed_slice(
    gray_staff: Any,
    header_end_x: int,
    x0: int,
    x1: int,
    pad_px: int = 12,
) -> Any:
    """Return a slice image, prepending the staff clef/key header for slices after the first."""
    import numpy as np

    arr = np.asarray(gray_staff)
    if x0 <= 0 or header_end_x <= 0:
        return arr[:, :x1].copy()

    header = arr[:, :header_end_x]
    body = arr[:, x0:x1]
    pad_shape = (arr.shape[0], max(0, int(pad_px))) + arr.shape[2:]
    white_pad = np.full(pad_shape, 255, dtype=arr.dtype)
    if white_pad.shape[1] > 0:
        return np.concatenate([header, white_pad, body], axis=1)
    return np.concatenate([header, body], axis=1)


def _split_slice_header_and_bars(
    symbols: list[Any],
    confs: list[SymbolConfidence],
) -> tuple[list[tuple[Any, SymbolConfidence]], list[list[tuple[Any, SymbolConfidence]]]]:
    pairs = list(zip(symbols, confs))
    header: list[tuple[Any, SymbolConfidence]] = []
    idx = 0
    while idx < len(pairs):
        sym, conf = pairs[idx]
        r = str(getattr(sym, "rhythm", conf.rhythm))
        if r.startswith(("note", "rest", "measureRest")) or r in BARLINE_TOKENS:
            break
        header.append((sym, conf))
        idx += 1

    bars: list[list[tuple[Any, SymbolConfidence]]] = []
    cur: list[tuple[Any, SymbolConfidence]] = []
    has_content = False
    while idx < len(pairs):
        sym, conf = pairs[idx]
        r = str(getattr(sym, "rhythm", conf.rhythm))
        if r in BARLINE_TOKENS:
            if has_content:
                cur.append((sym, conf))
                bars.append(cur)
                cur = []
                has_content = False
        else:
            if r.startswith(("note", "rest", "measureRest")):
                has_content = True
            cur.append((sym, conf))
        idx += 1
    if has_content and cur:
        bars.append(cur)
    return header, bars


def _bar_note_signature(bar: list[tuple[Any, SymbolConfidence]]) -> list[tuple[str, str]]:
    sig: list[tuple[str, str]] = []
    for sym, conf in bar:
        r = str(getattr(sym, "rhythm", conf.rhythm))
        if r.startswith(("note", "rest")):
            p = str(getattr(sym, "pitch", conf.pitch))
            sig.append((r, p))
    return sig


def _bar_similarity(bar_a: list[tuple[Any, SymbolConfidence]], bar_b: list[tuple[Any, SymbolConfidence]]) -> float:
    from difflib import SequenceMatcher

    sa = _bar_note_signature(bar_a)
    sb = _bar_note_signature(bar_b)
    if not sa or not sb:
        return 0.0
    return SequenceMatcher(None, sa, sb).ratio()


def _bar_mean_confidence(bar: list[tuple[Any, SymbolConfidence]]) -> float:
    scores = [min(conf.pitch_prob, conf.lift_prob) for _, conf in bar if conf.is_note]
    if not scores:
        scores = [conf.rhythm_prob for _, conf in bar if conf.is_rest]
    return (sum(scores) / len(scores)) if scores else 0.0


def merge_sliced_staff_runs(
    slice_runs: list[tuple[list[Any], list[SymbolConfidence]]],
    *,
    similarity_threshold: float = 0.45,
) -> tuple[list[Any], list[SymbolConfidence]]:
    """Merge overlapping staff slice outputs, keeping the higher confidence version of duplicate bars."""
    if not slice_runs:
        return [], []
    if len(slice_runs) == 1:
        return list(slice_runs[0][0]), list(slice_runs[0][1])

    first_header, merged_bars = _split_slice_header_and_bars(*slice_runs[0])
    for syms, confs in slice_runs[1:]:
        _, next_bars = _split_slice_header_and_bars(syms, confs)
        if not next_bars:
            continue
        if not merged_bars:
            merged_bars = next_bars
            continue

        best_k = 0
        best_score = -1.0
        max_k = min(2, len(merged_bars), len(next_bars))
        for k in range(1, max_k + 1):
            sims = [
                _bar_similarity(merged_bars[-k + j], next_bars[j])
                for j in range(k)
            ]
            avg_sim = sum(sims) / k
            if avg_sim >= similarity_threshold and avg_sim > best_score:
                best_k = k
                best_score = avg_sim

        if best_k > 0:
            for j in range(best_k):
                left_idx = len(merged_bars) - best_k + j
                left_conf = _bar_mean_confidence(merged_bars[left_idx])
                right_conf = _bar_mean_confidence(next_bars[j])
                # Break ties in favor of the interior non edge bar from the next slice
                if right_conf >= left_conf:
                    merged_bars[left_idx] = next_bars[j]
            merged_bars.extend(next_bars[best_k:])
        else:
            merged_bars.extend(next_bars)

    out_syms: list[Any] = [s for s, _ in first_header]
    out_confs: list[SymbolConfidence] = [c for _, c in first_header]
    for bar in merged_bars:
        for s, c in bar:
            out_syms.append(s)
            out_confs.append(c)
    return out_syms, out_confs


def run_homr_with_diagnostics(
    image_paths: list[Path],
    out_dir: Path,
    *,
    adaptive_slice: bool = True,
    solo_mode: bool = False,
    preprocess: bool = False,
    max_slice_aspect: float = 6.8,
    min_slice_width: int = 1500,
    progress_cb: Callable[[str, int, int], None] | None = None,
) -> tuple[list[Path], dict[str, Any]]:
    """Run homr in process with logit confidence tracking, optional adaptive slicing, and solo mode."""
    import numpy as np
    from homr import main as homr_main
    from homr import staff_parsing as homr_sp
    from homr import staff_parsing_tromr as homr_spt
    from homr.music_xml_generator import XmlGeneratorArguments
    from homr.staff_dewarping import dewarp_staff_image
    from homr.transformer import decoder_inference as homr_di

    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "_homr_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    # Shared state captured across decoder calls inside this invocation
    last_decoder_confs: list[SymbolConfidence] = []
    all_staff_runs: list[tuple[int, list[SymbolConfidence]]] = []
    sliced_staves = 0
    total_staves = 0
    skipped_ossia = 0
    staff_heights: list[float] = []

    orig_generate = homr_di.ScoreDecoder.generate
    orig_parse_staff_image = homr_sp.parse_staff_image

    def instrumented_generate(self: Any, start_tokens: Any, nonote_tokens: Any, **kwargs: Any) -> list[Any]:
        from homr.transformer.vocabulary import EncodedSymbol

        nonlocal last_decoder_confs
        if len(start_tokens.shape) == 1:
            start_tokens = start_tokens[None, :]

        out_rhythm = start_tokens
        out_pitch = nonote_tokens
        out_lift = nonote_tokens
        out_articulations = nonote_tokens
        out_slurs = nonote_tokens
        cache, kv_input_names, kv_output_names = self.init_cache()
        output_names = self.output_names + kv_output_names
        context = kwargs["context"]
        context_reduced = kwargs["context"][:, :1]

        symbols: list[Any] = []
        confs: list[SymbolConfidence] = []

        for step in range(self.max_seq_len):
            x_lift = out_lift[:, -1:]
            x_pitch = out_pitch[:, -1:]
            x_rhythm = out_rhythm[:, -1:]
            x_articulations = out_articulations[:, -1:]
            x_slurs = out_slurs[:, -1:]

            step_context = context if step == 0 else context_reduced

            self.io_binding.bind_cpu_input("rhythms", x_rhythm)
            self.io_binding.bind_cpu_input("pitchs", x_pitch)
            self.io_binding.bind_cpu_input("lifts", x_lift)
            self.io_binding.bind_cpu_input("articulations", x_articulations)
            self.io_binding.bind_cpu_input("slurs", x_slurs)
            self.io_binding.bind_cpu_input("context", step_context)
            self.io_binding.bind_cpu_input("cache_len", np.array([step], dtype=np.int64))
            for name, cache_val in zip(kv_input_names, cache, strict=True):
                self.io_binding.bind_ortvalue_input(name, cache_val)
            for name in output_names:
                self.io_binding.bind_output(name, self.device, self.device_id)

            self.net.run_with_iobinding(iobinding=self.io_binding)
            outputs = self.io_binding.get_outputs()
            cache = outputs[7:]

            rhythmsp = outputs[0].numpy()
            pitchsp = outputs[1].numpy()
            liftsp = outputs[2].numpy()
            positionsp = outputs[3].numpy()
            articulationsp = outputs[4].numpy()
            slursp = outputs[5].numpy()
            attention = outputs[6].numpy()

            r_conf = compute_head_confidence(rhythmsp[:, -1, :].reshape(-1), self.inv_rhythm_vocab)
            p_conf = compute_head_confidence(pitchsp[:, -1, :].reshape(-1), self.inv_pitch_vocab)
            l_conf = compute_head_confidence(liftsp[:, -1, :].reshape(-1), self.inv_lift_vocab)

            rhythm_sample = np.array([[r_conf["top1_idx"]]])
            pitch_sample = np.array([[p_conf["top1_idx"]]])
            lift_sample = np.array([[l_conf["top1_idx"]]])
            articulation_sample = np.array([[int(articulationsp[:, -1, :].argmax())]])
            slur_sample = np.array([[int(slursp[:, -1, :].argmax())]])
            position_sample = np.array([[int(positionsp[:, -1, :].argmax())]])

            if rhythm_sample[0][0] == self.eos_token:
                break

            r_tok = homr_di.detokenize(rhythm_sample, self.inv_rhythm_vocab)[0]
            p_tok = homr_di.detokenize(pitch_sample, self.inv_pitch_vocab)[0]
            l_tok = homr_di.detokenize(lift_sample, self.inv_lift_vocab)[0]
            a_tok = homr_di.detokenize(articulation_sample, self.inv_articulation_vocab)[0]
            s_tok = homr_di.detokenize(slur_sample, self.inv_slur_vocab)[0]
            pos_tok = homr_di.detokenize(position_sample, self.inv_position_vocab)[0]

            symbols.append(
                EncodedSymbol(
                    rhythm=r_tok,
                    pitch=p_tok,
                    lift=l_tok,
                    articulation=a_tok,
                    slur=s_tok,
                    position=pos_tok,
                    coordinates=attention,
                )
            )
            confs.append(
                SymbolConfidence(
                    rhythm=r_tok,
                    pitch=p_tok,
                    lift=l_tok,
                    rhythm_prob=r_conf["top1_prob"],
                    rhythm_margin=r_conf["prob_margin"],
                    pitch_prob=p_conf["top1_prob"],
                    pitch_margin=p_conf["prob_margin"],
                    pitch_entropy=p_conf["entropy"],
                    top2_pitch=p_conf["top2_token"],
                    lift_prob=l_conf["top1_prob"],
                    lift_margin=l_conf["prob_margin"],
                    lift_entropy=l_conf["entropy"],
                    top2_lift=l_conf["top2_token"],
                )
            )

            out_lift = np.concatenate((out_lift, lift_sample), axis=-1)
            out_pitch = np.concatenate((out_pitch, pitch_sample), axis=-1)
            out_rhythm = np.concatenate((out_rhythm, rhythm_sample), axis=-1)
            out_articulations = np.concatenate((out_articulations, articulation_sample), axis=-1)
            out_slurs = np.concatenate((out_slurs, slur_sample), axis=-1)

        last_decoder_confs = confs
        return symbols

    def instrumented_parse_staff_image(
        debug: Any,
        index: int,
        staff: Any,
        image: Any,
        regions: Any,
        config: Any,
        page_to_input_image: Any = homr_sp.identity,
    ) -> list[Any]:
        nonlocal last_decoder_confs, sliced_staves, total_staves, skipped_ossia
        total_staves += 1

        staff_h = max(1.0, float(staff.max_y - staff.min_y))
        if solo_mode:
            if staff_heights:
                med_h = float(np.median(staff_heights))
                if staff_h < 0.72 * med_h:
                    skipped_ossia += 1
                    return []
            staff_heights.append(staff_h)
            if hasattr(staff, "is_grandstaff") and staff.is_grandstaff:
                staff.is_grandstaff = False

        # Dewarp at full resolution to measure real aspect ratio before 1280x256 squashing
        if adaptive_slice:
            region = homr_sp._calculate_region(staff, regions)
            crop_pad = np.array(region) + np.array([-10, -50, 10, 50])
            full_crop, top_left1 = homr_sp.crop_image_and_return_new_top(image, *crop_pad)
            region_inner = np.array(region) - np.array([*top_left1, *top_left1])
            dewarp_staff = homr_sp._dewarp_staff(staff, None, top_left1, 1.0)
            dewarp = dewarp_staff_image(full_crop, dewarp_staff, index, debug)
            dewarped = dewarp.dewarp(full_crop)
            dewarped, _ = homr_sp.crop_image_and_return_new_top(dewarped, *region_inner)
            dewarped = homr_sp.remove_black_contours_at_edges_of_image(dewarped, staff.average_unit_size)
            dh, dw = dewarped.shape[:2]
            aspect = float(dw) / max(1.0, float(dh))
            if dw >= min_slice_width and aspect >= max_slice_aspect:
                target_slices = 2 if aspect < 11.5 else 3
                header_end_x, spans = find_staff_split_columns(dewarped, target_slices=target_slices)
                if len(spans) > 1:
                    slice_runs: list[tuple[list[Any], list[SymbolConfidence]]] = []
                    for x0, x1 in spans:
                        s_img = build_prefixed_slice(dewarped, header_end_x, x0, x1)
                        canvas = homr_sp.add_image_into_tr_omr_canvas(s_img)
                        last_decoder_confs = []
                        s_syms = homr_spt.parse_staff_tromr(staff_image=canvas, staff=staff, config=config)
                        s_confs = list(last_decoder_confs)
                        if len(s_confs) != len(s_syms):
                            # Pad or trim defensively if grandstaff filtering removed lower symbols
                            s_confs = (
                                [c for c in s_confs if c.rhythm in {s.rhythm for s in s_syms}][: len(s_syms)]
                                if len(s_confs) > len(s_syms)
                                else s_confs
                            )
                        slice_runs.append((s_syms, s_confs))
                    merged_syms, merged_confs = merge_sliced_staff_runs(slice_runs)
                    sliced_staves += 1
                    all_staff_runs.append((index, merged_confs))
                    return merged_syms

        # Standard single canvas path with full confidence capture
        last_decoder_confs = []
        result = orig_parse_staff_image(debug, index, staff, image, regions, config, page_to_input_image)
        captured = list(last_decoder_confs)
        if len(captured) > len(result):
            # When non grandstaff filtering removes lower symbols, align conservatively by rhythm
            r_iter = iter(result)
            cur = next(r_iter, None)
            aligned: list[SymbolConfidence] = []
            for conf in captured:
                if cur is not None and conf.rhythm == cur.rhythm:
                    aligned.append(conf)
                    cur = next(r_iter, None)
            captured = aligned
        all_staff_runs.append((index, captured))
        return result

    collected: list[Path] = []
    with contextlib.ExitStack():
        homr_di.ScoreDecoder.generate = instrumented_generate
        homr_sp.parse_staff_image = instrumented_parse_staff_image
        try:
            import os

            from homr.segmentation.config import segnet_path_onnx, segnet_path_onnx_fp16
            from homr.transformer.configs import Config as HomrConfig

            t_cfg = HomrConfig()
            segnet_use_gpu = os.path.exists(segnet_path_onnx_fp16) and not os.path.exists(segnet_path_onnx)
            transformer_use_gpu = (
                os.path.exists(t_cfg.filepaths.encoder_path_fp16)
                and os.path.exists(t_cfg.filepaths.decoder_path_fp16)
                and not os.path.exists(t_cfg.filepaths.encoder_path)
            )
            proc_cfg = homr_main.ProcessingConfig(
                enable_debug=False,
                enable_cache=False,
                write_staff_positions=False,
                read_staff_positions=False,
                selected_staff=-1,
                transformer_use_gpu=transformer_use_gpu,
                segnet_use_gpu=segnet_use_gpu,
                coreml_encoder=False,
                title_detection=False,
            )
            xml_args = XmlGeneratorArguments()
            total_pages = len(image_paths)
            for idx, img in enumerate(image_paths, start=1):
                if progress_cb is not None:
                    progress_cb("recognizing", idx, total_pages)
                staged = work_dir / f"page-{idx:04d}_{img.name}"
                if preprocess:
                    preprocess_scan_image(img, staged)
                else:
                    shutil.copy2(img, staged)
                homr_main.process_image(str(staged), proc_cfg, xml_args)
                for cand in (
                    staged.with_suffix(".musicxml"),
                    staged.with_suffix(".xml"),
                    work_dir / f"{staged.stem}.musicxml",
                    work_dir / f"{staged.stem}.xml",
                ):
                    if cand.exists():
                        dest = out_dir / f"page-{idx:04d}_{img.stem}{cand.suffix}"
                        if cand.suffix.lower() in (".musicxml", ".xml"):
                            dest.write_text(
                                postprocess_homr_musicxml(cand.read_text(encoding="utf-8")),
                                encoding="utf-8",
                            )
                        elif cand.resolve() != dest.resolve():
                            shutil.copy2(cand, dest)
                        collected.append(dest)
                        break
        finally:
            homr_di.ScoreDecoder.generate = orig_generate
            homr_sp.parse_staff_image = orig_parse_staff_image

    if not collected:
        raise RuntimeError(f"Instrumented homr completed without producing MusicXML in {out_dir}")

    report = aggregate_measure_confidence(all_staff_runs, start_measure=1)
    report["diagnostics"] = {
        "total_staves": total_staves,
        "sliced_staves": sliced_staves,
        "skipped_ossia": skipped_ossia,
        "adaptive_slice": adaptive_slice,
        "solo_mode": solo_mode,
        "preprocess": preprocess,
    }
    conf_path = out_dir / "omr_confidence.json"
    conf_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return collected, report
