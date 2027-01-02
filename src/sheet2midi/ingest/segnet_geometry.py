"""SegNet 2D notehead ink and ledger line geometry oracle for homr (zero LLM)."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

_NOTE_LETTERS = ("C", "D", "E", "F", "G", "A", "B")
_LETTER_TO_INDEX = {letter: idx for idx, letter in enumerate(_NOTE_LETTERS)}
_PITCH_TOKEN_RE = re.compile(r"^([A-G])(\d+)$")

# Diatonic index (octave * 7 + letter_index) of the bottom line (line 1) for each homr clef.
_CLEF_BOTTOM_LINE_DIATONIC: dict[str, int] = {
    "clef_G2": 4 * 7 + 2,  # E4
    "clef_G2_8va": 4 * 7 + 2,
    "clef_G2_8vb": 4 * 7 + 2,
    "clef_G1": 4 * 7 + 4,  # G4
    "clef_F4": 2 * 7 + 4,  # G2
    "clef_F4_8va": 2 * 7 + 4,
    "clef_F4_8vb": 2 * 7 + 4,
    "clef_F3": 2 * 7 + 6,  # B2
    "clef_F5": 2 * 7 + 2,  # E2
    "clef_C1": 4 * 7 + 0,  # C4
    "clef_C2": 3 * 7 + 5,  # A3
    "clef_C3": 3 * 7 + 3,  # F3
    "clef_C4": 3 * 7 + 1,  # D3
    "clef_C5": 2 * 7 + 6,  # B2
}


@dataclass
class SegNetBlob:
    """Connected component extracted from raw SegNet notehead mask in page and canvas space."""

    px: float
    py: float
    cx: float
    cy: float
    bw: float
    bh: float
    area: float
    unit_p: float
    is_lower: bool
    diatonic_step: float
    isolated: bool
    clipped: bool


def pitch_to_diatonic_step(pitch: str, clef: str) -> int | None:
    """Convert a homr written pitch token (e.g. 'C1', 'D5') to diatonic steps above bottom staff line."""
    m = _PITCH_TOKEN_RE.match((pitch or "").strip())
    if not m:
        return None
    bottom = _CLEF_BOTTOM_LINE_DIATONIC.get(clef)
    if bottom is None:
        return None
    letter = m.group(1)
    octave = int(m.group(2))
    diatonic = octave * 7 + _LETTER_TO_INDEX[letter]
    return diatonic - bottom


def diatonic_step_to_pitch(step: int, clef: str) -> str | None:
    """Convert integer diatonic steps above bottom staff line into a homr pitch token."""
    bottom = _CLEF_BOTTOM_LINE_DIATONIC.get(clef)
    if bottom is None:
        return None
    diatonic = bottom + int(step)
    if diatonic < 0 or diatonic >= 10 * 7:
        return None
    octave, letter_idx = divmod(diatonic, 7)
    return f"{_NOTE_LETTERS[letter_idx]}{octave}"


def ledger_lines_for_step(step: int) -> int:
    """Return number of ledger lines required for a diatonic step (0..8 are inside the 5 line staff)."""
    if step <= -2:
        return (-step) // 2
    if step >= 10:
        return (step - 8) // 2
    return 0


def _extract_symbol_xy(symbol: Any) -> tuple[float, float] | None:
    import numpy as np

    coords = getattr(symbol, "coordinates", None)
    if coords is None:
        return None
    flat = np.asarray(coords, dtype=np.float64).reshape(-1)
    if flat.size < 2 or math.isnan(float(flat[0])) or math.isnan(float(flat[1])):
        return None
    return float(flat[0]), float(flat[1])


def _normalize_grid(staff: Any) -> tuple[list[tuple[float, list[float]]], bool]:
    """Return sorted (x, y_lines) grid points and whether the staff is a 10 line grand staff."""
    raw_grid = getattr(staff, "grid", None) or []
    pts_10: list[tuple[float, list[float]]] = []
    pts_5: list[tuple[float, list[float]]] = []
    for p in raw_grid:
        ys = sorted(float(v) for v in getattr(p, "y", []))
        x = float(getattr(p, "x", 0.0))
        if len(ys) == 10:
            pts_10.append((x, ys))
        elif len(ys) == 5:
            pts_5.append((x, ys))

    is_grand = bool(getattr(staff, "is_grandstaff", False)) and len(pts_10) > 0
    if is_grand or (len(pts_10) >= len(pts_5) and len(pts_10) > 0):
        pts_10.sort(key=lambda item: item[0])
        return pts_10, True
    pts_5.sort(key=lambda item: item[0])
    return pts_5, False


def _interpolate_grid_ys(grid_pts: list[tuple[float, list[float]]], x: float) -> list[float]:
    if len(grid_pts) == 1 or x <= grid_pts[0][0]:
        return list(grid_pts[0][1])
    if x >= grid_pts[-1][0]:
        return list(grid_pts[-1][1])
    lo = 0
    hi = len(grid_pts) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if grid_pts[mid][0] <= x:
            lo = mid
        else:
            hi = mid
    x0, y0 = grid_pts[lo]
    x1, y1 = grid_pts[hi]
    if abs(x1 - x0) < 1e-6:
        return list(y0)
    t = (x - x0) / (x1 - x0)
    return [a + t * (b - a) for a, b in zip(y0, y1)]


def compute_true_staff_units(staff: Any) -> tuple[float, float, bool]:
    """Compute true single staff line spacing (upper_unit, lower_unit, is_grand).

    Never relies on Staff.average_unit_size, which averages across the inter staff gap on
    merged 10 line grand staves.
    """
    import numpy as np

    grid_pts, is_grand = _normalize_grid(staff)
    if not grid_pts:
        fallback = float(getattr(staff, "average_unit_size", 10.0) or 10.0)
        return max(1.0, fallback), max(1.0, fallback), False

    upper_diffs = [float(np.median(np.diff(ys[:5]))) for _, ys in grid_pts]
    unit_upper = max(1.0, float(np.median(upper_diffs)))
    if is_grand:
        lower_diffs = [float(np.median(np.diff(ys[5:10]))) for _, ys in grid_pts]
        unit_lower = max(1.0, float(np.median(lower_diffs)))
        return unit_upper, unit_lower, True
    return unit_upper, unit_upper, False


def fit_page_to_canvas_affine(orig_staff: Any, transformed_staff: Any) -> Any | None:
    """Fit a 2x3 affine matrix mapping page (px, py) to TrOMR canvas (cx, cy) via staff grids."""
    import numpy as np

    orig_grid = getattr(orig_staff, "grid", None) or []
    tr_grid = getattr(transformed_staff, "grid", None) or []
    if not orig_grid or len(orig_grid) != len(tr_grid):
        return None

    src_pts: list[list[float]] = []
    dst_pts: list[list[float]] = []
    for op, tp in zip(orig_grid, tr_grid):
        oys = sorted(float(v) for v in getattr(op, "y", []))
        tys = sorted(float(v) for v in getattr(tp, "y", []))
        if len(oys) != len(tys) or not oys:
            continue
        ox = float(getattr(op, "x", 0.0))
        tx = float(getattr(tp, "x", 0.0))
        for oy, ty in zip(oys, tys):
            src_pts.append([ox, oy, 1.0])
            dst_pts.append([tx, ty])

    if len(src_pts) < 3:
        return None
    A = np.asarray(src_pts, dtype=np.float64)
    B = np.asarray(dst_pts, dtype=np.float64)
    try:
        sol, _, rank, _ = np.linalg.lstsq(A, B, rcond=None)
    except np.linalg.LinAlgError:
        return None
    if rank < 3:
        return None
    return sol.T  # shape (2, 3)


def measure_blob_diatonic_step(blob: SegNetBlob | tuple[float, float], orig_staff: Any, is_lower: bool) -> float:
    """Evaluate continuous diatonic step relative to the local 5 line StaffPoint in page space."""
    import numpy as np

    if isinstance(blob, SegNetBlob):
        px, py = blob.px, blob.py
    else:
        px, py = float(blob[0]), float(blob[1])

    grid_pts, is_grand = _normalize_grid(orig_staff)
    if not grid_pts:
        return 0.0
    ys = _interpolate_grid_ys(grid_pts, px)
    five_lines = ys[5:10] if (is_lower and is_grand and len(ys) == 10) else ys[:5]
    local_u = max(1.0, float(np.median(np.diff(five_lines))))
    y_bottom_line = float(five_lines[4])
    return 2.0 * (y_bottom_line - py) / local_u


def extract_staff_notehead_blobs(
    notehead_mask: Any,
    orig_staff: Any,
    transformed_staff: Any,
    region: Any,
    *,
    regions: Any | None = None,
    ledger_search_units: float = 7.5,
) -> list[SegNetBlob]:
    """Extract filtered SegNet notehead connected components in page and canvas space."""
    import cv2
    import numpy as np

    if notehead_mask is None:
        return []
    mask = np.asarray(notehead_mask)
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    if mask.ndim != 2 or mask.size == 0:
        return []

    grid_pts, is_grand = _normalize_grid(orig_staff)
    if not grid_pts:
        return []
    affine = fit_page_to_canvas_affine(orig_staff, transformed_staff)
    if affine is None:
        return []

    unit_upper, unit_lower, _ = compute_true_staff_units(orig_staff)
    max_u = max(unit_upper, unit_lower)
    img_h, img_w = mask.shape[:2]

    min_x = float(getattr(orig_staff, "min_x", grid_pts[0][0]))
    max_x = float(getattr(orig_staff, "max_x", grid_pts[-1][0]))
    min_y = float(getattr(orig_staff, "min_y", min(ys[0] for _, ys in grid_pts)))
    max_y = float(getattr(orig_staff, "max_y", max(ys[-1] for _, ys in grid_pts)))

    above_bound = 0.0
    below_bound = float(img_h)
    if regions is not None:
        try:
            above_bound = max(0.0, float(regions.get_start_of_closest_staff_above(orig_staff)))
        except Exception:
            above_bound = 0.0
        try:
            below_bound = min(float(img_h), float(regions.get_start_of_closest_staff_below(orig_staff)))
        except Exception:
            below_bound = float(img_h)

    x0 = max(0, int(math.floor(min_x - 2.0 * max_u)))
    x1 = min(img_w, int(math.ceil(max_x + 2.0 * max_u)))
    y0 = max(0, int(math.floor(max(above_bound, min_y - ledger_search_units * unit_upper))))
    y1 = min(img_h, int(math.ceil(min(below_bound, max_y + ledger_search_units * unit_lower))))
    if x1 <= x0 or y1 <= y0:
        return []

    reg_arr = np.asarray(region, dtype=np.float64).reshape(-1)
    if reg_arr.size < 4:
        return []
    reg_y0 = float(reg_arr[1])
    reg_y1 = float(reg_arr[3])

    crop_bin = (mask[y0:y1, x0:x1] > 0).astype(np.uint8)
    n_labels, _labels, stats, centroids = cv2.connectedComponentsWithStats(crop_bin, connectivity=8)

    blobs: list[SegNetBlob] = []
    for lbl in range(1, n_labels):
        bw = float(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = float(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = float(stats[lbl, cv2.CC_STAT_AREA])
        px = float(x0) + float(centroids[lbl, 0])
        py = float(y0) + float(centroids[lbl, 1])

        local_ys = _interpolate_grid_ys(grid_pts, px)
        if is_grand and len(local_ys) == 10:
            mid_y = 0.5 * (local_ys[4] + local_ys[5])
            is_lower = py >= mid_y
            five_lines = local_ys[5:10] if is_lower else local_ys[:5]
        else:
            is_lower = False
            five_lines = local_ys[:5]

        local_u = max(1.0, float(np.median(np.diff(five_lines))))

        # Filter thin 1px..2px staff line slivers and oversized non notehead blobs.
        if bh < 0.60 * local_u or bw < 0.60 * local_u or area < 0.40 * local_u * local_u:
            continue
        if bh > 6.0 * local_u or bw > 6.0 * local_u:
            continue
        if py < five_lines[0] - ledger_search_units * local_u or py > five_lines[4] + ledger_search_units * local_u:
            continue

        isolated = (bh <= 1.55 * local_u) and (bw <= 2.20 * local_u)
        clipped = (py <= reg_y0 + 0.5 * local_u) or (py >= reg_y1 - 0.5 * local_u)

        cx = float(affine[0, 0] * px + affine[0, 1] * py + affine[0, 2])
        cy = float(affine[1, 0] * px + affine[1, 1] * py + affine[1, 2])
        step = 2.0 * (float(five_lines[4]) - py) / local_u

        blobs.append(
            SegNetBlob(
                px=px,
                py=py,
                cx=cx,
                cy=cy,
                bw=bw,
                bh=bh,
                area=area,
                unit_p=local_u,
                is_lower=is_lower,
                diatonic_step=step,
                isolated=isolated,
                clipped=clipped,
            )
        )

    return blobs


def _active_clefs_by_symbol(symbols: list[Any], is_grand: bool) -> list[tuple[str, bool]]:
    """Return (active_clef, is_lower) for every symbol index in the staff stream."""
    upper_clef = "clef_G2"
    lower_clef = "clef_F4"
    out: list[tuple[str, bool]] = []
    for sym in symbols:
        rhythm = str(getattr(sym, "rhythm", "") or "")
        pos = str(getattr(sym, "position", "") or "")
        is_lower = is_grand and pos.startswith("lower")
        if rhythm.startswith("clef_") and rhythm in _CLEF_BOTTOM_LINE_DIATONIC:
            if is_lower:
                lower_clef = rhythm
            else:
                upper_clef = rhythm
        out.append((lower_clef if is_lower else upper_clef, is_lower))
    return out


def _make_chord_and_octave_symbols(anchor_sym: Any, new_pitch: str, coords: tuple[float, float]) -> tuple[Any, Any]:
    sym_cls = type(anchor_sym)
    chord_tok = sym_cls("chord")
    new_sym = sym_cls(
        rhythm=str(getattr(anchor_sym, "rhythm", "note_4")),
        pitch=new_pitch,
        lift=str(getattr(anchor_sym, "lift", "_")),
        articulation="_",
        slur="_",
        position=str(getattr(anchor_sym, "position", "lower")),
        coordinates=coords,
    )
    if hasattr(new_sym, "_duration"):
        new_sym._duration = None
    return chord_tok, new_sym


def _make_matching_confs(anchor_conf: Any, new_pitch: str) -> tuple[Any, Any]:
    conf_cls = type(anchor_conf)
    chord_conf = conf_cls(
        rhythm="chord",
        pitch=".",
        lift=".",
        rhythm_prob=1.0,
        rhythm_margin=1.0,
        pitch_prob=1.0,
        pitch_margin=1.0,
        pitch_entropy=0.0,
        top2_pitch=".",
        lift_prob=1.0,
        lift_margin=1.0,
        lift_entropy=0.0,
        top2_lift=".",
    )
    new_conf = conf_cls(
        rhythm=str(getattr(anchor_conf, "rhythm", "note_4")),
        pitch=new_pitch,
        lift=str(getattr(anchor_conf, "lift", "_")),
        rhythm_prob=float(getattr(anchor_conf, "rhythm_prob", 0.99)),
        rhythm_margin=float(getattr(anchor_conf, "rhythm_margin", 0.99)),
        pitch_prob=0.99,
        pitch_margin=0.98,
        pitch_entropy=0.01,
        top2_pitch=new_pitch,
        lift_prob=float(getattr(anchor_conf, "lift_prob", 0.99)),
        lift_margin=float(getattr(anchor_conf, "lift_margin", 0.99)),
        lift_entropy=float(getattr(anchor_conf, "lift_entropy", 0.01)),
        top2_lift=str(getattr(anchor_conf, "top2_lift", "_")),
    )
    return chord_conf, new_conf


def apply_segnet_geometry_oracle(
    symbols: list[Any],
    symbol_confs: list[Any],
    orig_staff: Any,
    transformed_staff: Any,
    notehead_mask: Any,
    region: Any,
    *,
    regions: Any | None = None,
    max_pitch_prob: float = 0.95,
    min_step_delta: float = 1.25,
    max_step_delta: float = 4.0,
) -> dict[str, Any]:
    """Run guarded SegNet 2D notehead geometry passes in place on a staff's TrOMR symbols.

    Passes:
    1. Rescue empty pitch notes (`rhythm.startswith('note_')` and `pitch in ('_', '.')`).
    2. Correct deep ledger line pitch errors (`>= 2` ledger lines, `pitch_prob < max_pitch_prob`,
       isolated same side SegNet blob with chord partner vertical bias calibration).
    3. Recover clipped deep octave chord noteheads and report unexplained in canvas X gap blobs.
    """
    edits: list[dict[str, Any]] = []
    unexplained_gaps: list[dict[str, Any]] = []

    if not symbols or notehead_mask is None:
        return {"blob_count": 0, "edits": edits, "unexplained_gap_blobs": unexplained_gaps}

    blobs = extract_staff_notehead_blobs(
        notehead_mask,
        orig_staff,
        transformed_staff,
        region,
        regions=regions,
    )
    if not blobs:
        return {"blob_count": 0, "edits": edits, "unexplained_gap_blobs": unexplained_gaps}

    unit_c_upper, unit_c_lower, is_grand = compute_true_staff_units(transformed_staff)
    has_aligned_confs = len(symbol_confs) == len(symbols)
    clef_info = _active_clefs_by_symbol(symbols, is_grand)

    # Pass 1: rescue empty pitch notes (rhythm='note_*', pitch in ('_', '.')).
    for idx, sym in enumerate(symbols):
        rhythm = str(getattr(sym, "rhythm", "") or "")
        pitch = str(getattr(sym, "pitch", "") or "")
        if not rhythm.startswith("note_") or pitch not in ("_", "."):
            continue
        xy = _extract_symbol_xy(sym)
        if xy is None:
            continue
        cx, cy = xy
        active_clef, is_lower = clef_info[idx]
        unit_c = unit_c_lower if is_lower else unit_c_upper
        conf = symbol_confs[idx] if has_aligned_confs else None
        top2_pitch = str(getattr(conf, "top2_pitch", "") or "") if conf is not None else ""
        top2_step = pitch_to_diatonic_step(top2_pitch, active_clef)

        cands: list[tuple[float, SegNetBlob]] = []
        for b in blobs:
            if not b.isolated or b.is_lower != is_lower:
                continue
            dist = math.hypot(b.cx - cx, b.cy - cy)
            if dist <= 1.8 * unit_c:
                cands.append((dist, b))
        if not cands:
            continue

        chosen: tuple[float, SegNetBlob] | None = None
        if top2_step is not None:
            agreeing = [
                (dist, b)
                for dist, b in cands
                if abs(b.diatonic_step - float(top2_step)) <= 0.65
            ]
            if agreeing:
                chosen = min(agreeing, key=lambda item: item[0])

        if chosen is None:
            nearest_dist, nearest_blob = min(cands, key=lambda item: item[0])
            if nearest_dist <= 1.2 * unit_c and abs(nearest_blob.diatonic_step - round(nearest_blob.diatonic_step)) <= 0.35:
                chosen = (nearest_dist, nearest_blob)

        if chosen is None:
            continue
        dist, blob = chosen
        recovered = diatonic_step_to_pitch(round(blob.diatonic_step), active_clef)
        if not recovered:
            continue
        sym.pitch = recovered
        if conf is not None and hasattr(conf, "pitch"):
            conf.pitch = recovered
        edits.append({
            "kind": "rescue_empty_pitch",
            "symbol_index": idx,
            "old_pitch": pitch,
            "new_pitch": recovered,
            "lift": str(getattr(sym, "lift", "_")),
            "top2_pitch": top2_pitch,
            "dist_units": round(dist / unit_c, 3),
            "measured_step": round(blob.diatonic_step, 3),
        })

    # Precompute pitched note entries for partner calibration and Pass 2/3 matching.
    note_entries: list[dict[str, Any]] = []
    for idx, sym in enumerate(symbols):
        rhythm = str(getattr(sym, "rhythm", "") or "")
        if not rhythm.startswith("note_"):
            continue
        xy = _extract_symbol_xy(sym)
        if xy is None:
            continue
        active_clef, is_lower = clef_info[idx]
        step = pitch_to_diatonic_step(str(getattr(sym, "pitch", "") or ""), active_clef)
        if step is None:
            continue
        conf = symbol_confs[idx] if has_aligned_confs else None
        p_prob = float(getattr(conf, "pitch_prob", 1.0)) if conf is not None else 1.0
        note_entries.append({
            "idx": idx,
            "sym": sym,
            "conf": conf,
            "cx": xy[0],
            "cy": xy[1],
            "clef": active_clef,
            "is_lower": is_lower,
            "step": step,
            "pitch_prob": p_prob,
        })

    # Pass 2: correct deep ledger line pitch errors (>= 2 ledger lines, pitch_prob < max_pitch_prob).
    for entry in note_entries:
        tromr_step: int = entry["step"]
        if ledger_lines_for_step(tromr_step) < 2:
            continue
        if entry["pitch_prob"] >= max_pitch_prob:
            continue

        idx = entry["idx"]
        sym = entry["sym"]
        cx = entry["cx"]
        is_lower = entry["is_lower"]
        active_clef = entry["clef"]
        unit_c = unit_c_lower if is_lower else unit_c_upper

        # Identify isolated blobs already tightly claimed by high confidence chord partners at this X.
        partner_biases: list[float] = []
        claimed_blob_ids: set[int] = set()
        for other in note_entries:
            if other["idx"] == idx or other["is_lower"] != is_lower:
                continue
            if abs(other["cx"] - cx) > 0.8 * unit_c:
                continue
            if other["pitch_prob"] < max_pitch_prob:
                continue
            best_p_blob: tuple[float, int, SegNetBlob] | None = None
            for b_i, b in enumerate(blobs):
                if not b.isolated or b.is_lower != is_lower:
                    continue
                if abs(b.cx - other["cx"]) > 1.2 * unit_c:
                    continue
                step_err = abs(b.diatonic_step - float(other["step"]))
                if step_err <= 0.75 and (best_p_blob is None or step_err < best_p_blob[0]):
                    best_p_blob = (step_err, b_i, b)
            if best_p_blob is not None:
                claimed_blob_ids.add(best_p_blob[1])
                if other["pitch_prob"] >= 0.98:
                    partner_biases.append(best_p_blob[2].diatonic_step - float(other["step"]))

        bias = 0.0
        if partner_biases:
            partner_biases.sort()
            mid = len(partner_biases) // 2
            raw_bias = (
                partner_biases[mid]
                if len(partner_biases) % 2 == 1
                else 0.5 * (partner_biases[mid - 1] + partner_biases[mid])
            )
            bias = max(-0.6, min(0.6, raw_bias))

        # Match to unclaimed isolated same side blob on the same side of the staff.
        cands_p2: list[tuple[float, float, SegNetBlob]] = []
        for b_i, b in enumerate(blobs):
            if b_i in claimed_blob_ids or not b.isolated or b.is_lower != is_lower:
                continue
            if abs(b.cx - cx) > 1.2 * unit_c:
                continue
            if tromr_step <= -4 and b.diatonic_step > -2.0:
                continue
            if tromr_step >= 12 and b.diatonic_step < 10.0:
                continue
            step_cal = b.diatonic_step - bias
            delta = abs(step_cal - float(tromr_step))
            if min_step_delta <= delta <= max_step_delta:
                cands_p2.append((delta, step_cal, b))

        if not cands_p2:
            continue

        # Also check whether an unclaimed isolated blob already agrees closely with tromr_step.
        has_exact_match = any(
            b_i not in claimed_blob_ids
            and b.isolated
            and b.is_lower == is_lower
            and abs(b.cx - cx) <= 1.2 * unit_c
            and abs((b.diatonic_step - bias) - float(tromr_step)) < min_step_delta
            for b_i, b in enumerate(blobs)
        )
        if has_exact_match:
            continue

        delta, step_cal, best_blob = min(cands_p2, key=lambda item: item[0])
        new_step = round(step_cal)
        new_pitch = diatonic_step_to_pitch(new_step, active_clef)
        old_pitch = str(getattr(sym, "pitch", ""))
        if not new_pitch or new_pitch == old_pitch:
            continue

        sym.pitch = new_pitch
        entry["step"] = new_step
        conf = entry["conf"]
        if conf is not None and hasattr(conf, "pitch"):
            conf.pitch = new_pitch
        edits.append({
            "kind": "correct_deep_ledger_pitch",
            "symbol_index": idx,
            "old_pitch": old_pitch,
            "new_pitch": new_pitch,
            "lift": str(getattr(sym, "lift", "_")),
            "pitch_prob": round(entry["pitch_prob"], 4),
            "measured_step": round(best_blob.diatonic_step, 3),
            "calibrated_step": round(step_cal, 3),
            "bias": round(bias, 3),
            "step_delta": round(delta, 3),
        })

    # Pass 3a: recover clipped deep octave chord noteheads.
    splices: list[tuple[int, Any, Any, Any | None, Any | None, dict[str, Any]]] = []
    for b in blobs:
        if not b.isolated or not b.clipped:
            continue
        unit_c = unit_c_lower if b.is_lower else unit_c_upper
        # Confirm no existing TrOMR note on the same staff side already covers this blob.
        already_covered = any(
            e["is_lower"] == b.is_lower
            and (
                math.hypot(b.cx - e["cx"], b.cy - e["cy"]) <= 2.0 * unit_c
                or (abs(b.cx - e["cx"]) <= 1.2 * unit_c and abs(b.diatonic_step - float(e["step"])) <= 1.5)
            )
            for e in note_entries
        )
        if already_covered:
            continue

        # Find an octave anchor note directly above or below within 0.8 * unit_c in X.
        anchor_cands: list[tuple[float, dict[str, Any], float]] = []
        for e in note_entries:
            if e["is_lower"] != b.is_lower:
                continue
            dx = abs(b.cx - e["cx"])
            if dx > 0.8 * unit_c:
                continue
            delta_step = b.diatonic_step - float(e["step"])
            if 6.2 <= abs(delta_step) <= 7.8:
                anchor_cands.append((dx, e, delta_step))
        if not anchor_cands:
            continue

        dx, anchor, delta_step = min(anchor_cands, key=lambda item: item[0])
        octave_shift = -7 if delta_step < 0 else 7
        new_step = int(anchor["step"]) + octave_shift
        new_pitch = diatonic_step_to_pitch(new_step, anchor["clef"])
        if not new_pitch:
            continue

        # Ensure the same octave pitch does not already exist at this X column.
        dup_exists = any(
            e["is_lower"] == b.is_lower
            and abs(e["cx"] - anchor["cx"]) <= 0.8 * unit_c
            and str(getattr(e["sym"], "pitch", "")) == new_pitch
            for e in note_entries
        )
        if dup_exists:
            continue

        chord_sym, new_sym = _make_chord_and_octave_symbols(anchor["sym"], new_pitch, (b.cx, b.cy))
        chord_conf: Any | None = None
        new_conf: Any | None = None
        if has_aligned_confs and anchor["conf"] is not None:
            chord_conf, new_conf = _make_matching_confs(anchor["conf"], new_pitch)

        edit_info = {
            "kind": "recover_clipped_octave",
            "anchor_index": anchor["idx"],
            "anchor_pitch": str(getattr(anchor["sym"], "pitch", "")),
            "new_pitch": new_pitch,
            "lift": str(getattr(anchor["sym"], "lift", "_")),
            "dx_units": round(dx / unit_c, 3),
            "delta_step": round(delta_step, 3),
            "measured_step": round(b.diatonic_step, 3),
        }
        splices.append((anchor["idx"], chord_sym, new_sym, chord_conf, new_conf, edit_info))

    # Apply splices from right to left so anchor indices remain exact.
    splices.sort(key=lambda item: item[0], reverse=True)
    for anchor_idx, chord_sym, new_sym, chord_conf, new_conf, edit_info in splices:
        insert_pos = anchor_idx + 1
        symbols.insert(insert_pos, chord_sym)
        symbols.insert(insert_pos + 1, new_sym)
        if has_aligned_confs and chord_conf is not None and new_conf is not None:
            symbol_confs.insert(insert_pos, chord_conf)
            symbol_confs.insert(insert_pos + 1, new_conf)
        edits.append(edit_info)

    # Pass 3b: flag unexplained in canvas X gap blobs in diagnostics.
    timed_xs_by_side: dict[bool, list[float]] = {False: [], True: []}
    for sym in symbols:
        rhythm = str(getattr(sym, "rhythm", "") or "")
        if not rhythm.startswith(("note_", "rest_")):
            continue
        xy = _extract_symbol_xy(sym)
        if xy is None:
            continue
        pos = str(getattr(sym, "position", "") or "")
        side_lower = is_grand and pos.startswith("lower")
        timed_xs_by_side[side_lower].append(xy[0])

    for b in blobs:
        if not b.isolated or b.clipped:
            continue
        unit_c = unit_c_lower if b.is_lower else unit_c_upper
        side_xs = timed_xs_by_side[b.is_lower]
        if not side_xs:
            continue
        min_dx = min(abs(b.cx - sx) for sx in side_xs)
        if min_dx >= 1.8 * unit_c:
            unexplained_gaps.append({
                "cx": round(b.cx, 2),
                "cy": round(b.cy, 2),
                "px": round(b.px, 2),
                "py": round(b.py, 2),
                "diatonic_step": round(b.diatonic_step, 3),
                "is_lower": b.is_lower,
                "min_dx_units": round(min_dx / unit_c, 3),
            })

    return {
        "blob_count": len(blobs),
        "edits": edits,
        "unexplained_gap_blobs": unexplained_gaps,
    }
