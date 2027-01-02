"""Post processing helpers for homr OMR: caesura detection and compound duplet restoration."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any
from xml.etree import ElementTree as ET


def detect_caesuras_in_staff(gray_strip: Any, top_y: float, spacing: float) -> list[float]:
    """Detect double diagonal slash caesuras ('//') crossing the top staff line via sheared Radon profiles."""
    import cv2
    import numpy as np

    gray = gray_strip
    if gray is None or gray.size == 0 or spacing < 4.0:
        return []
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)

    h, w = gray.shape[:2]
    sp = float(spacing)
    by0 = max(0, int(round(top_y - 1.3 * sp)))
    by1 = min(h, int(round(top_y + 1.3 * sp)))
    band = gray[by0:by1, :]
    if band.shape[0] < 12 or band.shape[1] < max(30, int(round(4.0 * sp))):
        return []

    _, dark = cv2.threshold(band, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(16, int(round(sp * 2.5))), 1))
    non_h = cv2.subtract(dark, cv2.morphologyEx(dark, cv2.MORPH_OPEN, hk))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(10, int(round(sp * 1.25)))))
    non_hv = cv2.subtract(non_h, cv2.morphologyEx(non_h, cv2.MORPH_OPEN, vk))

    bh, bw = non_hv.shape
    rel_top = float(top_y) - by0
    ys = np.arange(bh)
    gap_half = max(1.5, 0.14 * sp)
    above_rows = (ys >= rel_top - 0.72 * sp) & (ys <= rel_top - gap_half)
    below_rows = (ys >= rel_top + gap_half) & (ys <= rel_top + 0.85 * sp)
    valid_rows = above_rows | below_rows
    if int(above_rows.sum()) < 3 or int(below_rows.sum()) < 3:
        return []

    _, full_dark = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    full_non_h = cv2.subtract(full_dark, cv2.morphologyEx(full_dark, cv2.MORPH_OPEN, hk))

    k_sm = np.ones((1, 3), dtype=np.float32)
    x_min = int(2.5 * sp)
    x_max = bw - int(sp)
    if x_max <= x_min:
        return []

    cands: list[tuple[float, float]] = []
    for slope in (0.55, 0.65, 0.75):
        sheared = np.zeros_like(non_hv)
        for y in range(bh):
            if not valid_rows[y]:
                continue
            shift = int(round((y - rel_top) * slope))
            if shift > 0:
                if shift < bw:
                    sheared[y, shift:] = non_hv[y, :-shift]
            elif shift < 0:
                if -shift < bw:
                    sheared[y, :shift] = non_hv[y, -shift:]
            else:
                sheared[y, :] = non_hv[y, :]

        sm = cv2.filter2D((sheared > 0).astype(np.float32), -1, k_sm)
        ca = (sm[above_rows, :] > 0.5).mean(axis=0)
        cb = (sm[below_rows, :] > 0.5).mean(axis=0)
        prof = np.minimum(ca, cb)
        raw_col = (sh_valid := (sheared[valid_rows, :] > 0)).mean(axis=0)

        peaks: list[tuple[int, float, float]] = []
        x = x_min
        while x < x_max:
            if raw_col[x] >= 0.45:
                x0 = x
                while x < x_max and raw_col[x] >= 0.35:
                    x += 1
                if (x - x0) <= 0.45 * sp:
                    pk_x = x0 + int(np.argmax(raw_col[x0:x]))
                    pk_raw = float(raw_col[pk_x])
                    pk_prof = float(np.max(prof[x0:x]))
                    if pk_raw >= 0.55 and pk_prof >= 0.55:
                        peaks.append((pk_x, pk_raw, pk_prof))
            else:
                x += 1

        for i in range(len(peaks)):
            x1, r1, p1 = peaks[i]
            for j in range(i + 1, len(peaks)):
                x2, r2, p2 = peaks[j]
                dx = x2 - x1
                if dx > 0.90 * sp:
                    break
                if dx < 0.30 * sp:
                    continue
                if max(r1, r2) < 0.68 or min(r1, r2) < 0.55 or min(p1, p2) < 0.55:
                    continue
                valley = float(np.min(raw_col[x1 + 1 : x2])) if x2 > x1 + 1 else 1.0
                if valley > 0.08:
                    continue
                l_lo = max(0, x1 - int(round(0.55 * sp)))
                l_hi = max(l_lo + 1, x1 - int(round(0.22 * sp)))
                r_lo = min(bw - 1, x2 + int(round(0.22 * sp)))
                r_hi = min(bw, max(r_lo + 1, x2 + int(round(0.55 * sp))))
                l_ink = float(sh_valid[:, l_lo:l_hi].mean())
                r_ink = float(sh_valid[:, r_lo:r_hi].mean())
                if l_ink > 0.12 or r_ink > 0.12:
                    continue

                cx = 0.5 * (x1 + x2)
                ax0 = max(0, int(round(cx - 0.45 * sp)))
                ax1 = min(w, max(ax0 + 1, int(round(cx + 0.45 * sp))))
                above_top_y0 = max(0, int(round(top_y - 1.6 * sp)))
                above_top_y1 = max(above_top_y0 + 1, int(round(top_y - 0.85 * sp)))
                if float((full_non_h[above_top_y0:above_top_y1, ax0:ax1] > 0).mean()) > 0.18:
                    continue

                mid_y0 = min(h - 1, int(round(top_y + 1.25 * sp)))
                mid_y1 = min(h, max(mid_y0 + 1, int(round(top_y + 3.8 * sp))))
                if float((full_non_h[mid_y0:mid_y1, ax0:ax1] > 0).mean()) > 0.25:
                    continue

                score = min(r1, r2) + 0.5 * max(r1, r2) + 0.3 * min(p1, p2) - valley - l_ink - r_ink
                cands.append((score, cx))

    cands.sort(key=lambda item: item[0], reverse=True)
    kept: list[float] = []
    for _score, cx in cands:
        if all(abs(cx - prev) > 1.5 * sp for prev in kept):
            kept.append(cx)
    return sorted(kept)


def attach_caesuras_to_symbols(staff_image: Any, symbols: list[Any], transformed_staff: Any) -> int:
    """Detect caesuras in a dewarped staff image and attach 'caesura' to each preceding note symbol."""
    import cv2
    from homr import number_recognition as nr

    if staff_image is None or not symbols or transformed_staff is None:
        return 0
    gray = staff_image if staff_image.ndim == 2 else cv2.cvtColor(staff_image, cv2.COLOR_BGR2GRAY)
    lines = nr.staff_lines(transformed_staff, gray.shape[0])
    if lines is None:
        return 0

    caesura_xs = detect_caesuras_in_staff(gray, float(lines.top), float(lines.unit))
    if not caesura_xs:
        return 0

    sp = float(lines.unit)
    bar_xs: list[float] = []
    note_items: list[tuple[float, Any]] = []
    for sym in symbols:
        sx = nr._symbol_x(sym)
        if sx is None:
            continue
        rhythm = getattr(sym, "rhythm", "") or ""
        if "barline" in rhythm:
            bar_xs.append(float(sx))
        elif rhythm.startswith("note"):
            note_items.append((float(sx), sym))

    attached = 0
    for cx in caesura_xs:
        best: tuple[float, Any] | None = None
        for sx, sym in note_items:
            if sx >= cx or (cx - sx) > 8.0 * sp:
                continue
            if any(sx < bx < cx for bx in bar_xs):
                continue
            if best is None or sx > best[0]:
                best = (sx, sym)
        if best is None:
            continue
        target = best[1]
        raw_art = str(getattr(target, "articulation", "") or "")
        tokens = [t for t in raw_art.split("_") if t and t not in (".", "nonote")]
        if "caesura" not in tokens:
            tokens.append("caesura")
            target.articulation = "_".join(sorted(tokens))
            attached += 1
    return attached


def _append_tuplet_notation(note_el: ET.Element, kind: str) -> None:
    nots = note_el.find("notations")
    if nots is None:
        nots = ET.SubElement(note_el, "notations")
    attrs = {"type": kind}
    if kind == "start":
        attrs["bracket"] = "yes"
    ET.SubElement(nots, "tuplet", attrs)


def _solve_compound_duplets(
    evs: list[tuple[ET.Element, Fraction, bool, str | None]],
    sub_q: Fraction,
    beat_q: Fraction,
    n_beats: int,
    k_need: int,
) -> list[int] | None:
    n = len(evs)
    memo: dict[tuple[int, int, int], list[int] | None] = {}

    def solve(idx: int, b_done: int, d_used: int) -> list[int] | None:
        key = (idx, b_done, d_used)
        if key in memo:
            return memo[key]
        if b_done == n_beats:
            res: list[int] | None = [] if (idx == n and d_used == k_need) else None
            memo[key] = res
            return res
        if idx >= n or d_used > k_need:
            memo[key] = None
            return None

        acc = Fraction(0)
        rem_q = (n_beats - b_done) * beat_q
        for j in range(idx, n):
            acc += evs[j][1]
            if acc > rem_q:
                break
            if acc % beat_q == 0:
                m_beats = int(acc // beat_q)
                sub = solve(j + 1, b_done + m_beats, d_used)
                if sub is not None:
                    memo[key] = sub
                    return sub

        if d_used < k_need and idx + 1 < n and evs[idx][1] == sub_q and evs[idx + 1][1] == sub_q:
            _, _, r0, b0 = evs[idx]
            _, _, r1, b1 = evs[idx + 1]
            clean_beam_pair = b0 == "begin" and b1 == "end"
            rest_pair = (r0 or r1) and b0 not in ("continue", "end") and b1 not in ("begin", "continue")
            if clean_beam_pair or rest_pair:
                sub = solve(idx + 2, b_done + 1, d_used + 1)
                if sub is not None:
                    ans = [idx] + sub
                    memo[key] = ans
                    return ans

        memo[key] = None
        return None

    return solve(0, 0, 0)


def _strip_ns_tag(tag: str) -> str:
    return tag.split("}", 1)[1] if "}" in tag else tag


def restore_compound_duplets_xml(xml_str: str) -> str:
    """Restore unmarked duplet (2:3) pairs in compound meters (6/8, 9/8, 12/8, etc.) inside MusicXML."""
    root = ET.fromstring(xml_str)
    any_changed = False

    for part_el in root.iter():
        if _strip_ns_tag(part_el.tag) != "part":
            continue
        cur_num, cur_den, cur_div = 4, 4, 1
        part_run_edits: list[tuple[ET.Element, list[tuple[ET.Element, ET.Element]], list[ET.Element], ET.Element | None]] = []
        part_all_note_groups: dict[int, list[ET.Element]] = {}

        for m_el in list(part_el):
            if _strip_ns_tag(m_el.tag) != "measure":
                continue
            attr = next((c for c in list(m_el) if _strip_ns_tag(c.tag) == "attributes"), None)
            if attr is not None:
                div_el = next((c for c in list(attr) if _strip_ns_tag(c.tag) == "divisions"), None)
                if div_el is not None and (div_el.text or "").strip().isdigit():
                    cur_div = max(1, int((div_el.text or "1").strip()))
                t_el = next((c for c in list(attr) if _strip_ns_tag(c.tag) == "time"), None)
                if t_el is not None:
                    b_el = next((c for c in list(t_el) if _strip_ns_tag(c.tag) == "beats"), None)
                    bt_el = next((c for c in list(t_el) if _strip_ns_tag(c.tag) == "beat-type"), None)
                    if b_el is not None and bt_el is not None:
                        try:
                            cur_num = int((b_el.text or "4").strip())
                            cur_den = int((bt_el.text or "4").strip())
                        except ValueError:
                            pass

            if not (cur_num in (6, 9, 12) and cur_den in (4, 8, 16)):
                continue

            # Split measure into voice runs separated by <backup>.
            runs: list[tuple[list[ET.Element], ET.Element | None]] = []
            cur_run: list[ET.Element] = []
            voices_per_staff: dict[str, set[str]] = {}
            for ch in list(m_el):
                tag = _strip_ns_tag(ch.tag)
                if tag == "backup":
                    runs.append((cur_run, ch))
                    cur_run = []
                else:
                    cur_run.append(ch)
                    if tag == "note" and not any(_strip_ns_tag(sc.tag) == "grace" for sc in ch):
                        v_el = next((c for c in list(ch) if _strip_ns_tag(c.tag) == "voice"), None)
                        s_el = next((c for c in list(ch) if _strip_ns_tag(c.tag) == "staff"), None)
                        voice = (v_el.text or "1").strip() if v_el is not None else "1"
                        staff = (s_el.text or "1").strip() if s_el is not None else "1"
                        voices_per_staff.setdefault(staff, set()).add(voice)
            runs.append((cur_run, None))

            expected_q = Fraction(cur_num * 4, cur_den)
            sub_q = Fraction(4, cur_den)
            beat_q = 3 * sub_q
            n_beats = cur_num // 3

            for run_elems, following_backup in runs:
                evs: list[tuple[ET.Element, Fraction, bool, str | None]] = []
                fwd_elems: list[ET.Element] = []
                run_staves: set[str] = set()
                has_tm = False
                prev_main: ET.Element | None = None

                for ch in run_elems:
                    tag = _strip_ns_tag(ch.tag)
                    if tag == "forward":
                        fd_el = next((c for c in list(ch) if _strip_ns_tag(c.tag) == "duration"), None)
                        try:
                            fd_val = int((fd_el.text or "0").strip()) if fd_el is not None else 0
                        except ValueError:
                            fd_val = 0
                        if fd_val > 0:
                            fwd_elems.append(ch)
                        continue
                    if tag != "note":
                        continue
                    if any(_strip_ns_tag(sc.tag) == "grace" for sc in ch):
                        continue
                    if any(_strip_ns_tag(sc.tag) == "chord" for sc in ch):
                        if prev_main is not None:
                            part_all_note_groups.setdefault(id(prev_main), []).append(ch)
                        continue
                    prev_main = ch
                    if any(_strip_ns_tag(sc.tag) == "time-modification" for sc in ch):
                        has_tm = True
                        continue
                    dur_el = next((c for c in list(ch) if _strip_ns_tag(c.tag) == "duration"), None)
                    if dur_el is None:
                        continue
                    try:
                        dur_ticks = int((dur_el.text or "0").strip())
                    except ValueError:
                        continue
                    dur_q = Fraction(dur_ticks, cur_div)
                    s_el = next((c for c in list(ch) if _strip_ns_tag(c.tag) == "staff"), None)
                    staff = (s_el.text or "1").strip() if s_el is not None else "1"
                    run_staves.add(staff)
                    is_rest = any(_strip_ns_tag(sc.tag) == "rest" for sc in ch)
                    beam1: str | None = None
                    for sc in ch:
                        if _strip_ns_tag(sc.tag) == "beam" and sc.get("number", "1") == "1":
                            beam1 = (sc.text or "").strip()
                            break
                    evs.append((ch, dur_q, is_rest, beam1))

                if has_tm or not evs:
                    continue
                tot = sum((d for _, d, _, _ in evs), Fraction(0))
                deficit = expected_q - tot
                if deficit <= 0 or deficit % sub_q != 0:
                    continue
                k_need = int(deficit // sub_q)
                sol = _solve_compound_duplets(evs, sub_q, beat_q, n_beats, k_need)
                if not sol:
                    continue

                if fwd_elems:
                    # Only strip <forward> elements when this run is the sole voice on its staff
                    # and every matched duplet pair is a clean begin/end beam pair.
                    sole_on_staff = (
                        len(run_staves) == 1
                        and len(voices_per_staff.get(next(iter(run_staves)), set())) == 1
                    )
                    all_clean_beams = all(
                        evs[idx][3] == "begin" and evs[idx + 1][3] == "end"
                        for idx in sol
                    )
                    if not (sole_on_staff and all_clean_beams):
                        continue

                pairs = [(evs[start_idx][0], evs[start_idx + 1][0]) for start_idx in sol]
                part_run_edits.append((m_el, pairs, fwd_elems, following_backup))

        if not part_run_edits:
            continue

        any_changed = True
        need_double = False
        for _m_el, pairs, _fwds, _bk in part_run_edits:
            for first_el, second_el in pairs:
                for el in (first_el, second_el):
                    d_el = next((c for c in list(el) if _strip_ns_tag(c.tag) == "duration"), None)
                    if d_el is not None and (int((d_el.text or "0").strip()) * 3) % 2 != 0:
                        need_double = True
                        break
                if need_double:
                    break
            if need_double:
                break

        if need_double:
            for el in part_el.iter():
                tag = _strip_ns_tag(el.tag)
                if tag in ("divisions", "duration", "offset") and (el.text or "").strip().isdigit():
                    el.text = str(int((el.text or "0").strip()) * 2)

        for m_el, pairs, fwd_elems, following_backup in part_run_edits:
            added_main_total = 0
            for first_el, second_el in pairs:
                for el, tup_kind in ((first_el, "start"), (second_el, "stop")):
                    d_main = next((c for c in list(el) if _strip_ns_tag(c.tag) == "duration"), None)
                    if d_main is not None and (d_main.text or "").strip().isdigit():
                        old_m = int((d_main.text or "0").strip())
                        added_main_total += ((old_m * 3) // 2) - old_m
                    targets = [el] + part_all_note_groups.get(id(el), [])
                    for t_el in targets:
                        d_el = next((c for c in list(t_el) if _strip_ns_tag(c.tag) == "duration"), None)
                        if d_el is not None and (d_el.text or "").strip().isdigit():
                            old_ticks = int((d_el.text or "0").strip())
                            d_el.text = str((old_ticks * 3) // 2)
                        if not any(_strip_ns_tag(sc.tag) == "time-modification" for sc in t_el):
                            tm = ET.Element("time-modification")
                            ET.SubElement(tm, "actual-notes").text = "2"
                            ET.SubElement(tm, "normal-notes").text = "3"
                            # Insert right after <type> if present, else append
                            insert_at = len(list(t_el))
                            for c_i, child in enumerate(list(t_el)):
                                if _strip_ns_tag(child.tag) == "type":
                                    insert_at = c_i + 1
                                    break
                            t_el.insert(insert_at, tm)
                    _append_tuplet_notation(el, tup_kind)

            removed_fwd_ticks = 0
            for fe in fwd_elems:
                fd_el = next((c for c in list(fe) if _strip_ns_tag(c.tag) == "duration"), None)
                if fd_el is not None and (fd_el.text or "").strip().isdigit():
                    removed_fwd_ticks += int((fd_el.text or "0").strip())
                if fe in list(m_el):
                    m_el.remove(fe)

            if following_backup is not None:
                bd_el = next((c for c in list(following_backup) if _strip_ns_tag(c.tag) == "duration"), None)
                if bd_el is not None and (bd_el.text or "").strip().isdigit():
                    old_b = int((bd_el.text or "0").strip())
                    new_b = max(0, old_b + added_main_total - removed_fwd_ticks)
                    if new_b == 0:
                        if following_backup in list(m_el):
                            m_el.remove(following_backup)
                    else:
                        bd_el.text = str(new_b)

    if not any_changed:
        return xml_str
    return ET.tostring(root, encoding="unicode", xml_declaration=True)


_BEAMED_TUPLET_RATIOS: dict[int, int] = {
    3: 2,
    5: 4,
    6: 4,
    7: 4,
    9: 8,
    10: 8,
    11: 8,
    12: 8,
}

_BEAMED_TUPLET_PRIORITY: dict[int, int] = {
    3: 0,
    6: 1,
    5: 2,
    9: 3,
    10: 4,
    7: 5,
    11: 6,
    12: 7,
}


def _find_beam_level_text(note_el: ET.Element, level: int) -> str | None:
    lvl_s = str(level)
    for sc in note_el:
        if _strip_ns_tag(sc.tag) == "beam" and sc.get("number", "1") == lvl_s:
            return (sc.text or "").strip().lower()
    return None


def _select_exact_tuplet_subset(
    candidates: list[tuple[int, int, int, int, Fraction]],
    excess_q: Fraction,
) -> list[tuple[int, int, int, int, Fraction]] | None:
    """Select non overlapping (start, end, actual, normal, saving_q) summing to excess_q.

    Tie breaker prefers fewer tuplet groups first, then standard ratios.
    """
    ordered = sorted(candidates, key=lambda c: (c[0], c[1]))
    best_solution: list[tuple[int, int, int, int, Fraction]] | None = None
    best_rank: tuple[int, int] | None = None

    def _dfs(idx: int, last_end: int, rem: Fraction, chosen: list[tuple[int, int, int, int, Fraction]]) -> None:
        nonlocal best_solution, best_rank
        if rem == 0:
            rank = (len(chosen), sum(_BEAMED_TUPLET_PRIORITY.get(c[2], 99) for c in chosen))
            if best_rank is None or rank < best_rank:
                best_rank = rank
                best_solution = list(chosen)
            return
        if idx >= len(ordered) or rem < 0:
            return
        # Prune if we already match or exceed the best group count.
        if best_rank is not None and len(chosen) >= best_rank[0]:
            return
        for j in range(idx, len(ordered)):
            s, e, act, norm, sav = ordered[j]
            if s < last_end or sav > rem:
                continue
            chosen.append(ordered[j])
            _dfs(j + 1, e, rem - sav, chosen)
            chosen.pop()

    _dfs(0, 0, excess_q, [])
    return best_solution


def restore_beamed_tuplets_xml(xml_str: str, *, max_scale: int = 360) -> str:
    """Restore unmarked homogeneous beamed tuplets (3:2, 5:4, 6:4, 7:4, 9:8, 10:8, etc.).

    Only triggers on voice runs whose written note sum strictly exceeds the active time
    signature, and only applies edits when non overlapping beamed groups yield an exact
    rational match to the excess duration. Rescales part divisions using math.lcm (capped
    at max_scale) and keeps following <backup> elements aligned.
    """
    root = ET.fromstring(xml_str)
    any_changed = False

    for part_el in root.iter():
        if _strip_ns_tag(part_el.tag) != "part":
            continue

        cur_num, cur_den, cur_div = 4, 4, 1
        part_edits: list[tuple[list[tuple[ET.Element, list[ET.Element], int]], int, int, ET.Element | None]] = []

        for m_el in list(part_el):
            if _strip_ns_tag(m_el.tag) != "measure":
                continue
            attr = next((c for c in list(m_el) if _strip_ns_tag(c.tag) == "attributes"), None)
            if attr is not None:
                div_el = next((c for c in list(attr) if _strip_ns_tag(c.tag) == "divisions"), None)
                if div_el is not None and (div_el.text or "").strip().isdigit():
                    cur_div = max(1, int((div_el.text or "1").strip()))
                t_el = next((c for c in list(attr) if _strip_ns_tag(c.tag) == "time"), None)
                if t_el is not None:
                    b_el = next((c for c in list(t_el) if _strip_ns_tag(c.tag) == "beats"), None)
                    bt_el = next((c for c in list(t_el) if _strip_ns_tag(c.tag) == "beat-type"), None)
                    if b_el is not None and bt_el is not None:
                        b_raw = (b_el.text or "4").strip()
                        bt_raw = (bt_el.text or "4").strip()
                        try:
                            b_sum = sum(int(tok.strip()) for tok in b_raw.split("+") if tok.strip())
                            bt_val = int(bt_raw)
                            if b_sum > 0 and bt_val > 0:
                                cur_num, cur_den = b_sum, bt_val
                        except ValueError:
                            pass

            expected_q = Fraction(cur_num * 4, cur_den)
            # Split measure into voice runs separated by <backup>.
            runs: list[tuple[list[ET.Element], ET.Element | None]] = []
            cur_run: list[ET.Element] = []
            for ch in list(m_el):
                if _strip_ns_tag(ch.tag) == "backup":
                    runs.append((cur_run, ch))
                    cur_run = []
                else:
                    cur_run.append(ch)
            runs.append((cur_run, None))

            for run_elems, following_backup in runs:
                entries: list[tuple[ET.Element, list[ET.Element], int, Fraction, bool, bool]] = []
                last_entry: tuple[ET.Element, list[ET.Element], int, Fraction, bool, bool] | None = None
                total_q = Fraction(0)

                for el in run_elems:
                    if _strip_ns_tag(el.tag) != "note":
                        continue
                    if any(_strip_ns_tag(sc.tag) == "grace" for sc in el):
                        continue
                    if any(_strip_ns_tag(sc.tag) == "chord" for sc in el):
                        if last_entry is not None:
                            last_entry[1].append(el)
                        continue
                    dur_el = next((c for c in list(el) if _strip_ns_tag(c.tag) == "duration"), None)
                    if dur_el is None or not (dur_el.text or "").strip().isdigit():
                        continue
                    dur_ticks = int((dur_el.text or "0").strip())
                    dur_q = Fraction(dur_ticks, cur_div)
                    total_q += dur_q
                    is_rest = any(_strip_ns_tag(sc.tag) == "rest" for sc in el)
                    has_tm = any(_strip_ns_tag(sc.tag) == "time-modification" for sc in el)
                    last_entry = (el, [], dur_ticks, dur_q, is_rest, has_tm)
                    entries.append(last_entry)

                excess_q = total_q - expected_q
                if excess_q <= 0 or not entries:
                    continue

                # Extract candidate contiguous homogeneous beamed groups at beam levels 1, 2, or 3.
                seen_spans: set[tuple[int, int]] = set()
                candidates: list[tuple[int, int, int, int, Fraction]] = []
                for level in (1, 2, 3):
                    i = 0
                    while i < len(entries):
                        state = _find_beam_level_text(entries[i][0], level)
                        if state != "begin":
                            i += 1
                            continue
                        j = i + 1
                        valid_span = True
                        while j < len(entries):
                            st_j = _find_beam_level_text(entries[j][0], level)
                            if st_j == "continue":
                                j += 1
                            elif st_j == "end":
                                j += 1
                                break
                            else:
                                valid_span = False
                                break
                        else:
                            valid_span = False

                        if not valid_span:
                            i += 1
                            continue

                        span_len = j - i
                        if span_len in _BEAMED_TUPLET_RATIOS and (i, j) not in seen_spans:
                            group = entries[i:j]
                            u_q = group[0][3]
                            normal = _BEAMED_TUPLET_RATIOS[span_len]
                            homogeneous = (
                                u_q > 0
                                and all(not e[4] and not e[5] and e[3] == u_q for e in group)
                                and normal * u_q <= Fraction(2)
                            )
                            if homogeneous:
                                saving_q = Fraction(span_len - normal) * u_q
                                if Fraction(0) < saving_q <= excess_q:
                                    seen_spans.add((i, j))
                                    candidates.append((i, j, span_len, normal, saving_q))
                        i = j

                chosen = _select_exact_tuplet_subset(candidates, excess_q) if candidates else None
                if not chosen:
                    # Fallback: uniform rest inclusive 3:2 triplet run matching exact 3/2 bar excess.
                    has_forward = any(_strip_ns_tag(el.tag) == "forward" for el in run_elems)
                    u_q = entries[0][3]
                    pitched_count = sum(1 for e in entries if not e[4])
                    if (
                        not has_forward
                        and total_q == expected_q * Fraction(3, 2)
                        and len(entries) >= 3
                        and len(entries) % 3 == 0
                        and Fraction(0) < u_q <= Fraction(1, 2)
                        and all(not e[5] and e[3] == u_q for e in entries)
                        and pitched_count * 3 >= len(entries) * 2
                        and any(_find_beam_level_text(e[0], 1) is not None for e in entries)
                    ):
                        chosen = [(k, k + 3, 3, 2, u_q) for k in range(0, len(entries), 3)]
                if not chosen:
                    continue

                for s, e, act, norm, _sav in chosen:
                    group_notes = [(entries[k][0], entries[k][1], entries[k][2]) for k in range(s, e)]
                    part_edits.append((group_notes, act, norm, following_backup))

        if not part_edits:
            continue

        # Compute exact integer LCM scale factor required across the part.
        lcm_scale = 1
        for group_notes, act, norm, _fb in part_edits:
            for _el, _chords, old_ticks in group_notes:
                need = Fraction(old_ticks * norm, act).denominator
                lcm_scale = math.lcm(lcm_scale, need)
        if lcm_scale > max_scale:
            continue

        any_changed = True
        if lcm_scale != 1:
            for el in part_el.iter():
                tag = _strip_ns_tag(el.tag)
                if tag in ("divisions", "duration", "offset") and (el.text or "").strip().isdigit():
                    el.text = str(int((el.text or "0").strip()) * lcm_scale)

        for group_notes, act, norm, following_backup in part_edits:
            saved_ticks = 0
            for idx, (el, chords, old_ticks) in enumerate(group_notes):
                scaled_old = old_ticks * lcm_scale
                new_ticks = (scaled_old * norm) // act
                saved_ticks += scaled_old - new_ticks
                for t_el in [el, *chords]:
                    d_el = next((c for c in list(t_el) if _strip_ns_tag(c.tag) == "duration"), None)
                    if d_el is not None:
                        d_el.text = str(new_ticks)
                    if not any(_strip_ns_tag(sc.tag) == "time-modification" for sc in t_el):
                        tm = ET.Element("time-modification")
                        ET.SubElement(tm, "actual-notes").text = str(act)
                        ET.SubElement(tm, "normal-notes").text = str(norm)
                        insert_at = len(list(t_el))
                        for c_i, child in enumerate(list(t_el)):
                            if _strip_ns_tag(child.tag) == "type":
                                insert_at = c_i + 1
                                break
                        t_el.insert(insert_at, tm)
                if idx == 0:
                    _append_tuplet_notation(el, "start")
                elif idx == len(group_notes) - 1:
                    _append_tuplet_notation(el, "stop")

            if following_backup is not None and saved_ticks > 0:
                bd_el = next((c for c in list(following_backup) if _strip_ns_tag(c.tag) == "duration"), None)
                if bd_el is not None and (bd_el.text or "").strip().isdigit():
                    old_b = int((bd_el.text or "0").strip())
                    bd_el.text = str(max(0, old_b - saved_ticks))

    if not any_changed:
        return xml_str
    return ET.tostring(root, encoding="unicode", xml_declaration=True)
