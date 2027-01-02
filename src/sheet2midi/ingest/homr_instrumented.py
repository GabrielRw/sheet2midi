"""Instrumented in process homr wrapper: logit confidence extraction, adaptive crop slicing, and solo mode."""

from __future__ import annotations

import contextlib
import importlib.util
import json
import math
import os
import shutil
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Union

from .musicxml_sanitize import postprocess_homr_musicxml
from .pdf_render import preprocess_scan_image
from .segnet_geometry import apply_segnet_geometry_oracle

BARLINE_TOKENS = frozenset({
    "barline",
    "doublebarline",
    "bolddoublebarline",
    "repeatStart",
    "repeatEnd",
    "repeatEndStart",
})
EXPLICIT_ACCIDENTALS = frozenset({"#", "##", "b", "bb", "N"})
_VALID_RHYTHM_DENOMS = frozenset({"1", "2", "3", "4", "6", "8", "12", "16", "24", "32", "48", "64"})
_SPLIT_BARLINE_TOKENS = frozenset({"doublebarline", "bolddoublebarline", "repeatStart", "repeatEnd", "repeatEndStart"})
_TRIPLET_3_2_DENOMS = frozenset({"3", "6", "12", "24", "48"})
_CANONICAL_OPENING_METERS = frozenset({
    (4, 4),
    (3, 4),
    (2, 4),
    (3, 8),
    (6, 8),
    (9, 8),
    (12, 8),
    (6, 4),
    (2, 2),
    (4, 8),
    (2, 8),
    (3, 2),
})
_PRIOR_CANDIDATE_METERS: tuple[tuple[int, int], ...] = (
    (4, 4),
    (3, 4),
    (2, 4),
    (3, 8),
    (9, 8),
    (6, 4),
)


def _is_triplet_3_2_rhythm_token(tok: str) -> bool:
    if not tok:
        return False
    if tok.startswith("note_"):
        body = tok[5:]
    elif tok.startswith("rest_"):
        body = tok[5:]
    else:
        return False
    if not body or "G" in body or body.endswith("m"):
        return False
    body = body.rstrip(".")
    return body in _TRIPLET_3_2_DENOMS


def _rhythm_token_duration_whole(tok: str) -> Fraction | None:
    """Parse a clean timed homr rhythm token into its whole note Fraction duration.

    Explicitly rejects breve/whole measure 0, 128th, grace ('G'), and multi measure ('m') tokens.
    """
    if not tok:
        return None
    if tok.startswith("note_"):
        body = tok[5:]
    elif tok.startswith("rest_"):
        body = tok[5:]
    else:
        return None
    if not body or "G" in body or body.endswith("m"):
        return None

    dots = 0
    while body.endswith("."):
        dots += 1
        body = body[:-1]
    if dots > 2 or body not in _VALID_RHYTHM_DENOMS:
        return None

    base = Fraction(1, int(body))
    if dots == 1:
        return base * Fraction(3, 2)
    if dots == 2:
        return base * Fraction(7, 4)
    return base


def _rhythm_token_kind(tok: str) -> str | None:
    if tok.startswith("note_"):
        return "note"
    if tok.startswith("rest_"):
        return "rest"
    return None


def extract_topk_head_candidates(
    logits_1d: Any,
    inv_vocab: dict[int, str],
    *,
    top_k: int = 6,
    min_prob: float = 0.008,
) -> list[tuple[str, float, float]]:
    """Return top K (token, prob, log_prob) candidates from a 1D logit vector."""
    import numpy as np

    z = np.asarray(logits_1d, dtype=np.float64).reshape(-1)
    if z.size == 0 or top_k <= 0:
        return []

    z_max = float(np.max(z))
    exp_z = np.exp(z - z_max)
    probs = exp_z / float(np.sum(exp_z))
    log_probs = np.log(probs + 1e-12)

    k = min(int(top_k), int(z.size))
    top_idxs = np.argpartition(z, -k)[-k:]
    top_idxs = top_idxs[np.argsort(z[top_idxs])[::-1]]

    out: list[tuple[str, float, float]] = []
    for rank, raw_idx in enumerate(top_idxs):
        idx = int(raw_idx)
        p = float(probs[idx])
        if rank > 0 and p < min_prob:
            continue
        tok = inv_vocab.get(idx, str(idx))
        out.append((tok, p, float(log_probs[idx])))
    return out


def solve_measure_rhythm_viterbi(
    slots: list[list[tuple[str, Fraction, float, float]]],
    expected_whole: Fraction,
    *,
    max_changes: int = 2,
    change_penalty: float = 0.15,
    max_total_cost: float = 5.5,
) -> list[tuple[int, str, float, float]] | None:
    """Find the lowest cost rhythm edit sequence summing exactly to expected_whole.

    Each slot holds candidates (token, dur_whole, prob, log_prob) with greedy choice at index 0.
    Returns [(slot_idx, new_tok, new_prob, delta_logp), ...] or None if already valid or no
    low cost path exists.
    """
    if not slots or expected_whole <= 0 or max_changes <= 0:
        return None
    if any(not slot for slot in slots):
        return None

    greedy_sum = sum((slot[0][1] for slot in slots), Fraction(0))
    if greedy_sum == expected_whole:
        return None

    # State: (cur_dur, changes) -> (min_cost, tuple of edits)
    states: dict[tuple[Fraction, int], tuple[float, tuple[tuple[int, str, float, float], ...]]] = {
        (Fraction(0), 0): (0.0, ())
    }

    for slot_idx, cands in enumerate(slots):
        greedy_tok, _greedy_dur, _greedy_prob, greedy_logp = cands[0]
        next_states: dict[tuple[Fraction, int], tuple[float, tuple[tuple[int, str, float, float], ...]]] = {}
        for (cur_dur, changes), (cost, edits) in states.items():
            for tok, dur, prob, logp in cands:
                is_change = tok != greedy_tok
                new_changes = changes + (1 if is_change else 0)
                if new_changes > max_changes:
                    continue
                new_dur = cur_dur + dur
                if new_dur > expected_whole:
                    continue
                if is_change:
                    delta_logp = max(0.0, greedy_logp - logp)
                    new_cost = cost + delta_logp + change_penalty
                else:
                    delta_logp = 0.0
                    new_cost = cost
                if new_cost > max_total_cost:
                    continue
                key = (new_dur, new_changes)
                prev = next_states.get(key)
                if prev is None or new_cost < prev[0]:
                    new_edits = edits + ((slot_idx, tok, prob, delta_logp),) if is_change else edits
                    next_states[key] = (new_cost, new_edits)
        if not next_states:
            return None
        states = next_states

    best: tuple[float, int, tuple[tuple[int, str, float, float], ...]] | None = None
    for (dur, changes), (cost, edits) in states.items():
        if dur != expected_whole or changes < 1:
            continue
        if best is None or (cost, changes) < (best[0], best[1]):
            best = (cost, changes, edits)

    return list(best[2]) if best is not None else None


def _position_staff_and_primary(pos: str) -> tuple[str, bool]:
    if pos == "lower2":
        return ("lower", False)
    if pos == "lower":
        return ("lower", True)
    if pos == "upper2":
        return ("upper", False)
    return ("upper", True)


def _strip_homr_beam_from_slur(slur_val: str) -> str:
    from homr.transformer.vocabulary import split_slur_and_beam

    slur_part, _beam_part = split_slur_and_beam(slur_val or ".")
    return slur_part or "."


def infer_canonical_opening_time_for_staff(staff: list[Any]) -> tuple[str, str] | None:
    """Infer a canonical opening time signature when no opening timeSignature token was emitted.

    Operates purely on clean per position note sums (excluding <forward> cursor drift) across
    measures before the first mid system time signature change, applying three guarded rules:
    Rule A (4/4 to 9/8), Rule B (later printed meter echo), and Rule C (non canonical meter prior).
    """
    from homr.music_xml.tokens import (
        division_and_measure_lengths,
        group_into_chords,
        length,
        starts_with_time_signature,
        time_signature_of,
    )

    if not staff:
        return None
    groups = group_into_chords(staff)
    if not groups or starts_with_time_signature(groups):
        return None

    _, seg_lengths, leading_length = division_and_measure_lengths(groups)
    default_beats, default_type = time_signature_of("timeSignature/4", leading_length)
    if default_beats <= 0 or default_type <= 0:
        return None
    default_meter = (default_beats, default_type)
    default_whole = Fraction(default_beats, default_type)

    # Split opening segment measures (before first explicit mid system timeSignature)
    # and collect any later printed time signatures on the same system.
    opening_measures: list[list[Any]] = []
    cur_groups: list[Any] = []
    saw_notes = False
    in_opening = True
    later_times: list[tuple[int, int]] = []
    seg_idx = 0

    for g in groups:
        if g.rhythm.startswith("timeSignature"):
            if in_opening and saw_notes and cur_groups:
                opening_measures.append(cur_groups)
                cur_groups = []
                saw_notes = False
            in_opening = False
            seg_len = seg_lengths[seg_idx] if seg_idx < len(seg_lengths) else leading_length
            lb, lbt = time_signature_of(g.rhythm, seg_len)
            if lb > 0 and lbt > 0 and (lb, lbt) not in later_times:
                later_times.append((lb, lbt))
            seg_idx += 1
        elif g.is_barline():
            if in_opening and saw_notes and cur_groups:
                opening_measures.append(cur_groups)
                cur_groups = []
                saw_notes = False
        elif in_opening:
            if g.is_notes() or g.is_multi_rest():
                saw_notes = True
            cur_groups.append(g)

    if in_opening and saw_notes and cur_groups:
        opening_measures.append(cur_groups)

    # Extract per measure clean per position runs: (is_primary, note_sum, span, untupled_3_2_sum, has_3_2).
    m_runs: list[list[tuple[bool, Fraction, Fraction, Fraction, bool]]] = []
    for m_groups in opening_measures:
        if any(
            g.is_multi_rest()
            or any(str(getattr(s, "rhythm", "")) in ("measureRest", "rest_0") for s in g.symbols)
            for g in m_groups
        ):
            continue
        pos_slots: dict[str, list[tuple[Fraction, list[Any]]]] = {}
        for g in m_groups:
            if not g.is_notes():
                continue
            by_pos: dict[str, list[Any]] = {}
            for s in g.timed():
                pos = str(getattr(s, "position", ".") or ".")
                by_pos.setdefault(pos, []).append(s)
            for pos, syms in by_pos.items():
                pos_slots.setdefault(pos, []).append((g.start, syms))

        runs_in_m: list[tuple[bool, Fraction, Fraction, Fraction, bool]] = []
        for pos, entries in pos_slots.items():
            note_sum = Fraction(0)
            untupled_sum = Fraction(0)
            span = Fraction(0)
            has_3_2 = False
            for g_start, slot_syms in entries:
                durs = [length(s) for s in slot_syms]
                slot_dur = min(durs)
                slot_max = max(durs)
                note_sum += slot_dur
                slot_32 = any(
                    _is_triplet_3_2_rhythm_token(str(getattr(s, "rhythm", "")))
                    for s, sd in zip(slot_syms, durs)
                    if sd == slot_dur
                )
                if slot_32:
                    has_3_2 = True
                    untupled_sum += slot_dur * Fraction(3, 2)
                else:
                    untupled_sum += slot_dur
                end_t = g_start + slot_max
                if end_t > span:
                    span = end_t
            if note_sum > 0:
                is_primary = _position_staff_and_primary(pos)[1]
                runs_in_m.append((is_primary, note_sum, span, untupled_sum, has_3_2))
        if runs_in_m:
            m_runs.append(runs_in_m)

    if not m_runs:
        return None

    # Rule A: 4/4 to 9/8 when untupling 3:2 tokens matches 9/8 across measures alongside raw 9/8 bars.
    if default_meter == (4, 4) and len(m_runs) >= 2:
        span_default_hits = sum(
            1
            for runs in m_runs
            if any(is_p and sp == default_whole for is_p, _ns, sp, _us, _h32 in runs)
        )
        if span_default_hits == 0:
            target_9_8 = Fraction(9, 8)
            m_hit_9_8 = 0
            m_32_to_9_8 = 0
            m_raw_9_8 = 0
            for runs in m_runs:
                hit_32 = any(h32 and us == target_9_8 for _is_p, _ns, _sp, us, h32 in runs)
                hit_raw = any((not h32) and ns == target_9_8 for _is_p, ns, _sp, _us, h32 in runs)
                if hit_32 or hit_raw:
                    m_hit_9_8 += 1
                if hit_32:
                    m_32_to_9_8 += 1
                if hit_raw:
                    m_raw_9_8 += 1
            if (
                m_hit_9_8 >= max(2, math.ceil(0.6 * len(m_runs)))
                and m_32_to_9_8 >= 1
                and m_raw_9_8 >= 1
            ):
                return ("9", "8")

    # Rule B: echo a later printed time signature on the same system when opening clean note sums match it.
    if later_times:
        prim_default_hits = sum(
            1
            for runs in m_runs
            for is_p, ns, _sp, _us, _h32 in runs
            if is_p and ns == default_whole
        )
        if prim_default_hits == 0:
            default_clean_hits = sum(
                1
                for runs in m_runs
                for _is_p, ns, _sp, _us, _h32 in runs
                if ns == default_whole
            )
            best_later: tuple[int, tuple[int, int]] | None = None
            for cand in later_times:
                if cand == default_meter:
                    continue
                cand_whole = Fraction(cand[0], cand[1])
                hits = sum(
                    1
                    for runs in m_runs
                    for _is_p, ns, _sp, _us, _h32 in runs
                    if ns == cand_whole
                )
                if best_later is None or hits > best_later[0]:
                    best_later = (hits, cand)
            if best_later is not None and best_later[0] >= 2 and best_later[0] > default_clean_hits:
                return (str(best_later[1][0]), str(best_later[1][1]))

    # Rule C: non canonical inferred meter prior (or weak 5/4 with primary exact hit ratio < 0.75).
    prim_runs = [(ns, sp) for runs in m_runs for is_p, ns, sp, _us, _h32 in runs if is_p]
    prim_ratio = (
        sum(1 for ns, _sp in prim_runs if ns == default_whole) / len(prim_runs)
        if prim_runs
        else 0.0
    )
    if default_meter not in _CANONICAL_OPENING_METERS or (default_meter == (5, 4) and prim_ratio < 0.75):
        best_choice: tuple[tuple[int, int, int, int], tuple[int, int]] | None = None
        for priority, cand in enumerate(_PRIOR_CANDIDATE_METERS):
            c_whole = Fraction(cand[0], cand[1])
            score = 0
            exact_hits = 0
            for runs in m_runs:
                for is_p, ns, sp, _us, _h32 in runs:
                    if ns == c_whole:
                        score += 4 if is_p else 2
                        exact_hits += 1
                    elif is_p and sp == c_whole and ns < c_whole:
                        score += 2
                    elif is_p and ns > c_whole and ns != 2 * c_whole:
                        score -= 3
            rank = (1 if exact_hits > 0 else 0, score, exact_hits, -priority)
            if best_choice is None or rank > best_choice[0]:
                best_choice = (rank, cand)
        if best_choice is not None and best_choice[0][0] == 1 and best_choice[1] != default_meter:
            return (str(best_choice[1][0]), str(best_choice[1][1]))

    return None


def apply_beat_constrained_decoding_to_parts(
    staffs: list[list[Any]],
    rhythm_candidates_by_sym_id: dict[int, list[tuple[str, float, float]]],
    *,
    inherited_times: list[tuple[str, str] | None] | None = None,
    max_changes: int = 2,
    change_penalty: float = 0.15,
    max_total_cost: float = 5.5,
    min_cand_prob: float = 0.008,
) -> list[dict[str, Any]]:
    """Repair failing measures in place using homr's own top K rhythm logits."""
    from homr.music_xml.tokens import (
        division_and_measure_lengths,
        group_into_chords,
        time_signature_length,
        time_signature_of,
    )

    repairs: list[dict[str, Any]] = []

    for part_idx, staff in enumerate(staffs):
        if not staff:
            continue
        groups = group_into_chords(staff)
        if not groups:
            continue
        _, seg_lengths, leading_length = division_and_measure_lengths(groups)
        seg_idx = 0

        inherited = (
            inherited_times[part_idx]
            if inherited_times is not None and part_idx < len(inherited_times)
            else None
        )
        active_expected = time_signature_length(inherited) or leading_length

        # Split groups into measures with expected lengths and boundary barline types.
        measures: list[tuple[list[Any], Fraction, str | None, str | None]] = []
        cur_groups: list[Any] = []
        cur_expected = active_expected
        prev_barline: str | None = None
        saw_notes = False

        for g in groups:
            if g.rhythm.startswith("timeSignature"):
                seg_len = seg_lengths[seg_idx] if seg_idx < len(seg_lengths) else cur_expected
                beats, beat_type = time_signature_of(g.rhythm, seg_len)
                if beat_type > 0 and beats > 0:
                    cur_expected = Fraction(beats, beat_type)
                    active_expected = cur_expected
                seg_idx += 1
                cur_groups.append(g)
            elif g.is_barline():
                if saw_notes:
                    measures.append((cur_groups, cur_expected, prev_barline, g.rhythm))
                    cur_groups = []
                    saw_notes = False
                prev_barline = g.rhythm
            else:
                if g.is_notes() or g.is_multi_rest():
                    saw_notes = True
                cur_groups.append(g)
        if saw_notes and cur_groups:
            measures.append((cur_groups, cur_expected, prev_barline, None))

        if not measures:
            continue

        # Identify complementary split measure pairs across double barlines or repeats and skip them.
        measure_max_spans: list[Fraction | None] = []
        for m_groups, _, _, _ in measures:
            max_end = Fraction(0)
            has_timed = False
            for g in m_groups:
                if g.is_notes():
                    for s in g.timed():
                        has_timed = True
                        end = g.start + s.get_duration().fraction
                        if end > max_end:
                            max_end = end
            measure_max_spans.append(max_end if has_timed else None)

        split_pair_indices: set[int] = set()
        for idx_a in range(len(measures) - 1):
            if idx_a in split_pair_indices:
                continue
            _, exp_a, _, right_bl_a = measures[idx_a]
            _, exp_b, left_bl_b, _ = measures[idx_a + 1]
            if exp_a != exp_b:
                continue
            if right_bl_a not in _SPLIT_BARLINE_TOKENS and left_bl_b not in _SPLIT_BARLINE_TOKENS:
                continue
            sp_a = measure_max_spans[idx_a]
            sp_b = measure_max_spans[idx_a + 1]
            if (
                sp_a is not None
                and sp_b is not None
                and Fraction(0) < sp_a < exp_a
                and Fraction(0) < sp_b < exp_a
                and sp_a + sp_b == exp_a
            ):
                split_pair_indices.add(idx_a)
                split_pair_indices.add(idx_a + 1)

        total_measures = len(measures)
        for m_idx, (m_groups, expected_whole, _left_bl, _right_bl) in enumerate(measures):
            if m_idx in split_pair_indices or expected_whole <= 0:
                continue
            if any(
                g.is_multi_rest()
                or any(s.rhythm in ("measureRest", "rest_0") for s in g.symbols)
                for g in m_groups
            ):
                continue

            # Collect timed non grace symbols grouped by position -> list of (start, chord_syms).
            pos_slot_entries: dict[str, list[tuple[Fraction, list[Any]]]] = {}
            for g in m_groups:
                if not g.is_notes():
                    continue
                by_pos: dict[str, list[Any]] = {}
                for s in g.timed():
                    pos = str(getattr(s, "position", ".") or ".")
                    by_pos.setdefault(pos, []).append(s)
                for pos, syms in by_pos.items():
                    pos_slot_entries.setdefault(pos, []).append((g.start, syms))

            if not pos_slot_entries:
                continue

            pos_sums: dict[str, Fraction] = {}
            pos_spans: dict[str, Fraction] = {}
            pos_uniform: dict[str, bool] = {}
            pos_contiguous: dict[str, bool] = {}
            for pos, slot_entries in pos_slot_entries.items():
                total = Fraction(0)
                max_end = Fraction(0)
                uniform = True
                contiguous = True
                expected_cursor = Fraction(0)
                for g_start, slot_syms in slot_entries:
                    durs = {_rhythm_token_duration_whole(str(s.rhythm)) for s in slot_syms}
                    if len(durs) != 1 or None in durs:
                        uniform = False
                        break
                    d = next(iter(durs))
                    assert d is not None
                    if g_start != expected_cursor:
                        contiguous = False
                    expected_cursor = g_start + d
                    total += d
                    if expected_cursor > max_end:
                        max_end = expected_cursor
                pos_sums[pos] = total
                pos_spans[pos] = max_end
                pos_uniform[pos] = uniform
                pos_contiguous[pos] = contiguous

            primary_ok_by_staff: dict[str, bool] = {}
            for pos, p_span in pos_spans.items():
                staff_grp, is_primary = _position_staff_and_primary(pos)
                if is_primary:
                    primary_ok_by_staff[staff_grp] = primary_ok_by_staff.get(staff_grp, False) or (
                        p_span == expected_whole
                    )

            for pos, slot_entries in pos_slot_entries.items():
                if not pos_uniform.get(pos, False):
                    continue
                p_sum = pos_sums[pos]
                p_span = pos_spans[pos]
                if p_span == expected_whole:
                    continue
                if not pos_contiguous.get(pos, False):
                    continue
                staff_grp, is_primary = _position_staff_and_primary(pos)
                if not is_primary and p_span < expected_whole and primary_ok_by_staff.get(staff_grp, False):
                    continue
                if m_idx in (0, total_measures - 1) and p_span < expected_whole:
                    continue
                # Leave complementary same staff voice swaps to Stage 1's lossless voice rebalancer.
                has_complementary_sibling = any(
                    other_pos != pos
                    and _position_staff_and_primary(other_pos)[0] == staff_grp
                    and pos_uniform.get(other_pos, False)
                    and pos_sums[other_pos] > 0
                    and p_sum + pos_sums[other_pos] == 2 * expected_whole
                    for other_pos in pos_slot_entries
                )
                if has_complementary_sibling:
                    continue

                slots_syms = [syms for _start, syms in slot_entries]

                # Build Viterbi candidate lists per slot.
                viterbi_slots: list[list[tuple[str, Fraction, float, float]]] = []
                for slot_syms in slots_syms:
                    greedy_tok = str(slot_syms[0].rhythm)
                    greedy_dur = _rhythm_token_duration_whole(greedy_tok)
                    greedy_kind = _rhythm_token_kind(greedy_tok)
                    if greedy_dur is None or greedy_kind is None:
                        viterbi_slots = []
                        break

                    # Aggregate candidate probabilities/log_probs across chord tones in the slot.
                    sym_cand_maps: list[dict[str, tuple[float, float]]] = []
                    for sym in slot_syms:
                        raw_cands = rhythm_candidates_by_sym_id.get(id(sym))
                        if raw_cands:
                            sym_cand_maps.append({t: (p, lp) for t, p, lp in raw_cands})

                    if not sym_cand_maps:
                        viterbi_slots.append([(greedy_tok, greedy_dur, 1.0, 0.0)])
                        continue

                    cand_tokens: list[str] = []
                    seen_tok: set[str] = set()
                    for cmap in sym_cand_maps:
                        for t in cmap:
                            if t not in seen_tok:
                                seen_tok.add(t)
                                cand_tokens.append(t)

                    slot_cands: list[tuple[str, Fraction, float, float]] = []
                    greedy_entry: tuple[str, Fraction, float, float] | None = None
                    for tok in cand_tokens:
                        if _rhythm_token_kind(tok) != greedy_kind:
                            continue
                        dur = _rhythm_token_duration_whole(tok)
                        if dur is None:
                            continue
                        matches = [cmap[tok] for cmap in sym_cand_maps if tok in cmap]
                        if not matches:
                            continue
                        avg_prob = sum(p for p, _ in matches) / len(matches)
                        avg_logp = sum(lp for _, lp in matches) / len(matches)
                        if tok == greedy_tok:
                            greedy_entry = (tok, dur, avg_prob, avg_logp)
                        elif avg_prob >= min_cand_prob:
                            slot_cands.append((tok, dur, avg_prob, avg_logp))

                    if greedy_entry is None:
                        greedy_entry = (greedy_tok, greedy_dur, 1.0, 0.0)
                    slot_cands.sort(key=lambda item: item[2], reverse=True)
                    viterbi_slots.append([greedy_entry, *slot_cands])

                if not viterbi_slots:
                    continue

                edits = solve_measure_rhythm_viterbi(
                    viterbi_slots,
                    expected_whole,
                    max_changes=max_changes,
                    change_penalty=change_penalty,
                    max_total_cost=max_total_cost,
                )
                if not edits:
                    continue

                for slot_idx, new_tok, new_prob, delta_logp in edits:
                    slot_syms = slots_syms[slot_idx]
                    old_tok = str(slot_syms[0].rhythm)
                    old_prob = viterbi_slots[slot_idx][0][2]
                    new_dur = _rhythm_token_duration_whole(new_tok)
                    for sym in slot_syms:
                        sym.rhythm = new_tok
                        if hasattr(sym, "_duration"):
                            sym._duration = None
                        if new_dur is not None and new_dur >= Fraction(1, 4):
                            sym.slur = _strip_homr_beam_from_slur(str(getattr(sym, "slur", ".")))
                    repairs.append({
                        "part_index": part_idx,
                        "measure": m_idx + 1,
                        "position": pos,
                        "slot_index": slot_idx,
                        "old_rhythm": old_tok,
                        "new_rhythm": new_tok,
                        "old_prob": round(old_prob, 4),
                        "new_prob": round(new_prob, 4),
                        "delta_logp": round(delta_logp, 4),
                    })

    return repairs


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


def resolve_tromr_onnx_paths(tromr_dir: Union[Path, str]) -> dict[str, Path]:
    """Resolve custom TrOMR ONNX encoder and decoder paths inside tromr_dir.

    Supports both `encoder_tromr.onnx` + `decoder_tromr.onnx` and upstream
    `encoder_pytorch_model_*.onnx` + `decoder_pytorch_model_*.onnx` naming,
    plus optional `*_fp16.onnx` variants. Raises FileNotFoundError when missing.
    """
    root = Path(tromr_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Custom TrOMR checkpoint directory not found: {root}")

    def _pick(exact_name: str, pattern: str, *, want_fp16: bool) -> Path | None:
        exact = root / exact_name
        if exact.is_file():
            return exact
        matches = sorted(
            p
            for p in root.glob(pattern)
            if p.is_file() and (p.name.endswith("_fp16.onnx") == want_fp16)
        )
        return matches[0] if matches else None

    enc_fp32 = _pick("encoder_tromr.onnx", "encoder_pytorch_model_*.onnx", want_fp16=False)
    dec_fp32 = _pick("decoder_tromr.onnx", "decoder_pytorch_model_*.onnx", want_fp16=False)
    enc_fp16 = _pick("encoder_tromr_fp16.onnx", "encoder_pytorch_model_*_fp16.onnx", want_fp16=True)
    dec_fp16 = _pick("decoder_tromr_fp16.onnx", "decoder_pytorch_model_*_fp16.onnx", want_fp16=True)

    has_fp32_pair = enc_fp32 is not None and dec_fp32 is not None
    has_fp16_pair = enc_fp16 is not None and dec_fp16 is not None
    if not (has_fp32_pair or has_fp16_pair):
        missing: list[str] = []
        if enc_fp32 is None and enc_fp16 is None:
            missing.append("encoder_tromr.onnx (or encoder_pytorch_model_*.onnx)")
        if dec_fp32 is None and dec_fp16 is None:
            missing.append("decoder_tromr.onnx (or decoder_pytorch_model_*.onnx)")
        if not missing:
            missing.append("matching precision pair (both fp32 or both fp16)")
        raise FileNotFoundError(
            f"Incomplete TrOMR ONNX checkpoint in {root}: missing {', '.join(missing)}"
        )

    out: dict[str, Path] = {}
    if enc_fp32 is not None:
        out["encoder_path"] = enc_fp32
    if dec_fp32 is not None:
        out["decoder_path"] = dec_fp32
    if enc_fp16 is not None:
        out["encoder_path_fp16"] = enc_fp16
    if dec_fp16 is not None:
        out["decoder_path_fp16"] = dec_fp16
    return out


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
    beat_constrained: bool = True,
    segnet_oracle: bool = True,
    tromr_dir: Union[str, Path, None] = None,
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

    raw_tromr = (
        tromr_dir
        if tromr_dir is not None
        else ((os.environ.get("SHEET2MIDI_TROMR_DIR") or "").strip() or None)
    )
    resolved_tromr_dir: Path | None = None
    custom_tromr_paths: dict[str, Path] | None = None
    if raw_tromr is not None:
        resolved_tromr_dir = Path(raw_tromr)
        custom_tromr_paths = resolve_tromr_onnx_paths(resolved_tromr_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "_homr_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    # Shared state captured across decoder calls inside this invocation
    last_decoder_confs: list[SymbolConfidence] = []
    all_staff_runs: list[tuple[int, list[SymbolConfidence]]] = []
    rhythm_candidates_by_sym_id: dict[int, list[tuple[str, float, float]]] = {}
    all_constrained_repairs: list[dict[str, Any]] = []
    all_inferred_opening_meters: list[dict[str, Any]] = []
    all_segnet_edits: list[dict[str, Any]] = []
    all_segnet_gaps: list[dict[str, Any]] = []
    current_page_notehead_mask: Any | None = None
    last_prepared_transformed_staff: Any | None = None
    last_prepared_region: Any | None = None
    page_inherited_times: list[tuple[str, str] | None] | None = None
    sliced_staves = 0
    total_staves = 0
    skipped_ossia = 0
    staff_heights: list[float] = []

    orig_generate = homr_di.ScoreDecoder.generate
    orig_parse_staff_image = homr_sp.parse_staff_image
    orig_prepare_staff_image = homr_sp.prepare_staff_image
    orig_detect_single_staffs = homr_main.detect_single_staffs
    orig_generate_xml = homr_main.generate_xml
    orig_homr_config_cls = homr_main.Config
    orig_tromr_inference = getattr(homr_spt, "inference", None)

    def _apply_tromr_paths_to_config(cfg: Any) -> Any:
        if custom_tromr_paths is not None and resolved_tromr_dir is not None:
            cfg.filepaths.encoder_path = str(
                custom_tromr_paths.get("encoder_path", resolved_tromr_dir / "encoder_tromr.onnx")
            )
            cfg.filepaths.decoder_path = str(
                custom_tromr_paths.get("decoder_path", resolved_tromr_dir / "decoder_tromr.onnx")
            )
            cfg.filepaths.encoder_path_fp16 = str(
                custom_tromr_paths.get("encoder_path_fp16", resolved_tromr_dir / "encoder_tromr_fp16.onnx")
            )
            cfg.filepaths.decoder_path_fp16 = str(
                custom_tromr_paths.get("decoder_path_fp16", resolved_tromr_dir / "decoder_tromr_fp16.onnx")
            )
        return cfg

    def custom_homr_config_factory(*args: Any, **kwargs: Any) -> Any:
        return _apply_tromr_paths_to_config(orig_homr_config_cls(*args, **kwargs))

    def instrumented_detect_single_staffs(image_path: str, proc_config: Any) -> Any:
        nonlocal current_page_notehead_mask
        single = orig_detect_single_staffs(image_path, proc_config)
        preds = getattr(single, "predictions", None)
        current_page_notehead_mask = getattr(preds, "notehead", None) if preds is not None else None
        return single

    def instrumented_prepare_staff_image(
        debug: Any,
        index: int,
        staff: Any,
        staff_image: Any,
        regions: Any,
    ) -> Any:
        nonlocal last_prepared_transformed_staff, last_prepared_region
        last_prepared_region = homr_sp._calculate_region(staff, regions)
        prepared = orig_prepare_staff_image(debug, index, staff, staff_image, regions)
        last_prepared_transformed_staff = prepared[1]
        return prepared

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

            sym = EncodedSymbol(
                rhythm=r_tok,
                pitch=p_tok,
                lift=l_tok,
                articulation=a_tok,
                slur=s_tok,
                position=pos_tok,
                coordinates=attention,
            )
            if beat_constrained:
                rhythm_candidates_by_sym_id[id(sym)] = extract_topk_head_candidates(
                    rhythmsp[:, -1, :].reshape(-1),
                    self.inv_rhythm_vocab,
                )
            symbols.append(sym)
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
        nonlocal last_decoder_confs, last_prepared_transformed_staff, last_prepared_region, sliced_staves, total_staves, skipped_ossia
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
        last_prepared_transformed_staff = None
        last_prepared_region = None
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
        if (
            segnet_oracle
            and current_page_notehead_mask is not None
            and last_prepared_transformed_staff is not None
            and last_prepared_region is not None
        ):
            oracle_res = apply_segnet_geometry_oracle(
                result,
                captured,
                staff,
                last_prepared_transformed_staff,
                current_page_notehead_mask,
                last_prepared_region,
                regions=regions,
            )
            for ed in oracle_res["edits"]:
                all_segnet_edits.append({"staff_index": int(index), **ed})
            for gap in oracle_res["unexplained_gap_blobs"]:
                all_segnet_gaps.append({"staff_index": int(index), **gap})
        all_staff_runs.append((index, captured))
        return result

    def instrumented_generate_xml(
        xml_args: Any,
        result_staffs: list[list[Any]],
        title: str,
        inherited_times: list[tuple[str, str] | None] | None = None,
    ) -> Any:
        nonlocal page_inherited_times
        eff_inherited = inherited_times if inherited_times is not None else page_inherited_times
        inferred_list: list[tuple[str, str] | None] = (
            list(eff_inherited)
            if eff_inherited is not None
            else [None for _ in result_staffs]
        )
        while len(inferred_list) < len(result_staffs):
            inferred_list.append(None)
        used_inferred = False
        for part_idx, staff_syms in enumerate(result_staffs):
            if inferred_list[part_idx] is not None:
                continue
            inferred_ts = infer_canonical_opening_time_for_staff(staff_syms)
            if inferred_ts is not None:
                inferred_list[part_idx] = inferred_ts
                used_inferred = True
                all_inferred_opening_meters.append({
                    "part_index": part_idx,
                    "beats": inferred_ts[0],
                    "beat_type": inferred_ts[1],
                })
        if used_inferred:
            eff_inherited = inferred_list
        if beat_constrained:
            repairs = apply_beat_constrained_decoding_to_parts(
                result_staffs,
                rhythm_candidates_by_sym_id,
                inherited_times=eff_inherited,
            )
            all_constrained_repairs.extend(repairs)
        xml_el = orig_generate_xml(xml_args, result_staffs, title, eff_inherited)
        page_inherited_times = homr_main.last_time_signatures(xml_el)
        return xml_el

    collected: list[Path] = []
    with contextlib.ExitStack():
        homr_di.ScoreDecoder.generate = instrumented_generate
        homr_sp.parse_staff_image = instrumented_parse_staff_image
        homr_sp.prepare_staff_image = instrumented_prepare_staff_image
        homr_main.detect_single_staffs = instrumented_detect_single_staffs
        homr_main.generate_xml = instrumented_generate_xml
        if custom_tromr_paths is not None:
            homr_main.Config = custom_homr_config_factory
            homr_spt.inference = None
        try:
            from homr.segmentation.config import segnet_path_onnx, segnet_path_onnx_fp16
            from homr.transformer.configs import Config as HomrConfig

            t_cfg = _apply_tromr_paths_to_config(HomrConfig())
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
                current_page_notehead_mask = None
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
            homr_sp.prepare_staff_image = orig_prepare_staff_image
            homr_main.detect_single_staffs = orig_detect_single_staffs
            homr_main.generate_xml = orig_generate_xml
            if custom_tromr_paths is not None:
                homr_main.Config = orig_homr_config_cls
                homr_spt.inference = orig_tromr_inference

    if not collected:
        raise RuntimeError(f"Instrumented homr completed without producing MusicXML in {out_dir}")

    report = aggregate_measure_confidence(all_staff_runs, start_measure=1)
    report["constrained_decoding"] = {
        "enabled": beat_constrained,
        "repair_count": len(all_constrained_repairs),
        "repairs": all_constrained_repairs,
    }
    report["canonical_meter_prior"] = {
        "inferred_count": len(all_inferred_opening_meters),
        "inferred_meters": all_inferred_opening_meters,
    }
    report["segnet_geometry"] = {
        "enabled": segnet_oracle,
        "edit_count": len(all_segnet_edits),
        "gap_flag_count": len(all_segnet_gaps),
        "edits": all_segnet_edits,
        "unexplained_gap_blobs": all_segnet_gaps,
    }
    report["diagnostics"] = {
        "total_staves": total_staves,
        "sliced_staves": sliced_staves,
        "skipped_ossia": skipped_ossia,
        "adaptive_slice": adaptive_slice,
        "solo_mode": solo_mode,
        "preprocess": preprocess,
        "beat_constrained": beat_constrained,
        "segnet_oracle": segnet_oracle,
        "tromr_dir": str(resolved_tromr_dir) if resolved_tromr_dir is not None else None,
    }
    conf_path = out_dir / "omr_confidence.json"
    conf_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return collected, report
