"""Deterministic musical invariant validator for ScoreIR."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from ..profiles import resolve_profile
from ..schema import ScoreIR, TimeSignature


@dataclass
class ValidationIssue:
    level: str
    code: str
    message: str
    location: str

    def to_dict(self) -> dict[str, str]:
        return {
            "level": self.level,
            "code": self.code,
            "message": self.message,
            "location": self.location,
        }


@dataclass
class ValidationReport:
    issues: list[ValidationIssue] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def errors(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.level == "error"]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.level == "warning"]

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "stats": self.stats,
            "issues": [i.to_dict() for i in self.issues],
        }


_MEASURE_LOC_RE = re.compile(r":m(\d+)(?:$|:)")
_CORE_DYNAMICS = frozenset({"ppp", "pp", "p", "mp", "mf", "f", "ff", "fff"})


def flagged_measures_from_report(report: ValidationReport) -> set[int]:
    """Extract unique 1-based measure numbers referenced by any error or warning."""
    flagged: set[int] = set()
    for issue in report.issues:
        m = _MEASURE_LOC_RE.search(issue.location or "")
        if m:
            flagged.add(int(m.group(1)))
    return flagged


def _check_tolerance(actual: Fraction, expected: Fraction, tol: Fraction = Fraction(1, 32)) -> bool:
    return abs(actual - expected) <= tol


def validate_score(score: ScoreIR) -> ValidationReport:
    """Validate musical invariants on a ScoreIR and return a ValidationReport."""
    issues: list[ValidationIssue] = []
    total_measures = 0
    total_events = 0
    total_pitched = 0
    measure_fingerprints: dict[tuple[str, ...], int] = {}

    if not score.parts:
        issues.append(ValidationIssue("error", "EMPTY_SCORE", "Score contains no parts.", "score"))
        return ValidationReport(issues=issues, stats={"parts": 0, "measures": 0, "events": 0, "pitched_notes": 0})

    for part in score.parts:
        profile = resolve_profile(part.instrument)
        if not part.measures:
            issues.append(ValidationIssue("error", "EMPTY_PART", f"Part {part.id} has no measures.", f"part:{part.id}"))
            continue

        total_measures += len(part.measures)
        active_ts = TimeSignature(4, 4)
        event_order: dict[str, tuple[int, Fraction, int]] = {}
        measure_lengths: dict[int, Fraction] = {}
        valid_measure_nums = {m.number for m in part.measures}

        # Track open tie_start pitches per (voice, staff)
        open_ties: dict[tuple[str, int], set[int]] = {}
        prev_mono_pitch: dict[tuple[str, int], int] = {}
        mono_history: dict[tuple[str, int], list[tuple[int, str]]] = {}
        seen_voltas: list[int] = []
        order_counter = 0

        # Precompute mid piece complementary split measure pairs across double barlines, repeats,
        # or new system time/key section breaks whose durations sum to the active bar length.
        pre_expected_q: list[Fraction] = []
        pre_max_span: list[Fraction | None] = []
        scan_ts = TimeSignature(4, 4)
        for m in part.measures:
            if m.time_signature is not None:
                scan_ts = m.time_signature
            pre_expected_q.append(scan_ts.measure_quarters)
            if m.events:
                pre_max_span.append(max(ev.onset + ev.duration for ev in m.events))
            else:
                pre_max_span.append(None)

        split_bar_expected: dict[int, Fraction] = {}
        paired_split_indices: set[int] = set()
        for idx_a in range(len(part.measures) - 1):
            if idx_a in paired_split_indices:
                continue
            m_a = part.measures[idx_a]
            m_b = part.measures[idx_a + 1]
            has_section_boundary = (
                m_a.double_barline
                or m_a.repeat_end
                or m_b.repeat_start
                or (m_b.new_system and (m_b.time_signature is not None or m_b.key_signature is not None))
            )
            if not has_section_boundary:
                continue
            span_a = pre_max_span[idx_a]
            span_b = pre_max_span[idx_a + 1]
            exp_a = pre_expected_q[idx_a]
            exp_b = pre_expected_q[idx_a + 1]
            if span_a is None or span_b is None or exp_a != exp_b:
                continue
            if (
                Fraction(0) < span_a < exp_a
                and Fraction(0) < span_b < exp_a
                and not _check_tolerance(span_a, exp_a)
                and not _check_tolerance(span_b, exp_a)
                and _check_tolerance(span_a + span_b, exp_a)
            ):
                split_bar_expected[idx_a] = span_a
                split_bar_expected[idx_a + 1] = span_b
                paired_split_indices.add(idx_a)
                paired_split_indices.add(idx_a + 1)

        for m_idx, measure in enumerate(part.measures):
            loc_m = f"{part.id}:m{measure.number}"
            if measure.time_signature is not None:
                active_ts = measure.time_signature
            expected_q = active_ts.measure_quarters
            measure_lengths[measure.number] = expected_q

            if measure.repeat_end and measure.repeat_times < 2:
                issues.append(
                    ValidationIssue("error", "REPEAT_TIMES", f"Invalid repeat_times={measure.repeat_times} (< 2).", loc_m)
                )
            if measure.volta:
                for v in measure.volta:
                    if v <= 0:
                        issues.append(ValidationIssue("error", "VOLTA_INVALID", f"Invalid volta number {v}.", loc_m))
                    seen_voltas.append(v)

            if not measure.events:
                issues.append(ValidationIssue("warning", "EMPTY_MEASURE", f"Measure {measure.number} has no events.", loc_m))
                continue

            # Group events by (voice, staff) to check beat sums
            voice_spans: dict[tuple[str, int], list[tuple[Fraction, Fraction]]] = {}
            voice_events: dict[tuple[str, int], list[Any]] = {}
            fp_parts: list[str] = []

            for ev in measure.events:
                order_counter += 1
                total_events += 1
                loc_e = f"{loc_m}:{ev.id}"
                event_order[ev.id] = (measure.number, ev.onset, order_counter)

                if ev.duration <= 0:
                    issues.append(ValidationIssue("error", "DURATION_NONPOSITIVE", f"Event duration {ev.duration} <= 0.", loc_e))
                elif ev.duration < Fraction(1, 32):
                    issues.append(ValidationIssue("warning", "DURATION_TINY", f"Very short event duration {ev.duration}.", loc_e))

                if ev.onset < 0:
                    issues.append(ValidationIssue("error", "ONSET_NEGATIVE", f"Negative onset {ev.onset}.", loc_e))

                vs = (ev.voice, ev.staff)
                voice_spans.setdefault(vs, []).append((ev.onset, ev.onset + ev.duration))
                voice_events.setdefault(vs, []).append(ev)

                if not ev.is_rest:
                    total_pitched += 1
                    fp_parts.append(",".join(str(p.midi) for p in ev.pitches) + f"@{ev.duration}")
                    for p in ev.pitches:
                        if p.midi < profile.min_midi or p.midi > profile.max_midi:
                            issues.append(
                                ValidationIssue(
                                    "warning",
                                    "RANGE",
                                    f"Written pitch MIDI {p.midi} ({p.step}{p.octave}) outside {profile.name} range {profile.min_midi}..{profile.max_midi}.",
                                    loc_e,
                                )
                            )
                        if abs(p.alter) > 1:
                            issues.append(
                                ValidationIssue(
                                    "warning",
                                    "DOUBLE_ACC",
                                    f"Double accidental alter={p.alter} on {p.step}{p.octave}.",
                                    loc_e,
                                )
                            )

                    # Melodic leap warning for monophonic single note events
                    if len(ev.pitches) == 1:
                        cur_midi = ev.pitches[0].midi
                        if vs in prev_mono_pitch:
                            leap = abs(cur_midi - prev_mono_pitch[vs])
                            if leap > 16:
                                issues.append(
                                    ValidationIssue(
                                        "warning",
                                        "LARGE_LEAP",
                                        f"Large melodic leap of {leap} semitones ({prev_mono_pitch[vs]} -> {cur_midi}).",
                                        loc_e,
                                    )
                                )
                        prev_mono_pitch[vs] = cur_midi
                        hist = mono_history.setdefault(vs, [])
                        hist.append((cur_midi, loc_e))
                        if len(hist) >= 3:
                            p_prev, _ = hist[-3]
                            p_cur, cur_loc = hist[-2]
                            p_next, _ = hist[-1]
                            if (
                                abs(p_cur - p_prev) >= 11
                                and abs(p_next - p_cur) >= 11
                                and (p_cur - p_prev) * (p_next - p_cur) < 0
                                and abs(p_next - p_prev) <= 7
                            ):
                                issues.append(
                                    ValidationIssue(
                                        "warning",
                                        "OCTAVE_OUTLIER",
                                        f"Isolated octave outlier MIDI {p_cur} between {p_prev} and {p_next}.",
                                        cur_loc,
                                    )
                                )

                    if ev.breath_after and (ev.tie_start or any(p.tie_start for p in ev.pitches)):
                        issues.append(
                            ValidationIssue(
                                "warning",
                                "BREATH_MID_TIE",
                                "Breath mark placed inside an active tie_start.",
                                loc_e,
                            )
                        )

            if fp_parts:
                fp_key = tuple(fp_parts)
                measure_fingerprints[fp_key] = measure_fingerprints.get(fp_key, 0) + 1

            # Check per (voice, staff) beat sum
            is_first = m_idx == 0
            is_last = m_idx == len(part.measures) - 1
            eff_expected_q = split_bar_expected.get(m_idx, expected_q)
            primary_voice_by_staff: dict[int, str] = {}
            for vs in voice_spans:
                v_id, st_num = vs
                sort_key = (0, int(v_id)) if v_id.isdigit() else (1, v_id)
                cur_best = primary_voice_by_staff.get(st_num)
                if cur_best is None:
                    primary_voice_by_staff[st_num] = v_id
                else:
                    best_key = (0, int(cur_best)) if cur_best.isdigit() else (1, cur_best)
                    if sort_key < best_key:
                        primary_voice_by_staff[st_num] = v_id
            primary_ok_by_staff: dict[int, bool] = {}
            for vs, spans in voice_spans.items():
                if vs[0] == primary_voice_by_staff[vs[1]]:
                    primary_ok_by_staff[vs[1]] = _check_tolerance(max(end for _, end in spans), eff_expected_q)
            for vs, spans in voice_spans.items():
                actual_q = max(end for _, end in spans)
                sum_dur = sum((end - start for start, end in spans), Fraction(0))
                if not _check_tolerance(actual_q, eff_expected_q):
                    if vs[0] != primary_voice_by_staff[vs[1]] and actual_q < eff_expected_q and primary_ok_by_staff.get(vs[1], False):
                        # Partial secondary or cue voice is allowed when the staff primary voice fills the bar
                        continue
                    if is_first and (measure.implicit_pickup or actual_q < expected_q):
                        # Pickup measure allowed
                        continue
                    if is_last and actual_q < expected_q:
                        # Check balanced pickup + final partial bar if applicable
                        first_m = part.measures[0]
                        first_end = max((e.onset + e.duration for e in first_m.events), default=expected_q)
                        if first_end < expected_q and _check_tolerance(first_end + actual_q, expected_q):
                            continue
                        issues.append(
                            ValidationIssue(
                                "warning",
                                "PARTIAL_FINAL_BAR",
                                f"Final measure voice {vs[0]} staff {vs[1]} has {actual_q} quarters (expected {expected_q}).",
                                loc_m,
                            )
                        )
                        continue
                    issues.append(
                        ValidationIssue(
                            "error",
                            "BEAT_SUM",
                            f"Measure voice {vs[0]} staff {vs[1]} spans {actual_q} quarters (sum={sum_dur}, expected {expected_q}).",
                            loc_m,
                        )
                    )

            # Flag triplet-inflation signature: >=10 fast notes ending with 0.5 + 0.75 in 4/4
            if active_ts.numerator == 4 and active_ts.denominator == 4:
                for _vs, ev_list in voice_events.items():
                    ordered = sorted(ev_list, key=lambda e: e.onset)
                    fast_count = sum(1 for e in ordered if not e.is_rest and e.duration <= Fraction(3, 8))
                    if fast_count >= 10 and len(ordered) >= 2:
                        e_prev, e_last = ordered[-2], ordered[-1]
                        if (
                            not e_prev.is_rest
                            and not e_last.is_rest
                            and e_prev.duration == Fraction(1, 2)
                            and e_last.duration == Fraction(3, 4)
                        ):
                            issues.append(
                                ValidationIssue(
                                    "warning",
                                    "SUSPICIOUS_ASYMMETRIC_BAR_END",
                                    f"Bar with {fast_count} fast notes ends on 1/2 + 3/4 (1.25 beats); possible OMR triplet inflation.",
                                    loc_m,
                                )
                            )

            # Check tie chains inside and across measures per (voice, staff)
            for vs, ev_list in voice_events.items():
                ordered = sorted(ev_list, key=lambda e: e.onset)
                for ev in ordered:
                    if ev.is_rest:
                        continue
                    pending = open_ties.setdefault(vs, set())
                    stop_midis = {p.midi for p in ev.pitches if p.tie_stop or ev.tie_stop}
                    start_midis = {p.midi for p in ev.pitches if p.tie_start or ev.tie_start}
                    if stop_midis:
                        unmatched = stop_midis - pending
                        if not pending or unmatched:
                            issues.append(
                                ValidationIssue(
                                    "warning",
                                    "TIE_ORPHAN_STOP",
                                    f"tie_stop without matching preceding tie_start for MIDI {sorted(unmatched or stop_midis)}.",
                                    f"{loc_m}:{ev.id}",
                                )
                            )
                        pending -= stop_midis
                    if start_midis:
                        pending |= start_midis

        # Dangling tie_start at end of part
        for vs, pending in open_ties.items():
            if pending:
                issues.append(
                    ValidationIssue(
                        "warning",
                        "TIE_DANGLING_START",
                        f"Unclosed tie_start at end of part for voice {vs[0]} staff {vs[1]} MIDI {sorted(pending)}.",
                        f"part:{part.id}",
                    )
                )

        # Volta sequence sanity check
        if seen_voltas and 1 not in seen_voltas:
            issues.append(
                ValidationIssue("warning", "VOLTA_MISSING_1", f"Volta endings present without 1st ending: {seen_voltas}.", f"part:{part.id}")
            )

        # Slur anchor integrity
        for slur in part.slurs:
            if slur.start_event_id not in event_order:
                issues.append(
                    ValidationIssue("error", "SLUR_ANCHOR", f"Slur start event {slur.start_event_id!r} not found.", f"part:{part.id}")
                )
            elif slur.end_event_id not in event_order:
                issues.append(
                    ValidationIssue("error", "SLUR_ANCHOR", f"Slur end event {slur.end_event_id!r} not found.", f"part:{part.id}")
                )
            elif event_order[slur.start_event_id] >= event_order[slur.end_event_id]:
                issues.append(
                    ValidationIssue(
                        "error",
                        "SLUR_ORDER",
                        f"Slur start {slur.start_event_id!r} does not precede end {slur.end_event_id!r}.",
                        f"part:{part.id}",
                    )
                )

        # Dynamic anchor bounds and offbeat placement heuristic
        events_by_m: dict[int, list] = {m.number: sorted(m.events, key=lambda e: e.onset) for m in part.measures}
        active_ts_by_m: dict[int, TimeSignature] = {}
        cur_ts = TimeSignature(4, 4)
        for m in part.measures:
            if m.time_signature is not None:
                cur_ts = m.time_signature
            active_ts_by_m[m.number] = cur_ts

        for dm in part.dynamics:
            if dm.measure not in valid_measure_nums:
                issues.append(
                    ValidationIssue("error", "DYN_MEASURE", f"Dynamic {dm.mark!r} references missing measure {dm.measure}.", f"part:{part.id}")
                )
            elif dm.onset < 0 or dm.onset > measure_lengths.get(dm.measure, Fraction(4)) + Fraction(1, 16):
                issues.append(
                    ValidationIssue("warning", "DYN_ONSET", f"Dynamic {dm.mark!r} onset {dm.onset} out of measure bounds.", f"{part.id}:m{dm.measure}")
                )
            elif dm.mark.lower() in _CORE_DYNAMICS:
                mts = active_ts_by_m.get(dm.measure, TimeSignature(4, 4))
                if mts.numerator == 4 and mts.denominator == 4 and dm.onset.denominator >= 2:
                    m_evs = events_by_m.get(dm.measure, [])
                    prev_evs = [e for e in m_evs if e.onset < dm.onset]
                    if prev_evs and prev_evs[-1].duration <= Fraction(1, 2):
                        issues.append(
                            ValidationIssue(
                                "warning",
                                "SUSPICIOUS_OFFBEAT_DYNAMIC",
                                f"Dynamic {dm.mark!r} sits on fractional beat onset {dm.onset} in 4/4 after a short note.",
                                f"{part.id}:m{dm.measure}",
                            )
                        )

        # Hairpin anchor bounds
        for hp in part.hairpins:
            if hp.start_measure not in valid_measure_nums or hp.end_measure not in valid_measure_nums:
                issues.append(
                    ValidationIssue("error", "HAIRPIN_MEASURE", f"Hairpin {hp.kind} references missing measure {hp.start_measure}..{hp.end_measure}.", f"part:{part.id}")
                )
            elif (hp.start_measure, hp.start_onset) > (hp.end_measure, hp.end_onset):
                issues.append(
                    ValidationIssue("error", "HAIRPIN_ORDER", f"Hairpin {hp.kind} start precedes end mismatch ({hp.start_measure} > {hp.end_measure}).", f"part:{part.id}")
                )

    duplicate_measures = sum(count - 1 for count in measure_fingerprints.values() if count > 1)
    stats = {
        "parts": len(score.parts),
        "measures": total_measures,
        "events": total_events,
        "pitched_notes": total_pitched,
        "duplicate_measures": duplicate_measures,
    }

    omr_conf = (score.source or {}).get("omr_confidence") if isinstance(score.source, dict) else None
    if isinstance(omr_conf, dict) and isinstance(omr_conf.get("measures"), list):
        primary_pid = score.parts[0].id if score.parts else "P1"
        low_conf_count = 0
        for entry in omr_conf["measures"]:
            if not isinstance(entry, dict):
                continue
            reasons = entry.get("flagged_reasons") or []
            if not reasons:
                continue
            m_num = entry.get("measure")
            if not isinstance(m_num, int):
                continue
            low_conf_count += 1
            reason_str = ", ".join(str(r) for r in reasons)
            hints: list[str] = []
            for tok in (entry.get("uncertain_tokens") or [])[:3]:
                if not isinstance(tok, dict):
                    continue
                p1 = tok.get("pitch", "?")
                p2 = tok.get("top2_pitch", "?")
                l1 = tok.get("lift", "_")
                l2 = tok.get("top2_lift", "_")
                hints.append(f"{p1}{'' if l1 in ('_', '.') else l1} vs {p2}{'' if l2 in ('_', '.') else l2}")
            hint_str = f" ({'; '.join(hints)})" if hints else ""
            msg = (
                f"OMR uncertain [{reason_str}]: m{m_num} "
                f"min_pitch_margin={entry.get('min_pitch_margin')} "
                f"min_lift_margin={entry.get('min_lift_margin')}{hint_str}"
            )
            issues.append(ValidationIssue("warning", "OMR_LOW_CONFIDENCE", msg, f"{primary_pid}:m{m_num}"))
        stats["omr_low_confidence_measures"] = low_conf_count

    return ValidationReport(issues=issues, stats=stats)
