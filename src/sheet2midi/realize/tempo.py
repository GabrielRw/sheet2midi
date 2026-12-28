"""Tempo map realizer handling tempo words, curves (rit./accel.), and fermatas."""

from __future__ import annotations

import bisect
import re
from fractions import Fraction

from ..schema import ScoreIR
from .timeline import UnrolledMeasure

_TEMPO_WORDS: tuple[tuple[str, float], ...] = (
    ("prestissimo", 184.0),
    ("presto", 168.0),
    ("allegro vivace", 148.0),
    ("allegro brillante", 136.0),
    ("allegro maestoso", 112.0),
    ("allegro scherzando", 132.0),
    ("allegro", 128.0),
    ("vivace", 144.0),
    ("allegretto", 108.0),
    ("moderato", 96.0),
    ("andantino", 84.0),
    ("andante cantabile", 72.0),
    ("andante", 76.0),
    ("larghetto", 64.0),
    ("adagio", 60.0),
    ("largo", 52.0),
    ("grave", 44.0),
)

_MM_RE = re.compile(r"(?:M\.?\s*M\.?|=\s*)(\d+(?:\.\d+)?)", re.IGNORECASE)
_NEGATED_TEMPO_RE = re.compile(
    r"\b(?:sans|senza|non)\s+(?:ralentir|rall\.?|rit\.?|ritardando|string\.?|stringendo|accel\.?|accelerando|allarg\.?)",
    re.IGNORECASE,
)
_RESTORE_TEMPO_TERMS: tuple[str, ...] = (
    "a tempo",
    "tempo i",
    "tempo primo",
    "i° tempo",
    "stesso tempo",
)


def parse_tempo_text(text: str | None, fallback: float = 100.0) -> float:
    """Estimate BPM from a classical tempo label or metronome string."""
    if not text:
        return fallback
    mm = _MM_RE.search(text)
    if mm:
        val = float(mm.group(1))
        if 20.0 <= val <= 320.0:
            return val
    low = text.lower()
    for phrase, bpm in _TEMPO_WORDS:
        if phrase in low:
            return bpm
    return fallback


class TempoMap:
    """Linear global quarter note tempo map with stepped ramps and fermata holds."""

    def __init__(
        self,
        score: ScoreIR,
        unrolled: list[UnrolledMeasure],
        default_bpm: float | None = None,
    ) -> None:
        self.base_bpm = float(default_bpm) if default_bpm is not None else 100.0
        # Map measure_number -> list of global_start offsets and preserve barline meter spans
        m_starts: dict[int, list[Fraction]] = {}
        m_lengths: dict[int, Fraction] = {}
        self.measure_meters: list[tuple[Fraction, Fraction, int, int]] = []
        for um in unrolled:
            m_starts.setdefault(um.measure.number, []).append(um.global_start)
            m_lengths[um.measure.number] = um.length_quarters
            self.measure_meters.append(
                (
                    um.global_start,
                    um.global_start + um.length_quarters,
                    um.time_signature.numerator,
                    um.time_signature.denominator,
                )
            )

        total_q = unrolled[-1].global_start + unrolled[-1].length_quarters if unrolled else Fraction(4)
        self.total_quarters = total_q

        # Collect raw events: (global_q, is_explicit_bpm, bpm_or_none, curve, end_q_or_none, target_ratio, text)
        raw_events: list[tuple[Fraction, bool, float | None, str | None, Fraction | None, float | None, str | None]] = []
        self.markers: list[tuple[Fraction, str]] = []

        for tm in score.tempo_marks:
            starts = m_starts.get(tm.measure, [])
            if not starts:
                continue
            text_val = tm.text or ""
            is_negated = bool(text_val and _NEGATED_TEMPO_RE.search(text_val))
            for m_start in starts:
                g_q = m_start + tm.onset
                if text_val:
                    self.markers.append((g_q, text_val))
                if is_negated and tm.bpm is None:
                    continue

                bpm_q: float | None = None
                is_explicit = False
                curve = None if is_negated else tm.curve
                if tm.bpm is not None:
                    bpm_q = float(tm.bpm) * float(tm.beat_unit)
                    is_explicit = True
                elif text_val and not curve:
                    low = text_val.lower()
                    if any(term in low for term in _RESTORE_TEMPO_TERMS) or any(
                        term in low for term in ("meno mosso", "poco meno", "più mosso", "piu mosso")
                    ):
                        bpm_q = None
                    else:
                        bpm_q = parse_tempo_text(text_val, self.base_bpm)

                end_q: Fraction | None = None
                if curve:
                    if tm.end_measure is not None:
                        e_starts = m_starts.get(tm.end_measure, [])
                        for es in e_starts:
                            cand = es + (tm.end_onset or Fraction(0))
                            if cand > g_q:
                                end_q = cand
                                break
                    else:
                        end_q = min(total_q, g_q + m_lengths.get(tm.measure, Fraction(4)))

                raw_events.append((g_q, is_explicit, bpm_q, curve, end_q, tm.target_ratio, tm.text))

        # Sort so explicit numeric BPM runs after text heuristics at the same g_q and wins
        raw_events.sort(key=lambda e: (e[0], 1 if e[1] else 0))

        # Expand into sorted (global_q, bpm) points
        points: dict[Fraction, float] = {Fraction(0): self.base_bpm}
        cur_bpm = self.base_bpm
        saved_bpm = self.base_bpm
        if default_bpm is not None:
            points[Fraction(0)] = float(default_bpm)
            cur_bpm = float(default_bpm)
            saved_bpm = cur_bpm

        for g_q, is_explicit, bpm_q, curve, end_q, target_ratio, text in raw_events:
            low = (text or "").lower()
            if not is_explicit and any(term in low for term in _RESTORE_TEMPO_TERMS):
                cur_bpm = saved_bpm
                points[g_q] = cur_bpm
                continue

            if not is_explicit and ("meno mosso" in low or "poco meno" in low):
                cur_bpm = max(24.0, min(300.0, saved_bpm * 0.84))
                points[g_q] = cur_bpm
                continue

            if not is_explicit and ("più mosso" in low or "piu mosso" in low):
                cur_bpm = max(24.0, min(300.0, saved_bpm * 1.16))
                points[g_q] = cur_bpm
                continue

            if curve and end_q is not None and end_q > g_q:
                ratio = target_ratio if target_ratio is not None else (0.72 if curve == "rit" else 1.22)
                start_bpm = cur_bpm
                target_bpm = max(24.0, min(300.0, start_bpm * ratio))
                step = Fraction(1, 4)
                pos = g_q
                while pos <= end_q:
                    frac = float(pos - g_q) / float(end_q - g_q)
                    points[pos] = start_bpm + (target_bpm - start_bpm) * frac
                    pos += step
                points[end_q] = target_bpm
                cur_bpm = target_bpm
            elif bpm_q is not None:
                if default_bpm is None or g_q > 0:
                    cur_bpm = max(24.0, min(300.0, bpm_q))
                    saved_bpm = cur_bpm
                    points[g_q] = cur_bpm

        self.events: list[tuple[Fraction, float]] = sorted(points.items(), key=lambda pair: pair[0])
        self._event_qs: list[Fraction] = [pair[0] for pair in self.events]
        self.markers.sort(key=lambda pair: pair[0])

    def bpm_at(self, q: Fraction) -> float:
        if not self._event_qs:
            return self.base_bpm
        idx = bisect.bisect_right(self._event_qs, q) - 1
        return self.events[max(0, idx)][1]

    def apply_fermata(self, start_q: Fraction, end_q: Fraction, ratio: float = 0.48) -> None:
        """Slow tempo across a fermata note and restore immediately afterwards."""
        if end_q <= start_q:
            return
        pre_bpm = self.bpm_at(start_q)
        post_bpm = self.bpm_at(end_q)
        fermata_bpm = max(20.0, pre_bpm * ratio)

        # Merge into events dict preserving other events
        ev_map = {q: bpm for q, bpm in self.events}
        ev_map[start_q] = fermata_bpm
        ev_map[end_q] = post_bpm
        self.events = sorted(ev_map.items(), key=lambda pair: pair[0])
        self._event_qs = [pair[0] for pair in self.events]

    def apply_rubato_curve(self, multipliers: list[tuple[Fraction, float]]) -> None:
        """Modulate the tempo map smoothly using (quarter, bpm_multiplier) points."""
        if not multipliers:
            return
        orig_events = list(self.events)
        orig_qs = list(self._event_qs)
        ordered_mults = sorted(multipliers, key=lambda pair: pair[0])
        mult_qs = [pair[0] for pair in ordered_mults]

        def _orig_bpm_at(q: Fraction) -> float:
            if not orig_qs:
                return self.base_bpm
            idx = bisect.bisect_right(orig_qs, q) - 1
            return orig_events[max(0, idx)][1]

        def _mult_at(q: Fraction) -> float:
            idx = bisect.bisect_right(mult_qs, q) - 1
            raw_m = ordered_mults[max(0, idx)][1]
            return max(0.82, min(1.18, float(raw_m)))

        ev_map: dict[Fraction, float] = {}
        for eq, ebpm in orig_events:
            # Keep fermata holds anchored rather than compounding further slowdowns
            if ebpm < 0.6 * self.base_bpm:
                ev_map[eq] = ebpm
            else:
                ev_map[eq] = max(24.0, min(300.0, ebpm * _mult_at(eq)))

        last_emitted: float | None = None
        for q, mult in ordered_mults:
            clamped_m = max(0.82, min(1.18, float(mult)))
            base = _orig_bpm_at(q)
            if base < 0.6 * self.base_bpm:
                continue
            scaled = max(24.0, min(300.0, base * clamped_m))
            if q == 0 or last_emitted is None or abs(scaled - last_emitted) >= 0.35:
                ev_map[q] = scaled
                last_emitted = scaled

        self.events = sorted(ev_map.items(), key=lambda pair: pair[0])
        self._event_qs = [pair[0] for pair in self.events]

    def quarters_to_seconds(self, q: Fraction) -> float:
        """Integrate the stepped tempo map from 0 to q quarters in seconds."""
        if q <= 0:
            return 0.0
        total_sec = 0.0
        for i, (eq, bpm) in enumerate(self.events):
            if eq >= q:
                break
            next_q = self.events[i + 1][0] if i + 1 < len(self.events) else q
            seg_end = min(q, next_q)
            if seg_end > eq:
                total_sec += float(seg_end - eq) * (60.0 / bpm)
        return total_sec
