"""Continuous dynamics, hairpins, fp swells, and expression planner.

Generalized from TrompetBox trumpet-synth.js buildDynamicPlan().
"""

from __future__ import annotations

import bisect
import re
from fractions import Fraction

from ..schema import Part
from .timeline import UnrolledMeasure

DYNAMIC_LEVEL: dict[str, float] = {
    "pppp": 0.0,
    "ppp": 0.0,
    "pp": 1.0,
    "p": 2.0,
    "mp": 3.0,
    "mf": 4.0,
    "f": 5.0,
    "ff": 6.0,
    "fff": 7.0,
    "ffff": 7.0,
    "sf": 5.8,
    "sfz": 6.2,
    "fz": 5.8,
    "rf": 5.8,
    "rfz": 5.8,
    "sffz": 6.8,
    "fp": 5.0,
    "pf": 2.0,
}

_SPIKE_MARKS: frozenset[str] = frozenset({"sf", "sfz", "fz", "rf", "rfz", "sffz"})
_CRESC_RE = re.compile(r"cresc", re.IGNORECASE)
_DIM_RE = re.compile(r"dim|decresc|morendo|smorz|perdend", re.IGNORECASE)


def dynamic_to_level(mark: str, fallback: float = 4.0) -> float:
    """Map a dynamic marking string to continuous level 0.0..7.0."""
    key = (mark or "").strip().lower()
    return DYNAMIC_LEVEL.get(key, fallback)


def level_to_velocity(level: float) -> int:
    """Map continuous dynamic level 0..7 to MIDI Note On velocity 24..122."""
    clamped = max(0.0, min(7.0, level))
    return max(24, min(122, round(24 + (clamped / 7.0) * 98)))


def level_to_cc(level: float) -> int:
    """Map continuous dynamic level 0..7 to MIDI CC expression value 26..127."""
    clamped = max(0.0, min(7.0, level))
    return max(26, min(127, round(26 + (clamped / 7.0) * 101)))


class DynamicCurvePlanner:
    """Resolve continuous dynamic level at any global quarter offset."""

    def __init__(
        self,
        part: Part,
        unrolled: list[UnrolledMeasure],
        default_dynamic: str = "mf",
        staff: int | None = None,
    ) -> None:
        self.default_level = dynamic_to_level(default_dynamic, 4.0)
        self.staff = staff
        # Map measure_number -> list of global_start offsets (for repeated measures)
        m_starts: dict[int, list[Fraction]] = {}
        for um in unrolled:
            m_starts.setdefault(um.measure.number, []).append(um.global_start)

        # Ambient anchor points: (global_quarter, level, mark_lower)
        # Single onset spikes (sfz, sf, fz, rf, rfz, sffz) live in self._spikes
        self._marks: list[tuple[Fraction, float, str]] = []
        self._spikes: list[tuple[Fraction, float, str]] = []
        self._fp_points: list[Fraction] = []
        for dm in part.dynamics:
            if staff is not None and dm.staff is not None and dm.staff != staff:
                continue
            for m_start in m_starts.get(dm.measure, []):
                g_q = m_start + dm.onset
                mark_low = dm.mark.strip().lower()
                lvl = dynamic_to_level(mark_low, self.default_level)
                if mark_low in _SPIKE_MARKS:
                    self._spikes.append((g_q, lvl, mark_low))
                    continue
                self._marks.append((g_q, lvl, mark_low))
                if mark_low == "fp":
                    self._fp_points.append(g_q)
        self._marks.sort(key=lambda item: item[0])
        self._spikes.sort(key=lambda item: item[0])
        self._mark_qs: list[Fraction] = [m[0] for m in self._marks]
        self._spike_qs: list[Fraction] = [s[0] for s in self._spikes]

        # Hairpin ramps: (start_q, end_q, start_lvl, end_lvl, anchored)
        self._ramps: list[tuple[Fraction, Fraction, float, float, bool]] = []
        covered_starts: set[Fraction] = set()
        for hp in part.hairpins:
            if staff is not None and hp.staff is not None and hp.staff != staff:
                continue
            starts = m_starts.get(hp.start_measure, [])
            ends = m_starts.get(hp.end_measure, [])
            if not starts or not ends:
                continue
            for _idx, m_start in enumerate(starts):
                s_q = m_start + hp.start_onset
                # Pick matching occurrence of end_measure >= s_q
                e_q: Fraction | None = None
                for end_m_start in ends:
                    cand = end_m_start + hp.end_onset
                    if cand >= s_q:
                        e_q = cand
                        break
                if e_q is None or e_q <= s_q:
                    continue
                covered_starts.add(s_q)
                start_lvl = self._base_level_at(s_q)
                is_dim = hp.kind.lower().startswith(("dim", "dec"))
                # Look for an explicit dynamic right near e_q
                explicit_target = self._explicit_level_near(e_q, Fraction(1, 2))
                anchored = explicit_target is not None
                if explicit_target is None:
                    delta = -1.35 if is_dim else 1.35
                    target_lvl = max(0.0, min(7.0, start_lvl + delta))
                else:
                    target_lvl = explicit_target
                self._ramps.append((s_q, e_q, start_lvl, target_lvl, anchored))

        # Expression text ramps (cresc., dim., decresc., morendo, smorz.)
        for ex in part.expressions:
            is_cresc = bool(_CRESC_RE.search(ex.text))
            is_dim = bool(_DIM_RE.search(ex.text))
            if not is_cresc and not is_dim:
                continue
            for m_start in m_starts.get(ex.measure, []):
                s_q = m_start + ex.onset
                if s_q in covered_starts:
                    continue
                # Find next explicit dynamic within 16 quarters, else span 4 quarters
                next_mark = next(
                    ((q, lvl) for q, lvl, _ in self._marks if s_q < q <= s_q + Fraction(16)),
                    None,
                )
                start_lvl = self._base_level_at(s_q)
                anchored = next_mark is not None
                if next_mark is not None:
                    e_q, target_lvl = next_mark
                else:
                    e_q = s_q + Fraction(4)
                    delta = -1.35 if is_dim else 1.35
                    target_lvl = max(0.0, min(7.0, start_lvl + delta))
                self._ramps.append((s_q, e_q, start_lvl, target_lvl, anchored))

        self._ramps.sort(key=lambda r: r[0])

    def _base_level_at(self, q: Fraction) -> float:
        idx = bisect.bisect_right(self._mark_qs, q) - 1
        if idx < 0:
            return self.default_level
        m_q, m_lvl, m_mark = self._marks[idx]
        if m_mark == "fp" and q > m_q + Fraction(1, 4):
            return DYNAMIC_LEVEL["p"]
        return m_lvl

    def spike_level_at(self, q: Fraction, tol: Fraction = Fraction(1, 32)) -> float | None:
        """Return single onset accent spike level (sfz, sf, fz, rf, rfz, sffz) near q."""
        if not self._spike_qs:
            return None
        pos = bisect.bisect_left(self._spike_qs, q - tol)
        best_lvl: float | None = None
        while pos < len(self._spike_qs) and self._spike_qs[pos] <= q + tol:
            lvl = self._spikes[pos][1]
            if best_lvl is None or lvl > best_lvl:
                best_lvl = lvl
            pos += 1
        return best_lvl

    def _explicit_level_near(self, target_q: Fraction, tol: Fraction) -> float | None:
        pos = bisect.bisect_left(self._mark_qs, target_q - tol)
        best_lvl: float | None = None
        best_dist = tol + Fraction(1)
        while pos < len(self._mark_qs) and self._mark_qs[pos] <= target_q + tol:
            dist = abs(self._mark_qs[pos] - target_q)
            if dist <= tol and dist < best_dist:
                best_dist = dist
                best_lvl = self._marks[pos][1]
            pos += 1
        return best_lvl

    def level_at(self, q: Fraction) -> float:
        """Compute continuous dynamic level 0..7 at global quarter offset q."""
        # Check active hairpin/expression ramps first
        for s_q, e_q, s_lvl, e_lvl, _ in self._ramps:
            if s_q <= q <= e_q and e_q > s_q:
                frac = float(q - s_q) / float(e_q - s_q)
                return max(0.0, min(7.0, s_lvl + (e_lvl - s_lvl) * frac))

        # Hold anchored ramps, relax unanchored swells back toward the ambient dynamic
        base_lvl = self._base_level_at(q)
        lvl = base_lvl
        idx = bisect.bisect_right(self._mark_qs, q) - 1
        last_mark_q = self._mark_qs[idx] if idx >= 0 else Fraction(-1)
        for _s_q, e_q, _, e_lvl, anchored in self._ramps:
            if e_q < q and e_q >= last_mark_q:
                if anchored:
                    lvl = e_lvl
                else:
                    decay = min(1.0, max(0.0, float(q - (e_q + Fraction(1))) / 4.0))
                    lvl = e_lvl + (base_lvl - e_lvl) * decay
        return max(0.0, min(7.0, lvl))

    def has_dynamic_change_in(self, start_q: Fraction, end_q: Fraction) -> bool:
        """Return True if a hairpin, fp, or dynamic mark falls inside [start_q, end_q]."""
        for s_q, e_q, _, _, _ in self._ramps:
            if s_q <= end_q and e_q >= start_q:
                return True
        for fp_q in self._fp_points:
            if start_q <= fp_q <= end_q:
                return True
        for m_q, _, _ in self._marks:
            if start_q < m_q <= end_q:
                return True
        return False

    def sample_note_cc(self, start_q: Fraction, end_q: Fraction, sustained: bool) -> list[tuple[Fraction, int]]:
        """Sample CC expression curve across a note, deduplicating steps smaller than 2."""
        step = Fraction(1, 8)
        dur = end_q - start_q
        if not sustained and not self.has_dynamic_change_in(start_q, end_q):
            return []

        points: list[tuple[Fraction, int]] = []
        # Check for fp spike right at start_q
        if any(abs(fp_q - start_q) <= Fraction(1, 32) for fp_q in self._fp_points) and dur >= Fraction(1, 4):
            points.append((start_q, level_to_cc(DYNAMIC_LEVEL["fp"])))
            drop_q = min(end_q, start_q + min(Fraction(1, 2), dur / Fraction(3)))
            points.append((drop_q, level_to_cc(DYNAMIC_LEVEL["p"])))
            return points

        cur = start_q
        last_val: int | None = None
        while cur < end_q:
            val = level_to_cc(self.level_at(cur))
            if last_val is None or abs(val - last_val) >= 2:
                points.append((cur, val))
                last_val = val
            cur += step

        # Ensure end point is captured if dynamic moved significantly
        end_val = level_to_cc(self.level_at(end_q))
        if last_val is None or abs(end_val - last_val) >= 2:
            points.append((end_q, end_val))

        return points
