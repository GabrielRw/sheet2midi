"""Unit tests for SegNet 2D notehead ink and ledger line geometry oracle (zero LLM)."""

from __future__ import annotations

import unittest
from dataclasses import dataclass
from typing import Any

try:
    import cv2
    import numpy as np
except ImportError:  # pragma: no cover - optional dependency on stdlib CI
    cv2 = None  # type: ignore[assignment]
    np = None  # type: ignore[assignment]

from sheet2midi.ingest.homr_instrumented import SymbolConfidence
from sheet2midi.ingest.segnet_geometry import (
    apply_segnet_geometry_oracle,
    compute_true_staff_units,
    diatonic_step_to_pitch,
    extract_staff_notehead_blobs,
    ledger_lines_for_step,
    measure_blob_diatonic_step,
    pitch_to_diatonic_step,
)


@dataclass
class _MockStaffPoint:
    x: float
    y: list[float]


class _MockStaff:
    def __init__(self, grid: list[_MockStaffPoint], *, is_grandstaff: bool = False) -> None:
        self.grid = grid
        self.is_grandstaff = is_grandstaff
        self.min_x = min(p.x for p in grid)
        self.max_x = max(p.x for p in grid)
        self.min_y = min(min(p.y) for p in grid)
        self.max_y = max(max(p.y) for p in grid)
        # Replicate homr's StaffPoint.average_unit_size bug across merged 10 line grand staves.
        all_means = [
            sum(p.y[i + 1] - p.y[i] for i in range(len(p.y) - 1)) / max(1, len(p.y) - 1)
            for p in grid
        ]
        all_means.sort()
        self.average_unit_size = all_means[len(all_means) // 2]


class _MockSymbol:
    def __init__(
        self,
        rhythm: str,
        pitch: str = ".",
        lift: str = ".",
        articulation: str = ".",
        slur: str = ".",
        position: str = ".",
        coordinates: tuple[float, float] | None = None,
    ) -> None:
        self.rhythm = rhythm
        self.pitch = pitch
        self.lift = lift
        self.articulation = articulation
        self.slur = slur
        self.position = position
        self.coordinates = coordinates
        self._duration: Any = "cached"


def _make_conf(
    rhythm: str,
    pitch: str = ".",
    lift: str = "_",
    *,
    p_prob: float = 0.99,
    p_margin: float = 0.98,
    top2_pitch: str = "C4",
) -> SymbolConfidence:
    return SymbolConfidence(
        rhythm=rhythm,
        pitch=pitch,
        lift=lift,
        rhythm_prob=0.99,
        rhythm_margin=0.98,
        pitch_prob=p_prob,
        pitch_margin=p_margin,
        pitch_entropy=0.02 if p_prob > 0.95 else 0.7,
        top2_pitch=top2_pitch,
        lift_prob=0.99,
        lift_margin=0.98,
        lift_entropy=0.02,
        top2_lift="_",
    )


def _make_synthetic_grand_staff(
    *,
    unit: float = 16.0,
    upper_top: float = 100.0,
    lower_top: float = 240.0,
    scale_x: float = 0.8,
    scale_y: float = 0.5,
    offset_y: float = 20.0,
) -> tuple[_MockStaff, _MockStaff, list[int]]:
    upper_ys = [upper_top + i * unit for i in range(5)]
    lower_ys = [lower_top + i * unit for i in range(5)]
    ys_10 = upper_ys + lower_ys
    orig_grid = [_MockStaffPoint(x=float(x), y=list(ys_10)) for x in range(100, 1101, 100)]
    tr_grid = [
        _MockStaffPoint(x=p.x * scale_x, y=[v * scale_y + offset_y for v in p.y])
        for p in orig_grid
    ]
    orig_staff = _MockStaff(orig_grid, is_grandstaff=True)
    tr_staff = _MockStaff(tr_grid, is_grandstaff=True)
    # Standard homr region: 4 * average_unit_size around staff (simulated clip above deep B0).
    region = [60, int(upper_top - 4 * unit), 1140, int(lower_ys[4] + 5 * unit)]
    return orig_staff, tr_staff, region


def _draw_blob(mask: Any, cx: float, cy: float, rx: int, ry: int) -> None:
    cv2.ellipse(mask, (int(round(cx)), int(round(cy))), (rx, ry), 0, 0, 360, 255, -1)


class TestSegNetGeometry(unittest.TestCase):
    def test_pitch_step_and_ledger_conversions(self) -> None:
        self.assertEqual(pitch_to_diatonic_step("G2", "clef_F4"), 0)
        self.assertEqual(pitch_to_diatonic_step("F3", "clef_F4"), 6)
        self.assertEqual(pitch_to_diatonic_step("C2", "clef_F4"), -4)
        self.assertEqual(pitch_to_diatonic_step("C1", "clef_F4"), -11)
        self.assertEqual(pitch_to_diatonic_step("B0", "clef_F4"), -12)
        self.assertEqual(diatonic_step_to_pitch(-11, "clef_F4"), "C1")
        self.assertEqual(diatonic_step_to_pitch(-8, "clef_F4"), "F1")
        self.assertEqual(diatonic_step_to_pitch(6, "clef_G2"), "D5")
        self.assertEqual(ledger_lines_for_step(0), 0)
        self.assertEqual(ledger_lines_for_step(-2), 1)
        self.assertEqual(ledger_lines_for_step(-4), 2)
        self.assertEqual(ledger_lines_for_step(12), 2)

    @unittest.skipIf(np is None or cv2 is None, "numpy or opencv not installed")
    def test_grand_staff_unit_trap_and_sliver_filtering(self) -> None:
        orig_staff, tr_staff, region = _make_synthetic_grand_staff(unit=16.0, upper_top=100.0, lower_top=240.0)
        # Confirm naive average_unit_size is inflated by the inter staff gap.
        self.assertGreater(orig_staff.average_unit_size, 22.0)
        u_up, u_lo, is_grand = compute_true_staff_units(orig_staff)
        self.assertTrue(is_grand)
        self.assertAlmostEqual(u_up, 16.0, places=3)
        self.assertAlmostEqual(u_lo, 16.0, places=3)

        mask = np.zeros((500, 1200), dtype=np.uint8)
        # 2px thin horizontal staff line sliver (must be filtered out).
        mask[115:117, 300:340] = 255
        # Valid isolated notehead on bass line 1 (G2 = step 0, y = 240 + 4*16 = 304).
        _draw_blob(mask, 400.0, 304.0, rx=9, ry=7)
        # Vertical merged chord clump (bh = 36 > 1.55 * 16 = 24.8 gives isolated=False).
        _draw_blob(mask, 500.0, 272.0, rx=9, ry=18)

        blobs = extract_staff_notehead_blobs(mask, orig_staff, tr_staff, region)
        self.assertEqual(len(blobs), 2)
        iso = [b for b in blobs if b.isolated]
        clump = [b for b in blobs if not b.isolated]
        self.assertEqual(len(iso), 1)
        self.assertEqual(len(clump), 1)
        self.assertTrue(iso[0].is_lower)
        self.assertAlmostEqual(measure_blob_diatonic_step(iso[0], orig_staff, True), 0.0, delta=0.15)

    @unittest.skipIf(np is None or cv2 is None, "numpy or opencv not installed")
    def test_deep_ledger_pitch_correction_with_partner_bias_and_high_conf_guard(self) -> None:
        orig_staff, tr_staff, region = _make_synthetic_grand_staff(unit=16.0, upper_top=100.0, lower_top=240.0)
        # Lower staff bottom line G2 is at y = 304.0.
        # Draw chord at px=400:
        #   Partner C2 (true step -4 at y=336.0) shifted up slightly by +0.25 steps (y=334.0, measured -3.75).
        #   Deep C#1 (true step -11 at y=392.0) also shifted up by +0.25 steps (y=390.0, measured -10.75).
        # Also draw a high confidence deep ledger note at px=600 (true A1 = -6, shifted visually) that MUST stay untouched.
        mask = np.zeros((500, 1200), dtype=np.uint8)
        _draw_blob(mask, 400.0, 334.0, rx=9, ry=7)  # C2 partner
        _draw_blob(mask, 400.0, 390.0, rx=9, ry=7)  # C#1 deep ledger (TrOMR misread E#1 = -9)
        _draw_blob(mask, 600.0, 368.0, rx=9, ry=7)  # F1 (-8), but TrOMR has p1=0.99 on A1 (-6)

        # Canvas coords via scale_x=0.8, scale_y=0.5, offset_y=20.
        syms = [
            _MockSymbol("clef_G2", position="upper"),
            _MockSymbol("chord"),
            _MockSymbol("clef_F4", position="lower"),
            _MockSymbol("note_4", pitch="C2", lift="_", position="lower", coordinates=(320.0, 187.0)),
            _MockSymbol("chord"),
            _MockSymbol("note_4", pitch="E1", lift="#", position="lower", coordinates=(320.0, 210.0)),
            _MockSymbol("note_4", pitch="A1", lift="_", position="lower", coordinates=(480.0, 196.0)),
        ]
        confs = [
            _make_conf("clef_G2"),
            _make_conf("chord"),
            _make_conf("clef_F4"),
            _make_conf("note_4", "C2", "_", p_prob=1.0, p_margin=1.0),
            _make_conf("chord"),
            _make_conf("note_4", "E1", "#", p_prob=0.60, p_margin=0.20, top2_pitch="D1"),
            _make_conf("note_4", "A1", "_", p_prob=0.99, p_margin=0.98, top2_pitch="F1"),
        ]

        res = apply_segnet_geometry_oracle(syms, confs, orig_staff, tr_staff, mask, region)
        self.assertEqual(len(res["edits"]), 1)
        self.assertEqual(res["edits"][0]["kind"], "correct_deep_ledger_pitch")
        self.assertEqual(syms[5].pitch, "C1")
        self.assertEqual(syms[5].lift, "#")
        # High confidence p1=0.99 note stayed untouched.
        self.assertEqual(syms[6].pitch, "A1")

    @unittest.skipIf(np is None or cv2 is None, "numpy or opencv not installed")
    def test_cross_staff_guard_blocks_upper_lower_leak(self) -> None:
        orig_staff, tr_staff, region = _make_synthetic_grand_staff(unit=16.0, upper_top=100.0, lower_top=240.0)
        # Upper bottom line E4 is at y=164; midpoint between staves is (164+240)/2 = 202.
        # Put a blob on the lower staff (y=240 for A3 on bass) directly under an uncertain low upper note (A3 = step -4).
        mask = np.zeros((500, 1200), dtype=np.uint8)
        _draw_blob(mask, 400.0, 240.0, rx=9, ry=7)

        syms = [
            _MockSymbol("clef_G2", position="upper"),
            _MockSymbol("chord"),
            _MockSymbol("clef_F4", position="lower"),
            _MockSymbol("note_4", pitch="A3", lift="_", position="upper", coordinates=(320.0, 118.0)),
        ]
        confs = [
            _make_conf("clef_G2"),
            _make_conf("chord"),
            _make_conf("clef_F4"),
            _make_conf("note_4", "A3", "_", p_prob=0.70, p_margin=0.30, top2_pitch="G3"),
        ]
        res = apply_segnet_geometry_oracle(syms, confs, orig_staff, tr_staff, mask, region)
        self.assertEqual(res["edits"], [])
        self.assertEqual(syms[3].pitch, "A3")

    @unittest.skipIf(np is None or cv2 is None, "numpy or opencv not installed")
    def test_rescue_empty_pitch_note(self) -> None:
        orig_staff, tr_staff, region = _make_synthetic_grand_staff(unit=16.0, upper_top=100.0, lower_top=240.0)
        # Upper treble line 4 (D5, step +6) is at y = 100 + 16 = 116.0 mapped to canvas (320.0, 78.0).
        mask = np.zeros((500, 1200), dtype=np.uint8)
        _draw_blob(mask, 400.0, 116.0, rx=9, ry=7)

        syms = [
            _MockSymbol("clef_G2", position="upper"),
            _MockSymbol("note_8", pitch="_", lift="#", position="upper", coordinates=(322.0, 79.0)),
        ]
        confs = [
            _make_conf("clef_G2"),
            _make_conf("note_8", "_", "#", p_prob=0.40, p_margin=0.10, top2_pitch="D5"),
        ]
        res = apply_segnet_geometry_oracle(syms, confs, orig_staff, tr_staff, mask, region)
        self.assertEqual(len(res["edits"]), 1)
        self.assertEqual(res["edits"][0]["kind"], "rescue_empty_pitch")
        self.assertEqual(syms[1].pitch, "D5")
        self.assertEqual(syms[1].lift, "#")

    @unittest.skipIf(np is None or cv2 is None, "numpy or opencv not installed")
    def test_recover_clipped_octave_and_unexplained_gap_diagnostic(self) -> None:
        orig_staff, tr_staff, region = _make_synthetic_grand_staff(unit=16.0, upper_top=100.0, lower_top=240.0)
        # Lower staff bottom line G2 is at y=304.0; region bottom is 304 + 5*16 = 384.
        # Anchor B1 (step -5) at y = 304 + 2.5*16 = 344.0 (canvas y = 192.0, x = 320.0).
        # Clipped octave B0 (step -12) at y = 304 + 6*16 = 400.0 (below region[3]=384 so clipped=True).
        # Also draw an unexplained in canvas blob far to the right (px=700, py=116 at canvas x=560) for gap flag.
        mask = np.zeros((500, 1200), dtype=np.uint8)
        _draw_blob(mask, 400.0, 344.0, rx=9, ry=7)  # B1 anchor
        _draw_blob(mask, 402.0, 400.0, rx=9, ry=7)  # B0 clipped octave
        _draw_blob(mask, 700.0, 116.0, rx=9, ry=7)  # unexplained upper gap blob

        syms = [
            _MockSymbol("clef_G2", position="upper"),
            _MockSymbol("chord"),
            _MockSymbol("clef_F4", position="lower"),
            _MockSymbol("note_4", pitch="D5", lift="_", position="upper", coordinates=(320.0, 78.0)),
            _MockSymbol("chord"),
            _MockSymbol("note_4", pitch="B1", lift="_", position="lower", coordinates=(320.0, 192.0)),
        ]
        confs = [
            _make_conf("clef_G2"),
            _make_conf("chord"),
            _make_conf("clef_F4"),
            _make_conf("note_4", "D5", "_"),
            _make_conf("chord"),
            _make_conf("note_4", "B1", "_"),
        ]
        res = apply_segnet_geometry_oracle(syms, confs, orig_staff, tr_staff, mask, region)
        self.assertEqual(len(res["edits"]), 1)
        self.assertEqual(res["edits"][0]["kind"], "recover_clipped_octave")
        self.assertEqual(res["edits"][0]["new_pitch"], "B0")
        # Spliced [chord, note_4 B0] right after anchor B1 giving total 8 symbols and aligned confs.
        self.assertEqual(len(syms), 8)
        self.assertEqual(len(confs), 8)
        self.assertEqual(syms[6].rhythm, "chord")
        self.assertEqual(syms[7].pitch, "B0")
        self.assertEqual(syms[7].rhythm, "note_4")
        self.assertEqual(syms[7].position, "lower")
        self.assertIsNone(syms[7]._duration)
        # Unexplained X gap blob flagged in diagnostics.
        self.assertEqual(len(res["unexplained_gap_blobs"]), 1)
        self.assertFalse(res["unexplained_gap_blobs"][0]["is_lower"])


if __name__ == "__main__":
    unittest.main()
