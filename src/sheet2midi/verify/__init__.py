"""Deterministic score validation, backtesting, and round trip visual audit rendering."""

from .audit_render import export_musicxml, render_audit_svg
from .backtest import (
    ScoreBacktestResult,
    backtest_score,
    build_golden_entry,
    compare_omr_to_ground_truth,
    run_trompetbox_backtest,
    save_golden_snapshot,
    verify_golden_snapshot,
)
from .validator import ValidationIssue, ValidationReport, validate_score

__all__ = [
    "ValidationIssue",
    "ValidationReport",
    "validate_score",
    "export_musicxml",
    "render_audit_svg",
    "ScoreBacktestResult",
    "backtest_score",
    "build_golden_entry",
    "compare_omr_to_ground_truth",
    "save_golden_snapshot",
    "verify_golden_snapshot",
    "run_trompetbox_backtest",
]
