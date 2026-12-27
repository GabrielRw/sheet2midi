"""Expressive performance realization from ScoreIR."""

from .dynamics import DYNAMIC_LEVEL, DynamicCurvePlanner, level_to_cc, level_to_velocity
from .ornaments import (
    diatonic_lower_neighbor,
    diatonic_upper_neighbor,
    expand_arpeggio,
    expand_graces,
    expand_mordent,
    expand_trill,
    expand_turn,
)
from .performance import (
    RealizedCC,
    RealizedLyric,
    RealizedNote,
    RealizedPerformance,
    RealizedTrack,
    realize_score,
)
from .tempo import TempoMap
from .timeline import PlayNote, UnrolledMeasure, build_play_notes, unroll_part_measures
from .timestral_curves import (
    CATEGORICAL_COVARIATE_NAMES,
    CHANNEL_BOUNDS,
    CHANNEL_SCALES,
    CONTINUOUS_COVARIATE_NAMES,
    TARGET_CHANNEL_NAMES,
    ExpressiveCurvePlan,
    extract_rich_covariates,
    extract_score_covariates,
    generate_timestral_curves,
    load_timestral_forecaster,
    resolve_timestral_model_id,
)

__all__ = [
    "DYNAMIC_LEVEL",
    "DynamicCurvePlanner",
    "level_to_velocity",
    "level_to_cc",
    "diatonic_upper_neighbor",
    "diatonic_lower_neighbor",
    "expand_graces",
    "expand_trill",
    "expand_turn",
    "expand_mordent",
    "expand_arpeggio",
    "TempoMap",
    "UnrolledMeasure",
    "PlayNote",
    "unroll_part_measures",
    "build_play_notes",
    "RealizedNote",
    "RealizedCC",
    "RealizedLyric",
    "RealizedTrack",
    "RealizedPerformance",
    "realize_score",
    "TARGET_CHANNEL_NAMES",
    "CHANNEL_SCALES",
    "CHANNEL_BOUNDS",
    "CONTINUOUS_COVARIATE_NAMES",
    "CATEGORICAL_COVARIATE_NAMES",
    "ExpressiveCurvePlan",
    "extract_rich_covariates",
    "extract_score_covariates",
    "generate_timestral_curves",
    "load_timestral_forecaster",
    "resolve_timestral_model_id",
]
