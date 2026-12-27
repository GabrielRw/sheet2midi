"""Dataset alignment, windowing, and Timestral fine tuning pipeline."""

from .dataset import (
    AlignedPerformance,
    align_score_to_performance,
    build_dataset_from_manifest,
    generate_synthetic_human_dataset,
    slice_training_windows,
)
from .finetune_timestral import (
    evaluate_checkpoint,
    finetune_timestral,
    musical_pinball_smoothness_loss,
)

__all__ = [
    "AlignedPerformance",
    "align_score_to_performance",
    "slice_training_windows",
    "build_dataset_from_manifest",
    "generate_synthetic_human_dataset",
    "musical_pinball_smoothness_loss",
    "finetune_timestral",
    "evaluate_checkpoint",
]
