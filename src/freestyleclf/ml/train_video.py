from __future__ import annotations

from pathlib import Path


def train_video_classifier(config_path: str | Path) -> Path:
    """Entry point placeholder for VideoMAE fine-tuning.

    The practical work uses this file as a reproducible boundary for the video
    experiment. The implementation should follow the Hugging Face video
    classification task: load clip manifest, sample frames, use VideoMAE image
    processor and train `AutoModelForVideoClassification`.
    """
    raise NotImplementedError(
        "VideoMAE training is documented in docs/EXPERIMENTS.md. "
        "Implement after collecting enough real clips for each phase."
    )
