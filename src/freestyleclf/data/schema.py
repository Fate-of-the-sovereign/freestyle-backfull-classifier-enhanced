from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from freestyleclf.constants import PHASE_CLASSES


@dataclass(frozen=True)
class DatasetRow:
    path: str
    label: str
    video_id: str = "unknown"
    frame_index: int = -1
    athlete: str = "Drebenkov Igor"
    element: str = "bFFF"

    def validate(self, root: Path, classes: tuple[str, ...] = PHASE_CLASSES) -> list[str]:
        errors: list[str] = []
        if self.label not in classes:
            errors.append(f"unknown label: {self.label}")
        if not (root / self.path).exists():
            errors.append(f"missing image: {self.path}")
        if self.frame_index < -1:
            errors.append(f"invalid frame_index: {self.frame_index}")
        return errors
