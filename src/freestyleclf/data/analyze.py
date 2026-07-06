from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from freestyleclf.constants import PHASE_CLASSES
from freestyleclf.data.dataset import read_labels


def analyze_dataset(root: str | Path, labels: str | Path, classes: tuple[str, ...] = PHASE_CLASSES) -> dict[str, Any]:
    rows = read_labels(labels)
    class_counts = Counter(row.label for row in rows)
    video_counts = Counter(row.video_id for row in rows)
    total = len(rows)
    distribution = {
        class_name: {
            "count": class_counts.get(class_name, 0),
            "share": round(class_counts.get(class_name, 0) / total, 4) if total else 0,
        }
        for class_name in classes
    }
    return {
        "root": str(root),
        "labels": str(labels),
        "total_frames": total,
        "num_classes": len(classes),
        "class_distribution": distribution,
        "video_counts": dict(video_counts),
        "class_imbalance_ratio": round(
            max(class_counts.values()) / max(1, min(class_counts.values())), 4
        )
        if class_counts
        else 0,
    }
