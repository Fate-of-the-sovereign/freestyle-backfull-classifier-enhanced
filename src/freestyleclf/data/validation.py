from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image

from freestyleclf.constants import PHASE_CLASSES
from freestyleclf.data.dataset import read_labels


def validate_dataset(root: str | Path, labels: str | Path, classes: tuple[str, ...] = PHASE_CLASSES) -> dict[str, Any]:
    root_path = Path(root)
    rows = read_labels(labels)
    errors: list[dict[str, Any]] = []
    duplicates = [path for path, count in Counter(row.path for row in rows).items() if count > 1]

    for index, row in enumerate(rows):
        row_errors = row.validate(root_path, classes)
        image_path = root_path / row.path
        if image_path.exists():
            try:
                with Image.open(image_path) as img:
                    if img.width < 16 or img.height < 16:
                        row_errors.append(f"image too small: {img.size}")
            except Exception as exc:  # noqa: BLE001
                row_errors.append(f"cannot read image: {exc}")
        if row_errors:
            errors.append({"row": index, "path": row.path, "errors": row_errors})

    class_counts = Counter(row.label for row in rows)
    missing_classes = [name for name in classes if class_counts.get(name, 0) == 0]
    report = {
        "root": str(root_path),
        "labels": str(labels),
        "total_rows": len(rows),
        "class_counts": dict(class_counts),
        "duplicates": duplicates,
        "missing_classes": missing_classes,
        "errors": errors,
        "ok": not errors and not duplicates and not missing_classes,
    }
    return report
