from __future__ import annotations

import csv
import random
from collections import defaultdict
from pathlib import Path

from freestyleclf.data.dataset import read_labels


def stratified_split(
    labels_csv: str | Path,
    output: str | Path,
    train_share: float = 0.7,
    val_share: float = 0.15,
    seed: int = 42,
) -> Path:
    if not 0 < train_share < 1:
        raise ValueError("train_share must be between 0 and 1")
    if not 0 <= val_share < 1:
        raise ValueError("val_share must be between 0 and 1")
    if train_share + val_share >= 1:
        raise ValueError("train_share + val_share must be < 1")

    rng = random.Random(seed)
    rows = read_labels(labels_csv)
    grouped: dict[str, list] = defaultdict(list)
    for row in rows:
        grouped[row.label].append(row)

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["path", "label", "split"])
        writer.writeheader()
        for label, label_rows in sorted(grouped.items()):
            rng.shuffle(label_rows)
            n = len(label_rows)
            train_end = max(1, int(n * train_share))
            val_end = min(n, train_end + max(1, int(n * val_share))) if n >= 3 else train_end
            for index, row in enumerate(label_rows):
                split = "train" if index < train_end else "val" if index < val_end else "test"
                writer.writerow({"path": row.path, "label": label, "split": split})
    return output_path
