from __future__ import annotations

import csv
from pathlib import Path

from freestyleclf.data.schema import DatasetRow

FIELDNAMES = ["path", "label", "video_id", "frame_index", "athlete", "element"]


def read_labels(path: str | Path) -> list[DatasetRow]:
    rows: list[DatasetRow] = []
    with Path(path).open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for raw in reader:
            rows.append(
                DatasetRow(
                    path=str(raw["path"]),
                    label=str(raw["label"]),
                    video_id=str(raw.get("video_id") or "unknown"),
                    frame_index=int(raw.get("frame_index") or -1),
                    athlete=str(raw.get("athlete") or "Drebenkov Igor"),
                    element=str(raw.get("element") or "bFFF"),
                )
            )
    return rows


def write_labels(path: str | Path, rows: list[DatasetRow]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "path": row.path,
                    "label": row.label,
                    "video_id": row.video_id,
                    "frame_index": row.frame_index,
                    "athlete": row.athlete,
                    "element": row.element,
                }
            )
