from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw

from freestyleclf.constants import PHASE_CLASSES
from freestyleclf.ml.metrics import accuracy, precision_recall_f1_macro


def _read_labels(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _demo_predictions(labels: Iterable[str]) -> list[str]:
    """Create deterministic pseudo-predictions for report artifact examples.

    The output is marked as a smoke report and must not be interpreted as real model quality.
    """
    result: list[str] = []
    classes = list(PHASE_CLASSES)
    for idx, label in enumerate(labels):
        if idx % 11 == 0:
            result.append(classes[(classes.index(label) + 1) % len(classes)])
        else:
            result.append(label)
    return result


def _confusion_matrix(y_true: list[str], y_pred: list[str]) -> list[list[int]]:
    label_to_idx = {label: idx for idx, label in enumerate(PHASE_CLASSES)}
    matrix = [[0 for _ in PHASE_CLASSES] for _ in PHASE_CLASSES]
    for true, pred in zip(y_true, y_pred, strict=True):
        matrix[label_to_idx[true]][label_to_idx[pred]] += 1
    return matrix


def _write_matrix_csv(matrix: list[list[int]], output: Path) -> None:
    with output.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["true/pred", *PHASE_CLASSES])
        for label, row in zip(PHASE_CLASSES, matrix, strict=True):
            writer.writerow([label, *row])


def _write_matrix_png(matrix: list[list[int]], output: Path) -> None:
    cell = 72
    left = 130
    top = 72
    width = left + cell * len(PHASE_CLASSES) + 20
    height = top + cell * len(PHASE_CLASSES) + 40
    max_value = max(max(row) for row in matrix) or 1
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    draw.text((left, 16), "Confusion matrix, smoke report", fill=(0, 0, 0))
    for col, label in enumerate(PHASE_CLASSES):
        draw.text((left + col * cell + 4, top - 32), label[:8], fill=(0, 0, 0))
    for row_idx, label in enumerate(PHASE_CLASSES):
        draw.text((8, top + row_idx * cell + 24), label, fill=(0, 0, 0))
        for col_idx, value in enumerate(matrix[row_idx]):
            intensity = int(255 - 180 * (value / max_value))
            x0 = left + col_idx * cell
            y0 = top + row_idx * cell
            x1 = x0 + cell
            y1 = y0 + cell
            draw.rectangle((x0, y0, x1, y1), fill=(intensity, intensity, 255), outline=(80, 80, 80))
            draw.text((x0 + 24, y0 + 24), str(value), fill=(0, 0, 0))
    image.save(output)


def export_report_artifacts(labels_csv: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = _read_labels(labels_csv)
    y_true = [row["label"] for row in rows]
    y_pred = _demo_predictions(y_true)
    metrics = {
        "report_type": "smoke_demo",
        "benchmark_eligible": False,
        "note": "Synthetic smoke report. Do not use as real model quality.",
        "num_samples": len(y_true),
        "class_counts": dict(Counter(y_true)),
        "accuracy": accuracy(y_true, y_pred),
        **precision_recall_f1_macro(y_true, y_pred, PHASE_CLASSES),
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    with (output_dir / "predictions_sample.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["path", "true_label", "predicted_label", "is_correct"])
        writer.writeheader()
        for row, pred in zip(rows, y_pred, strict=True):
            writer.writerow(
                {
                    "path": row["path"],
                    "true_label": row["label"],
                    "predicted_label": pred,
                    "is_correct": str(row["label"] == pred).lower(),
                }
            )

    matrix = _confusion_matrix(y_true, y_pred)
    _write_matrix_csv(matrix, output_dir / "confusion_matrix.csv")
    _write_matrix_png(matrix, output_dir / "confusion_matrix.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--splits", type=Path, help="Reserved for report compatibility")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    export_report_artifacts(args.labels, args.output)
    print(f"Report artifacts saved to {args.output}")


if __name__ == "__main__":
    main()
