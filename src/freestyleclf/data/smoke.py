from __future__ import annotations

import math
import shutil
from pathlib import Path

from PIL import Image, ImageDraw

from freestyleclf.constants import ATHLETE_NAME, ELEMENT_CODE, PHASE_CLASSES
from freestyleclf.data.dataset import write_labels
from freestyleclf.data.schema import DatasetRow


def _pose(label: str, frame: int) -> tuple[int, int, float]:
    base_x = 30 + frame * 8
    if label == "approach":
        return base_x, 150, 0.0
    if label == "takeoff":
        return base_x, 130 - frame * 4, 0.2
    if label == "full_1":
        return base_x, 90, math.pi / 3 + frame * 0.15
    if label == "full_2":
        return base_x, 80, math.pi + frame * 0.15
    if label == "full_3":
        return base_x, 95, 5 * math.pi / 3 + frame * 0.15
    if label == "landing":
        return base_x, 145, -0.15
    return base_x, 160, 0.0


def _draw_stick(draw: ImageDraw.ImageDraw, cx: int, cy: int, angle: float, label: str) -> None:
    length = 38
    dx = int(math.cos(angle) * length)
    dy = int(math.sin(angle) * length)
    body_color = (20, 40, 90) if label != "other" else (80, 80, 80)
    draw.ellipse((cx - 7, cy - 50, cx + 7, cy - 36), fill=(240, 190, 140), outline=(0, 0, 0))
    draw.line((cx, cy - 35, cx + dx, cy - 5 + dy), fill=body_color, width=5)
    draw.line((cx + dx // 2, cy - 22 + dy // 2, cx - 22, cy - 8), fill=body_color, width=4)
    draw.line((cx + dx // 2, cy - 22 + dy // 2, cx + 24, cy - 8), fill=body_color, width=4)
    draw.line((cx + dx, cy - 5 + dy, cx - 20, cy + 22), fill=body_color, width=4)
    draw.line((cx + dx, cy - 5 + dy, cx + 26, cy + 20), fill=body_color, width=4)


def create_smoke_dataset(output: str | Path, frames_per_class: int = 12, overwrite: bool = False) -> Path:
    root = Path(output)
    if root.exists() and overwrite:
        shutil.rmtree(root)
    (root / "frames").mkdir(parents=True, exist_ok=True)

    rows: list[DatasetRow] = []
    for label_id, label in enumerate(PHASE_CLASSES):
        class_dir = root / "frames" / label
        class_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(frames_per_class):
            img = Image.new("RGB", (224, 224), (225, 235, 245))
            draw = ImageDraw.Draw(img)
            draw.rectangle((0, 172, 224, 224), fill=(230, 230, 230))
            draw.line((0, 172, 224, 172), fill=(120, 120, 120), width=2)
            draw.text((8, 8), f"{label} / {ELEMENT_CODE}", fill=(0, 0, 0))
            cx, cy, angle = _pose(label, idx)
            _draw_stick(draw, cx % 210 + 7, cy, angle, label)
            path = class_dir / f"{label}_{idx:03d}.jpg"
            img.save(path, quality=92)
            rows.append(
                DatasetRow(
                    path=str(path.relative_to(root)),
                    label=label,
                    video_id="synthetic_smoke",
                    frame_index=label_id * frames_per_class + idx,
                    athlete=ATHLETE_NAME,
                    element=ELEMENT_CODE,
                )
            )
    write_labels(root / "labels.csv", rows)
    (root / "synthetic_manifest.json").write_text(
        '{\n  "benchmark_eligible": false,\n  "reason": "synthetic data for smoke testing only"\n}\n',
        encoding="utf-8",
    )
    return root / "labels.csv"
