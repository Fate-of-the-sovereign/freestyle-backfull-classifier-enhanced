from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from freestyleclf.constants import PHASE_CLASSES


@dataclass(frozen=True)
class ProjectConfig:
    name: str
    element_code: str
    element_name: str
    athlete: str | None = None


@dataclass(frozen=True)
class DataConfig:
    root: Path
    labels_csv: Path
    classes: tuple[str, ...]
    split_csv: Path | None = None
    image_column: str = "path"
    label_column: str = "label"


@dataclass(frozen=True)
class ModelConfig:
    task: str
    checkpoint: str
    image_size: int = 224
    num_labels: int = 7


@dataclass(frozen=True)
class TrainingConfig:
    output_dir: Path
    seed: int = 42
    epochs: int = 5
    batch_size: int = 8
    learning_rate: float = 5e-5
    weight_decay: float = 0.01
    fp16: bool = False


@dataclass(frozen=True)
class AppConfig:
    project: ProjectConfig
    data: DataConfig
    model: ModelConfig
    training: TrainingConfig
    raw: dict[str, Any]


def load_config(path: str | Path) -> AppConfig:
    config_path = Path(path)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    data_raw = raw.get("data", {})
    model_raw = raw.get("model", {})
    train_raw = raw.get("training", {})
    project_raw = raw.get("project", {})

    classes = tuple(data_raw.get("classes") or PHASE_CLASSES)
    return AppConfig(
        project=ProjectConfig(
            name=str(project_raw.get("name", "freestyle-backfull-classifier")),
            element_code=str(project_raw.get("element_code", "bFFF")),
            element_name=str(project_raw.get("element_name", "Back Full-Full-Full")),
            athlete=project_raw.get("athlete"),
        ),
        data=DataConfig(
            root=Path(data_raw.get("root", "data/dataset")),
            labels_csv=Path(data_raw.get("labels_csv", "data/dataset/labels.csv")),
            split_csv=Path(data_raw["split_csv"]) if data_raw.get("split_csv") else None,
            classes=classes,
            image_column=str(data_raw.get("image_column", "path")),
            label_column=str(data_raw.get("label_column", "label")),
        ),
        model=ModelConfig(
            task=str(model_raw.get("task", "image-classification")),
            checkpoint=str(model_raw.get("checkpoint", "google/vit-base-patch16-224")),
            image_size=int(model_raw.get("image_size", 224)),
            num_labels=int(model_raw.get("num_labels", len(classes))),
        ),
        training=TrainingConfig(
            output_dir=Path(train_raw.get("output_dir", "runs")),
            seed=int(train_raw.get("seed", 42)),
            epochs=int(train_raw.get("epochs", 5)),
            batch_size=int(train_raw.get("batch_size", 8)),
            learning_rate=float(train_raw.get("learning_rate", 5e-5)),
            weight_decay=float(train_raw.get("weight_decay", 0.01)),
            fp16=bool(train_raw.get("fp16", False)),
        ),
        raw=raw,
    )
