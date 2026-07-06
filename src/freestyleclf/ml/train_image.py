from __future__ import annotations

import csv
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from freestyleclf.config import load_config


def train_image_classifier(config_path: str | Path) -> Path:
    """Fine-tune a Hugging Face image-classification model.

    This function is intentionally isolated from the smoke pipeline because it
    requires optional heavy ML dependencies: torch, datasets and transformers.
    """
    try:
        import evaluate  # type: ignore[import-not-found]
        import numpy as np  # type: ignore[no-redef]
        from datasets import Dataset, Image  # type: ignore[import-not-found]
        from transformers import (  # type: ignore[import-not-found]
            AutoImageProcessor,
            AutoModelForImageClassification,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError('Install ML dependencies: pip install -e ".[ml]"') from exc

    cfg = load_config(config_path)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = cfg.training.output_dir / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)

    label2id = {label: idx for idx, label in enumerate(cfg.data.classes)}
    id2label = {idx: label for label, idx in label2id.items()}
    (run_dir / "label2id.json").write_text(json.dumps(label2id, ensure_ascii=False, indent=2))
    (run_dir / "id2label.json").write_text(json.dumps(id2label, ensure_ascii=False, indent=2))

    records: list[dict[str, Any]] = []
    with cfg.data.labels_csv.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            records.append(
                {
                    "image": str(cfg.data.root / row[cfg.data.image_column]),
                    "label": label2id[row[cfg.data.label_column]],
                }
            )
    if not records:
        raise RuntimeError("No training records found")

    dataset = Dataset.from_list(records).cast_column("image", Image())
    dataset = dataset.train_test_split(test_size=0.2, seed=cfg.training.seed)

    processor = AutoImageProcessor.from_pretrained(cfg.model.checkpoint)

    def transform(batch: dict[str, Any]) -> dict[str, Any]:
        images = [image.convert("RGB") for image in batch["image"]]
        inputs = processor(images, return_tensors="pt")
        inputs["labels"] = batch["label"]
        return inputs

    prepared = dataset.with_transform(transform)
    model = AutoModelForImageClassification.from_pretrained(
        cfg.model.checkpoint,
        num_labels=len(cfg.data.classes),
        label2id=label2id,
        id2label={str(k): v for k, v in id2label.items()},
        ignore_mismatched_sizes=True,
    )
    metric_acc = evaluate.load("accuracy")
    metric_f1 = evaluate.load("f1")

    def compute_metrics(eval_pred: Any) -> dict[str, float]:
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        acc = metric_acc.compute(predictions=predictions, references=labels)["accuracy"]
        f1 = metric_f1.compute(predictions=predictions, references=labels, average="macro")["f1"]
        return {"accuracy": float(acc), "f1_macro": float(f1)}

    args = TrainingArguments(
        output_dir=str(run_dir / "checkpoints"),
        remove_unused_columns=False,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=cfg.training.learning_rate,
        per_device_train_batch_size=cfg.training.batch_size,
        per_device_eval_batch_size=cfg.training.batch_size,
        num_train_epochs=cfg.training.epochs,
        weight_decay=cfg.training.weight_decay,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        fp16=cfg.training.fp16,
        logging_dir=str(run_dir / "logs"),
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=prepared["train"],
        eval_dataset=prepared["test"],
        tokenizer=processor,
        compute_metrics=compute_metrics,
    )
    trainer.train()
    metrics = trainer.evaluate()
    trainer.save_model(str(run_dir / "model"))
    processor.save_pretrained(str(run_dir / "model"))
    (run_dir / "eval_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2))
    (run_dir / "config_resolved.json").write_text(json.dumps(cfg.raw, ensure_ascii=False, indent=2))
    return run_dir
