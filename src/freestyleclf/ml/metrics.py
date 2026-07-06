from __future__ import annotations

from collections import Counter
from typing import Iterable


def accuracy(y_true: Iterable[str], y_pred: Iterable[str]) -> float:
    true = list(y_true)
    pred = list(y_pred)
    if len(true) != len(pred):
        raise ValueError("y_true and y_pred must have equal length")
    if not true:
        return 0.0
    return sum(a == b for a, b in zip(true, pred, strict=True)) / len(true)


def precision_recall_f1_macro(y_true: Iterable[str], y_pred: Iterable[str], labels: Iterable[str]) -> dict[str, float]:
    true = list(y_true)
    pred = list(y_pred)
    labels_list = list(labels)
    scores: list[tuple[float, float, float]] = []
    for label in labels_list:
        tp = sum(t == label and p == label for t, p in zip(true, pred, strict=True))
        fp = sum(t != label and p == label for t, p in zip(true, pred, strict=True))
        fn = sum(t == label and p != label for t, p in zip(true, pred, strict=True))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        scores.append((precision, recall, f1))
    n = max(1, len(scores))
    return {
        "precision_macro": sum(s[0] for s in scores) / n,
        "recall_macro": sum(s[1] for s in scores) / n,
        "f1_macro": sum(s[2] for s in scores) / n,
    }


def majority_baseline(y_true: Iterable[str]) -> str | None:
    counter = Counter(y_true)
    if not counter:
        return None
    return counter.most_common(1)[0][0]
