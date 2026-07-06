from freestyleclf.constants import PHASE_CLASSES
from freestyleclf.ml.metrics import accuracy, precision_recall_f1_macro


def test_accuracy() -> None:
    assert accuracy(["a", "b", "c"], ["a", "x", "c"]) == 2 / 3


def test_macro_metrics_have_keys() -> None:
    metrics = precision_recall_f1_macro(
        ["approach", "takeoff", "takeoff"],
        ["approach", "approach", "takeoff"],
        PHASE_CLASSES,
    )
    assert set(metrics) == {"precision_macro", "recall_macro", "f1_macro"}
    assert 0 <= metrics["f1_macro"] <= 1
