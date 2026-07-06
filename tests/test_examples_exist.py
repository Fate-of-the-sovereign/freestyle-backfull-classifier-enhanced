from pathlib import Path


def test_examples_exist() -> None:
    root = Path(__file__).resolve().parents[1]
    assert (root / "examples" / "labels_sample.csv").exists()
    assert (root / "MODEL_CARD.md").exists()
    assert (root / "DATA_CARD.md").exists()
