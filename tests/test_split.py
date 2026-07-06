from pathlib import Path

from freestyleclf.data.smoke import create_smoke_dataset
from freestyleclf.data.split import stratified_split


def test_split_file_created(tmp_path: Path) -> None:
    labels = create_smoke_dataset(tmp_path / "smoke", frames_per_class=4)
    output = stratified_split(labels, tmp_path / "splits.csv")
    assert output.exists()
    text = output.read_text(encoding="utf-8")
    assert "train" in text
    assert "val" in text
