from pathlib import Path

from freestyleclf.data.smoke import create_smoke_dataset
from freestyleclf.data.validation import validate_dataset


def test_smoke_dataset_is_valid(tmp_path: Path) -> None:
    labels = create_smoke_dataset(tmp_path / "smoke", frames_per_class=2)
    report = validate_dataset(tmp_path / "smoke", labels)
    assert report["ok"] is True
    assert report["total_rows"] == 14
