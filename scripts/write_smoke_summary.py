from __future__ import annotations

import json
from pathlib import Path

summary_path = Path("artifacts/smoke/smoke_summary.md")
summary_path.parent.mkdir(parents=True, exist_ok=True)
report_path = Path("artifacts/smoke/dataset_report.json")
validation_path = Path("artifacts/smoke/validation_report.json")
report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
validation = json.loads(validation_path.read_text(encoding="utf-8")) if validation_path.exists() else {}
summary_path.write_text(
    "# Smoke pipeline report\n\n"
    f"Validation OK: `{validation.get('ok')}`\n\n"
    f"Total frames: `{report.get('total_frames')}`\n\n"
    "Synthetic data are used only for integration testing and are not benchmark-eligible.\n",
    encoding="utf-8",
)
print(f"Wrote {summary_path}")
