#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

mkdir -p artifacts/smoke artifacts/smoke_report

python -m freestyleclf create-smoke-data --output data/smoke --frames-per-class 12 --overwrite
python -m freestyleclf validate-data data/smoke --labels data/smoke/labels.csv --output artifacts/smoke/validation_report.json
python -m freestyleclf analyze-data data/smoke --labels data/smoke/labels.csv --output artifacts/smoke/dataset_report.json
python -m freestyleclf split-data data/smoke/labels.csv --output artifacts/smoke/splits.csv --seed 42
python scripts/export_report_artifacts.py   --labels data/smoke/labels.csv   --splits artifacts/smoke/splits.csv   --output artifacts/smoke_report
python scripts/write_smoke_summary.py

echo "Smoke pipeline finished. See artifacts/smoke_report/."
