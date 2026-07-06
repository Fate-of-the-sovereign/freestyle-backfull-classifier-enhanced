.PHONY: smoke-data smoke-pipeline full-pipeline report-artifacts validate analyze split quality test serve-api serve-ui clean

smoke-data:
	python -m freestyleclf create-smoke-data --output data/smoke --overwrite

validate:
	python -m freestyleclf validate-data data/smoke --labels data/smoke/labels.csv --output artifacts/smoke/validation_report.json

analyze:
	python -m freestyleclf analyze-data data/smoke --labels data/smoke/labels.csv --output artifacts/smoke/dataset_report.json

split:
	python -m freestyleclf split-data data/smoke/labels.csv --output artifacts/smoke/splits.csv --seed 42

smoke-pipeline: smoke-data validate analyze split
	python scripts/write_smoke_summary.py

report-artifacts:
	mkdir -p artifacts/smoke_report
	python scripts/export_report_artifacts.py --labels data/smoke/labels.csv --splits artifacts/smoke/splits.csv --output artifacts/smoke_report

full-pipeline:
	bash scripts/run_full_pipeline.sh

quality:
	ruff format --check .
	ruff check .
	mypy src tests
	pytest

test:
	pytest

serve-api:
	python -m freestyleclf serve-api --backend demo

serve-ui:
	python -m freestyleclf serve-ui

clean:
	rm -rf artifacts/smoke data/smoke .pytest_cache .ruff_cache
