from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from freestyleclf.constants import LABEL_DESCRIPTIONS, PHASE_CLASSES
from freestyleclf.ml.inference import demo_predict_image, hf_predict_image


def create_app(backend: str = "demo", model_path: str | None = None) -> Any:
    try:
        from fastapi import FastAPI, File, UploadFile  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError('Install web dependencies: pip install -e ".[web]"') from exc

    app = FastAPI(title="Freestyle Back Full-Full-Full Classifier", version="0.1.0")

    @app.get("/health/live")
    def live() -> dict[str, str]:
        return {"status": "live"}

    @app.get("/health/ready")
    def ready() -> dict[str, str]:
        return {"status": "ready", "backend": backend}

    @app.get("/api/v1/classes")
    def classes() -> list[dict[str, Any]]:
        return [
            {"id": idx, "label": label, "description": LABEL_DESCRIPTIONS[label]}
            for idx, label in enumerate(PHASE_CLASSES)
        ]

    @app.post("/api/v1/classify")
    async def classify(file: UploadFile = File(...)) -> dict[str, Any]:
        suffix = Path(file.filename or "image.jpg").suffix or ".jpg"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await file.read())
            tmp_path = Path(tmp.name)
        try:
            if backend == "demo":
                return demo_predict_image(tmp_path)
            if not model_path:
                raise RuntimeError("model_path is required for Hugging Face backend")
            predictions = hf_predict_image(model_path, tmp_path)
            return {"backend": "hf", "top_k": predictions, "label": predictions[0]["label"]}
        finally:
            tmp_path.unlink(missing_ok=True)

    return app
