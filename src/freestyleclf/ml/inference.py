from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

from freestyleclf.constants import PHASE_CLASSES


def demo_predict_image(image_path: str | Path) -> dict[str, Any]:
    """Deterministic demo classifier for API/UI smoke checks.

    It is not a neural network. It assigns a class by average vertical brightness,
    so the web contour can be tested without a trained model.
    """
    with Image.open(image_path) as image:
        gray = image.convert("L").resize((1, 1))
        value = gray.getpixel((0, 0))
    index = int(value) % len(PHASE_CLASSES)
    label = PHASE_CLASSES[index]
    return {"label": label, "score": 0.5, "backend": "demo", "top_k": [{"label": label, "score": 0.5}]}


def hf_predict_image(model_path: str | Path, image_path: str | Path, top_k: int = 3) -> list[dict[str, Any]]:
    try:
        from transformers import pipeline  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError('Install ML dependencies: pip install -e ".[ml]"') from exc
    classifier = pipeline("image-classification", model=str(model_path), top_k=top_k)
    return classifier(str(image_path))


def predict_video_frames(
    video_path: str | Path,
    output_csv: str | Path,
    fps: float = 5.0,
    backend: str = "demo",
    model_path: str | Path | None = None,
    top_k: int = 3,
) -> Path:
    """Sample video frames and classify them.

    This helper is intended for demonstration and report artifact generation.
    For a strict temporal model use the VideoMAE training/inference contour.
    """
    try:
        import cv2  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Install opencv-python to classify video frames") from exc

    import csv
    import tempfile

    input_path = Path(video_path)
    target = Path(output_csv)
    target.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {input_path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS) or fps
    step = max(1, int(round(source_fps / fps)))
    frame_index = 0
    saved_index = 0

    with target.open("w", encoding="utf-8", newline="") as fh, tempfile.TemporaryDirectory() as tmp:
        writer = csv.DictWriter(fh, fieldnames=["frame_index", "sample_index", "label", "score", "backend"])
        writer.writeheader()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_index % step == 0:
                frame_path = Path(tmp) / f"frame_{saved_index:06d}.jpg"
                cv2.imwrite(str(frame_path), frame)
                if backend == "demo":
                    pred = demo_predict_image(frame_path)
                    label = str(pred["label"])
                    score = float(pred["score"])
                else:
                    if model_path is None:
                        raise RuntimeError("model_path is required for hf backend")
                    predictions = hf_predict_image(model_path, frame_path, top_k=top_k)
                    first = predictions[0]
                    label = str(first["label"])
                    score = float(first["score"])
                writer.writerow(
                    {
                        "frame_index": frame_index,
                        "sample_index": saved_index,
                        "label": label,
                        "score": score,
                        "backend": backend,
                    }
                )
                saved_index += 1
            frame_index += 1
    cap.release()
    return target
