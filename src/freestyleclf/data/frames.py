from __future__ import annotations

from pathlib import Path


def extract_frames(input_video: str | Path, output: str | Path, fps: float = 10.0) -> int:
    """Extract frames using OpenCV.

    OpenCV is optional because the smoke pipeline does not need it.
    """
    try:
        import cv2  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Install opencv-python to extract frames from video") from exc

    input_path = Path(input_video)
    output_dir = Path(output)
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {input_path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS) or fps
    step = max(1, int(round(source_fps / fps)))
    frame_index = 0
    saved = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_index % step == 0:
            target = output_dir / f"frame_{saved:06d}.jpg"
            cv2.imwrite(str(target), frame)
            saved += 1
        frame_index += 1
    cap.release()
    return saved
