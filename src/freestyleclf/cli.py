from __future__ import annotations

import argparse
from pathlib import Path

from freestyleclf.data.analyze import analyze_dataset
from freestyleclf.data.frames import extract_frames
from freestyleclf.data.smoke import create_smoke_dataset
from freestyleclf.data.split import stratified_split
from freestyleclf.data.validation import validate_dataset
from freestyleclf.ml.inference import demo_predict_image, hf_predict_image, predict_video_frames
from freestyleclf.ml.train_image import train_image_classifier
from freestyleclf.ml.train_video import train_video_classifier
from freestyleclf.utils.files import write_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="freestyleclf")
    sub = parser.add_subparsers(dest="command", required=True)

    smoke = sub.add_parser("create-smoke-data")
    smoke.add_argument("--output", required=True)
    smoke.add_argument("--frames-per-class", type=int, default=12)
    smoke.add_argument("--overwrite", action="store_true")

    validate = sub.add_parser("validate-data")
    validate.add_argument("root")
    validate.add_argument("--labels", required=True)
    validate.add_argument("--output")

    analyze = sub.add_parser("analyze-data")
    analyze.add_argument("root")
    analyze.add_argument("--labels", required=True)
    analyze.add_argument("--output")

    split = sub.add_parser("split-data")
    split.add_argument("labels_csv")
    split.add_argument("--output", required=True)
    split.add_argument("--seed", type=int, default=42)
    split.add_argument("--train-share", type=float, default=0.7)
    split.add_argument("--val-share", type=float, default=0.15)

    frames = sub.add_parser("extract-frames")
    frames.add_argument("--input", required=True)
    frames.add_argument("--output", required=True)
    frames.add_argument("--fps", type=float, default=10.0)

    train_image = sub.add_parser("train-image")
    train_image.add_argument("--config", required=True)

    train_video = sub.add_parser("train-video")
    train_video.add_argument("--config", required=True)

    infer_image = sub.add_parser("infer-image")
    infer_image.add_argument("--image", required=True)
    infer_image.add_argument("--model")
    infer_image.add_argument("--backend", choices=["demo", "hf"], default="hf")
    infer_image.add_argument("--top-k", type=int, default=3)

    infer_video = sub.add_parser("infer-video")
    infer_video.add_argument("--video", required=True)
    infer_video.add_argument("--output", required=True)
    infer_video.add_argument("--model")
    infer_video.add_argument("--backend", choices=["demo", "hf"], default="demo")
    infer_video.add_argument("--fps", type=float, default=5.0)
    infer_video.add_argument("--top-k", type=int, default=3)

    api = sub.add_parser("serve-api")
    api.add_argument("--backend", choices=["demo", "hf"], default="demo")
    api.add_argument("--model-path")
    api.add_argument("--host", default="127.0.0.1")
    api.add_argument("--port", type=int, default=8000)
    api.add_argument("--reload", action="store_true")

    ui = sub.add_parser("serve-ui")
    ui.add_argument("--backend", choices=["demo", "hf"], default="demo")
    ui.add_argument("--model-path")
    ui.add_argument("--host", default="127.0.0.1")
    ui.add_argument("--port", type=int, default=8501)

    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    if args.command == "create-smoke-data":
        labels = create_smoke_dataset(args.output, args.frames_per_class, args.overwrite)
        print(f"Created smoke labels: {labels}")
        return

    if args.command == "validate-data":
        report = validate_dataset(args.root, args.labels)
        if args.output:
            write_json(args.output, report)
        print(report)
        if not report["ok"]:
            raise SystemExit(2)
        return

    if args.command == "analyze-data":
        report = analyze_dataset(args.root, args.labels)
        if args.output:
            write_json(args.output, report)
        print(report)
        return

    if args.command == "split-data":
        output = stratified_split(
            args.labels_csv,
            args.output,
            train_share=args.train_share,
            val_share=args.val_share,
            seed=args.seed,
        )
        print(f"Created split: {output}")
        return

    if args.command == "extract-frames":
        count = extract_frames(args.input, args.output, args.fps)
        print(f"Saved frames: {count}")
        return

    if args.command == "train-image":
        run_dir = train_image_classifier(args.config)
        print(f"Run saved: {run_dir}")
        return

    if args.command == "train-video":
        run_dir = train_video_classifier(args.config)
        print(f"Run saved: {run_dir}")
        return

    if args.command == "infer-image":
        if args.backend == "demo":
            print(demo_predict_image(args.image))
        else:
            if not args.model:
                raise SystemExit("--model is required for hf backend")
            print(hf_predict_image(args.model, args.image, args.top_k))
        return

    if args.command == "infer-video":
        output = predict_video_frames(
            video_path=args.video,
            output_csv=args.output,
            fps=args.fps,
            backend=args.backend,
            model_path=args.model,
            top_k=args.top_k,
        )
        print(f"Video predictions saved: {output}")
        return

    if args.command == "serve-api":
        try:
            import uvicorn  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError('Install web dependencies: pip install -e ".[web]"') from exc
        from freestyleclf.api.main import create_app

        app = create_app(backend=args.backend, model_path=args.model_path)
        uvicorn.run(app, host=args.host, port=args.port, reload=args.reload)
        return

    if args.command == "serve-ui":
        # Streamlit is normally launched as a module. This fallback allows local import testing.
        from freestyleclf.ui.app import run_ui

        run_ui(backend=args.backend, model_path=args.model_path)
        return

    raise SystemExit(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
