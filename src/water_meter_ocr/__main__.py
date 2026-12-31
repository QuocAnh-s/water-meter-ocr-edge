"""Command-line interface for water-meter-ocr-edge."""

from __future__ import annotations

import argparse
import base64
import json
import statistics
from pathlib import Path

from PIL import Image

from water_meter_ocr.pipeline import WaterMeterPipeline
from water_meter_ocr.server import create_default_pipeline, run_server


def _cmd_predict(args: argparse.Namespace) -> None:
    image_path = Path(args.image)
    if not image_path.exists():
        raise SystemExit(f"Image not found: {image_path}")

    pipeline = (
        WaterMeterPipeline(
            yolo_model_path=args.yolo_model,
            crnn_model_path=args.crnn_model,
            conf_threshold=args.conf,
        )
        if args.yolo_model
        else create_default_pipeline()
    )

    with Image.open(image_path) as opened:
        image = opened.convert("RGB")

    result = pipeline.run(
        image=image,
        previous_index=args.previous_index,
        conf_threshold=args.conf,
        include_visuals=bool(args.save_overlay or args.save_crop),
    )

    if args.save_overlay and result.overlay_image_b64:
        Path(args.save_overlay).write_bytes(base64.b64decode(result.overlay_image_b64))
    if args.save_crop and result.rectified_crop_b64:
        Path(args.save_crop).write_bytes(base64.b64decode(result.rectified_crop_b64))

    payload = result.to_dict()
    payload.pop("overlay_image_b64", None)
    payload.pop("rectified_crop_b64", None)
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def _cmd_batch(args: argparse.Namespace) -> None:
    input_dir = Path(args.directory)
    if not input_dir.is_dir():
        raise SystemExit(f"Directory not found: {input_dir}")

    images = sorted(
        p
        for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not images:
        raise SystemExit(f"No JPEG/PNG images found in: {input_dir}")

    pipeline = create_default_pipeline()
    items = []
    latencies: list[float] = []
    detected_count = 0

    for img_path in images:
        with Image.open(img_path) as opened:
            image = opened.convert("RGB")
        res = pipeline.run(image, conf_threshold=args.conf, include_visuals=False)
        latencies.append(res.timings_ms.total_ms)
        if res.detected:
            detected_count += 1
        items.append(
            {
                "file": img_path.name,
                "detected": res.detected,
                "confidence": res.detection.confidence if res.detection else 0.0,
                "angle_deg": res.rectification.angle_deg if res.rectification else None,
                "ocr_sequence": res.ocr.raw_sequence if res.ocr else "",
                "total_ms": round(res.timings_ms.total_ms, 2),
            }
        )

    summary = {
        "directory": str(input_dir),
        "model": pipeline.model_name,
        "total_images": len(images),
        "detected_images": detected_count,
        "detection_rate": round(detected_count / len(images), 4),
        "mean_latency_ms": round(statistics.mean(latencies), 2),
        "results": items,
    }
    output_json = json.dumps(summary, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(output_json, encoding="utf-8")
    print(output_json)


def _cmd_benchmark(args: argparse.Namespace) -> None:
    pipeline = create_default_pipeline()
    if args.image and Path(args.image).exists():
        with Image.open(args.image) as opened:
            image = opened.convert("RGB")
    else:
        image = Image.new("RGB", (640, 480), color=(90, 95, 100))

    # Warm-up
    pipeline.run(image, include_visuals=False)

    latencies: list[float] = []
    for _ in range(args.runs):
        res = pipeline.run(image, include_visuals=False)
        latencies.append(res.timings_ms.total_ms)

    mean_ms = statistics.mean(latencies)
    p95_ms = sorted(latencies)[max(0, int(len(latencies) * 0.95) - 1)]
    print(
        json.dumps(
            {
                "model": pipeline.model_name,
                "ocr_backend": pipeline.recognizer.name,
                "runs": args.runs,
                "mean_ms": round(mean_ms, 2),
                "min_ms": round(min(latencies), 2),
                "p95_ms": round(p95_ms, 2),
                "fps_cpu": round(1000.0 / max(mean_ms, 1e-6), 2),
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="water-meter-ocr",
        description="Edge inference CLI for water meter segmentation, rectification & OCR.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_predict = sub.add_parser("predict", help="Run inference on a single water meter image.")
    p_predict.add_argument("image", help="Path to input JPEG/PNG photo.")
    p_predict.add_argument("--yolo-model", default=None, help="Path to YOLO11-seg ONNX weights.")
    p_predict.add_argument("--crnn-model", default=None, help="Optional path to CRNN ONNX weights.")
    p_predict.add_argument(
        "--previous-index", type=float, default=None, help="Previous index (m3)."
    )
    p_predict.add_argument(
        "--conf", type=float, default=0.25, help="Detection confidence threshold."
    )
    p_predict.add_argument("--save-overlay", default=None, help="Save overlay visualization PNG.")
    p_predict.add_argument("--save-crop", default=None, help="Save rectified dial crop PNG.")
    p_predict.set_defaults(func=_cmd_predict)

    p_batch = sub.add_parser("batch", help="Run batch inference over a folder of meter photos.")
    p_batch.add_argument("directory", help="Directory containing JPEG/PNG photos.")
    p_batch.add_argument("--conf", type=float, default=0.25, help="Detection confidence.")
    p_batch.add_argument("--out", default=None, help="Optional path to save JSON report.")
    p_batch.set_defaults(func=_cmd_batch)

    p_serve = sub.add_parser("serve", help="Start the local interactive Web Demo & JSON API.")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.set_defaults(func=lambda a: run_server(host=a.host, port=a.port))

    p_bench = sub.add_parser("benchmark", help="Benchmark CPU ONNX inference latency & FPS.")
    p_bench.add_argument("--image", default=None, help="Optional sample image path.")
    p_bench.add_argument("--runs", type=int, default=15, help="Number of timed iterations.")
    p_bench.set_defaults(func=_cmd_benchmark)

    parsed = parser.parse_args()
    parsed.func(parsed)


if __name__ == "__main__":
    main()
