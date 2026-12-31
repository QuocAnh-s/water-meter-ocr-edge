"""Zero-extra-dependency HTTP demo server & JSON API (stdlib http.server + ONNX Runtime)."""

from __future__ import annotations

import base64
import io
import json
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import parse_qs, urlparse

from PIL import Image, UnidentifiedImageError

from water_meter_ocr.pipeline import WaterMeterPipeline
from water_meter_ocr.validator import MeterReadingValidator

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MiB
STATIC_INDEX_PATH = Path(__file__).resolve().parent / "static" / "index.html"


def _default_model_paths() -> tuple[Path, Path | None]:
    repo_root = Path(__file__).resolve().parents[2]
    yolo_path = Path(
        os.environ.get("YOLO_MODEL_PATH", repo_root / "models" / "yolo11n_seg_meter.onnx")
    )
    crnn_env = os.environ.get("CRNN_MODEL_PATH", str(repo_root / "models" / "crnn_digits.onnx"))
    crnn_path = Path(crnn_env) if crnn_env else None
    return yolo_path, crnn_path


def create_default_pipeline() -> WaterMeterPipeline:
    """Instantiate pipeline using environment variables or default repository model paths."""
    yolo_path, crnn_path = _default_model_paths()
    validator = MeterReadingValidator(
        integer_digits=int(os.environ.get("METER_INTEGER_DIGITS", "5")),
        decimal_digits=int(os.environ.get("METER_DECIMAL_DIGITS", "3")),
        max_period_consumption=float(os.environ.get("METER_MAX_PERIOD_CONSUMPTION", "200.0")),
    )
    return WaterMeterPipeline(
        yolo_model_path=yolo_path,
        crnn_model_path=crnn_path if crnn_path and crnn_path.exists() else None,
        validator=validator,
    )


def _json_response(status: int, payload: dict[str, Any]) -> tuple[int, str, bytes]:
    return (
        int(status),
        "application/json; charset=utf-8",
        json.dumps(payload, ensure_ascii=False).encode("utf-8"),
    )


def dispatch_request(
    pipeline: WaterMeterPipeline,
    method: str,
    raw_path: str,
    headers: Mapping[str, str],
    raw_body: bytes = b"",
) -> tuple[int, str, bytes]:
    """Pure HTTP request dispatcher returning (status_code, content_type, body_bytes)."""
    parsed = urlparse(raw_path)
    method_upper = method.upper()

    if method_upper == "GET":
        if parsed.path in ("/", "/index.html"):
            if STATIC_INDEX_PATH.exists():
                return (
                    int(HTTPStatus.OK),
                    "text/html; charset=utf-8",
                    STATIC_INDEX_PATH.read_bytes(),
                )
            return _json_response(HTTPStatus.NOT_FOUND, {"error": "Web UI asset missing."})

        if parsed.path == "/health":
            return _json_response(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "model": pipeline.model_name,
                    "ocr_backend": pipeline.recognizer.name,
                },
            )

        return _json_response(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {parsed.path}"})

    if method_upper != "POST":
        return _json_response(
            HTTPStatus.METHOD_NOT_ALLOWED, {"error": f"Method {method} not allowed."}
        )

    if len(raw_body) == 0:
        return _json_response(HTTPStatus.BAD_REQUEST, {"error": "Empty request body."})
    if len(raw_body) > MAX_UPLOAD_BYTES:
        return _json_response(
            HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            {"error": f"Payload exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MiB limit."},
        )

    if parsed.path == "/api/v1/validate":
        try:
            data = json.loads(raw_body.decode("utf-8"))
            seq = str(data.get("raw_sequence", ""))
            conf = float(data.get("confidence", 1.0))
            prev_raw = data.get("previous_index")
            prev = float(prev_raw) if prev_raw not in (None, "") else None
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            return _json_response(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})

        val = pipeline.validator.validate(seq, confidence=conf, previous_index=prev)
        status_code = HTTPStatus.UNPROCESSABLE_ENTITY if val.status == "REJECTED" else HTTPStatus.OK
        return _json_response(status_code, val.to_dict())

    if parsed.path == "/api/v1/predict":
        query = parse_qs(parsed.query)
        content_type = headers.get("Content-Type") or headers.get("content-type") or ""
        prev_index: float | None = None
        conf_thr: float | None = None

        if "application/json" in content_type:
            try:
                payload = json.loads(raw_body.decode("utf-8"))
                img_b64 = str(payload["image_base64"])
                if "," in img_b64:
                    img_b64 = img_b64.split(",", 1)[1]
                img_bytes = base64.b64decode(img_b64)
                if payload.get("previous_index") not in (None, ""):
                    prev_index = float(payload["previous_index"])
                if payload.get("conf_threshold") not in (None, ""):
                    conf_thr = float(payload["conf_threshold"])
            except Exception as exc:
                return _json_response(
                    HTTPStatus.BAD_REQUEST, {"error": f"Malformed JSON payload: {exc}"}
                )
        else:
            img_bytes = raw_body
            if "previous_index" in query and query["previous_index"][0]:
                try:
                    prev_index = float(query["previous_index"][0])
                except ValueError:
                    return _json_response(
                        HTTPStatus.BAD_REQUEST, {"error": "Invalid previous_index query."}
                    )
            if "conf_threshold" in query and query["conf_threshold"][0]:
                try:
                    conf_thr = float(query["conf_threshold"][0])
                except ValueError:
                    return _json_response(
                        HTTPStatus.BAD_REQUEST, {"error": "Invalid conf_threshold query."}
                    )

        try:
            with Image.open(io.BytesIO(img_bytes)) as opened:
                image = opened.convert("RGB")
        except (UnidentifiedImageError, OSError):
            return _json_response(
                HTTPStatus.BAD_REQUEST,
                {"error": "Unable to decode image. Upload a valid JPEG or PNG file."},
            )

        result = pipeline.run(
            image=image,
            previous_index=prev_index,
            conf_threshold=conf_thr,
            include_visuals=True,
        )
        return _json_response(HTTPStatus.OK, result.to_dict())

    return _json_response(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {parsed.path}"})


def build_http_server(
    pipeline: WaterMeterPipeline,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> ThreadingHTTPServer:
    """Build a threaded HTTP server serving the interactive UI and REST inference endpoints."""

    class MeterRequestHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _handle(self, method: str) -> None:
            content_len = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_len) if content_len > 0 else b""
            status, content_type, body = dispatch_request(
                pipeline=pipeline,
                method=method,
                raw_path=self.path,
                headers=self.headers,
                raw_body=raw_body,
            )
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            self._handle("GET")

        def do_POST(self) -> None:
            self._handle("POST")

    return ThreadingHTTPServer((host, port), MeterRequestHandler)


def run_server(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Start the built-in interactive demo server."""
    pipeline = create_default_pipeline()
    server = build_http_server(pipeline, host=host, port=port)
    print(f"Water Meter OCR Edge server running at http://{host}:{port}")
    print(f"  Detector : {pipeline.model_name}")
    print(f"  OCR      : {pipeline.recognizer.name}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
    finally:
        server.server_close()
