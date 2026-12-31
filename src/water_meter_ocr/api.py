"""Production FastAPI ASGI application for containerized deployment."""

from __future__ import annotations

import base64
import io
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from water_meter_ocr.pipeline import WaterMeterPipeline
from water_meter_ocr.server import (
    MAX_UPLOAD_BYTES,
    SAMPLES_DIR,
    STATIC_INDEX_PATH,
    create_default_pipeline,
    list_sample_files,
)

app = FastAPI(
    title="Water Meter OCR Edge API",
    version="1.0.0",
    description=(
        "End-to-end water meter reading service powered by YOLO11n-seg ONNX, "
        "4-point perspective rectification, pluggable OCR, and billing plausibility validation."
    ),
)


class ValidateRequest(BaseModel):
    raw_sequence: str
    confidence: float = 1.0
    previous_index: float | None = None


@lru_cache(maxsize=1)
def get_pipeline() -> WaterMeterPipeline:
    return create_default_pipeline()


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    if not Path(STATIC_INDEX_PATH).exists():
        raise HTTPException(status_code=404, detail="Web UI asset missing.")
    return HTMLResponse(content=STATIC_INDEX_PATH.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> dict[str, Any]:
    pipeline = get_pipeline()
    return {
        "status": "ok",
        "model": pipeline.model_name,
        "ocr_backend": pipeline.recognizer.name,
    }


@app.get("/api/v1/samples")
def get_samples() -> dict[str, list[str]]:
    return {"samples": list_sample_files()}


@app.get("/api/v1/samples/{sample_name}")
def get_sample_image(sample_name: str) -> FileResponse:
    safe_name = Path(sample_name).name
    if safe_name not in list_sample_files():
        raise HTTPException(status_code=404, detail="Sample image not found.")
    return FileResponse(SAMPLES_DIR / safe_name)


@app.post("/api/v1/predict")
async def predict(request: Request) -> dict[str, Any]:
    """Accept either multipart/form-data ('file') or application/json ('image_base64')."""
    content_type = request.headers.get("content-type", "")
    prev_index: float | None = None
    conf_threshold = 0.25

    if "application/json" in content_type:
        payload = await request.json()
        raw_b64 = str(payload.get("image_base64", ""))
        if "," in raw_b64:
            raw_b64 = raw_b64.split(",", 1)[1]
        try:
            raw_bytes = base64.b64decode(raw_b64)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid base64 image: {exc}") from exc
        if payload.get("previous_index") not in (None, ""):
            prev_index = float(payload["previous_index"])
        if payload.get("conf_threshold") not in (None, ""):
            conf_threshold = float(payload["conf_threshold"])
    elif "multipart/form-data" in content_type:
        form = await request.form()
        upload = form.get("file")
        if upload is None or not hasattr(upload, "read"):
            raise HTTPException(status_code=400, detail="Missing 'file' upload field.")
        raw_bytes = await upload.read()
        if form.get("previous_index") not in (None, ""):
            prev_index = float(str(form["previous_index"]))
        if form.get("conf_threshold") not in (None, ""):
            conf_threshold = float(str(form["conf_threshold"]))
    else:
        raw_bytes = await request.body()

    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds 10 MiB limit.")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as opened:
            image = opened.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(
            status_code=400, detail="Invalid image file. Upload JPEG or PNG."
        ) from exc

    pipeline = get_pipeline()
    result = pipeline.run(
        image=image,
        previous_index=prev_index,
        conf_threshold=conf_threshold,
        include_visuals=True,
    )
    return result.to_dict()


@app.post("/api/v1/validate")
def validate_reading(req: ValidateRequest) -> JSONResponse:
    pipeline = get_pipeline()
    result = pipeline.validator.validate(
        raw_sequence=req.raw_sequence,
        confidence=req.confidence,
        previous_index=req.previous_index,
    )
    status_code = 422 if result.status == "REJECTED" else 200
    return JSONResponse(status_code=status_code, content=result.to_dict())
