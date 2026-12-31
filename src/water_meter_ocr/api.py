"""Production FastAPI ASGI application for containerized deployment."""

from __future__ import annotations

import io
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from water_meter_ocr.pipeline import WaterMeterPipeline
from water_meter_ocr.server import MAX_UPLOAD_BYTES, STATIC_INDEX_PATH, create_default_pipeline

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


@app.post("/api/v1/predict")
async def predict(
    file: UploadFile = File(...),
    previous_index: float | None = Form(default=None),
    conf_threshold: float = Form(default=0.25),
) -> dict[str, Any]:
    raw_bytes = await file.read()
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
        previous_index=previous_index,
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
