"""End-to-end orchestration for water meter segmentation, rectification, OCR & validation."""

from __future__ import annotations

import base64
import io
import time
from pathlib import Path

from PIL import Image, ImageDraw

from water_meter_ocr.detector import YOLO11SegDetector
from water_meter_ocr.recognizer import BaseRecognizer, load_recognizer
from water_meter_ocr.rectifier import rectify_reading_region
from water_meter_ocr.schemas import DetectionResult, PipelineResult, StageTimingsMs
from water_meter_ocr.validator import MeterReadingValidator


def _image_to_base64_png(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def draw_detection_overlay(
    image: Image.Image,
    detection: DetectionResult,
    corners_xy: list[tuple[float, float]] | None = None,
) -> Image.Image:
    """Render semi-transparent polygon mask, oriented corners, and confidence label onto image."""
    base = image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    if len(detection.polygon) >= 3:
        draw.polygon(detection.polygon, fill=(16, 185, 129, 70), outline=(16, 185, 129, 240))

    x1, y1, x2, y2 = detection.bbox_xyxy
    draw.rectangle([x1, y1, x2, y2], outline=(56, 189, 248, 220), width=2)

    if corners_xy and len(corners_xy) == 4:
        loop = list(corners_xy) + [corners_xy[0]]
        draw.line(loop, fill=(250, 204, 21, 255), width=3)

    label = f"{detection.class_name} {detection.confidence:.2f}"
    text_y = max(4.0, y1 - 18.0)
    draw.rectangle([x1, text_y, x1 + max(120, len(label) * 7), text_y + 18], fill=(15, 23, 42, 210))
    draw.text((x1 + 4, text_y + 3), label, fill=(248, 250, 252, 255))

    return Image.alpha_composite(base, overlay).convert("RGB")


class WaterMeterPipeline:
    """Two-stage edge inference pipeline: YOLO11n-seg ONNX -> Rectification -> OCR -> Validation."""

    def __init__(
        self,
        yolo_model_path: str | Path,
        crnn_model_path: str | Path | None = None,
        recognizer: BaseRecognizer | None = None,
        validator: MeterReadingValidator | None = None,
        conf_threshold: float = 0.25,
    ) -> None:
        self.detector = YOLO11SegDetector(yolo_model_path, conf_threshold=conf_threshold)
        self.recognizer = recognizer or load_recognizer(crnn_model_path)
        self.validator = validator or MeterReadingValidator()
        self.model_name = Path(yolo_model_path).name

    def run(
        self,
        image: Image.Image,
        previous_index: float | None = None,
        conf_threshold: float | None = None,
        include_visuals: bool = True,
    ) -> PipelineResult:
        """Execute full end-to-end meter inference on an input PIL Image."""
        t_total_start = time.perf_counter()

        # Stage 1: Segmentation
        t0 = time.perf_counter()
        detections = self.detector.predict(image, conf_threshold=conf_threshold)
        t_det = (time.perf_counter() - t0) * 1000.0

        if not detections:
            total_ms = (time.perf_counter() - t_total_start) * 1000.0
            return PipelineResult(
                detected=False,
                detection=None,
                rectification=None,
                ocr=None,
                validation=None,
                timings_ms=StageTimingsMs(
                    detection_ms=t_det,
                    rectification_ms=0.0,
                    ocr_ms=0.0,
                    total_ms=total_ms,
                ),
                model_name=self.model_name,
            )

        best_det, best_mask = detections[0]

        # Stage 2: Perspective Rectification
        t1 = time.perf_counter()
        rectified_crop, rect_meta = rectify_reading_region(
            image=image,
            mask=best_mask,
            bbox_xyxy=best_det.bbox_xyxy,
        )
        t_rect = (time.perf_counter() - t1) * 1000.0

        # Stage 3: OCR Recognition
        t2 = time.perf_counter()
        ocr_result = self.recognizer.recognize(rectified_crop)
        t_ocr = (time.perf_counter() - t2) * 1000.0

        # Stage 4: Business Validation
        combined_conf = float(best_det.confidence * ocr_result.confidence)
        validation = self.validator.validate(
            raw_sequence=ocr_result.raw_sequence,
            confidence=combined_conf,
            previous_index=previous_index,
        )

        overlay_b64: str | None = None
        crop_b64: str | None = None
        if include_visuals:
            overlay_img = draw_detection_overlay(image, best_det, rect_meta.corners_xy)
            overlay_b64 = _image_to_base64_png(overlay_img)
            crop_b64 = _image_to_base64_png(rectified_crop)

        total_ms = (time.perf_counter() - t_total_start) * 1000.0
        return PipelineResult(
            detected=True,
            detection=best_det,
            rectification=rect_meta,
            ocr=ocr_result,
            validation=validation,
            timings_ms=StageTimingsMs(
                detection_ms=t_det,
                rectification_ms=t_rect,
                ocr_ms=t_ocr,
                total_ms=total_ms,
            ),
            model_name=self.model_name,
            overlay_image_b64=overlay_b64,
            rectified_crop_b64=crop_b64,
        )
