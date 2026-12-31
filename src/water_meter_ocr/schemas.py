"""Typed data models for the water meter OCR pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class DetectionResult:
    """Single segmented reading-region detection in original image coordinates."""

    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str
    polygon: list[tuple[float, float]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "bbox_xyxy": [round(v, 2) for v in self.bbox_xyxy],
            "confidence": round(float(self.confidence), 4),
            "class_id": self.class_id,
            "class_name": self.class_name,
            "polygon": [[round(x, 2), round(y, 2)] for x, y in self.polygon],
        }


@dataclass(frozen=True)
class RectificationResult:
    """Geometry metadata produced by 4-point perspective rectification."""

    corners_xy: list[tuple[float, float]]
    output_size: tuple[int, int]
    angle_deg: float
    used_perspective_warp: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "corners_xy": [[round(x, 2), round(y, 2)] for x, y in self.corners_xy],
            "output_size": list(self.output_size),
            "angle_deg": round(float(self.angle_deg), 2),
            "used_perspective_warp": self.used_perspective_warp,
        }


@dataclass(frozen=True)
class OCRResult:
    """Decoded digit string and confidence from the OCR stage."""

    raw_sequence: str
    confidence: float
    backend: str
    orientation_deg: int = 0
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_sequence": self.raw_sequence,
            "confidence": round(float(self.confidence), 4),
            "backend": self.backend,
            "orientation_deg": self.orientation_deg,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class ValidationResult:
    """Business plausibility check for an extracted meter reading."""

    status: str  # "VALID_SUGGESTION" | "REQUIRES_REVIEW" | "REJECTED"
    formatted_value: float | None
    integer_part: str
    decimal_part: str
    consumption: float | None
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StageTimingsMs:
    """Per-stage wall-clock latency measurements in milliseconds."""

    detection_ms: float
    rectification_ms: float
    ocr_ms: float
    total_ms: float

    def to_dict(self) -> dict[str, float]:
        return {
            "detection_ms": round(self.detection_ms, 2),
            "rectification_ms": round(self.rectification_ms, 2),
            "ocr_ms": round(self.ocr_ms, 2),
            "total_ms": round(self.total_ms, 2),
        }


@dataclass(frozen=True)
class PipelineResult:
    """Full structured output of one end-to-end meter inference request."""

    detected: bool
    detection: DetectionResult | None
    rectification: RectificationResult | None
    ocr: OCRResult | None
    validation: ValidationResult | None
    timings_ms: StageTimingsMs
    model_name: str
    overlay_image_b64: str | None = None
    rectified_crop_b64: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "detected": self.detected,
            "model_name": self.model_name,
            "detection": self.detection.to_dict() if self.detection else None,
            "rectification": self.rectification.to_dict() if self.rectification else None,
            "ocr": self.ocr.to_dict() if self.ocr else None,
            "validation": self.validation.to_dict() if self.validation else None,
            "timings_ms": self.timings_ms.to_dict(),
            "overlay_image_b64": self.overlay_image_b64,
            "rectified_crop_b64": self.rectified_crop_b64,
        }
