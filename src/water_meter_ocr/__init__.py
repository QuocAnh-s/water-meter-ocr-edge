"""Water Meter OCR Edge — modular ONNX segmentation, rectification & reading pipeline."""

from water_meter_ocr.detector import YOLO11SegDetector
from water_meter_ocr.pipeline import WaterMeterPipeline
from water_meter_ocr.recognizer import (
    CRNNOnnxRecognizer,
    TesseractRecognizer,
    ctc_greedy_decode,
    load_recognizer,
)
from water_meter_ocr.rectifier import enhance_dial_contrast, rectify_reading_region
from water_meter_ocr.schemas import (
    DetectionResult,
    OCRResult,
    PipelineResult,
    RectificationResult,
    StageTimingsMs,
    ValidationResult,
)
from water_meter_ocr.validator import MeterReadingValidator

__all__ = [
    "CRNNOnnxRecognizer",
    "DetectionResult",
    "MeterReadingValidator",
    "OCRResult",
    "PipelineResult",
    "RectificationResult",
    "StageTimingsMs",
    "TesseractRecognizer",
    "ValidationResult",
    "WaterMeterPipeline",
    "YOLO11SegDetector",
    "ctc_greedy_decode",
    "enhance_dial_contrast",
    "load_recognizer",
    "rectify_reading_region",
]

__version__ = "1.0.0"
