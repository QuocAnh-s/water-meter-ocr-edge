"""Unit & ONNX integration tests for YOLO11n-seg detector."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from water_meter_ocr.detector import (
    YOLO11SegDetector,
    compute_iou,
    extract_polygon_from_mask,
    letterbox_image,
    nms_xyxy,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ONNX_PATH = REPO_ROOT / "models" / "yolo11n_seg_meter.onnx"


class TestDetectorPrimitives(unittest.TestCase):
    def test_letterbox_preserves_aspect_ratio_and_shape(self) -> None:
        img = Image.new("RGB", (800, 400), color=(20, 40, 60))
        tensor, scale, (pad_x, pad_y) = letterbox_image(img, target_size=640)
        self.assertEqual(tensor.shape, (1, 3, 640, 640))
        self.assertAlmostEqual(scale, 0.8, places=4)
        self.assertEqual(pad_x, 0)
        self.assertEqual(pad_y, 160)
        self.assertGreaterEqual(float(tensor.min()), 0.0)
        self.assertLessEqual(float(tensor.max()), 1.0)

    def test_nms_suppresses_overlapping_lower_score_box(self) -> None:
        boxes = np.array(
            [
                [10.0, 10.0, 110.0, 60.0],
                [12.0, 12.0, 108.0, 58.0],
                [250.0, 250.0, 350.0, 300.0],
            ],
            dtype=np.float32,
        )
        scores = np.array([0.92, 0.75, 0.88], dtype=np.float32)
        keep = nms_xyxy(boxes, scores, iou_threshold=0.45)
        self.assertEqual(keep, [0, 2])

    def test_iou_exact_and_disjoint(self) -> None:
        box = np.array([0.0, 0.0, 10.0, 10.0], dtype=np.float32)
        others = np.array(
            [[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]],
            dtype=np.float32,
        )
        ious = compute_iou(box, others)
        self.assertAlmostEqual(float(ious[0]), 1.0, places=4)
        self.assertAlmostEqual(float(ious[1]), 0.0, places=4)

    def test_extract_polygon_from_rectangular_mask(self) -> None:
        mask = np.zeros((100, 100), dtype=bool)
        mask[20:50, 10:80] = True
        poly = extract_polygon_from_mask(mask)
        self.assertGreaterEqual(len(poly), 4)


class TestYOLO11OnnxIntegration(unittest.TestCase):
    @unittest.skipUnless(ONNX_PATH.exists(), "ONNX weights not present")
    def test_model_loads_and_runs_inference_cleanly(self) -> None:
        detector = YOLO11SegDetector(ONNX_PATH, conf_threshold=0.25)
        self.assertEqual(detector.input_size, 640)
        self.assertEqual(detector.class_names.get(0), "reading_region")

        blank = Image.new("RGB", (640, 480), color=(128, 128, 128))
        detections = detector.predict(blank)
        self.assertIsInstance(detections, list)


if __name__ == "__main__":
    unittest.main()
