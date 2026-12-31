"""End-to-end integration tests for the HTTP dispatcher and full ONNX pipeline."""

from __future__ import annotations

import base64
import json
import unittest
from pathlib import Path

from water_meter_ocr.pipeline import WaterMeterPipeline
from water_meter_ocr.recognizer import SegmentationOnlyRecognizer
from water_meter_ocr.server import dispatch_request

REPO_ROOT = Path(__file__).resolve().parents[1]
ONNX_PATH = REPO_ROOT / "models" / "yolo11n_seg_meter.onnx"
SAMPLE_STRAIGHT = REPO_ROOT / "samples" / "sample_meter_straight.jpg"
SAMPLE_TILTED = REPO_ROOT / "samples" / "sample_meter_tilted.jpg"


@unittest.skipUnless(ONNX_PATH.exists(), "ONNX weights not present")
class TestHTTPDispatcherIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.pipeline = WaterMeterPipeline(
            yolo_model_path=ONNX_PATH,
            recognizer=SegmentationOnlyRecognizer(),
        )

    def test_health_endpoint(self) -> None:
        status, ctype, body = dispatch_request(self.pipeline, "GET", "/health", {})
        self.assertEqual(status, 200)
        self.assertIn("application/json", ctype)
        data = json.loads(body.decode("utf-8"))
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["model"], "yolo11n_seg_meter.onnx")

    def test_index_serves_html_ui(self) -> None:
        status, ctype, body = dispatch_request(self.pipeline, "GET", "/", {})
        self.assertEqual(status, 200)
        self.assertIn("text/html", ctype)
        self.assertIn("Water Meter OCR Edge", body.decode("utf-8"))

    def test_validate_endpoint_accepts_valid_and_rejects_decreasing(self) -> None:
        ok_body = json.dumps(
            {"raw_sequence": "00322032", "confidence": 0.92, "previous_index": 312.0}
        ).encode("utf-8")
        status, _, resp = dispatch_request(
            self.pipeline,
            "POST",
            "/api/v1/validate",
            {"Content-Type": "application/json"},
            ok_body,
        )
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(resp)["status"], "VALID_SUGGESTION")

        bad_body = json.dumps(
            {"raw_sequence": "00100000", "confidence": 0.9, "previous_index": 250.0}
        ).encode("utf-8")
        status_bad, _, resp_bad = dispatch_request(
            self.pipeline,
            "POST",
            "/api/v1/validate",
            {"Content-Type": "application/json"},
            bad_body,
        )
        self.assertEqual(status_bad, 422)
        self.assertEqual(json.loads(resp_bad)["status"], "REJECTED")

    def test_predict_endpoint_rejects_corrupt_image(self) -> None:
        status, _, body = dispatch_request(
            self.pipeline,
            "POST",
            "/api/v1/predict",
            {"Content-Type": "application/octet-stream"},
            b"not-a-valid-image",
        )
        self.assertEqual(status, 400)
        self.assertIn("error", json.loads(body))

    def test_predict_endpoint_segments_and_rectifies_tilted_sample(self) -> None:
        self.assertTrue(SAMPLE_TILTED.exists(), "Run scripts/generate_sample.py first")
        b64 = base64.b64encode(SAMPLE_TILTED.read_bytes()).decode("ascii")
        payload = json.dumps({"image_base64": b64, "previous_index": 312.0}).encode("utf-8")
        status, _, body = dispatch_request(
            self.pipeline,
            "POST",
            "/api/v1/predict",
            {"Content-Type": "application/json"},
            payload,
        )
        self.assertEqual(status, 200)
        data = json.loads(body)
        self.assertTrue(data["detected"])
        self.assertGreater(data["detection"]["confidence"], 0.5)
        self.assertTrue(data["rectification"]["used_perspective_warp"])
        self.assertIsNotNone(data["overlay_image_b64"])
        self.assertIsNotNone(data["rectified_crop_b64"])

    def test_samples_endpoints_serve_bundled_fixtures(self) -> None:
        status, _, body = dispatch_request(self.pipeline, "GET", "/api/v1/samples", {})
        self.assertEqual(status, 200)
        samples = json.loads(body)["samples"]
        self.assertIn("sample_meter_tilted.jpg", samples)

        img_status, ctype, img_bytes = dispatch_request(
            self.pipeline, "GET", "/api/v1/samples/sample_meter_tilted.jpg", {}
        )
        self.assertEqual(img_status, 200)
        self.assertEqual(ctype, "image/jpeg")
        self.assertGreater(len(img_bytes), 1000)

        miss_status, _, _ = dispatch_request(
            self.pipeline, "GET", "/api/v1/samples/does_not_exist.jpg", {}
        )
        self.assertEqual(miss_status, 404)

    def test_predict_endpoint_accepts_multipart_form_upload(self) -> None:
        self.assertTrue(SAMPLE_STRAIGHT.exists(), "Run scripts/generate_sample.py first")
        boundary = "----MeterBoundary123"
        img_bytes = SAMPLE_STRAIGHT.read_bytes()
        body = (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="previous_index"\r\n\r\n310.0\r\n'
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="file"; filename="meter.jpg"\r\n'
            "Content-Type: image/jpeg\r\n\r\n"
        ).encode("utf-8") + img_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

        status, _, resp = dispatch_request(
            self.pipeline,
            "POST",
            "/api/v1/predict",
            {"Content-Type": f"multipart/form-data; boundary={boundary}"},
            body,
        )
        self.assertEqual(status, 200)
        data = json.loads(resp)
        self.assertTrue(data["detected"])
        self.assertGreater(data["detection"]["confidence"], 0.5)

    def test_unknown_route_returns_404(self) -> None:
        status, _, _ = dispatch_request(self.pipeline, "GET", "/api/v1/missing", {})
        self.assertEqual(status, 404)


if __name__ == "__main__":
    unittest.main()
