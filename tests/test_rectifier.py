"""Unit tests for 4-point perspective rectification and contrast enhancement."""

from __future__ import annotations

import math
import unittest

import numpy as np
from PIL import Image, ImageDraw

from water_meter_ocr.rectifier import (
    enhance_dial_contrast,
    min_area_bounding_rect,
    order_corners_clockwise,
    rectify_reading_region,
)


class TestPerspectiveRectifier(unittest.TestCase):
    def test_min_area_rect_matches_tilted_rectangle_dimensions(self) -> None:
        # Build a 160x40 rectangle rotated by 25 degrees
        w, h = 160.0, 40.0
        angle = math.radians(25.0)
        base = np.array(
            [[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]], dtype=np.float64
        )
        rot = np.array(
            [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]],
            dtype=np.float64,
        )
        pts = base @ rot.T + np.array([250.0, 200.0])

        corners, _ = min_area_bounding_rect(pts)
        ordered = order_corners_clockwise(corners)
        side_a = float(np.linalg.norm(ordered[1] - ordered[0]))
        side_b = float(np.linalg.norm(ordered[3] - ordered[0]))
        self.assertAlmostEqual(max(side_a, side_b), w, delta=1.5)
        self.assertAlmostEqual(min(side_a, side_b), h, delta=1.5)

    def test_rectify_tilted_mask_produces_landscape_crop(self) -> None:
        img = Image.new("RGB", (400, 300), (40, 40, 40))
        mask_img = Image.new("L", (400, 300), 0)

        # Draw a bright tilted strip representing a water meter reading window
        strip_pts = [(90, 160), (290, 110), (305, 160), (105, 210)]
        ImageDraw.Draw(img).polygon(strip_pts, fill=(240, 240, 240))
        ImageDraw.Draw(mask_img).polygon(strip_pts, fill=255)
        mask = np.asarray(mask_img) > 128

        crop, meta = rectify_reading_region(img, mask=mask, bbox_xyxy=(90, 110, 305, 210))
        self.assertTrue(meta.used_perspective_warp)
        self.assertGreater(crop.size[0], crop.size[1] * 2)
        self.assertLess(abs(meta.angle_deg), 30.0)
        # Rectified interior should be predominantly bright (straightened strip, minimal dark bg)
        mean_luma = float(np.asarray(crop.convert("L")).mean())
        self.assertGreater(mean_luma, 160.0)

    def test_fallback_bbox_crop_when_mask_is_missing(self) -> None:
        img = Image.new("RGB", (200, 150), (100, 100, 100))
        crop, meta = rectify_reading_region(img, mask=None, bbox_xyxy=(20, 40, 140, 80))
        self.assertFalse(meta.used_perspective_warp)
        self.assertEqual(crop.size, (120, 40))

    def test_enhance_dial_contrast_returns_grayscale(self) -> None:
        img = Image.new("RGB", (120, 40), (110, 115, 120))
        out = enhance_dial_contrast(img)
        self.assertEqual(out.mode, "L")
        self.assertEqual(out.size, (120, 40))


if __name__ == "__main__":
    unittest.main()
