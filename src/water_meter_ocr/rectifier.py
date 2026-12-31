"""4-point perspective rectification & contrast enhancement for segmented meter dials.

Directly addresses the end-to-end accuracy drop caused by tilted/perspective-distorted
field photos identified in the MeterReadAI evaluation (rectification boosted exact
sequence accuracy on Vietnamese field photos from 33-37% to 45-62%).
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageFilter, ImageOps
from scipy.spatial import ConvexHull

from water_meter_ocr.schemas import RectificationResult


def min_area_bounding_rect(points: np.ndarray) -> tuple[np.ndarray, float]:
    """Compute the minimum-area oriented bounding rectangle for 2D points (N, 2).

    Uses rotating calipers over the convex hull edges (pure NumPy + SciPy, no OpenCV needed).
    Returns (corners_4x2, angle_degrees).
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.shape[0] < 3:
        x_min, y_min = pts.min(axis=0)
        x_max, y_max = pts.max(axis=0)
        rect = np.array(
            [[x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max]], dtype=np.float64
        )
        return rect, 0.0

    try:
        hull = ConvexHull(pts)
        hull_pts = pts[hull.vertices]
    except Exception:
        x_min, y_min = pts.min(axis=0)
        x_max, y_max = pts.max(axis=0)
        rect = np.array(
            [[x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max]], dtype=np.float64
        )
        return rect, 0.0

    edges = np.roll(hull_pts, -1, axis=0) - hull_pts
    angles = np.arctan2(edges[:, 1], edges[:, 0])
    angles = np.unique(np.mod(angles, np.pi / 2.0))

    best_area = float("inf")
    best_corners = None
    best_angle = 0.0

    for theta in angles:
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)
        rot = np.array([[cos_t, sin_t], [-sin_t, cos_t]], dtype=np.float64)
        projected = hull_pts @ rot.T

        min_x, min_y = projected.min(axis=0)
        max_x, max_y = projected.max(axis=0)
        width = max_x - min_x
        height = max_y - min_y
        area = width * height

        if area < best_area:
            best_area = area
            best_angle = theta
            box_rot = np.array(
                [
                    [min_x, min_y],
                    [max_x, min_y],
                    [max_x, max_y],
                    [min_x, max_y],
                ],
                dtype=np.float64,
            )
            best_corners = box_rot @ rot  # inverse rotation

    assert best_corners is not None
    return best_corners, math.degrees(best_angle)


def order_corners_clockwise(corners: np.ndarray) -> np.ndarray:
    """Order 4 rectangle corners as [top-left, top-right, bottom-right, bottom-left]."""
    pts = np.asarray(corners, dtype=np.float64)
    ordered = np.zeros((4, 2), dtype=np.float64)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).ravel()

    ordered[0] = pts[np.argmin(s)]  # top-left
    ordered[2] = pts[np.argmax(s)]  # bottom-right
    ordered[1] = pts[np.argmin(diff)]  # top-right
    ordered[3] = pts[np.argmax(diff)]  # bottom-left
    return ordered


def _expand_corners(corners: np.ndarray, margin_ratio: float) -> np.ndarray:
    """Expand 4 ordered corners slightly outward from their centroid to avoid clipping digits."""
    if margin_ratio <= 0.0:
        return corners
    center = corners.mean(axis=0, keepdims=True)
    return center + (corners - center) * (1.0 + margin_ratio)


def _solve_perspective_coeffs(
    dst_pts: list[tuple[float, float]], src_pts: list[tuple[float, float]]
) -> tuple[float, ...]:
    """Solve 8 perspective transform coefficients mapping destination -> source pixels for PIL."""
    matrix = []
    for (xd, yd), (xs, ys) in zip(dst_pts, src_pts):
        matrix.append([xd, yd, 1.0, 0.0, 0.0, 0.0, -xs * xd, -xs * yd])
        matrix.append([0.0, 0.0, 0.0, xd, yd, 1.0, -ys * xd, -ys * yd])

    a = np.asarray(matrix, dtype=np.float64)
    b = np.asarray([coord for pt in src_pts for coord in pt], dtype=np.float64)
    coeffs = np.linalg.solve(a, b)
    return tuple(float(c) for c in coeffs)


def rectify_reading_region(
    image: Image.Image,
    mask: np.ndarray | None,
    bbox_xyxy: tuple[float, float, float, float],
    margin_ratio: float = 0.06,
    min_output_height: int = 32,
) -> tuple[Image.Image, RectificationResult]:
    """Extract and perspective-rectify the segmented meter dial into an upright horizontal strip."""
    rgb = image.convert("RGB")
    img_w, img_h = rgb.size

    if mask is not None and np.count_nonzero(mask) >= 16:
        ys, xs = np.nonzero(mask)
        pts = np.column_stack((xs.astype(np.float64), ys.astype(np.float64)))
        raw_corners, _ = min_area_bounding_rect(pts)
        ordered = order_corners_clockwise(raw_corners)

        # Ensure the longer edge runs horizontally (top-left -> top-right)
        edge_top = float(np.linalg.norm(ordered[1] - ordered[0]))
        edge_left = float(np.linalg.norm(ordered[3] - ordered[0]))
        if edge_left > edge_top * 1.15:
            # Rotate corner ordering 90 deg so the long axis is horizontal
            ordered = np.roll(ordered, -1, axis=0)
            edge_top, edge_left = edge_left, edge_top

        dx = ordered[1, 0] - ordered[0, 0]
        dy = ordered[1, 1] - ordered[0, 1]
        angle_deg = math.degrees(math.atan2(dy, dx))

        expanded = _expand_corners(ordered, margin_ratio)
        expanded[:, 0] = np.clip(expanded[:, 0], 0.0, img_w - 1.0)
        expanded[:, 1] = np.clip(expanded[:, 1], 0.0, img_h - 1.0)

        dst_w = max(min_output_height, int(round(edge_top * (1.0 + margin_ratio))))
        dst_h = max(min_output_height, int(round(edge_left * (1.0 + margin_ratio))))

        dst_pts = [
            (0.0, 0.0),
            (float(dst_w - 1), 0.0),
            (float(dst_w - 1), float(dst_h - 1)),
            (0.0, float(dst_h - 1)),
        ]
        src_pts = [(float(x), float(y)) for x, y in expanded]

        try:
            coeffs = _solve_perspective_coeffs(dst_pts, src_pts)
            warped = rgb.transform(
                (dst_w, dst_h),
                Image.Transform.PERSPECTIVE,
                coeffs,
                resample=Image.Resampling.BICUBIC,
            )
            return warped, RectificationResult(
                corners_xy=src_pts,
                output_size=(dst_w, dst_h),
                angle_deg=angle_deg,
                used_perspective_warp=True,
            )
        except np.linalg.LinAlgError:
            pass

    # Fallback: clean axis-aligned bbox crop
    x1, y1, x2, y2 = bbox_xyxy
    ix1 = max(0, int(math.floor(x1)))
    iy1 = max(0, int(math.floor(y1)))
    ix2 = min(img_w, max(ix1 + 1, int(math.ceil(x2))))
    iy2 = min(img_h, max(iy1 + 1, int(math.ceil(y2))))
    crop = rgb.crop((ix1, iy1, ix2, iy2))
    corners = [
        (float(ix1), float(iy1)),
        (float(ix2), float(iy1)),
        (float(ix2), float(iy2)),
        (float(ix1), float(iy2)),
    ]
    return crop, RectificationResult(
        corners_xy=corners,
        output_size=crop.size,
        angle_deg=0.0,
        used_perspective_warp=False,
    )


def enhance_dial_contrast(crop: Image.Image) -> Image.Image:
    """Apply grayscale conversion, autocontrast clipping, and mild unsharp filtering."""
    gray = ImageOps.grayscale(crop)
    enhanced = ImageOps.autocontrast(gray, cutoff=2)
    sharpened = enhanced.filter(ImageFilter.UnsharpMask(radius=1.2, percent=130, threshold=3))
    return sharpened
