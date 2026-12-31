"""Pure ONNX Runtime inference for YOLO11n-seg water meter reading-region segmentation."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import onnxruntime as ort
from PIL import Image
from scipy.spatial import ConvexHull

from water_meter_ocr.schemas import DetectionResult


def letterbox_image(
    image: Image.Image,
    target_size: int = 640,
    pad_color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize an RGB image with unchanged aspect ratio and pad to target_size x target_size."""
    rgb = image.convert("RGB")
    orig_w, orig_h = rgb.size
    scale = min(target_size / orig_w, target_size / orig_h)
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))

    resized = rgb.resize((new_w, new_h), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (target_size, target_size), pad_color)
    pad_x = (target_size - new_w) // 2
    pad_y = (target_size - new_h) // 2
    canvas.paste(resized, (pad_x, pad_y))

    tensor = np.asarray(canvas, dtype=np.float32) / 255.0
    tensor = np.transpose(tensor, (2, 0, 1))[None, ...]  # (1, 3, H, W)
    return np.ascontiguousarray(tensor), scale, (pad_x, pad_y)


def compute_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Compute IoU between a single xyxy box and an array of xyxy boxes."""
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])

    inter_w = np.maximum(0.0, x2 - x1)
    inter_h = np.maximum(0.0, y2 - y1)
    inter = inter_w * inter_h

    area_box = np.maximum(0.0, box[2] - box[0]) * np.maximum(0.0, box[3] - box[1])
    area_boxes = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(
        0.0, boxes[:, 3] - boxes[:, 1]
    )
    union = area_box + area_boxes - inter + 1e-6
    return inter / union


def nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.45) -> list[int]:
    """Greedy Non-Maximum Suppression on xyxy bounding boxes."""
    if boxes.size == 0:
        return []

    order = np.argsort(scores)[::-1]
    keep: list[int] = []

    while order.size > 0:
        best_idx = int(order[0])
        keep.append(best_idx)
        if order.size == 1:
            break
        ious = compute_iou(boxes[best_idx], boxes[order[1:]])
        remaining = np.where(ious <= iou_threshold)[0]
        order = order[remaining + 1]

    return keep


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def extract_polygon_from_mask(mask: np.ndarray, max_points: int = 32) -> list[tuple[float, float]]:
    """Extract an ordered convex boundary polygon (x, y) from a binary mask."""
    ys, xs = np.nonzero(mask)
    if xs.size < 3:
        return []

    pts = np.column_stack((xs.astype(np.float32), ys.astype(np.float32)))
    try:
        hull = ConvexHull(pts)
        poly = pts[hull.vertices]
    except Exception:
        # Fallback to axis-aligned bounding rectangle of foreground pixels
        x_min, x_max = float(xs.min()), float(xs.max())
        y_min, y_max = float(ys.min()), float(ys.max())
        return [(x_min, y_min), (x_max, y_min), (x_max, y_max), (x_min, y_max)]

    if len(poly) > max_points:
        step = max(1, len(poly) // max_points)
        poly = poly[::step]

    return [(float(x), float(y)) for x, y in poly]


class YOLO11SegDetector:
    """Lightweight ONNX Runtime detector for YOLO11n-seg meter reading segmentation.

    Supports Ultralytics YOLO11-seg ONNX exports with outputs:
      - output0: [1, 4 + num_classes + 32, num_anchors]
      - output1: [1, 32, mask_h, mask_w]
    """

    def __init__(
        self,
        model_path: str | Path,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        providers: Sequence[str] | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"ONNX segmentation model not found: {self.model_path}")

        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.session = ort.InferenceSession(
            str(self.model_path),
            providers=list(providers) if providers else ["CPUExecutionProvider"],
        )

        input_meta = self.session.get_inputs()[0]
        self.input_name = input_meta.name
        self.input_size = int(input_meta.shape[2]) if isinstance(input_meta.shape[2], int) else 640
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.class_names = self._parse_class_names()

    def _parse_class_names(self) -> dict[int, str]:
        meta = self.session.get_modelmeta().custom_metadata_map
        raw = meta.get("names", "{0: 'reading_region'}")
        names: dict[int, str] = {0: "reading_region"}
        try:
            cleaned = raw.strip().strip("{}")
            if cleaned:
                parsed: dict[int, str] = {}
                for part in cleaned.split(","):
                    if ":" not in part:
                        continue
                    k_str, v_str = part.split(":", 1)
                    parsed[int(k_str.strip())] = v_str.strip().strip("'\"")
                if parsed:
                    names = parsed
        except Exception:
            pass
        return names

    def predict(
        self,
        image: Image.Image,
        conf_threshold: float | None = None,
    ) -> list[tuple[DetectionResult, np.ndarray]]:
        """Run segmentation inference and return (DetectionResult, binary_mask_HW) pairs."""
        conf_thr = self.conf_threshold if conf_threshold is None else conf_threshold
        orig_w, orig_h = image.size
        tensor, scale, (pad_x, pad_y) = letterbox_image(image, target_size=self.input_size)

        outputs = self.session.run(self.output_names, {self.input_name: tensor})
        raw_preds = outputs[0][0].T  # (N, 4 + nc + 32)
        protos = outputs[1][0]  # (32, proto_h, proto_w)
        num_masks, proto_h, proto_w = protos.shape
        num_classes = raw_preds.shape[1] - 4 - num_masks

        boxes_cxcywh = raw_preds[:, :4]
        class_scores = raw_preds[:, 4 : 4 + num_classes]
        mask_coeffs = raw_preds[:, 4 + num_classes :]

        if num_classes == 1:
            scores = class_scores[:, 0]
            class_ids = np.zeros(scores.shape[0], dtype=np.int32)
        else:
            class_ids = np.argmax(class_scores, axis=1).astype(np.int32)
            scores = class_scores[np.arange(class_scores.shape[0]), class_ids]

        valid = scores >= conf_thr
        if not np.any(valid):
            return []

        boxes_cxcywh = boxes_cxcywh[valid]
        scores = scores[valid]
        class_ids = class_ids[valid]
        mask_coeffs = mask_coeffs[valid]

        # Convert cx, cy, w, h -> x1, y1, x2, y2 in letterbox pixel coordinates
        boxes_xyxy = np.empty_like(boxes_cxcywh)
        boxes_xyxy[:, 0] = boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] / 2.0
        boxes_xyxy[:, 1] = boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] / 2.0
        boxes_xyxy[:, 2] = boxes_cxcywh[:, 0] + boxes_cxcywh[:, 2] / 2.0
        boxes_xyxy[:, 3] = boxes_cxcywh[:, 1] + boxes_cxcywh[:, 3] / 2.0

        keep_indices = nms_xyxy(boxes_xyxy, scores, iou_threshold=self.iou_threshold)
        protos_flat = protos.reshape(num_masks, -1)

        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))
        results: list[tuple[DetectionResult, np.ndarray]] = []

        for idx in keep_indices:
            bx1, by1, bx2, by2 = boxes_xyxy[idx]
            coeff = mask_coeffs[idx]

            # Decode instance mask in prototype space and crop to bounding box
            mask_proto = _sigmoid(coeff @ protos_flat).reshape(proto_h, proto_w)
            sx = proto_w / float(self.input_size)
            sy = proto_h / float(self.input_size)
            px1 = max(0, int(np.floor(bx1 * sx)))
            py1 = max(0, int(np.floor(by1 * sy)))
            px2 = min(proto_w, int(np.ceil(bx2 * sx)))
            py2 = min(proto_h, int(np.ceil(by2 * sy)))

            cropped_proto = np.zeros_like(mask_proto)
            cropped_proto[py1:py2, px1:px2] = mask_proto[py1:py2, px1:px2]

            # Upsample mask -> remove letterbox padding -> resize to original image size
            mask_640 = np.asarray(
                Image.fromarray((cropped_proto * 255.0).astype(np.uint8)).resize(
                    (self.input_size, self.input_size), Image.Resampling.BILINEAR
                ),
                dtype=np.float32,
            ) / 255.0
            mask_unpadded = mask_640[pad_y : pad_y + new_h, pad_x : pad_x + new_w]
            mask_orig = np.asarray(
                Image.fromarray((mask_unpadded * 255.0).astype(np.uint8)).resize(
                    (orig_w, orig_h), Image.Resampling.BILINEAR
                ),
                dtype=np.uint8,
            )
            binary_mask = mask_orig >= 128

            # Map bbox back to original image coordinates
            ox1 = float(np.clip((bx1 - pad_x) / scale, 0.0, orig_w))
            oy1 = float(np.clip((by1 - pad_y) / scale, 0.0, orig_h))
            ox2 = float(np.clip((bx2 - pad_x) / scale, 0.0, orig_w))
            oy2 = float(np.clip((by2 - pad_y) / scale, 0.0, orig_h))

            polygon = extract_polygon_from_mask(binary_mask)
            if not polygon:
                polygon = [(ox1, oy1), (ox2, oy1), (ox2, oy2), (ox1, oy2)]

            cls_id = int(class_ids[idx])
            det = DetectionResult(
                bbox_xyxy=(ox1, oy1, ox2, oy2),
                confidence=float(scores[idx]),
                class_id=cls_id,
                class_name=self.class_names.get(cls_id, f"class_{cls_id}"),
                polygon=polygon,
            )
            results.append((det, binary_mask))

        return results
