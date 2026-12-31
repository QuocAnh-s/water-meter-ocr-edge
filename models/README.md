# Model Artifacts

| File | Architecture | Format | Size | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `yolo11n_seg_meter.onnx` | YOLO11n-seg + Asymmetric Inner-CIoU | ONNX (FP32) | ~11.1 MB | Trained on merged water meter dataset D1 (57,939 images: Word-Wheel + WaterMeters + OCR Water meters). Input `1x3x640x640`, class `0: reading_region`. |
| `crnn_digits.onnx` *(optional)* | CRNN (VGG-style CNN + 2×BiLSTM + CTC) | ONNX | ~30 MB | Not committed to Git by default to keep repo lightweight. Export from your trained `best_model.pth` via `python scripts/export_crnn_onnx.py`. |

## Exporting CRNN Weights to ONNX

```bash
python scripts/export_crnn_onnx.py \
  --weights /path/to/best_model.pth \
  --output models/crnn_digits.onnx
```

Once placed at `models/crnn_digits.onnx`, `WaterMeterPipeline` automatically loads `CRNNOnnxRecognizer`.
If omitted, the pipeline falls back to `TesseractRecognizer` (when `tesseract` is on `PATH`) or runs in segmentation + rectification inspection mode.
