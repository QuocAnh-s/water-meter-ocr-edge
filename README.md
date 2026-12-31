# Water Meter OCR Edge (`water-meter-ocr-edge`)

[![CI](https://github.com/QuocAnh-s/water-meter-ocr-edge/actions/workflows/ci.yml/badge.svg)](https://github.com/QuocAnh-s/water-meter-ocr-edge/actions/workflows/ci.yml)
[![Published Paper](https://img.shields.io/badge/SSRC%202026-Published%20Paper-10b981?style=flat-square)](https://ssrc.fit.iuh.edu.vn/conf/article/view/500)
[![Live Team Demo](https://img.shields.io/badge/Hugging%20Face-Team%20Demo-FFD21E?style=flat-square&logo=huggingface&logoColor=000)](https://huggingface.co/spaces/Thinh11062005/MeterReadAI)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/Inference-ONNX%20Runtime-005CED?style=flat-square)
![Docker](https://img.shields.io/badge/Deploy-Docker%20%2F%20FastAPI-2496ED?style=flat-square&logo=docker&logoColor=white)

A lightweight, **production-oriented water meter reading pipeline** running purely on **ONNX Runtime** (no PyTorch or Ultralytics required at inference time). It combines **YOLO11n-seg** instance segmentation, **4-point perspective rectification**, pluggable **CRNN-CTC / Tesseract OCR**, and **billing plausibility validation** behind a clean CLI, REST API, and interactive Web UI.

## Publication, Award & Shared Team Results (SSRC 2026)

> 🏆 **Best Presentation Award (*Giải Trình Bày Xuất Sắc*)** — 2nd FIT-IUH Student Scientific Research Conference (2026)

This standalone edge-deployment repository is built upon our team's published research paper **MeterReadAI**:
- **Published Article:** [*MeterReadAI: Phân đoạn vùng số và nhận dạng chỉ số đồng hồ nước bằng YOLO và CRNN*](https://ssrc.fit.iuh.edu.vn/conf/article/view/500) — *International Student Scientific Research Journal on ICT (SSRC)*, Vol. 2, No. 2 (2026), Faculty of Information Technology, Industrial University of Ho Chi Minh City (IUH).
- **Authors:** Nguyen Le Nguyen Khanh, Lam Gia Thinh, Tran Quang Hung, **Huynh Quoc Anh**, Pham Dang Khoa, Vo Nguyen Bao Duy, Nguyen Ngo Cong Hung, Le Thi Vinh Thanh.
- **Original Team Repository & Live Demo:** [`GiaThinh110605/MeterReadAI`](https://github.com/GiaThinh110605/MeterReadAI) · [Hugging Face Spaces Live Demo](https://huggingface.co/spaces/Thinh11062005/MeterReadAI) *(core model & WaterFlow full-stack architecture primarily led by **Lam Gia Thinh** and **Nguyen Le Nguyen Khanh**)*.

### My Individual Contributions
1. **In the Original Team Research (`MeterReadAI`):**
   - Trained & evaluated **`YOLOE-v8s-seg`** across all 4 benchmarks (D1–D4) to test open-vocabulary single-class adaptation against closed-set YOLO nano models.
   - Implemented the **Zacharias et al. (arXiv:2004.08079)** image preprocessing pipeline (RMS gamma correction, line-angle deskewing, 15px border padding) and evaluated **Tesseract 5.3.4** as the controlled OCR baseline against CRNN.
   - Annotated D4 training digit sequences and specified the water tariff & billing validation rules.
2. **In This Standalone Repository (`water-meter-ocr-edge`):**
   - Engineered a **zero-PyTorch ONNX Runtime** CPU inference package (`11.1 MB` model, `~64ms` latency).
   - Integrated **4-point perspective rectification** (rotating calipers + bicubic perspective warp) directly into the production serving path.
   - Built unified `multipart/form-data` + JSON REST APIs (`FastAPI` + stdlib HTTP server), a **1-click Web Demo UI**, batch evaluation CLI, Docker setup, and **25 automated CI tests**.

---

## Architecture

```mermaid
flowchart LR
    A["Meter Photo (JPEG / PNG)"] --> B["Stage 1: YOLO11n-seg ONNX\n(Letterbox -> NMS -> Mask Proto)"]
    B --> C["Stage 2: Perspective Rectifier\n(Min-Area Rotated Rect -> 4-Point Warp)"]
    C --> D["Stage 3: Pluggable OCR\n(CRNN-CTC ONNX or Tesseract CLI)"]
    D --> E["Stage 4: Plausibility Validator\n(5+3 Format, Monotonicity, <= 200 m³)"]
    E --> F["JSON API / Web UI / CLI\n(Overlay + Rectified Crop + Review Status)"]
```

### Visual Output (14° Tilted Meter Sample)

| Stage 1 — Segmentation & Oriented Box (`0.90` conf) | Stage 2 — 4-Point Perspective Rectified Crop (`-13.8°`) |
| :---: | :---: |
| ![Segmentation Overlay](docs/demo_overlay.png) | ![Rectified Dial Crop](docs/demo_rectified_crop.png) |

### Why Perspective Rectification Matters
In our MeterReadAI end-to-end field evaluation (125 `WaterMeters` D3 photos + 24 Vietnamese field photos), **high accuracy on pre-cropped dials (89.96%–95.96% CRNN sequence accuracy) did not translate directly to raw photos** because tilted crops, glass glare, and rolling digits distorted sequence decoding. Adding perspective rectification lifted exact full-string accuracy on Vietnamese field photos from **33.3%–37.5%** up to **45.8%–62.5%** (McNemar *p* = 0.016 on the transfer-learned backbone).

---

## Research & Benchmark Summary

### 1. Segmentation Model Comparison (Tesla T4, D1 Merged Dataset: 13,961 test images)

| Model | Params | GFLOPs | Box mAP50 | Mask mAP50 | Mask mAP50-95 | F1-Score | Latency (T4) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLO11n-seg (Baseline)** | 2.83M | 9.6 | 0.995 | 0.983 | **0.690** | 0.9939 | 6.93 ms |
| **YOLO11n-seg + C3k2_Star** | 2.85M | 9.7 | 0.995 | 0.983 | 0.684 | 0.9945 | 8.50 ms |
| **YOLO11n-seg + Inner-SIoU** | 2.85M | 9.7 | 0.995 | 0.983 | 0.687 | 0.9939 | 7.40 ms |
| **YOLO11n-seg + Asymmetric Inner-CIoU** *(deployed)* | 2.85M | 9.7 | 0.995 | 0.983 | 0.688 | **0.9946** | 7.80 ms |

### 2. Local CPU Edge Runtime (Pure ONNX Runtime, No GPU / No PyTorch)

| Stage | Latency (CPU) | Notes |
| :--- | :---: | :--- |
| YOLO11n-seg ONNX (`640×640`) | ~59–110 ms | Pure `onnxruntime` CPUExecutionProvider (`11.1 MB` model) |
| 4-Point Perspective Rectification | ~5–7 ms | Rotating-calipers min-area rectangle + PIL bicubic warp |
| End-to-End Total | **~64–117 ms** (~8.5–15.5 FPS) | Measured via `python -m water_meter_ocr benchmark` |

### 3. OCR Baseline Comparison (My Tesseract Baseline vs. Team CRNN)

| OCR Engine | Word-Wheel (2,400 crops) Seq Acc / CER | Extended Multi-Source (2,669 crops) Seq Acc / CER |
| :--- | :---: | :---: |
| **CRNN + CTC** *(team neural recognizer)* | **95.96%** / 0.98% | **89.96%** / 3.71% |
| **Tesseract 5.3.4 (Untuned Baseline)** *(my evaluation)* | 3.54% / 84.1% | 3.18% / 82.80% |

### 4. Open-Vocabulary Ablation — `YOLOE-v8s-seg` Benchmark (My Assigned Model)

To test whether open-vocabulary segmentation could replace closed-set detectors without visual prompts, I trained and evaluated `YOLOE-v8s-seg` (15.41M params, 41.0 GFLOPs) across all 4 datasets:

| Dataset Split | Box mAP50 | Box mAP50-95 | Mask mAP50 | Mask mAP50-95 | F1-Score | FPS (T4) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **D1 — Merged** | 0.296 | 0.230 | 0.293 | 0.210 | 0.4068 | 57.44 |
| **D2 — Word-Wheel** | 0.449 | 0.318 | 0.459 | 0.310 | 0.4875 | 60.53 |
| **D3 — WaterMeters** | 0.730 | 0.674 | 0.730 | 0.651 | 0.7272 | 43.07 |
| **D4 — OCR Water Meters** | 0.116 | 0.059 | 0.091 | 0.031 | 0.2279 | 52.25 |

**Takeaway:** Compared to `YOLO11n-seg` (`0.690` Mask mAP50-95 on D1, ~1 box/image), `YOLOE-v8s-seg` produced ~21.75 false background masks/image and required 5.4× more parameters—providing empirical evidence to standardize deployment on closed-set `YOLO11n-seg`.

### 5. Honest Error Analysis & Safety Design
End-to-end failure analysis showed that segmentation succeeds on **749/750** D3 runs, while remaining errors concentrate in:
1. **Rolling/transitioning decimal wheels** (23 of 44 decimal errors occur strictly on the last digit).
2. **Sequence length mismatches** (missing/extra digit shifts integer/decimal alignment).
3. **Glare and angled shots** (mitigated by `rectifier.py` and contrast enhancement).

Therefore, `MeterReadingValidator` treats every model prediction as a **staff suggestion**, never auto-billing:
- `REJECTED` (HTTP 422): New index `< previous_index`.
- `REQUIRES_REVIEW`: Consumption `> 200 m³`, low confidence (`< 0.70`), or unexpected digit length.
- `VALID_SUGGESTION`: Ready for one-click staff confirmation.

---

## Quickstart

### 1. Local Setup (Minimal — Pure ONNX Runtime)

```bash
git clone https://github.com/QuocAnh-s/water-meter-ocr-edge.git
cd water-meter-ocr-edge
pip install -r requirements.txt
```

### 2. Launch the Interactive Web Demo & JSON API

```bash
# Windows PowerShell
$env:PYTHONPATH="src"; python -m water_meter_ocr serve --host 127.0.0.1 --port 8000

# Linux / macOS
PYTHONPATH=src python -m water_meter_ocr serve --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in your browser to upload a meter photo, visualize the segmented polygon & perspective-rectified dial crop, and inspect JSON output + latency.

### 3. CLI Inference, Batch Evaluation & CPU Benchmark

```bash
# Run single-image prediction
PYTHONPATH=src python -m water_meter_ocr predict samples/sample_meter_tilted.jpg --previous-index 312.0

# Run batch inference over a directory of photos and export JSON metrics
PYTHONPATH=src python -m water_meter_ocr batch samples/ --out batch_report.json

# Measure CPU ONNX latency & FPS
PYTHONPATH=src python -m water_meter_ocr benchmark --image samples/sample_meter_straight.jpg --runs 15

# Query running server with curl (supports both multipart/form-data and JSON base64)
curl -F "file=@samples/sample_meter_tilted.jpg" -F "previous_index=312.0" http://127.0.0.1:8000/api/v1/predict
```

### 4. Production Container (FastAPI + Uvicorn + Docker)

```bash
docker compose up --build
# Swagger UI: http://localhost:8000/docs
# Web Demo  : http://localhost:8000/
```

---

## Optional: Plug In Your CRNN ONNX Model

To keep the Git repository lightweight (~11 MB total), `models/yolo11n_seg_meter.onnx` is included while the larger PyTorch CRNN checkpoint (`best_model.pth`) is excluded from Git. To enable full neural digit decoding:

```bash
python scripts/export_crnn_onnx.py \
  --weights /path/to/best_model.pth \
  --output models/crnn_digits.onnx
```

The pipeline automatically detects `models/crnn_digits.onnx` on startup. Without it, the pipeline uses Tesseract CLI if installed on `PATH`, or runs cleanly in **segmentation + perspective rectification inspection mode**.

---

## Project Structure

```text
water-meter-ocr-edge/
├── .github/workflows/ci.yml        # Automated Ruff lint + Pytest CI
├── Dockerfile & docker-compose.yml # Containerized FastAPI service
├── models/
│   └── yolo11n_seg_meter.onnx      # 11.1 MB YOLO11n-seg ONNX model
├── samples/                        # Deterministic test meter fixtures
├── scripts/
│   ├── export_crnn_onnx.py         # Export PyTorch CRNN weights -> ONNX
│   └── generate_sample.py          # Generate synthetic meter test images
├── src/water_meter_ocr/
│   ├── detector.py                 # Pure ONNX Runtime YOLO11-seg + NMS + mask decode
│   ├── rectifier.py                # Rotating-calipers min-area rect + 4-point warp
│   ├── recognizer.py               # CRNN-CTC ONNX & Tesseract OCR backends
│   ├── validator.py                # 5+3 formatting & billing plausibility guards
│   ├── pipeline.py                 # End-to-end orchestration + overlay rendering
│   ├── server.py                   # Built-in zero-dependency HTTP server
│   ├── api.py                      # FastAPI ASGI application
│   └── static/index.html           # Interactive drag-and-drop Web UI
└── tests/                          # Unit & integration tests (unittest / pytest)
```

---

## Running Tests

```bash
# Using standard library unittest (zero extra install)
PYTHONPATH=src python -m unittest discover -s tests -v

# Or using pytest + ruff
pip install pytest ruff
ruff check src tests scripts
PYTHONPATH=src pytest -v
```

---

## Credits & License

- **Original Research Team & Paper:** Group 07 — [`GiaThinh110605/MeterReadAI`](https://github.com/GiaThinh110605/MeterReadAI) (Faculty-level Student Research Conference, successfully defended at FIT — Industrial University of Ho Chi Minh City, advised by Dr. Le Thi Vinh Thanh; core model/system research led by **Lam Gia Thinh** and **Nguyen Le Nguyen Khanh**).
- **Public Datasets Referenced During Training:** Word-Wheel (Zhao et al.), WaterMeters (Kaggle), OCR Water meters (Roboflow Universe).
- **Standalone Edge Deployment (`water-meter-ocr-edge`):** Huynh Quoc Anh (`QuocAnh-s`) — pure ONNX Runtime segmentation decoding, 4-point perspective rectification, validation guards, REST API, 1-click Web UI, batch CLI, Docker packaging, and automated CI test suite.
