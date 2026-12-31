"""Pluggable OCR recognizers: CRNN-CTC (ONNX Runtime) and Tesseract baseline."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Protocol

import numpy as np
import onnxruntime as ort
from PIL import Image

from water_meter_ocr.rectifier import enhance_dial_contrast
from water_meter_ocr.schemas import OCRResult

DIGIT_ALPHABET = "0123456789"


def _softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def ctc_greedy_decode(
    logits: np.ndarray,
    alphabet: str = DIGIT_ALPHABET,
    blank_index: int = 0,
) -> tuple[str, float]:
    """Decode CRNN-CTC time-step logits [T, num_classes] into (digit_string, mean_confidence).

    Collapses consecutive duplicate indices and removes blank tokens (index 0 by default,
    matching the MeterReadAI CRNN architecture where 1..10 map to '0'..'9').
    """
    arr = np.asarray(logits, dtype=np.float32)
    if arr.ndim == 3:
        # Handle either [T, B, C] or [B, T, C] with batch size 1
        arr = arr[:, 0, :] if arr.shape[1] == 1 else arr[0]
    if arr.ndim != 2 or arr.shape[0] == 0:
        return "", 0.0

    probs = _softmax(arr, axis=-1)
    best_indices = np.argmax(probs, axis=-1)
    best_probs = np.max(probs, axis=-1)

    chars: list[str] = []
    char_probs: list[float] = []
    prev_idx = -1

    for idx, prob in zip(best_indices.tolist(), best_probs.tolist()):
        if idx != blank_index and idx != prev_idx:
            alpha_pos = idx - 1 if blank_index == 0 else idx
            if 0 <= alpha_pos < len(alphabet):
                chars.append(alphabet[alpha_pos])
                char_probs.append(float(prob))
        prev_idx = idx

    if not chars:
        return "", 0.0

    return "".join(chars), float(np.mean(char_probs))


class BaseRecognizer(Protocol):
    """Common interface for digit sequence recognizers."""

    name: str

    def recognize(self, dial_crop: Image.Image) -> OCRResult:
        ...


class CRNNOnnxRecognizer:
    """CRNN-CTC ONNX Runtime recognizer matching MeterReadAI's 32x100 grayscale preprocessing."""

    name = "crnn-onnx"

    def __init__(
        self,
        model_path: str | Path,
        img_height: int = 32,
        img_width: int = 100,
        alphabet: str = DIGIT_ALPHABET,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"CRNN ONNX model not found: {self.model_path}")

        self.img_height = img_height
        self.img_width = img_width
        self.alphabet = alphabet
        self.session = ort.InferenceSession(
            str(self.model_path), providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def _preprocess(self, crop: Image.Image) -> np.ndarray:
        gray = crop.convert("L").resize(
            (self.img_width, self.img_height), Image.Resampling.BILINEAR
        )
        arr = np.asarray(gray, dtype=np.float32) / 255.0
        arr = (arr - 0.5) / 0.5  # Normalize((0.5,), (0.5,))
        return np.ascontiguousarray(arr[None, None, :, :])  # (1, 1, 32, 100)

    def recognize(self, dial_crop: Image.Image) -> OCRResult:
        candidates: list[tuple[int, Image.Image]] = [
            (0, dial_crop),
            (0, enhance_dial_contrast(dial_crop)),
        ]
        # Handle tall vertical crops by evaluating +/-90 deg rotations (matches MeterReadAI backend)
        w, h = dial_crop.size
        if h > w * 1.2:
            candidates.append((90, dial_crop.rotate(90, expand=True)))
            candidates.append((270, dial_crop.rotate(-90, expand=True)))

        best_seq = ""
        best_conf = 0.0
        best_angle = 0
        valid_lengths = {4, 5, 6, 7, 8}

        for angle, img in candidates:
            tensor = self._preprocess(img)
            logits = self.session.run([self.output_name], {self.input_name: tensor})[0]
            seq, conf = ctc_greedy_decode(logits, alphabet=self.alphabet)

            is_valid_new = len(seq) in valid_lengths
            is_valid_old = len(best_seq) in valid_lengths
            if (is_valid_new and not is_valid_old) or (
                is_valid_new == is_valid_old and conf > best_conf
            ):
                best_seq = seq
                best_conf = conf
                best_angle = angle

        return OCRResult(
            raw_sequence=best_seq,
            confidence=best_conf,
            backend=self.name,
            orientation_deg=best_angle,
        )


class TesseractRecognizer:
    """Tesseract CLI baseline recognizer with contrast-enhanced digit-only decoding."""

    name = "tesseract-cli"

    def __init__(self, tesseract_cmd: str = "tesseract") -> None:
        self.tesseract_cmd = shutil.which(tesseract_cmd) or tesseract_cmd
        if shutil.which(self.tesseract_cmd) is None:
            raise FileNotFoundError(
                "Tesseract binary not found on PATH. Install tesseract-ocr or provide CRNN ONNX."
            )

    def recognize(self, dial_crop: Image.Image) -> OCRResult:
        enhanced = enhance_dial_contrast(dial_crop)
        # Upscale small crops to improve Tesseract segmentation (Zacharias et al.)
        w, h = enhanced.size
        if h < 64:
            scale = 64.0 / max(1, h)
            enhanced = enhanced.resize(
                (max(1, int(round(w * scale))), 64), Image.Resampling.BICUBIC
            )

        with tempfile.NamedTemporaryFile(suffix=".png", delete=True) as tmp:
            enhanced.save(tmp.name)
            cmd = [
                self.tesseract_cmd,
                tmp.name,
                "stdout",
                "--oem",
                "1",
                "--psm",
                "7",
                "-c",
                "tessedit_char_whitelist=0123456789",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
            digits = re.sub(r"[^0-9]", "", proc.stdout or "")

        confidence = 0.55 if digits else 0.0
        return OCRResult(
            raw_sequence=digits,
            confidence=confidence,
            backend=self.name,
            notes="Baseline Tesseract OCR (digit whitelist, PSM 7).",
        )


class SegmentationOnlyRecognizer:
    """Graceful fallback when neither CRNN ONNX nor Tesseract is configured locally."""

    name = "none-segmentation-only"

    def recognize(self, dial_crop: Image.Image) -> OCRResult:
        return OCRResult(
            raw_sequence="",
            confidence=0.0,
            backend=self.name,
            notes=(
                "No OCR weight configured. Export CRNN to models/crnn_digits.onnx "
                "(see scripts/export_crnn_onnx.py) or install Tesseract OCR."
            ),
        )


def load_recognizer(crnn_model_path: str | Path | None = None) -> BaseRecognizer:
    """Auto-select the best available OCR backend: CRNN ONNX -> Tesseract -> Segmentation-only."""
    if crnn_model_path:
        path = Path(crnn_model_path)
        if path.exists():
            return CRNNOnnxRecognizer(path)

    if shutil.which("tesseract"):
        return TesseractRecognizer()

    return SegmentationOnlyRecognizer()
