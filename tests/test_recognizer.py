"""Unit tests for CTC greedy decoding and OCR recognizer utilities."""

from __future__ import annotations

import unittest

import numpy as np

from water_meter_ocr.recognizer import ctc_greedy_decode


class TestCTCDecoder(unittest.TestCase):
    def _make_logits(self, class_indices: list[int], num_classes: int = 11) -> np.ndarray:
        logits = np.full((len(class_indices), num_classes), -6.0, dtype=np.float32)
        for t, cls_idx in enumerate(class_indices):
            logits[t, cls_idx] = 6.0
        return logits

    def test_collapses_repeats_and_preserves_blank_separated_duplicates(self) -> None:
        # Index 0 = blank, index 1..10 = '0'..'9'
        # Sequence: '0', '0', blank, '0', '3', '3', '2', blank, '2' -> "00322"
        indices = [1, 1, 0, 1, 4, 4, 3, 0, 3]
        logits = self._make_logits(indices)
        seq, conf = ctc_greedy_decode(logits)
        self.assertEqual(seq, "00322")
        self.assertGreater(conf, 0.99)

    def test_all_blank_returns_empty_string(self) -> None:
        logits = self._make_logits([0, 0, 0, 0])
        seq, conf = ctc_greedy_decode(logits)
        self.assertEqual(seq, "")
        self.assertEqual(conf, 0.0)

    def test_handles_3d_tbc_logits(self) -> None:
        logits_2d = self._make_logits([2, 0, 5, 6])  # '1', '4', '5'
        logits_3d = logits_2d[:, None, :]
        seq, conf = ctc_greedy_decode(logits_3d)
        self.assertEqual(seq, "145")
        self.assertGreater(conf, 0.99)


if __name__ == "__main__":
    unittest.main()
