"""Unit tests for meter index formatting and billing plausibility validation."""

from __future__ import annotations

import unittest

from water_meter_ocr.validator import MeterReadingValidator


class TestMeterReadingValidator(unittest.TestCase):
    def setUp(self) -> None:
        self.validator = MeterReadingValidator(
            integer_digits=5,
            decimal_digits=3,
            max_period_consumption=200.0,
            min_confidence=0.70,
        )

    def test_valid_eight_digit_reading_with_reasonable_consumption(self) -> None:
        res = self.validator.validate("00322032", confidence=0.91, previous_index=312.0)
        self.assertEqual(res.status, "VALID_SUGGESTION")
        self.assertAlmostEqual(res.formatted_value, 322.032, places=3)
        self.assertEqual(res.integer_part, "00322")
        self.assertEqual(res.decimal_part, "032")
        self.assertAlmostEqual(res.consumption, 10.032, places=3)
        self.assertEqual(res.errors, [])
        self.assertEqual(res.warnings, [])

    def test_decreasing_index_is_rejected(self) -> None:
        res = self.validator.validate("00310000", confidence=0.95, previous_index=312.5)
        self.assertEqual(res.status, "REJECTED")
        self.assertEqual(len(res.errors), 1)
        self.assertLess(res.consumption, 0.0)

    def test_excessive_consumption_requires_staff_review(self) -> None:
        res = self.validator.validate("00650000", confidence=0.95, previous_index=312.0)
        self.assertEqual(res.status, "REQUIRES_REVIEW")
        self.assertTrue(any("High consumption" in w for w in res.warnings))

    def test_low_confidence_flags_review(self) -> None:
        res = self.validator.validate("00322032", confidence=0.45, previous_index=312.0)
        self.assertEqual(res.status, "REQUIRES_REVIEW")
        self.assertTrue(any("Low OCR confidence" in w for w in res.warnings))

    def test_empty_digits_flags_manual_entry(self) -> None:
        res = self.validator.validate("", confidence=0.0, previous_index=312.0)
        self.assertEqual(res.status, "REQUIRES_REVIEW")
        self.assertIsNone(res.formatted_value)


if __name__ == "__main__":
    unittest.main()
