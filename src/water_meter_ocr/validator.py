"""Business validation and formatting rules for mechanical water meter readings."""

from __future__ import annotations

from water_meter_ocr.schemas import ValidationResult


class MeterReadingValidator:
    """Formats digit strings into m^3 values and enforces MeterReadAI plausibility checks.

    Rules aligned with WaterFlow billing safety design:
      1. 8-digit strings split by integer_digits + decimal_digits
         (default 5 + 3 -> 00322032 = 322.032 m^3).
      2. Readings with low confidence or unexpected digit lengths are flagged REQUIRES_REVIEW.
      3. New readings lower than previous_index are REJECTED (prevents negative billing).
      4. Single-period consumption exceeding max_period_consumption (default 200 m^3) is flagged
         REQUIRES_REVIEW so staff must verify & supply a correction reason.
    """

    def __init__(
        self,
        integer_digits: int = 5,
        decimal_digits: int = 3,
        max_period_consumption: float = 200.0,
        min_confidence: float = 0.70,
    ) -> None:
        self.integer_digits = integer_digits
        self.decimal_digits = decimal_digits
        self.max_period_consumption = max_period_consumption
        self.min_confidence = min_confidence

    def parse_reading(self, raw_sequence: str) -> tuple[float | None, str, str]:
        """Parse digit string into (numeric_value, integer_part, decimal_part)."""
        cleaned = "".join(ch for ch in raw_sequence if ch.isdigit())
        if not cleaned:
            return None, "", ""

        full_len = self.integer_digits + self.decimal_digits
        if len(cleaned) == full_len and self.decimal_digits > 0:
            int_part = cleaned[: self.integer_digits]
            dec_part = cleaned[self.integer_digits :]
            value = float(f"{int(int_part)}.{dec_part}")
            return value, int_part, dec_part

        # Shorter 4-6 digit dials represent integer-only readings
        return float(int(cleaned)), cleaned, ""

    def validate(
        self,
        raw_sequence: str,
        confidence: float,
        previous_index: float | None = None,
    ) -> ValidationResult:
        """Validate OCR output against meter format and historical reading constraints."""
        warnings: list[str] = []
        errors: list[str] = []

        value, int_part, dec_part = self.parse_reading(raw_sequence)
        if value is None:
            return ValidationResult(
                status="REQUIRES_REVIEW",
                formatted_value=None,
                integer_part="",
                decimal_part="",
                consumption=None,
                warnings=["No valid digits decoded; manual staff entry required."],
                errors=[],
            )

        expected_lengths = {self.integer_digits, self.integer_digits + self.decimal_digits, 4, 5, 6}
        if len(raw_sequence) not in expected_lengths:
            warnings.append(
                f"Unexpected digit length ({len(raw_sequence)}); "
                "check for clipped or rolling digits."
            )

        if confidence < self.min_confidence:
            warnings.append(
                f"Low OCR confidence ({confidence:.2f} < {self.min_confidence:.2f}); "
                "manual check recommended."
            )

        consumption: float | None = None
        if previous_index is not None:
            consumption = round(value - previous_index, 3)
            if consumption < 0:
                errors.append(
                    f"Reading ({value:.3f} m3) is lower than previous index "
                    f"({previous_index:.3f} m3)."
                )
            elif consumption > self.max_period_consumption:
                warnings.append(
                    f"High consumption ({consumption:.3f} m3 > "
                    f"{self.max_period_consumption:.1f} m3); "
                    "requires staff confirmation with reason."
                )

        if errors:
            status = "REJECTED"
        elif warnings:
            status = "REQUIRES_REVIEW"
        else:
            status = "VALID_SUGGESTION"

        return ValidationResult(
            status=status,
            formatted_value=value,
            integer_part=int_part,
            decimal_part=dec_part,
            consumption=consumption,
            warnings=warnings,
            errors=errors,
        )
