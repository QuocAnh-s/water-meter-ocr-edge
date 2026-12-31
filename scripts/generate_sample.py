"""Generate clean synthetic water meter dial test images for deterministic verification."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def create_synthetic_meter(
    digits: str = "00322032",
    tilt_deg: float = 0.0,
    size: tuple[int, int] = (640, 480),
) -> Image.Image:
    """Create a synthetic mechanical water meter face with a black/red roller window."""
    w, h = size
    img = Image.new("RGB", (w, h), (58, 65, 75))
    draw = ImageDraw.Draw(img)

    cx, cy = w // 2, h // 2
    r_outer = 195
    r_inner = 172

    # Brass rim + white meter dial face
    draw.ellipse((cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer), fill=(185, 145, 75))
    draw.ellipse((cx - r_inner, cy - r_inner, cx + r_inner, cy + r_inner), fill=(238, 240, 242))

    # Digit window
    win_w, win_h = 240, 56
    wx1, wy1 = cx - win_w // 2, cy - 55
    wx2, wy2 = wx1 + win_w, wy1 + win_h
    draw.rectangle((wx1 - 4, wy1 - 4, wx2 + 4, wy2 + 4), fill=(35, 38, 42))

    slot_w = win_w // len(digits)
    try:
        font = ImageFont.truetype("arial.ttf", 34)
    except OSError:
        font = ImageFont.load_default()

    for i, ch in enumerate(digits):
        sx1 = wx1 + i * slot_w + 2
        sx2 = wx1 + (i + 1) * slot_w - 2
        # Last 3 digits are red decimal wheels (Vietnamese 5+3 convention)
        bg = (180, 32, 32) if i >= 5 else (20, 22, 26)
        draw.rectangle((sx1, wy1 + 3, sx2, wy2 - 3), fill=bg)
        draw.text((sx1 + 6, wy1 + 9), ch, fill=(248, 250, 252), font=font)

    # Small unit text & dial needles below the roller window
    draw.text((cx + 125, wy1 + 18), "m3", fill=(30, 41, 59))
    for offset_x in (-75, 0, 75):
        nx, ny = cx + offset_x, cy + 75
        draw.ellipse((nx - 24, ny - 24, nx + 24, ny + 24), outline=(50, 55, 65), width=2)
        draw.line((nx, ny, nx + 14, ny - 10), fill=(200, 35, 35), width=3)

    if abs(tilt_deg) > 1e-3:
        img = img.rotate(tilt_deg, resample=Image.Resampling.BICUBIC, fillcolor=(58, 65, 75))
    return img


def main() -> None:
    out_dir = Path(__file__).resolve().parents[1] / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    create_synthetic_meter("00322032", tilt_deg=0.0).save(
        out_dir / "sample_meter_straight.jpg", quality=92
    )
    create_synthetic_meter("00418520", tilt_deg=14.0).save(
        out_dir / "sample_meter_tilted.jpg", quality=92
    )
    print(f"Generated sample images in {out_dir}")


if __name__ == "__main__":
    main()
