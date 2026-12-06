"""Convert sweating PC artwork into tightly cropped, transparent-corner Windows .ico and favicons."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
STATIC = ROOT / "static"


def find_icon_bbox(img: Image.Image) -> tuple[int, int, int, int]:
    """Detect the glossy rounded-square icon bounds inside the uniform outer margin."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    bg = rgb.getpixel((4, 4))

    def diff(px: tuple[int, int, int]) -> int:
        return abs(px[0] - bg[0]) + abs(px[1] - bg[1]) + abs(px[2] - bg[2])

    # Scan along middle row and middle column to find the crisp outer rim of the icon tile
    mid_y = h // 2
    mid_x = w // 2
    thresh = 28

    left = 0
    for x in range(w):
        if diff(rgb.getpixel((x, mid_y))) > thresh:
            left = x
            break

    right = w - 1
    for x in range(w - 1, -1, -1):
        if diff(rgb.getpixel((x, mid_y))) > thresh:
            right = x
            break

    top = 0
    for y in range(h):
        if diff(rgb.getpixel((mid_x, y))) > thresh:
            top = y
            break

    bottom = h - 1
    for y in range(h - 1, -1, -1):
        if diff(rgb.getpixel((mid_x, y))) > thresh:
            bottom = y
            break

    # Normalize to a centered square bounding box
    cx = (left + right) / 2.0
    cy = (top + bottom) / 2.0
    side = max(right - left, bottom - top)
    half = side / 2.0
    x0 = max(0, int(round(cx - half)))
    y0 = max(0, int(round(cy - half)))
    x1 = min(w, int(round(cx + half)))
    y1 = min(h, int(round(cy + half)))
    return (x0, y0, x1, y1)


def make_rounded_icon(src_path: Path, size: int = 512, radius_ratio: float = 0.215) -> Image.Image:
    raw = Image.open(src_path).convert("RGBA")
    bbox = find_icon_bbox(raw)
    print(f"Detected icon tile bbox: {bbox} (from {raw.size})")
    cropped = raw.crop(bbox).resize((size, size), Image.Resampling.LANCZOS)

    # Apply smooth anti-aliased rounded-square transparency mask matching the glossy bezel
    ss = 4
    mask_lg = Image.new("L", (size * ss, size * ss), 0)
    draw = ImageDraw.Draw(mask_lg)
    r = int(size * ss * radius_ratio)
    pad = int(size * ss * 0.006)
    draw.rounded_rectangle([pad, pad, size * ss - pad, size * ss - pad], radius=r, fill=255)
    mask = mask_lg.resize((size, size), Image.Resampling.LANCZOS)

    out = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    out.paste(cropped, (0, 0), mask)
    return out


def main() -> None:
    src = Path(sys.argv[1]) if len(sys.argv) >= 2 else (ASSETS / "sweating_pc_raw.jpg")
    if not src.is_file():
        raise FileNotFoundError(f"Source icon image not found: {src}")

    ASSETS.mkdir(parents=True, exist_ok=True)
    STATIC.mkdir(parents=True, exist_ok=True)

    # Keep a copy of the source artwork in assets/
    raw_copy = ASSETS / "sweating_pc_source.jpg"
    if src.resolve() != raw_copy.resolve():
        shutil.copy2(src, raw_copy)

    icon_512 = make_rounded_icon(src, size=512)
    ico_sizes = [(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (24, 24), (16, 16)]

    ico_path = ASSETS / "sweating_pc.ico"
    icon_512.save(ico_path, format="ICO", sizes=ico_sizes)

    favicon_path = STATIC / "favicon.ico"
    icon_512.save(favicon_path, format="ICO", sizes=ico_sizes)

    png_path = STATIC / "icon.png"
    icon_512.save(png_path, format="PNG")

    print(f"Created:\n  {ico_path}\n  {favicon_path}\n  {png_path}")


if __name__ == "__main__":
    main()
