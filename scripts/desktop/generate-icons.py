#!/usr/bin/env python3
"""Generate the BitInf desktop icon assets deterministically.

Outputs under crates/bitinf-desktop/assets/icons/:
  icon.png (1024), icon_512x512.png, icon_256x256.png, icon_128x128.png,
  icon_32x32.png, icon.ico (256 PNG-compressed), AppIcon.icns (macOS, when
  iconutil is available).

Uses only the Python standard library; macOS iconutil is an optional external
tool for the .icns container.
"""

from __future__ import annotations

import argparse
import shutil
import struct
import subprocess
import tempfile
import zlib
from pathlib import Path

# White "B" on a dark blue rounded tile; 5x7 bitmap rows (MSB = left).
GLYPH = (0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110)
MARGIN = 0.04
RADIUS = 0.22
CELL = 0.095
TOP = (0x25, 0x63, 0xEB)
BOTTOM = (0x0B, 0x12, 0x20)


def inside_rounded(x: float, y: float) -> bool:
    lo, hi = MARGIN, 1.0 - MARGIN
    cx = min(max(x, lo + RADIUS), hi - RADIUS)
    cy = min(max(y, lo + RADIUS), hi - RADIUS)
    return (x - cx) ** 2 + (y - cy) ** 2 <= RADIUS * RADIUS


def render(size: int) -> bytes:
    glyph_w = 5 * CELL
    glyph_h = 7 * CELL
    glyph_x = (1.0 - glyph_w) / 2.0
    glyph_y = (1.0 - glyph_h) / 2.0
    pixels = bytearray(size * size * 4)
    for py in range(size):
        y = (py + 0.5) / size
        for px in range(size):
            x = (px + 0.5) / size
            index = (py * size + px) * 4
            if not inside_rounded(x, y):
                continue  # transparent outside the tile
            gx = int((x - glyph_x) / CELL)
            gy = int((y - glyph_y) / CELL)
            if 0 <= gx < 5 and 0 <= gy < 7 and (GLYPH[gy] >> (4 - gx)) & 1:
                pixels[index:index + 4] = b"\xff\xff\xff\xff"
                continue
            t = (x + y) / 2.0
            pixels[index] = round(TOP[0] * (1 - t) + BOTTOM[0] * t)
            pixels[index + 1] = round(TOP[1] * (1 - t) + BOTTOM[1] * t)
            pixels[index + 2] = round(TOP[2] * (1 - t) + BOTTOM[2] * t)
            pixels[index + 3] = 0xFF
    return bytes(pixels)


def png_chunk(tag: bytes, data: bytes) -> bytes:
    return (
        struct.pack(">I", len(data))
        + tag
        + data
        + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    )


def write_png(path: Path, size: int, rgba: bytes) -> None:
    stride = size * 4
    raw = bytearray()
    for row in range(size):
        raw.append(0)  # PNG filter type 0 (None)
        raw.extend(rgba[row * stride:(row + 1) * stride])
    header = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    data = (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", header)
        + png_chunk(b"IDAT", zlib.compress(bytes(raw), 9))
        + png_chunk(b"IEND", b"")
    )
    path.write_bytes(data)


def write_ico(path: Path, png_bytes: bytes, size: int) -> None:
    if size != 256:
        raise ValueError("PNG-compressed ICO entry is generated at 256x256")
    header = struct.pack("<HHH", 0, 1, 1)
    entry = struct.pack(
        "<BBBBHHII", 0, 0, 0, 0, 1, 32, len(png_bytes), 6 + 16
    )
    path.write_bytes(header + entry + png_bytes)


def write_icns(out: Path, renders: dict[int, bytes]) -> bool:
    iconutil = shutil.which("iconutil")
    if iconutil is None:
        print("iconutil not found; skipping AppIcon.icns")
        return False
    names = {
        16: "icon_16x16.png",
        32: "icon_16x16@2x.png",
        128: "icon_128x128.png",
        256: "icon_128x128@2x.png",
        512: "icon_256x256@2x.png",
        1024: "icon_512x512@2x.png",
    }
    additional = {
        32: "icon_32x32.png",
        64: "icon_32x32@2x.png",
        256: "icon_256x256.png",
        512: "icon_512x512.png",
    }
    with tempfile.TemporaryDirectory(prefix="bitinf-iconset-") as temp:
        iconset = Path(temp) / "AppIcon.iconset"
        iconset.mkdir()
        for size, name in {**names, **additional}.items():
            write_png(iconset / name, size, renders[size])
        subprocess.run(
            [iconutil, "-c", "icns", str(iconset), "-o", str(out)],
            check=True,
        )
    return True


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "crates" / "bitinf-desktop" / "assets" / "icons",
        help="directory that receives icon files",
    )
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)

    renders = {size: render(size) for size in (16, 32, 64, 128, 256, 512, 1024)}
    write_png(out / "icon.png", 1024, renders[1024])
    for size in (512, 256, 128, 32):
        write_png(out / f"icon_{size}x{size}.png", size, renders[size])
    write_ico(out / "icon.ico", (out / "icon_256x256.png").read_bytes(), 256)
    write_icns(out / "AppIcon.icns", renders)
    for name in sorted(path.name for path in out.iterdir() if path.is_file()):
        print(f"wrote {out / name}")


if __name__ == "__main__":
    main()
