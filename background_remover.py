"""Image Background Remover - Day 29 of the daily AI & CS mini-projects.

Removes a solid / near-solid background and writes a transparent PNG.

How it works (classic computer vision, no paid API, no model download):
1. Sample the image border and take the median colour as the background.
2. Flood-fill inward from every border pixel, crossing only into pixels
   whose colour is close to the background (within --tolerance).
3. Pixels the flood reaches become transparent; everything else stays.

Step 2 is the point: a plain "make every background-coloured pixel
transparent" (chroma key) also punches holes through the subject wherever
the subject happens to contain the background colour - white eyes on a
white backdrop, a white shirt, a logo. Edge-connected flood fill only
removes background that is actually connected to the edge, so those
interior regions survive.

Alpha is feathered: pixels near the tolerance boundary get partial
transparency instead of a hard jagged edge.

Input/output:
- PPM (P3/P6) input and PNG output work with the standard library only
  (the PNG encoder below is ~30 lines on top of zlib).
- If Pillow is installed, JPG/PNG/WebP input works too.

Honest limits: this is segmentation by colour + connectivity, not a
learned matting model. It works well on product shots, logos, scans and
screenshots with a plain backdrop. Busy photographic backgrounds need a
real model (e.g. rembg / U2Net) - see the README.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import zlib
from collections import deque
from pathlib import Path

Pixel = tuple[int, int, int]


# --------------------------------------------------------------------------
# Core algorithm
# --------------------------------------------------------------------------

def colour_distance(a: Pixel, b: Pixel) -> float:
    """Euclidean distance in RGB space (0 .. ~441.7)."""
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def median_colour(pixels: list[Pixel]) -> Pixel:
    """Per-channel median - robust to a subject touching part of the border."""
    if not pixels:
        raise ValueError("no pixels to take the median of")
    channels = list(zip(*pixels))
    return tuple(sorted(ch)[len(ch) // 2] for ch in channels)  # type: ignore[return-value]


def border_pixels(pixels: list[list[Pixel]]) -> list[Pixel]:
    height, width = len(pixels), len(pixels[0])
    border = list(pixels[0]) + list(pixels[-1])
    border += [pixels[y][0] for y in range(1, height - 1)]
    border += [pixels[y][-1] for y in range(1, height - 1)]
    return border


def estimate_background(pixels: list[list[Pixel]]) -> Pixel:
    return median_colour(border_pixels(pixels))


def flood_background(
    pixels: list[list[Pixel]], background: Pixel, tolerance: float
) -> list[list[bool]]:
    """True where a pixel is background-coloured AND connected to the edge."""
    height, width = len(pixels), len(pixels[0])
    reached = [[False] * width for _ in range(height)]
    queue: deque[tuple[int, int]] = deque()

    def try_seed(x: int, y: int) -> None:
        if not reached[y][x] and colour_distance(pixels[y][x], background) <= tolerance:
            reached[y][x] = True
            queue.append((x, y))

    for x in range(width):
        try_seed(x, 0)
        try_seed(x, height - 1)
    for y in range(height):
        try_seed(0, y)
        try_seed(width - 1, y)

    while queue:
        x, y = queue.popleft()
        for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
            if 0 <= nx < width and 0 <= ny < height:
                try_seed(nx, ny)
    return reached


def remove_background(
    pixels: list[list[Pixel]],
    tolerance: float = 40.0,
    feather: float = 25.0,
    background: Pixel | None = None,
) -> tuple[list[list[tuple[int, int, int, int]]], dict]:
    """Return an RGBA grid plus stats. Foreground keeps alpha 255."""
    if not pixels or not pixels[0]:
        raise ValueError("empty image")
    if tolerance < 0 or feather < 0:
        raise ValueError("tolerance and feather must be >= 0")

    bg = background if background is not None else estimate_background(pixels)
    reached = flood_background(pixels, bg, tolerance + feather)

    rgba: list[list[tuple[int, int, int, int]]] = []
    removed = partial = kept = 0
    for y, row in enumerate(pixels):
        out_row = []
        for x, (r, g, b) in enumerate(row):
            if not reached[y][x]:
                alpha = 255
                kept += 1
            else:
                dist = colour_distance((r, g, b), bg)
                if feather == 0 or dist <= tolerance:
                    alpha = 0
                    removed += 1
                else:  # in the feather band: fade out towards the boundary
                    alpha = round(255 * (dist - tolerance) / feather)
                    alpha = max(0, min(255, alpha))
                    if alpha == 0:
                        removed += 1
                    elif alpha == 255:
                        kept += 1
                    else:
                        partial += 1
            out_row.append((r, g, b, alpha))
        rgba.append(out_row)

    total = removed + partial + kept
    stats = {
        "background_colour": bg,
        "width": len(pixels[0]),
        "height": len(pixels),
        "removed_pixels": removed,
        "partial_pixels": partial,
        "kept_pixels": kept,
        "removed_percent": round(100.0 * removed / total, 1),
    }
    return rgba, stats


# --------------------------------------------------------------------------
# Image IO - stdlib PPM in, stdlib PNG out, Pillow for everything else
# --------------------------------------------------------------------------

def read_ppm(path: str | Path) -> list[list[Pixel]]:
    data = Path(path).read_bytes()
    tokens: list[bytes] = []
    i = 0
    while len(tokens) < 4:  # magic, width, height, maxval (comments allowed)
        while i < len(data) and data[i : i + 1].isspace():
            i += 1
        if data[i : i + 1] == b"#":
            while i < len(data) and data[i : i + 1] not in b"\n\r":
                i += 1
            continue
        start = i
        while i < len(data) and not data[i : i + 1].isspace():
            i += 1
        tokens.append(data[start:i])
    magic = tokens[0].decode()
    width, height, maxval = int(tokens[1]), int(tokens[2]), int(tokens[3])
    if magic not in ("P3", "P6"):
        raise ValueError(f"unsupported PPM type {magic!r} (want P3 or P6)")
    if maxval != 255:
        raise ValueError("only maxval 255 PPM files are supported")
    i += 1  # single whitespace after maxval
    if magic == "P6":
        raw = data[i : i + width * height * 3]
        if len(raw) < width * height * 3:
            raise ValueError("truncated P6 pixel data")
        values = list(raw)
    else:
        values = [int(v) for v in data[i:].split()]
        if len(values) < width * height * 3:
            raise ValueError("truncated P3 pixel data")
    return [
        [tuple(values[(y * width + x) * 3 : (y * width + x) * 3 + 3])  # type: ignore[misc]
         for x in range(width)]
        for y in range(height)
    ]


def write_ppm(pixels: list[list[Pixel]], path: str | Path) -> None:
    height, width = len(pixels), len(pixels[0])
    raw = bytes(channel for row in pixels for px in row for channel in px)
    Path(path).write_bytes(f"P6\n{width} {height}\n255\n".encode() + raw)


def _png_chunk(tag: bytes, payload: bytes) -> bytes:
    return (struct.pack(">I", len(payload)) + tag + payload
            + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF))


def write_png_rgba(rgba: list[list[tuple[int, int, int, int]]], path: str | Path) -> None:
    height, width = len(rgba), len(rgba[0])
    scanlines = b"".join(
        b"\x00" + bytes(channel for px in row for channel in px) for row in rgba
    )
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)  # 8-bit RGBA
    png = (b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr)
           + _png_chunk(b"IDAT", zlib.compress(scanlines))
           + _png_chunk(b"IEND", b""))
    Path(path).write_bytes(png)


def read_image(path: str | Path) -> list[list[Pixel]]:
    path = Path(path)
    if path.suffix.lower() in (".ppm", ".pnm"):
        return read_ppm(path)
    try:
        from PIL import Image
    except ImportError:
        raise SystemExit(
            f"{path.suffix} input needs Pillow (pip install Pillow); "
            "PPM input works without it."
        ) from None
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        width, height = rgb.size
        data = list(rgb.getdata())
    return [data[y * width:(y + 1) * width] for y in range(height)]


# --------------------------------------------------------------------------
# Demo scene
# --------------------------------------------------------------------------

def make_demo_scene(size: int = 200) -> list[list[Pixel]]:
    """Noisy off-white backdrop, a red disc + blue bar subject.

    The disc has an off-white hole in its centre - the same colour as the
    backdrop. Chroma key would delete it; edge-connected flood fill keeps it.
    """
    backdrop = (238, 240, 242)
    pixels: list[list[Pixel]] = []
    for y in range(size):
        row = []
        for x in range(size):
            noise = ((x * 37 + y * 91) % 9) - 4  # deterministic +-4 noise
            colour = tuple(max(0, min(255, c + noise)) for c in backdrop)
            dx, dy = x - size // 2, y - size // 2
            if dx * dx + dy * dy <= (size // 3) ** 2:
                colour = (200, 40, 40)                       # red disc
            if dx * dx + dy * dy <= (size // 9) ** 2:
                colour = backdrop                           # backdrop-coloured hole
            if size - 30 <= y < size - 15 and 20 <= x < size - 20:
                colour = (30, 80, 200)                       # blue bar
            row.append(colour)  # type: ignore[arg-type]
        pixels.append(row)
    return pixels


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Remove a plain image background.")
    parser.add_argument("--demo", action="store_true",
                        help="generate a demo scene and remove its background")
    parser.add_argument("--input", help="input image (PPM always; JPG/PNG with Pillow)")
    parser.add_argument("--output", default="output.png", help="transparent PNG to write")
    parser.add_argument("--tolerance", type=float, default=40.0,
                        help="colour distance from the backdrop still counted as background")
    parser.add_argument("--feather", type=float, default=25.0,
                        help="width of the soft-alpha band at the edge (0 = hard edge)")
    parser.add_argument("--json", action="store_true", help="print stats as JSON")
    args = parser.parse_args(argv)

    if args.demo:
        pixels = make_demo_scene()
        write_ppm(pixels, "demo_input.ppm")
        print("Wrote demo_input.ppm (red disc + blue bar on an off-white backdrop,")
        print("with a backdrop-coloured hole in the disc that must survive).")
    elif args.input:
        pixels = read_image(args.input)
    else:
        parser.error("give --demo or --input IMAGE")

    rgba, stats = remove_background(pixels, args.tolerance, args.feather)
    write_png_rgba(rgba, args.output)

    if args.json:
        print(json.dumps(stats, indent=2))
    else:
        print(f"Background colour: rgb{stats['background_colour']}")
        print(f"Removed {stats['removed_pixels']} px ({stats['removed_percent']}%), "
              f"feathered {stats['partial_pixels']} px, kept {stats['kept_pixels']} px")
        print(f"Wrote {args.output} ({stats['width']}x{stats['height']}, transparent PNG)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
