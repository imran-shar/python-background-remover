# Image Background Remover — Day 29

Removes a plain image background and writes a **transparent PNG** — with
only the Python standard library. No installs, no API keys, no paid
services, no model download. Part of a daily AI & CS mini-projects series
(advanced section).

## The interesting part: connectivity, not just colour

The naive way to remove a background is chroma key: make every pixel that
matches the background colour transparent. That punches holes through the
subject wherever the subject contains the background colour — white eyes
on a white backdrop, a white shirt, a pale logo.

This project instead **flood-fills inward from the image edges**, crossing
only into background-coloured pixels. Only background that is actually
*connected to the edge* is removed, so a background-coloured region sealed
inside the subject survives. The demo proves it: a red disc with an
off-white hole (exactly the backdrop colour) keeps its hole while 59.8%
of the image — the real backdrop — becomes transparent.

## How it works

1. **Estimate the backdrop**: per-channel median of the border pixels
   (robust even if the subject touches part of the edge).
2. **Flood fill** (breadth-first) from every border pixel, entering only
   pixels within `--tolerance` colour distance of the backdrop.
3. **Feather the edge**: pixels in the `--feather` band beyond the
   tolerance get partial alpha instead of a hard jagged cut.
4. **Write a transparent PNG** with a small standard-library PNG encoder
   (zlib + struct, ~30 lines).

## Run it

```bash
python background_remover.py --demo                 # synthetic scene -> demo_output.png
python background_remover.py --input photo.ppm      # PPM works with no installs
python background_remover.py --input photo.jpg --output cutout.png   # needs Pillow
python background_remover.py --input logo.png --tolerance 60 --feather 10 --json
```

Demo result (200×200, noisy off-white backdrop, red disc + blue bar):
background `rgb(238, 240, 242)` detected automatically, **23,927 px
removed (59.8%)**, 16,073 px kept — including the backdrop-coloured hole
in the disc, verified at alpha 255 while the corners are alpha 0.

## Tuning

- `--tolerance` (default 40): raise it if backdrop shading/noise survives;
  lower it if the subject's pale edges get eaten.
- `--feather` (default 25): width of the soft-alpha band; `0` = hard edge,
  better for logos and pixel art.

## Tests

```bash
python -m unittest -v   # 27 tests
```

Covers colour distance, median backdrop estimation, flood-fill reach
(including the sealed-hole and gap-in-subject cases), feather alpha,
stats accounting, PPM P3/P6 reading, and PNG signature/IHDR/pixel-data
round-trip.

## Honest limits

This is classic computer-vision segmentation (colour + connectivity),
not a learned matting model. It works well on product shots, logos,
scans and screenshots with a plain backdrop. Busy photographic
backgrounds — hair against a street scene — need a real model such as
[rembg](https://github.com/danielgatis/rembg) (U2Net); swapping the
flood-fill mask for a model mask is the natural next step, and everything
downstream (feathering, PNG output) stays the same.

## What you learn

Flood fill / BFS on a pixel grid, colour distance, robust statistics
(median vs mean), alpha matting basics, and writing a real PNG encoder
from scratch.
