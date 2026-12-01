#!/usr/bin/env python3
"""Pixelize the 1923 portrait of Kafka into the README / site hero.

Crop to the face, shrink to 72 px wide, quantize to 8 grey levels, and
shift a few rows across the eyes sideways in the accent colour: a clean
picture with a small planted fault, which is what the experiment is about.
"""

from __future__ import annotations

import random
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "assets" / "hero-source.jpg"
OUT = ROOT / "assets" / "hero.png"
SITE = ROOT / "docs" / "hero.png"

WIDTH, LEVELS, SCALE = 96, 8, 10
DARK, LIGHT = (14, 14, 16), (244, 241, 232)
ACCENT = (235, 104, 52)  # visual-vocabulary highlight orange


def main() -> None:
    im = Image.open(SRC).convert("L")
    w, h = im.size
    # A wide crop through the face (eyes sit about 36% down the photo).
    top, bottom = int(h * 0.16), int(h * 0.62)
    im = im.crop((0, top, w, bottom))
    im = ImageOps.autocontrast(im, cutoff=1)
    small_h = round(WIDTH * im.height / im.width)
    im = im.resize((WIDTH, small_h), Image.Resampling.LANCZOS)
    step = 255 / (LEVELS - 1)
    q = im.point(lambda v: int(round(v / step) * step))
    rgb = Image.new("RGB", q.size)
    px, qx = rgb.load(), q.load()
    for y in range(q.height):
        for x in range(q.width):
            t = qx[x, y] / 255
            px[x, y] = tuple(int(DARK[i] + t * (LIGHT[i] - DARK[i])) for i in range(3))
    rng = random.Random(1915)
    eye_row = int(q.height * 0.43)
    for y in range(eye_row - 2, eye_row + 3):
        if rng.random() < 0.6:
            shift = rng.choice([-3, -2, 2, 3])
            row = [px[x, y] for x in range(q.width)]
            for x in range(q.width):
                c = row[(x - shift) % q.width]
                if rng.random() < 0.25:
                    c = tuple(int(0.45 * c[i] + 0.55 * ACCENT[i]) for i in range(3))
                px[x, y] = c
    big = rgb.resize((rgb.width * SCALE, rgb.height * SCALE), Image.Resampling.NEAREST)
    for out in (OUT, SITE):
        out.parent.mkdir(parents=True, exist_ok=True)
        big.save(out, format="PNG", optimize=True)
    print(f"wrote {OUT.relative_to(ROOT)} and {SITE.relative_to(ROOT)} {big.size}")


if __name__ == "__main__":
    main()
