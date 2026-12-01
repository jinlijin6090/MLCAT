"""Generate the mlcat app icon (icon.ico + icon.png) into mlcat/app/assets/.

Motif: a copper surface slab (two atomic layers) with a small three-atom cluster
on top, on a blue→navy rounded badge. Drawn at 4x and downsampled for clean
anti-aliasing. Re-run after tweaking (needs Pillow: ``pip install pillow``).
"""
from __future__ import annotations
import os
from PIL import Image, ImageDraw


def _lerp(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def _sphere(d, cx, cy, r, color, hi=(255, 255, 255)):
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color + (255,),
              outline=(0, 0, 0, 90), width=max(2, r // 14))
    # soft top-left highlight
    hr = int(r * 0.42)
    hx, hy = cx - int(r * 0.34), cy - int(r * 0.36)
    d.ellipse([hx - hr, hy - hr, hx + hr, hy + hr], fill=hi + (120,))


def build(size=256):
    S = size * 4
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))

    # vertical gradient (accent blue -> deep navy)
    top, bot = (0x3b, 0x82, 0xf6), (0x15, 0x1c, 0x2e)
    grad = Image.new("RGBA", (S, S))
    gp = grad.load()
    for y in range(S):
        c = _lerp(top, bot, y / S) + (255,)
        for x in range(S):
            gp[x, y] = c
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, S - 1, S - 1], radius=int(S * 0.22), fill=255)
    img.paste(grad, (0, 0), mask)

    d = ImageDraw.Draw(img)
    # surface slab: two rows of copper atoms near the bottom
    r = int(S * 0.072)
    metal = (0xCB, 0x83, 0x36)
    metal_dim = (0x9c, 0x63, 0x28)
    for yy, mcol, off in ((0.90, metal_dim, 0.085), (0.79, metal, 0.0)):
        y = int(S * yy)
        for i in range(5):
            x = int(S * (0.17 + 0.165 * i + off))
            _sphere(d, x, y, r, mcol)

    # small 3-atom cluster (3 atoms + 2 bonds) sitting on the slab
    A = (int(S * 0.40), int(S * 0.47))
    B = (int(S * 0.55), int(S * 0.355))
    C = (int(S * 0.63), int(S * 0.52))
    bw = int(S * 0.032)
    for p, q in ((A, B), (B, C)):
        d.line([p, q], fill=(235, 240, 250, 240), width=bw)
    rr = int(S * 0.058)
    for (x, y), col in zip((A, B, C), ((0xff, 0xff, 0xff), (0xe5, 0x48, 0x4d), (0xb8, 0xc0, 0xd0))):
        _sphere(d, x, y, rr, col)

    return img.resize((size, size), Image.LANCZOS)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    assets = os.path.normpath(os.path.join(here, "..", "app", "assets"))
    os.makedirs(assets, exist_ok=True)
    base = build(256)
    png = os.path.join(assets, "icon.png")
    ico = os.path.join(assets, "icon.ico")
    base.save(png)
    base.save(ico, sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print("wrote", png)
    print("wrote", ico)


if __name__ == "__main__":
    main()
