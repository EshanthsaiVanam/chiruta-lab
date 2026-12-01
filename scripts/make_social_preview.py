"""Render the GitHub social preview (1280x640) in a dark and a light variant.

    python scripts/make_social_preview.py --out-dir docs
writes docs/social-preview.png (dark, the one to upload) and
docs/social-preview-light.png.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
from PIL import Image, ImageDraw, ImageFont

W, H = 1280, 640
TTF = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
TITLE = "Chiruta"
TAGLINE = "An honest quant research workflow for Claude Code"
FEATURES = ["pre-registration", "hash-pinned engine", "bias battery",
            "planted-fault guards", "deflated Sharpe", "kill bands"]
FOOTER = "Not a strategy. No performance claims."
URL = "github.com/EshanthsaiVanam/chiruta-lab"

THEMES = {
    "dark": dict(bg=(13, 17, 23), fg=(240, 246, 252), sub=(139, 148, 158),
                 accent=(88, 166, 255), chip_bg=(22, 27, 34), chip_fg=(201, 209, 217),
                 chip_line=(48, 54, 61)),
    "light": dict(bg=(255, 255, 255), fg=(31, 35, 40), sub=(89, 99, 110),
                  accent=(9, 105, 218), chip_bg=(246, 248, 250), chip_fg=(31, 35, 40),
                  chip_line=(208, 215, 222)),
}


def font(name: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(TTF / name), size)


def render(theme: dict, out: Path) -> None:
    im = Image.new("RGB", (W, H), theme["bg"])
    d = ImageDraw.Draw(im)
    x0 = 96
    d.rectangle((0, 0, 14, H), fill=theme["accent"])                 # accent bar
    d.text((x0, 120), TITLE, font=font("DejaVuSans-Bold.ttf", 112), fill=theme["fg"])
    d.text((x0 + 4, 268), TAGLINE, font=font("DejaVuSans.ttf", 40), fill=theme["sub"])
    # feature chips, wrapped onto rows
    f = font("DejaVuSansMono.ttf", 26)
    x, y = x0, 370
    for word in FEATURES:
        w = d.textlength(word, font=f) + 36
        if x + w > W - 96:
            x, y = x0, y + 64
        d.rounded_rectangle((x, y, x + w, y + 46), radius=10, fill=theme["chip_bg"],
                            outline=theme["chip_line"], width=2)
        d.text((x + 18, y + 8), word, font=f, fill=theme["chip_fg"])
        x += w + 16
    small = font("DejaVuSans.ttf", 24)
    d.text((x0, H - 78), FOOTER, font=small, fill=theme["sub"])
    url_w = d.textlength(URL, font=small)
    d.text((W - 96 - url_w, H - 78), URL, font=small, fill=theme["accent"])
    out.parent.mkdir(parents=True, exist_ok=True)
    im.save(out, optimize=True)
    print(f"{out}: {im.size[0]}x{im.size[1]}, {out.stat().st_size / 1e3:.0f} KB")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default="docs")
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    render(THEMES["dark"], out / "social-preview.png")
    render(THEMES["light"], out / "social-preview-light.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
