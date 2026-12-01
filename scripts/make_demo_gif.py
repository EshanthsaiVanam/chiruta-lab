"""Render docs/demo.gif from REAL terminal output of the demo.

Capture the two outputs first (any workspace folder):
    chiruta demo --workspace ws > demo_out.txt
    cd ws && chiruta holdout orb_demo --variant base --provider csv --csv data/DEMO_1min.csv 2> refused.txt
Then:
    python scripts/make_demo_gif.py demo_out.txt refused.txt --out docs/demo.gif

The text shown is copied verbatim from those files (only blank lines and the
long findings table are left out); nothing is typed by hand.
"""
from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

import matplotlib
from PIL import Image, ImageDraw, ImageFont

BG, FG, DIM = (13, 17, 23), (201, 209, 217), (139, 148, 158)
GREEN, RED, BLUE, YELLOW = (63, 185, 80), (248, 81, 73), (88, 166, 255), (210, 153, 34)
WIDTH, PAD, SIZE, LINE_H, WRAP = 1000, 22, 15, 21, 108
FONT = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSansMono.ttf"
FONT_BOLD = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSansMono-Bold.ttf"


def pick_lines(demo_text: str) -> list[str]:
    keep = []
    for line in demo_text.splitlines():
        s = line.rstrip()
        if not s.strip():
            continue
        if s.startswith("# Findings"):
            break
        keep.append(s)
    lines = demo_text.splitlines()
    for i, line in enumerate(lines):               # the verdict sentence from the report
        if line.startswith("Verdict:"):
            keep.append(line.rstrip())
            if i + 1 < len(lines) and lines[i + 1].strip():
                keep.append(lines[i + 1].rstrip())
            break
    return keep


RED_LINES: set[str] = set()
YELLOW_LINES: set[str] = set()


def colour(line: str) -> tuple:
    s = line.strip()
    if line in RED_LINES:
        return RED
    if line in YELLOW_LINES:
        return YELLOW
    if s.startswith("$"):
        return FG
    if s.startswith("PASS") or "refused as it should be" in s:
        return GREEN
    if s.startswith("REFUSED"):
        return RED
    if s.startswith("Verdict"):
        return YELLOW
    if s.startswith("["):
        return BLUE
    return DIM


def build(lines_a: list[str], refused: str, out: Path) -> None:
    cmd1 = "$ chiruta demo"
    cmd2 = "$ chiruta holdout orb_demo --variant base --provider csv --csv data/DEMO_1min.csv"
    refused_lines = textwrap.wrap(refused.strip(), WRAP)
    RED_LINES.update(refused_lines)
    for i, line in enumerate(lines_a):
        if line.startswith("Verdict:") and i + 1 < len(lines_a):
            YELLOW_LINES.add(lines_a[i + 1])
    body = [cmd1, *lines_a, "", cmd2, *refused_lines]
    height = PAD * 2 + 30 + LINE_H * len(body)
    font = ImageFont.truetype(str(FONT), SIZE)
    bold = ImageFont.truetype(str(FONT_BOLD), SIZE)

    def frame(shown: list[str], partial: str | None = None) -> Image.Image:
        im = Image.new("RGB", (WIDTH, height), BG)
        d = ImageDraw.Draw(im)
        for i, c in enumerate(((255, 95, 86), (255, 189, 46), (39, 201, 63))):
            d.ellipse((PAD + i * 20, 12, PAD + i * 20 + 12, 24), fill=c)
        d.text((WIDTH // 2 - 60, 9), "chiruta demo", font=font, fill=DIM)
        y = PAD + 22
        for line in shown + ([partial] if partial is not None else []):
            f = bold if line.startswith(("$", "PASS", "REFUSED", "Verdict")) or "PASS:" in line else font
            d.text((PAD, y), line, font=f, fill=colour(line))
            y += LINE_H
        return im

    frames, durations = [], []

    def add(im, ms):
        frames.append(im.quantize(colors=32, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
        durations.append(ms)

    def type_cmd(shown, cmd):
        for k in range(2, len(cmd) + 1, 4):
            add(frame(shown, cmd[:k]), 40)
        add(frame(shown, cmd), 500)

    shown: list[str] = []
    type_cmd(shown, cmd1)
    shown.append(cmd1)
    for line in lines_a:
        shown.append(line)
        hold = 1100 if colour(line) in (GREEN, YELLOW) else 420
        add(frame(shown), hold)
    shown.append("")
    type_cmd(shown, cmd2)
    shown.append(cmd2)
    shown.extend(refused_lines)
    add(frame(shown), 4500)

    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=durations,
                   loop=0, optimize=True, disposal=1)
    total = sum(durations) / 1000
    print(f"{out}: {len(frames)} frames, {total:.1f} s, {out.stat().st_size / 1e6:.2f} MB, "
          f"{WIDTH}x{height}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("demo_output")
    ap.add_argument("refused_output")
    ap.add_argument("--out", default="docs/demo.gif")
    a = ap.parse_args(argv)
    lines = pick_lines(Path(a.demo_output).read_text(encoding="utf-8"))
    refused = Path(a.refused_output).read_text(encoding="utf-8").strip()
    build(lines, refused, Path(a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
