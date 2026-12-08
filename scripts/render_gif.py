"""Render a captured terminal transcript as an animated GIF for the README.

    python scripts/render_gif.py docs/assets/demo.txt docs/assets/demo.gif --title "my-tool"

Needs Pillow and a monospace font (Menlo on macOS, DejaVu Sans Mono elsewhere).
The transcript is real command output saved to a text file. The first frame is
the finished screen, so places that show a still image show the result.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONTS = ["/System/Library/Fonts/Menlo.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", "C:/Windows/Fonts/consola.ttf"]
SCALE = 2
SIZE = 13 * SCALE
LINE = 19 * SCALE
PAD_X = 22 * SCALE
PAD_TOP = 40 * SCALE
PAD_BOTTOM = 18 * SCALE
BAR = 36 * SCALE

BG, BAR_BG, EDGE = "#0d1117", "#161b22", "#30363d"
TEXT, DIM, COMMAND, PROMPT, GOOD, BAD, WARN = "#c9d1d9", "#6e7681", "#e6edf3", "#58a6ff", "#3fb950", "#f85149", "#d29922"
GOOD_WORDS = re.compile(r"^(AGILE|MATCH)\b|\bfaster with ports on|Program output: identical")
BAD_WORDS = re.compile(r"^(NOT AGILE|MISMATCH)\b|SLOWER")


def color_for(line: str) -> str:
    stripped = line.strip()
    if GOOD_WORDS.search(stripped):
        return GOOD
    if BAD_WORDS.search(stripped):
        return BAD
    if stripped and set(stripped) <= set("- "):
        return DIM
    if stripped.startswith("- ") or stripped.startswith("Hard-wired"):
        return WARN
    if stripped.startswith("#"):
        return DIM
    return TEXT


def load_font(size: int):
    for path in FONTS:
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    raise SystemExit("no monospace font found; edit FONTS in this script")


def draw(lines: list, shown: list, title: str, font, small, width: int, height: int, cursor=None) -> Image.Image:
    """`shown[i]` is how much of line i is visible: None for hidden, an int for that many characters."""
    image = Image.new("RGB", (width, height), BG)
    pen = ImageDraw.Draw(image)
    pen.rectangle([0, 0, width, BAR], fill=BAR_BG)
    pen.line([0, BAR, width, BAR], fill=EDGE)
    for index, dot in enumerate(("#ff5f57", "#febc2e", "#28c840")):
        cx = (20 + 20 * index) * SCALE
        pen.ellipse([cx - 6 * SCALE, BAR // 2 - 6 * SCALE, cx + 6 * SCALE, BAR // 2 + 6 * SCALE], fill=dot)
    pen.text((width // 2, BAR // 2), title, font=small, fill=DIM, anchor="mm")
    for index, line in enumerate(lines):
        count = shown[index]
        if count is None:
            continue
        y = BAR + PAD_TOP - BAR + index * LINE
        if line.startswith("$ "):
            pen.text((PAD_X, y), "$ ", font=font, fill=PROMPT)
            typed = line[2 : 2 + count]
            offset = pen.textlength("$ ", font=font)
            pen.text((PAD_X + offset, y), typed, font=font, fill=COMMAND)
            if cursor == index:
                x = PAD_X + offset + pen.textlength(typed, font=font)
                pen.rectangle([x + 2, y + 2, x + SIZE * 0.55, y + SIZE], fill=COMMAND)
        else:
            pen.text((PAD_X, y), line, font=font, fill=color_for(line))
    return image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("transcript")
    parser.add_argument("output")
    parser.add_argument("--title", default="terminal")
    parser.add_argument("--max-lines", type=int, default=0, help="only use the first N lines of the transcript")
    args = parser.parse_args()
    lines = [line.rstrip() for line in Path(args.transcript).read_text().rstrip("\n").split("\n")]
    if args.max_lines:
        lines = lines[: args.max_lines]
    font, small = load_font(SIZE), load_font(12 * SCALE)
    probe = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    width = int(max(probe.textlength(line, font=font) for line in lines + ["x" * 40]) + 2 * PAD_X)
    height = BAR + (PAD_TOP - BAR) + len(lines) * LINE + PAD_BOTTOM

    full = [len(line) for line in lines]
    frames, durations = [draw(lines, full, args.title, font, small, width, height)], [2500]
    shown: list = [None] * len(lines)
    frames.append(draw(lines, shown, args.title, font, small, width, height))
    durations.append(500)
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith("$ "):
            body = len(line) - 2
            for typed in range(0, body + 1, max(1, body // 7)):
                shown[index] = typed
                frames.append(draw(lines, shown, args.title, font, small, width, height, cursor=index))
                durations.append(90)
            shown[index] = body
            frames.append(draw(lines, shown, args.title, font, small, width, height, cursor=index))
            durations.append(600)
            index += 1
            continue
        # reveal output in small bursts, the way a tool prints it
        burst = 0
        while index < len(lines) and not lines[index].startswith("$ ") and burst < 4:
            shown[index] = len(lines[index])
            index += 1
            burst += 1
        frames.append(draw(lines, shown, args.title, font, small, width, height))
        durations.append(160)
    durations[-1] = 6000

    # A fixed palette built from the theme: every color, blended toward the background in steps
    # for smooth text edges. Letting the encoder pick colors drops the small ones (dots, prompt).
    def blend(color: str, weight: float) -> tuple:
        fore = tuple(int(color[i : i + 2], 16) for i in (1, 3, 5))
        back = tuple(int(BG[i : i + 2], 16) for i in (1, 3, 5))
        return tuple(round(b + (f - b) * weight) for f, b in zip(fore, back))

    swatches = [blend(BG, 1), blend(BAR_BG, 1), blend(EDGE, 1)]
    for color in (TEXT, DIM, COMMAND, PROMPT, GOOD, BAD, WARN, "#ff5f57", "#febc2e", "#28c840"):
        swatches += [blend(color, step / 8) for step in range(1, 9)]
    flat = [channel for swatch in swatches for channel in swatch]
    palette = Image.new("P", (1, 1))
    palette.putpalette(flat + flat[:3] * (256 - len(swatches)))
    converted = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    converted[0].save(args.output, save_all=True, append_images=converted[1:], duration=durations, loop=0, optimize=True, disposal=1)
    print(f"{args.output}: {len(frames)} frames, {width}x{height}, {Path(args.output).stat().st_size // 1024} kB")


if __name__ == "__main__":
    main()
