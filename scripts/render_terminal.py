"""Render a captured terminal transcript as an SVG for the README.

    python scripts/render_terminal.py docs/assets/demo.txt docs/assets/demo.svg --title "my-tool"

The transcript is real command output saved to a text file. Lines that start
with "$ " are shown as typed commands. Nothing here invents output.
"""

from __future__ import annotations

import argparse
import html
import re
from pathlib import Path

FONT = "ui-monospace, SFMono-Regular, 'SF Mono', Menlo, Consolas, 'Liberation Mono', monospace"
SIZE = 13
CHAR = 8.3  # a little more than one monospace character at 13px, so no font clips the right edge
LINE = 19
PAD_X = 22
PAD_TOP = 54
PAD_BOTTOM = 22

BG = "#0d1117"
BAR = "#161b22"
EDGE = "#30363d"
TEXT = "#c9d1d9"
DIM = "#6e7681"
COMMAND = "#e6edf3"
PROMPT = "#58a6ff"
GOOD = "#3fb950"
BAD = "#f85149"
WARN = "#d29922"
KEEP = 'xml:space="preserve" style="white-space:pre"'  # keep column alignment

GOOD_WORDS = re.compile(r"^(AGILE|MATCH)\b|\bfaster with ports on|Program output: identical")
BAD_WORDS = re.compile(r"^(NOT AGILE|MISMATCH)\b|SLOWER")


def color_for(line: str) -> tuple:
    stripped = line.strip()
    if line.startswith("$ "):
        return COMMAND, True
    if GOOD_WORDS.search(stripped):
        return GOOD, True
    if BAD_WORDS.search(stripped):
        return BAD, True
    if stripped and set(stripped) <= set("- "):
        return DIM, False
    if stripped.startswith("- ") or stripped.startswith("Hard-wired"):
        return WARN, False
    if stripped.startswith("#"):
        return DIM, False
    return TEXT, False


def render(lines: list, title: str) -> str:
    width = int(max([len(line) for line in lines] + [40]) * CHAR + 2 * PAD_X)
    height = PAD_TOP + len(lines) * LINE + PAD_BOTTOM
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(title)} terminal output">',
        f'<rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="10" fill="{BG}" stroke="{EDGE}"/>',
        f'<path d="M0.5 10.5a10 10 0 0 1 10-10h{width - 21}a10 10 0 0 1 10 10v25.5H0.5z" fill="{BAR}"/>',
        f'<line x1="0.5" y1="36" x2="{width - 0.5}" y2="36" stroke="{EDGE}"/>',
        '<circle cx="20" cy="18" r="6" fill="#ff5f57"/><circle cx="40" cy="18" r="6" fill="#febc2e"/><circle cx="60" cy="18" r="6" fill="#28c840"/>',
        f'<text x="{width / 2}" y="23" text-anchor="middle" font-family="{FONT}" font-size="12" fill="{DIM}">{html.escape(title)}</text>',
        f'<g font-family="{FONT}" font-size="{SIZE}">',
    ]
    for index, line in enumerate(lines):
        y = PAD_TOP + index * LINE
        color, bold = color_for(line)
        weight = ' font-weight="600"' if bold else ""
        if line.startswith("$ "):
            out.append(f'<text x="{PAD_X}" y="{y}" {KEEP}><tspan fill="{PROMPT}" font-weight="600">$ </tspan><tspan fill="{color}"{weight}>{html.escape(line[2:])}</tspan></text>')
        elif line:
            out.append(f'<text x="{PAD_X}" y="{y}" {KEEP} fill="{color}"{weight}>{html.escape(line)}</text>')
    out.append("</g></svg>")
    return "\n".join(out) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("transcript")
    parser.add_argument("output")
    parser.add_argument("--title", default="terminal")
    args = parser.parse_args()
    lines = Path(args.transcript).read_text().rstrip("\n").split("\n")
    Path(args.output).write_text(render([line.rstrip() for line in lines], args.title))


if __name__ == "__main__":
    main()
