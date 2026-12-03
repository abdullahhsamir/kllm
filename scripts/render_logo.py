"""Draw the terminal logo (kagllm.ui.LOGO, Aurora colors) as a vector SVG banner for the README.

Run: uv run python scripts/render_logo.py   ->  docs/logo.svg
Blocks become rectangles and the box-drawing shadow edges become double lines, so it renders the same
everywhere, with no font needed.
"""
from pathlib import Path

from kagllm.ui import LOGO, LOGO_COLORS

CELL_W, CELL_H = 14, 26  # one terminal character
GAP, STROKE = 5, 2  # double-line spacing and thickness for the shadow edges
PAD_X, PAD_TOP = 60, 48
WIDTH = 860


def shadow_paths(ch: str, x0: float, y0: float) -> list[str]:
    """Polylines for the double-line box characters, in cell coordinates."""
    x1, y1 = x0 + CELL_W, y0 + CELL_H
    cx, cy = x0 + CELL_W / 2, y0 + CELL_H / 2
    lo, hi = -GAP / 2, GAP / 2
    if ch == "═":
        return [f"M{x0},{cy + lo} H{x1}", f"M{x0},{cy + hi} H{x1}"]
    if ch == "║":
        return [f"M{cx + lo},{y0} V{y1}", f"M{cx + hi},{y0} V{y1}"]
    if ch == "╗":  # left and down
        return [f"M{x0},{cy + lo} H{cx + hi} V{y1}", f"M{x0},{cy + hi} H{cx + lo} V{y1}"]
    if ch == "╔":  # right and down
        return [f"M{x1},{cy + lo} H{cx + lo} V{y1}", f"M{x1},{cy + hi} H{cx + hi} V{y1}"]
    if ch == "╚":  # up and right
        return [f"M{cx + lo},{y0} V{cy + hi} H{x1}", f"M{cx + hi},{y0} V{cy + lo} H{x1}"]
    if ch == "╝":  # up and left
        return [f"M{cx + hi},{y0} V{cy + hi} H{x0}", f"M{cx + lo},{y0} V{cy + lo} H{x0}"]
    return []


def render() -> str:
    logo_w = max(len(line) for line in LOGO) * CELL_W
    left = (WIDTH - logo_w) / 2
    logo_h = len(LOGO) * CELL_H
    tagline_y = PAD_TOP + logo_h + 46
    height = tagline_y + 40

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" viewBox="0 0 {WIDTH} {height}" '
        'role="img" aria-label="kagllm">',
        "<defs>",
        '<linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">'
        '<stop offset="0" stop-color="#0B1220"/><stop offset="1" stop-color="#0D1B2A"/></linearGradient>',
        "</defs>",
        f'<rect width="{WIDTH}" height="{height}" rx="18" fill="url(#bg)"/>',
    ]
    for row, (line, color) in enumerate(zip(LOGO, LOGO_COLORS)):
        y0 = PAD_TOP + row * CELL_H
        blocks, edges = [], []
        for col, ch in enumerate(line):
            x0 = left + col * CELL_W
            if ch == "█":
                blocks.append(f'<rect x="{x0}" y="{y0}" width="{CELL_W + 0.5}" height="{CELL_H + 0.5}"/>')
            else:
                edges += shadow_paths(ch, x0, y0)
        parts.append(f'<g fill="{color}">{"".join(blocks)}</g>')
        if edges:
            parts.append(
                f'<path d="{" ".join(edges)}" fill="none" stroke="{color}" stroke-width="{STROKE}" '
                'stroke-opacity="0.55" stroke-linecap="square"/>'
            )
    parts.append(
        f'<text x="{WIDTH / 2}" y="{tagline_y}" text-anchor="middle" fill="#9FB3C8" '
        "font-family=\"-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif\" font-size=\"20\">"
        "Your own LLM API on Kaggle's free GPUs</text>"
    )
    parts.append("</svg>")
    return "\n".join(parts)


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "docs" / "logo.svg"
    out.write_text(render(), encoding="utf-8")
    print("wrote", out)
