"""Standard 16-color ARC-AGI-3-style palette and crisp 64x64 grid drawing helpers."""
from __future__ import annotations

GRID_SIZE = 64

# 16 high-contrast colors (indices 0..15)
PALETTE = [
    "#0f1116",  # 0  void / bg dark
    "#20252f",  # 1  panel / wall dark
    "#475161",  # 2  slate / neutral wall
    "#8e9ab0",  # 3  silver / rail
    "#dce2ec",  # 4  light floor / neutral tile
    "#f8fafc",  # 5  white / active highlight
    "#ef4444",  # 6  red
    "#f97316",  # 7  orange
    "#facc15",  # 8  yellow / gold
    "#22c55e",  # 9  green
    "#14b8a6",  # 10 teal
    "#3b82f6",  # 11 blue
    "#6366f1",  # 12 indigo
    "#a855f7",  # 13 purple
    "#ec4899",  # 14 pink / magenta
    "#7c2d12",  # 15 dark rust / water-deep
]

# Action IDs aligned with ARC-AGI-3 convention
ACT_UP = 1
ACT_DOWN = 2
ACT_LEFT = 3
ACT_RIGHT = 4
ACT_USE = 5
ACT_CLICK = 6
ACT_UNDO = 7

# 3x3 glyph patterns for cipher dials (16 distinct crisp glyphs)
GLYPHS_3X3 = [
    ((1, 0, 1), (0, 1, 0), (1, 0, 1)),  # X
    ((0, 1, 0), (1, 1, 1), (0, 1, 0)),  # +
    ((1, 1, 1), (1, 0, 1), (1, 1, 1)),  # O
    ((1, 0, 0), (1, 1, 0), (1, 1, 1)),  # tri
    ((1, 1, 1), (0, 1, 0), (0, 1, 0)),  # T
    ((1, 0, 1), (1, 1, 1), (1, 0, 1)),  # H
    ((1, 1, 0), (0, 1, 0), (0, 1, 1)),  # Z
    ((0, 1, 1), (0, 1, 0), (1, 1, 0)),  # S
    ((1, 1, 1), (1, 0, 0), (1, 0, 0)),  # F
    ((0, 0, 1), (1, 1, 1), (1, 0, 0)),  # bolt
    ((1, 0, 0), (1, 0, 0), (1, 1, 1)),  # L
    ((1, 1, 1), (0, 0, 1), (1, 1, 1)),  # bracket
]


def new_grid(bg: int = 0) -> list[list[int]]:
    return [[bg] * GRID_SIZE for _ in range(GRID_SIZE)]


def fill_rect(g: list[list[int]], r0: int, c0: int, h: int, w: int, color: int) -> None:
    r_end = min(GRID_SIZE, r0 + h)
    c_end = min(GRID_SIZE, c0 + w)
    for r in range(max(0, r0), r_end):
        row = g[r]
        for c in range(max(0, c0), c_end):
            row[c] = color


def stroke_rect(g: list[list[int]], r0: int, c0: int, h: int, w: int, color: int) -> None:
    if h <= 0 or w <= 0:
        return
    fill_rect(g, r0, c0, 1, w, color)
    fill_rect(g, r0 + h - 1, c0, 1, w, color)
    fill_rect(g, r0, c0, h, 1, color)
    fill_rect(g, r0, c0 + w - 1, h, 1, color)


def set_px(g: list[list[int]], r: int, c: int, color: int) -> None:
    if 0 <= r < GRID_SIZE and 0 <= c < GRID_SIZE:
        g[r][c] = color


def draw_line(g: list[list[int]], r0: int, c0: int, r1: int, c1: int, color: int) -> None:
    dr = abs(r1 - r0)
    dc = abs(c1 - c0)
    sr = 1 if r1 >= r0 else -1
    sc = 1 if c1 >= c0 else -1
    err = dc - dr
    r, c = r0, c0
    while True:
        set_px(g, r, c, color)
        if r == r1 and c == c1:
            break
        e2 = 2 * err
        if e2 > -dr:
            err -= dr
            c += sc
        if e2 < dc:
            err += dc
            r += sr


def draw_glyph(g: list[list[int]], r0: int, c0: int, glyph_id: int, color: int, scale: int = 1) -> None:
    pat = GLYPHS_3X3[glyph_id % len(GLYPHS_3X3)]
    for dr in range(3):
        for dc in range(3):
            if pat[dr][dc]:
                fill_rect(g, r0 + dr * scale, c0 + dc * scale, scale, scale, color)


def draw_progress_bar(g: list[list[int]], level_idx: int, total_levels: int, actions: int, budget: int) -> None:
    """Minimal, wordless top HUD: level pips on left, action meter on right."""
    fill_rect(g, 0, 0, 5, GRID_SIZE, 1)
    for i in range(total_levels):
        col = 9 if i < level_idx else (8 if i == level_idx else 2)
        fill_rect(g, 1, 2 + i * 4, 3, 3, col)
    # Action budget meter (right side, 28px wide)
    bar_c0, bar_w = 34, 28
    fill_rect(g, 1, bar_c0, 3, bar_w, 0)
    frac = min(1.0, actions / max(1, budget))
    used = int(round(frac * bar_w))
    rem_col = 9 if frac < 0.7 else (8 if frac < 1.0 else 6)
    if bar_w - used > 0:
        fill_rect(g, 1, bar_c0, 3, bar_w - used, rem_col)
    if used > 0:
        fill_rect(g, 1, bar_c0 + (bar_w - used), 3, used, 2)
