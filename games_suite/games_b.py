"""Original games g06..g10 — 64x64, 16-color, 6 escalating parametric levels each."""
from __future__ import annotations

from collections import deque
import random

from .base import BaseGame
from .palette import (
    ACT_CLICK,
    ACT_DOWN,
    ACT_LEFT,
    ACT_RIGHT,
    ACT_UNDO,
    ACT_UP,
    ACT_USE,
    draw_glyph,
    draw_line,
    fill_rect,
    new_grid,
    set_px,
    stroke_rect,
)

DIRS = {ACT_UP: (-1, 0), ACT_DOWN: (1, 0), ACT_LEFT: (0, -1), ACT_RIGHT: (0, 1)}


def _cell_layout(rows: int, cols: int, top: int = 8, max_h: int = 52, max_w: int = 58):
    cs = min(max_h // rows, max_w // cols)
    h = cs * rows
    w = cs * cols
    r0 = top + (max_h - h) // 2
    c0 = (64 - w) // 2
    return r0, c0, cs


# ===========================================================================
# g06: parity_dial — intersecting permutation tracks; click endpoint dials
# ===========================================================================

class ParityDial(BaseGame):
    game_id = "g06"
    title = "Parity Dial"
    available_actions = (ACT_CLICK,)
    tags = ("click", "permutation", "shared-tracks")

    def _rotate(self, state: tuple[int, ...], track: tuple[int, ...]) -> tuple[int, ...]:
        s = list(state)
        last = s[track[-1]]
        for i in range(len(track) - 1, 0, -1):
            s[track[i]] = s[track[i - 1]]
        s[track[0]] = last
        return tuple(s)

    def _build_level(self, idx: int, seed: int):
        rng = random.Random(seed * 83 + idx * 37 + 17)
        # Layout: 2 or 3 intersecting tracks over shared nodes
        if idx < 2:
            # 2 tracks sharing 1 node (7 nodes total)
            nodes = [(1, 0), (1, 1), (1, 2), (1, 3), (0, 1), (2, 1), (3, 1)]
            tracks = ((0, 1, 2, 3), (4, 1, 5, 6))
            dials = ((1, 4), (4, 1))
        elif idx < 4:
            # 2 loops sharing 2 nodes (8 nodes)
            nodes = [(0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (1, 3), (2, 1), (2, 2)]
            tracks = ((0, 1, 4, 3), (2, 3, 4, 5))
            dials = ((0, 0), (2, 3))
        else:
            # 3 intersecting tracks (9 nodes in 3x3)
            nodes = [(r, c) for r in range(3) for c in range(3)]
            tracks = ((0, 1, 2), (3, 4, 5), (1, 4, 7))
            dials = ((0, 3), (1, 3), (3, 1))

        # Place 2-3 distinct colored key tokens; apply random rotations to define target
        n = len(nodes)
        n_keys = 1 if idx == 0 else (2 if idx < 4 else 3)
        palette_keys = (8, 11, 14)  # yellow, blue, pink
        start = [0] * n
        for ki, pos in enumerate(rng.sample(range(n), n_keys)):
            start[pos] = palette_keys[ki]
        start_t = tuple(start)

        # Generate guaranteed solvable target by scrambling with random track rotations
        scrambles = 2 + idx
        target = start_t
        for _ in range(scrambles):
            target = self._rotate(target, rng.choice(tracks))
        if target == start_t:
            for tr in tracks:
                cand = self._rotate(target, tr)
                if cand != start_t:
                    target = cand
                    break

        ld = {"nodes": tuple(nodes), "tracks": tracks, "dials": dials, "target": target}
        dyn = {"state": start_t}
        sol = self._bfs(ld, dyn)
        budget = max(len(sol) + 3, int(round(len(sol) * 2.0))) if sol else 30
        return ld, dyn, budget

    def _dial_centers(self, ld: dict):
        # Compute cell centers from bounding box of nodes + dials
        all_pts = list(ld["nodes"]) + list(ld["dials"])
        max_r = max(r for r, _ in all_pts) + 1
        max_c = max(c for _, c in all_pts) + 1
        r0, c0, cs = _cell_layout(max_r, max_c, top=10, max_h=48, max_w=54)
        return r0, c0, cs

    def _apply(self, action: int, x: int | None = None, y: int | None = None) -> bool:
        if action != ACT_CLICK or x is None or y is None:
            return False
        ld = self.level_data
        r0, c0, cs = self._dial_centers(ld)
        for ti, (dr, dc) in enumerate(ld["dials"]):
            dy, dx = r0 + dr * cs, c0 + dc * cs
            if dx - 1 <= x <= dx + cs and dy - 1 <= y <= dy + cs:
                self.dyn["state"] = self._rotate(self.dyn["state"], ld["tracks"][ti])
                return True
        return False

    def _is_cleared(self) -> bool:
        return self.dyn["state"] == self.level_data["target"]

    def _bfs(self, ld: dict, start_dyn: dict):
        start = start_dyn["state"]
        r0, c0, cs = self._dial_centers(ld)
        q = deque([(start, [])])
        seen = {start}
        while q and len(seen) < 15000:
            st, path = q.popleft()
            if st == ld["target"]:
                return path
            for ti, tr in enumerate(ld["tracks"]):
                nxt = self._rotate(st, tr)
                if nxt not in seen:
                    seen.add(nxt)
                    dr, dc = ld["dials"][ti]
                    q.append((nxt, path + [(ACT_CLICK, c0 + dc * cs + cs // 2, r0 + dr * cs + cs // 2)]))
        return None

    def solve_level(self, idx: int, seed: int):
        ld, dyn, _ = self._build_level(idx, seed)
        return self._bfs(ld, dyn) or []

    def _render_board(self) -> list[list[int]]:
        g = new_grid(0)
        ld = self.level_data
        r0, c0, cs = self._dial_centers(ld)
        track_cols = (6, 9, 12)
        # Draw rail connections
        for ti, tr in enumerate(ld["tracks"]):
            col = track_cols[ti % len(track_cols)]
            for a, b in zip(tr, tr[1:]):
                ra, ca = ld["nodes"][a]
                rb, cb = ld["nodes"][b]
                draw_line(g, r0 + ra * cs + cs // 2, c0 + ca * cs + cs // 2,
                          r0 + rb * cs + cs // 2, c0 + cb * cs + cs // 2, col)
        # Nodes + target outer ring + current token inner fill
        for i, (nr, nc) in enumerate(ld["nodes"]):
            y, x = r0 + nr * cs + 1, c0 + nc * cs + 1
            fill_rect(g, y, x, cs - 2, cs - 2, 1)
            tgt = ld["target"][i]
            if tgt:
                stroke_rect(g, y, x, cs - 2, cs - 2, tgt)
            cur = self.dyn["state"][i]
            if cur:
                fill_rect(g, y + 2, x + 2, max(2, cs - 6), max(2, cs - 6), cur)
        # Clickable endpoint dials
        for ti, (dr, dc) in enumerate(ld["dials"]):
            y, x = r0 + dr * cs + 1, c0 + dc * cs + 1
            col = track_cols[ti % len(track_cols)]
            fill_rect(g, y, x, cs - 2, cs - 2, col)
            fill_rect(g, y + 2, x + 2, max(2, cs - 6), max(2, cs - 6), 5)
        return g


# ===========================================================================
# g07: cipher_lock — coupled cyclic symbol dials (tests persist_recover!)
# ===========================================================================

class CipherLock(BaseGame):
    game_id = "g07"
    title = "Cipher Lock"
    available_actions = (ACT_UP, ACT_DOWN, ACT_LEFT, ACT_RIGHT)
    tags = ("cyclic-state", "memory", "coupled-controls")

    def _build_level(self, idx: int, seed: int):
        rng = random.Random(seed * 71 + idx * 43 + 19)
        n_dials = 3 if idx < 3 else 4
        cycle_len = 3 if idx < 2 else (4 if idx < 5 else 5)
        # Each dial owns a distinct permutation of glyph IDs
        dials = [rng.sample(range(len(GLYPHS := list(range(12)))), cycle_len) for _ in range(n_dials)]
        # Coupling matrix: L1-2 uncoupled, L3+ shifting dial i also shifts dial (i+1) mod n
        couplings: list[tuple[int, ...]] = []
        for i in range(n_dials):
            if idx < 2:
                couplings.append((i,))
            elif idx < 4:
                couplings.append((i, (i + 1) % n_dials) if i == 0 else (i,))
            else:
                couplings.append((i, (i + 1) % n_dials))
        start_pos = tuple(0 for _ in range(n_dials))
        # Generate guaranteed reachable target via random valid shifts
        pos = list(start_pos)
        for _ in range(3 + idx * 2):
            di = rng.randrange(n_dials)
            step = rng.choice((1, -1))
            for k in couplings[di]:
                pos[k] = (pos[k] + step) % cycle_len
        if tuple(pos) == start_pos:
            for k in couplings[0]:
                pos[k] = (pos[k] + 1) % cycle_len
        target_pos = tuple(pos)
        ld = {"n_dials": n_dials, "cycle_len": cycle_len, "dials": dials,
              "couplings": couplings, "target_pos": target_pos}
        dyn = {"cursor": 0, "pos": start_pos}
        sol = self._bfs(ld, dyn)
        budget = max(len(sol) + 4, int(round(len(sol) * 1.9))) if sol else 40
        return ld, dyn, budget

    def _apply(self, action: int, x: int | None = None, y: int | None = None) -> bool:
        ld = self.level_data
        cur = self.dyn["cursor"]
        if action == ACT_LEFT:
            self.dyn["cursor"] = (cur - 1) % ld["n_dials"]
            return True
        if action == ACT_RIGHT:
            self.dyn["cursor"] = (cur + 1) % ld["n_dials"]
            return True
        if action in (ACT_UP, ACT_DOWN):
            delta = 1 if action == ACT_UP else -1
            pos = list(self.dyn["pos"])
            for k in ld["couplings"][cur]:
                pos[k] = (pos[k] + delta) % ld["cycle_len"]
            self.dyn["pos"] = tuple(pos)
            return True
        return False

    def _is_cleared(self) -> bool:
        return self.dyn["pos"] == self.level_data["target_pos"]

    def _bfs(self, ld: dict, start_dyn: dict):
        n = ld["n_dials"]
        cl = ld["cycle_len"]
        start = (start_dyn["cursor"], start_dyn["pos"])
        q = deque([(start, [])])
        seen = {start}
        while q and len(seen) < 20000:
            (cur, pos), path = q.popleft()
            if pos == ld["target_pos"]:
                return path
            for act in (ACT_LEFT, ACT_RIGHT):
                ncur = (cur - 1) % n if act == ACT_LEFT else (cur + 1) % n
                nxt = (ncur, pos)
                if nxt not in seen:
                    seen.add(nxt)
                    q.append((nxt, path + [(act, None, None)]))
            for act, delta in ((ACT_UP, 1), (ACT_DOWN, -1)):
                npos = list(pos)
                for k in ld["couplings"][cur]:
                    npos[k] = (npos[k] + delta) % cl
                nxt = (cur, tuple(npos))
                if nxt not in seen:
                    seen.add(nxt)
                    q.append((nxt, path + [(act, None, None)]))
        return None

    def solve_level(self, idx: int, seed: int):
        ld, dyn, _ = self._build_level(idx, seed)
        return self._bfs(ld, dyn) or []

    def _render_board(self) -> list[list[int]]:
        g = new_grid(0)
        ld = self.level_data
        n = ld["n_dials"]
        box = 11
        gap = 3
        total_w = n * box + (n - 1) * gap
        c0 = (64 - total_w) // 2
        # Top target glyph row
        for i in range(n):
            x = c0 + i * (box + gap)
            fill_rect(g, 11, x, box, box, 1)
            stroke_rect(g, 11, x, box, box, 9)
            gid = ld["dials"][i][ld["target_pos"][i]]
            draw_glyph(g, 12, x + 1, gid, 9, scale=3)
        # Coupling indicator wires between current dial row boxes
        for i, targets in enumerate(ld["couplings"]):
            if len(targets) > 1:
                x1 = c0 + i * (box + gap) + box // 2
                for j in targets:
                    if j != i:
                        x2 = c0 + j * (box + gap) + box // 2
                        draw_line(g, 49 + (i % 3) * 2, x1, 49 + (i % 3) * 2, x2, 13)
                        set_px(g, 47, x2, 13)
        # Active dial row
        for i in range(n):
            x = c0 + i * (box + gap)
            is_cur = i == self.dyn["cursor"]
            matched = self.dyn["pos"][i] == ld["target_pos"][i]
            fill_rect(g, 33, x, box, box, 2 if is_cur else 1)
            stroke_rect(g, 33, x, box, box, 8 if is_cur else (9 if matched else 3))
            gid = ld["dials"][i][self.dyn["pos"][i]]
            draw_glyph(g, 34, x + 1, gid, 5 if is_cur else (9 if matched else 11), scale=3)
            if is_cur:
                fill_rect(g, 30, x + 3, 2, 5, 8)
        return g


# ===========================================================================
# g08: signal_bridge — cracked fragile tiles + toggle bridges over water
# ===========================================================================

class SignalBridge(BaseGame):
    game_id = "g08"
    title = "Signal Bridge"
    available_actions = (ACT_UP, ACT_DOWN, ACT_LEFT, ACT_RIGHT, ACT_UNDO)
    tags = ("navigation", "fragile-tiles", "bridge-toggle")

    def _build_level(self, idx: int, seed: int):
        rng = random.Random(seed * 67 + idx * 13 + 29)
        rows = 5 + (idx >= 3)
        cols = 7 + (idx >= 4)
        # Water moat separating left island (with button) and right island (goal)
        moat_c = cols // 2
        bridge_r = rng.randint(1, rows - 2)
        water = {(r, moat_c) for r in range(rows) if r != bridge_r}
        bridge = (bridge_r, moat_c)
        # Button on left island toggles bridge; fragile tiles crack once stepped off
        left_cells = [(r, c) for r in range(rows) for c in range(moat_c)]
        start = (rows // 2, 0)
        left_free = [p for p in left_cells if p != start]
        rng.shuffle(left_free)
        button = left_free[0]
        # Place 1..3 fragile tiles on path to force thoughtful route
        fragile = set(left_free[1 : 1 + min(3, idx)])
        # Ensure right island has goal and optional detour rock
        goal = (rng.randint(0, rows - 1), cols - 1)
        rocks: set[tuple[int, int]] = set()
        right_free = [
            (r, c)
            for r in range(rows)
            for c in range(moat_c + 1, cols)
            if (r, c) != goal and (r, c) != (bridge_r, moat_c + 1)
        ]
        rng.shuffle(right_free)
        if idx >= 2 and len(right_free) >= 2:
            rocks.add(right_free[0])
        init_open = False
        ld = {
            "rows": rows,
            "cols": cols,
            "water": water,
            "bridge": bridge,
            "button": button,
            "fragile": fragile,
            "rocks": rocks,
            "goal": goal,
        }
        dyn = {"pos": start, "bridge_open": init_open, "broken": frozenset()}
        sol = self._bfs(ld, dyn)
        # Fallback: drop fragile/rock constraints if RNG blocked route
        if sol is None:
            ld["fragile"] = set()
            sol = self._bfs(ld, dyn)
        if sol is None:
            ld["rocks"] = set()
            sol = self._bfs(ld, dyn)
        budget = max(len(sol) + 4, int(round(len(sol) * 1.8))) if sol else 40
        return ld, dyn, budget

    def _apply(self, action: int, x: int | None = None, y: int | None = None) -> bool:
        if action not in DIRS:
            return False
        ld = self.level_data
        pr, pc = self.dyn["pos"]
        dr, dc = DIRS[action]
        nr, nc = pr + dr, pc + dc
        if not (0 <= nr < ld["rows"] and 0 <= nc < ld["cols"]):
            return False
        if (nr, nc) in ld["water"] or (nr, nc) in ld["rocks"] or (nr, nc) in self.dyn["broken"]:
            return False
        if (nr, nc) == ld["bridge"] and not self.dyn["bridge_open"]:
            return False
        # Stepping off a fragile tile breaks it
        broken = set(self.dyn["broken"])
        if (pr, pc) in ld["fragile"]:
            broken.add((pr, pc))
        b_open = self.dyn["bridge_open"]
        if (nr, nc) == ld["button"]:
            b_open = not b_open
        self.dyn["pos"] = (nr, nc)
        self.dyn["bridge_open"] = b_open
        self.dyn["broken"] = frozenset(broken)
        return True

    def _is_cleared(self) -> bool:
        return self.dyn["pos"] == self.level_data["goal"]

    def _bfs(self, ld: dict, start_dyn: dict):
        start = (start_dyn["pos"], start_dyn["bridge_open"], start_dyn["broken"])
        q = deque([(start, [])])
        seen = {start}
        while q and len(seen) < 15000:
            (pos, b_open, broken), path = q.popleft()
            if pos == ld["goal"]:
                return path
            for act, (dr, dc) in DIRS.items():
                nr, nc = pos[0] + dr, pos[1] + dc
                if not (0 <= nr < ld["rows"] and 0 <= nc < ld["cols"]):
                    continue
                if (nr, nc) in ld["water"] or (nr, nc) in ld["rocks"] or (nr, nc) in broken:
                    continue
                if (nr, nc) == ld["bridge"] and not b_open:
                    continue
                nbroken = broken | ({pos} if pos in ld["fragile"] else set())
                nbopen = (not b_open) if (nr, nc) == ld["button"] else b_open
                nxt = ((nr, nc), nbopen, frozenset(nbroken))
                if nxt not in seen:
                    seen.add(nxt)
                    q.append((nxt, path + [(act, None, None)]))
        return None

    def solve_level(self, idx: int, seed: int):
        ld, dyn, _ = self._build_level(idx, seed)
        return self._bfs(ld, dyn) or []

    def _render_board(self) -> list[list[int]]:
        g = new_grid(0)
        ld = self.level_data
        r0, c0, cs = _cell_layout(ld["rows"], ld["cols"])
        for r in range(ld["rows"]):
            for c in range(ld["cols"]):
                y, x = r0 + r * cs, c0 + c * cs
                p = (r, c)
                if p in ld["water"] or p in self.dyn["broken"]:
                    fill_rect(g, y, x, cs, cs, 11 if p in ld["water"] else 15)
                elif p in ld["rocks"]:
                    fill_rect(g, y, x, cs, cs, 2)
                    fill_rect(g, y + 1, x + 1, cs - 2, cs - 2, 1)
                elif p == ld["bridge"]:
                    fill_rect(g, y, x, cs, cs, 7 if self.dyn["bridge_open"] else 15)
                    if not self.dyn["bridge_open"]:
                        stroke_rect(g, y, x, cs, cs, 7)
                elif p in ld["fragile"]:
                    fill_rect(g, y, x, cs, cs, 8)
                    draw_line(g, y + 1, x + 1, y + cs - 2, x + cs - 2, 15)
                else:
                    fill_rect(g, y, x, cs, cs, 4 if (r + c) % 2 == 0 else 3)
        # Signal wire connecting button to bridge
        br, bc = ld["button"]
        gr_, gc_ = ld["bridge"]
        draw_line(g, r0 + br * cs + cs // 2, c0 + bc * cs + cs // 2,
                  r0 + gr_ * cs + cs // 2, c0 + gc_ * cs + cs // 2, 7)
        # Button
        fill_rect(g, r0 + br * cs + 2, c0 + bc * cs + 2, cs - 4, cs - 4, 14)
        # Goal
        tr, tc = ld["goal"]
        fill_rect(g, r0 + tr * cs, c0 + tc * cs, cs, cs, 9)
        fill_rect(g, r0 + tr * cs + 2, c0 + tc * cs + 2, cs - 4, cs - 4, 5)
        # Player
        pr, pc = self.dyn["pos"]
        fill_rect(g, r0 + pr * cs + 1, c0 + pc * cs + 1, cs - 2, cs - 2, 12)
        set_px(g, r0 + pr * cs + 2, c0 + pc * cs + 2, 5)
        return g


# ===========================================================================
# g09: rule_filter — 2/3/4-color eq/neq visual clues (tests domain_narrow!)
# ===========================================================================

_PAL = (6, 11, 8, 13)  # red, blue, yellow, purple


class RuleFilter(BaseGame):
    game_id = "g09"
    title = "Rule Filter"
    available_actions = (ACT_CLICK, ACT_USE)
    tags = ("click", "constraints", "domain-narrowing")

    def _build_level(self, idx: int, seed: int):
        rng = random.Random(seed * 89 + idx * 47 + 23)
        size = 3
        n_colors = 2 if idx < 2 else (3 if idx < 4 else 4)
        secret = tuple(rng.randrange(n_colors) for _ in range(size * size))
        # Generate 2 or 3 clue cards referencing a center swatch color
        # White dot = must EQUAL swatch; dark dot = must NOT EQUAL swatch
        clues = []
        n_clues = 2 if idx < 2 else 3
        for ci in range(n_clues):
            swatch = ci % n_colors
            mask = tuple(1 if secret[i] == swatch else 0 for i in range(size * size))
            clues.append((swatch, mask))
        # Start board scrambled away from secret
        board = list(secret)
        changes = rng.sample(range(size * size), min(size * size, 2 + idx))
        for i in changes:
            board[i] = (board[i] + rng.randint(1, n_colors - 1)) % n_colors
        ld = {"size": size, "n_colors": n_colors, "clues": clues}
        dyn = {"board": tuple(board)}
        # Compute exact minimum clicks to satisfy ALL clues
        opt = self._optimal_clicks(ld, dyn)
        budget = max(opt + 4, int(round(opt * 2.0)))
        return ld, dyn, budget

    def _satisfies(self, board: tuple[int, ...], ld: dict) -> bool:
        for swatch, mask in ld["clues"]:
            for i, m in enumerate(mask):
                if m == 1 and board[i] != swatch:
                    return False
                if m == 0 and board[i] == swatch:
                    return False
        return True

    def _optimal_clicks(self, ld: dict, dyn: dict) -> int:
        total = 0
        nc = ld["n_colors"]
        for i, cur in enumerate(dyn["board"]):
            allowed = set(range(nc))
            for swatch, mask in ld["clues"]:
                if mask[i] == 1:
                    allowed &= {swatch}
                else:
                    allowed -= {swatch}
            total += min((a - cur) % nc for a in allowed)
        return total

    def _board_geom(self):
        return 30, (64 - 3 * 9) // 2, 9

    def _apply(self, action: int, x: int | None = None, y: int | None = None) -> bool:
        if action == ACT_USE:
            # Explicit commit check (counts as action; clears only if satisfied!)
            return True
        if action != ACT_CLICK or x is None or y is None:
            return False
        r0, c0, cs = self._board_geom()
        r = (y - r0) // cs
        c = (x - c0) // cs
        if not (0 <= r < 3 and 0 <= c < 3):
            return False
        b = list(self.dyn["board"])
        b[r * 3 + c] = (b[r * 3 + c] + 1) % self.level_data["n_colors"]
        self.dyn["board"] = tuple(b)
        return True

    def _is_cleared(self) -> bool:
        return self._satisfies(self.dyn["board"], self.level_data)

    def solve_level(self, idx: int, seed: int):
        ld, dyn, _ = self._build_level(idx, seed)
        r0, c0, cs = self._board_geom()
        nc = ld["n_colors"]
        actions = []
        for i, cur in enumerate(dyn["board"]):
            allowed = set(range(nc))
            for swatch, mask in ld["clues"]:
                if mask[i] == 1:
                    allowed &= {swatch}
                else:
                    allowed -= {swatch}
            best = min(allowed, key=lambda a: (a - cur) % nc)
            clicks = (best - cur) % nc
            rr, cc = divmod(i, 3)
            for _ in range(clicks):
                actions.append((ACT_CLICK, c0 + cc * cs + cs // 2, r0 + rr * cs + cs // 2))
        return actions

    def _render_board(self) -> list[list[int]]:
        g = new_grid(0)
        ld = self.level_data
        # Draw clue cards along top band
        nc_cards = len(ld["clues"])
        cw = 14
        gap = 4
        x0 = (64 - (nc_cards * cw + (nc_cards - 1) * gap)) // 2
        for ci, (swatch, mask) in enumerate(ld["clues"]):
            cx = x0 + ci * (cw + gap)
            fill_rect(g, 8, cx, 16, cw, 1)
            stroke_rect(g, 8, cx, 16, cw, _PAL[swatch])
            fill_rect(g, 10, cx + 2, 2, cw - 4, _PAL[swatch])
            for i, m in enumerate(mask):
                rr, cc = divmod(i, 3)
                fill_rect(g, 14 + rr * 3, cx + 3 + cc * 3, 2, 2, 5 if m == 1 else 2)
        # Main interactive 3x3 board
        r0, c0, cs = self._board_geom()
        stroke_rect(g, r0 - 1, c0 - 1, 29, 29, 3)
        for r in range(3):
            for c in range(3):
                fill_rect(g, r0 + r * cs, c0 + c * cs, cs - 1, cs - 1, _PAL[self.dyn["board"][r * 3 + c]])
        # Palette legend at bottom
        for k in range(ld["n_colors"]):
            fill_rect(g, 60, 22 + k * 6, 3, 4, _PAL[k])
        return g


# ===========================================================================
# g10: dock_plug — rigid polyomino plug + colored terminal pins (rotate + move)
# ===========================================================================

class DockPlug(BaseGame):
    game_id = "g10"
    title = "Dock Plug"
    available_actions = (ACT_UP, ACT_DOWN, ACT_LEFT, ACT_RIGHT, ACT_USE)
    tags = ("rigid-body", "rotation", "interface-alignment")

    def _rot_pins(self, pins: tuple[tuple[int, int, int], ...], rot: int):
        out = []
        for dr, dc, col in pins:
            r, c = dr, dc
            for _ in range(rot % 4):
                r, c = c, -r
            out.append((r, c, col))
        return tuple(out)

    def _build_level(self, idx: int, seed: int):
        rng = random.Random(seed * 97 + idx * 53 + 31)
        size = 7 if idx < 4 else 8
        # Build asymmetric rigid plug shape around (0,0) with colored terminal pins
        if idx < 2:
            pins = ((0, 0, 6), (0, 1, 11), (1, 0, 4))
        elif idx < 4:
            pins = ((0, 0, 6), (0, 1, 4), (0, 2, 11), (1, 0, 8))
        else:
            pins = ((0, 0, 6), (0, 1, 11), (1, 0, 8), (1, 1, 4), (-1, 0, 14))
        target_rot = rng.randint(1, 3) if idx >= 1 else 1
        target_pos = (rng.randint(2, size - 3), rng.randint(2, size - 3))
        goal_cells = {
            (target_pos[0] + dr, target_pos[1] + dc): col
            for dr, dc, col in self._rot_pins(pins, target_rot)
            if col != 4
        }
        # Start far from target and rotated differently
        start_rot = (target_rot + rng.randint(1, 3)) % 4
        start_pos = (2, 2) if target_pos != (2, 2) else (size - 3, size - 3)
        # Optional 1..2 obstacles that never sit on goal pins or start center
        pillars: set[tuple[int, int]] = set()
        if idx >= 3:
            cands = [(r, c) for r in range(size) for c in range(size)
                     if (r, c) not in goal_cells and (r, c) != start_pos and (r, c) != target_pos]
            rng.shuffle(cands)
            pillars.update(cands[: idx - 2])
        ld = {"size": size, "pins": pins, "goal_cells": goal_cells, "pillars": pillars}
        dyn = {"pos": start_pos, "rot": start_rot}
        sol = self._bfs(ld, dyn)
        if sol is None:
            ld["pillars"] = set()
            sol = self._bfs(ld, dyn)
        budget = max(len(sol) + 4, int(round(len(sol) * 1.8))) if sol else 40
        return ld, dyn, budget

    def _valid(self, pos: tuple[int, int], rot: int, ld: dict) -> bool:
        s = ld["size"]
        for dr, dc, _ in self._rot_pins(ld["pins"], rot):
            r, c = pos[0] + dr, pos[1] + dc
            if not (0 <= r < s and 0 <= c < s) or (r, c) in ld["pillars"]:
                return False
        return True

    def _pin_map(self, pos: tuple[int, int], rot: int, ld: dict) -> dict[tuple[int, int], int]:
        return {
            (pos[0] + dr, pos[1] + dc): col
            for dr, dc, col in self._rot_pins(ld["pins"], rot)
            if col != 4
        }

    def _apply(self, action: int, x: int | None = None, y: int | None = None) -> bool:
        ld = self.level_data
        pr, pc = self.dyn["pos"]
        rot = self.dyn["rot"]
        if action == ACT_USE:
            nrot = (rot + 1) % 4
            if self._valid((pr, pc), nrot, ld):
                self.dyn["rot"] = nrot
                return True
            return False
        if action in DIRS:
            dr, dc = DIRS[action]
            npos = (pr + dr, pc + dc)
            if self._valid(npos, rot, ld):
                self.dyn["pos"] = npos
                return True
        return False

    def _is_cleared(self) -> bool:
        return self._pin_map(self.dyn["pos"], self.dyn["rot"], self.level_data) == self.level_data["goal_cells"]

    def _bfs(self, ld: dict, start_dyn: dict):
        start = (start_dyn["pos"], start_dyn["rot"])
        q = deque([(start, [])])
        seen = {start}
        while q and len(seen) < 10000:
            (pos, rot), path = q.popleft()
            if self._pin_map(pos, rot, ld) == ld["goal_cells"]:
                return path
            for act, (dr, dc) in DIRS.items():
                npos = (pos[0] + dr, pos[1] + dc)
                if self._valid(npos, rot, ld) and (npos, rot) not in seen:
                    seen.add((npos, rot))
                    q.append(((npos, rot), path + [(act, None, None)]))
            nrot = (rot + 1) % 4
            if self._valid(pos, nrot, ld) and (pos, nrot) not in seen:
                seen.add((pos, nrot))
                q.append(((pos, nrot), path + [(ACT_USE, None, None)]))
        return None

    def solve_level(self, idx: int, seed: int):
        ld, dyn, _ = self._build_level(idx, seed)
        return self._bfs(ld, dyn) or []

    def _render_board(self) -> list[list[int]]:
        g = new_grid(0)
        ld = self.level_data
        s = ld["size"]
        r0, c0, cs = _cell_layout(s, s)
        for r in range(s):
            for c in range(s):
                y, x = r0 + r * cs, c0 + c * cs
                col = 2 if (r, c) in ld["pillars"] else 1
                fill_rect(g, y, x, cs - 1, cs - 1, col)
        # Socket target pins (hollow colored frames)
        for (gr, gc), col in ld["goal_cells"].items():
            stroke_rect(g, r0 + gr * cs, c0 + gc * cs, cs - 1, cs - 1, col)
        # Moving rigid plug body & pins
        for dr, dc, col in self._rot_pins(ld["pins"], self.dyn["rot"]):
            r, c = self.dyn["pos"][0] + dr, self.dyn["pos"][1] + dc
            y, x = r0 + r * cs + 1, c0 + c * cs + 1
            fill_rect(g, y, x, cs - 3, cs - 3, col)
            if col != 4:
                set_px(g, y + 1, x + 1, 5)
        return g
