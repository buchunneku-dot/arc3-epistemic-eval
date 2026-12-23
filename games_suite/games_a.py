"""Original games g01..g05 — 64x64, 16-color, 6 escalating parametric levels each."""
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
    draw_line,
    fill_rect,
    new_grid,
    set_px,
    stroke_rect,
)

DIRS = {ACT_UP: (-1, 0), ACT_DOWN: (1, 0), ACT_LEFT: (0, -1), ACT_RIGHT: (0, 1)}
GATE_COLORS = (6, 11, 13)  # red, blue, purple


def _cell_layout(rows: int, cols: int, top: int = 8, max_h: int = 52, max_w: int = 58):
    cs = min(max_h // rows, max_w // cols)
    h = cs * rows
    w = cs * cols
    r0 = top + (max_h - h) // 2
    c0 = (64 - w) // 2
    return r0, c0, cs


# ===========================================================================
# g01: latch_relay — colored switches toggle linked laser gates (wires shown)
# ===========================================================================

class LatchRelay(BaseGame):
    game_id = "g01"
    title = "Latch Relay"
    available_actions = (ACT_UP, ACT_DOWN, ACT_LEFT, ACT_RIGHT, ACT_USE)
    tags = ("planning", "coupled-switches", "state-tracking")

    def _build_level(self, idx: int, seed: int):
        rng = random.Random(seed * 97 + idx * 17 + 11)
        rows = 5 + (idx >= 3)
        cols = 8 + (idx >= 4)
        n_colors = 1 if idx == 0 else (2 if idx <= 3 else 3)

        # Build clear horizontal corridor divided by colored gates with open goal room
        walls: set[tuple[int, int]] = set()
        for r in range(rows):
            for c in range(cols):
                if r in (0, rows - 1) or c in (0, cols - 1):
                    walls.add((r, c))

        if n_colors == 1:
            gate_cols = [cols - 3]
        elif n_colors == 2:
            gate_cols = [cols - 4, cols - 2]
        else:
            gate_cols = [cols - 5, cols - 4, cols - 2]

        mid_r = rows // 2
        gates: dict[tuple[int, int], int] = {}
        for ci, gc in enumerate(gate_cols):
            for r in range(1, rows - 1):
                if r != mid_r:
                    walls.add((r, gc))
            gates[(mid_r, gc)] = ci

        switches: dict[tuple[int, int], tuple[int, ...]] = {}
        start = (mid_r, 1)
        # Carve guaranteed open goal chamber on the right border
        goal = (mid_r, cols - 1)
        walls.discard(goal)

        # Safe switch slots in the left chamber (always reachable from start)
        left_chamber = [
            (r, c)
            for r in range(1, rows - 1)
            for c in range(1, gate_cols[0])
            if (r, c) not in walls and (r, c) != start
        ]
        rng.shuffle(left_chamber)
        if idx == 0:
            switches[left_chamber[0]] = (0,)
            init_open = (0,)  # bitmask
        elif idx == 1:
            switches[left_chamber[0]] = (0,)
            switches[left_chamber[1]] = (1,)
            init_open = (0, 0)
        elif idx == 2:
            switches[left_chamber[0]] = (0, 1)
            switches[left_chamber[1]] = (1,)
            init_open = (0, 0)
        elif idx == 3:
            switches[left_chamber[0]] = (0, 1)
            switches[left_chamber[1]] = (0,)
            init_open = (1, 0)
        elif idx == 4:
            switches[left_chamber[0]] = (0, 1)
            switches[left_chamber[1]] = (1, 2)
            switches[left_chamber[2]] = (0, 2)
            init_open = (0, 1, 0)
        else:
            switches[left_chamber[0]] = (0, 1, 2)
            switches[left_chamber[1]] = (0, 1)
            switches[left_chamber[2]] = (1, 2)
            init_open = (1, 0, 1)

        # Add 1 interior block if room allows for spice (discarded if it disconnects chamber)
        optional_wall = None
        if idx >= 2 and len(left_chamber) > 4:
            cand = left_chamber[-1]
            if cand != start and cand not in switches and cand[1] > 1:
                walls.add(cand)
                optional_wall = cand

        level_data = {
            "rows": rows,
            "cols": cols,
            "walls": walls,
            "gates": gates,
            "switches": switches,
            "goal": goal,
            "n_colors": n_colors,
        }
        dyn = {"pos": start, "open": tuple(init_open)}
        sol = self._bfs(level_data, dyn)
        if sol is None and optional_wall is not None:
            walls.discard(optional_wall)
            sol = self._bfs(level_data, dyn)
        budget = max(len(sol) + 4, int(round(len(sol) * 1.8))) if sol else 40
        return level_data, dyn, budget

    def _apply(self, action: int, x: int | None = None, y: int | None = None) -> bool:
        ld = self.level_data
        pr, pc = self.dyn["pos"]
        if action == ACT_USE:
            toggles = ld["switches"].get((pr, pc))
            if not toggles:
                return False
            op = list(self.dyn["open"])
            for ci in toggles:
                op[ci] ^= 1
            self.dyn["open"] = tuple(op)
            return True
        if action in DIRS:
            dr, dc = DIRS[action]
            nr, nc = pr + dr, pc + dc
            if (nr, nc) in ld["walls"] or not (0 <= nr < ld["rows"] and 0 <= nc < ld["cols"]):
                return False
            g_ci = ld["gates"].get((nr, nc))
            if g_ci is not None and not self.dyn["open"][g_ci]:
                return False
            self.dyn["pos"] = (nr, nc)
            return True
        return False

    def _is_cleared(self) -> bool:
        return self.dyn["pos"] == self.level_data["goal"]

    def _bfs(self, ld: dict, start_dyn: dict) -> list[tuple[int, None, None]] | None:
        start = (start_dyn["pos"], start_dyn["open"])
        q = deque([(start, [])])
        seen = {start}
        while q:
            (pos, op), path = q.popleft()
            if pos == ld["goal"]:
                return path
            # Move actions
            for act, (dr, dc) in DIRS.items():
                nr, nc = pos[0] + dr, pos[1] + dc
                if (nr, nc) in ld["walls"] or not (0 <= nr < ld["rows"] and 0 <= nc < ld["cols"]):
                    continue
                g_ci = ld["gates"].get((nr, nc))
                if g_ci is not None and not op[g_ci]:
                    continue
                nxt = ((nr, nc), op)
                if nxt not in seen:
                    seen.add(nxt)
                    q.append((nxt, path + [(act, None, None)]))
            # Toggle action
            toggles = ld["switches"].get(pos)
            if toggles:
                nop = list(op)
                for ci in toggles:
                    nop[ci] ^= 1
                nxt = (pos, tuple(nop))
                if nxt not in seen:
                    seen.add(nxt)
                    q.append((nxt, path + [(ACT_USE, None, None)]))
        return None

    def solve_level(self, idx: int, seed: int):
        ld, dyn, _ = self._build_level(idx, seed)
        return self._bfs(ld, dyn) or []

    def _render_board(self) -> list[list[int]]:
        g = new_grid(0)
        ld = self.level_data
        r0, c0, cs = _cell_layout(ld["rows"], ld["cols"])
        # Floor & walls
        for r in range(ld["rows"]):
            for c in range(ld["cols"]):
                y, x = r0 + r * cs, c0 + c * cs
                if (r, c) in ld["walls"]:
                    fill_rect(g, y, x, cs, cs, 2)
                    fill_rect(g, y + 1, x + 1, cs - 2, cs - 2, 1)
                else:
                    fill_rect(g, y, x, cs, cs, 4 if (r + c) % 2 == 0 else 3)
        # Wires connecting switches to matching gates
        for (sr, sc), toggles in ld["switches"].items():
            sy, sx = r0 + sr * cs + cs // 2, c0 + sc * cs + cs // 2
            for ci in toggles:
                col = GATE_COLORS[ci]
                for (gr, gc), gci in ld["gates"].items():
                    if gci == ci:
                        gy, gx = r0 + gr * cs + cs // 2, c0 + gc * cs + cs // 2
                        draw_line(g, sy, sx, gy, gx, col)
        # Gates
        for (gr, gc), ci in ld["gates"].items():
            y, x = r0 + gr * cs, c0 + gc * cs
            col = GATE_COLORS[ci]
            if self.dyn["open"][ci]:
                stroke_rect(g, y, x, cs, cs, col)
            else:
                fill_rect(g, y, x, cs, cs, col)
                fill_rect(g, y + cs // 3, x + 1, max(1, cs // 3), cs - 2, 5)
        # Switches
        for (sr, sc), toggles in ld["switches"].items():
            y, x = r0 + sr * cs + 1, c0 + sc * cs + 1
            fill_rect(g, y, x, cs - 2, cs - 2, 1)
            for k, ci in enumerate(toggles):
                fill_rect(g, y + 1 + k, x + 1, max(1, cs - 4 - k), max(1, cs - 4), GATE_COLORS[ci])
        # Goal portal
        gr, gc = ld["goal"]
        y, x = r0 + gr * cs, c0 + gc * cs
        fill_rect(g, y, x, cs, cs, 9)
        fill_rect(g, y + 2, x + 2, max(1, cs - 4), max(1, cs - 4), 5)
        # Player
        pr, pc = self.dyn["pos"]
        py, px = r0 + pr * cs + 1, c0 + pc * cs + 1
        fill_rect(g, py, px, cs - 2, cs - 2, 8)
        set_px(g, py + 1, px + 1, 5)
        return g


# ===========================================================================
# g02: prism_beam — click mirrors ('/' <-> '\') to route beam to receiver(s)
# ===========================================================================

# Directions: 0=U, 1=R, 2=D, 3=L
_BDR = (-1, 0, 1, 0)
_BDC = (0, 1, 0, -1)
# Mirror reflection maps: '/' swaps U<->R, D<->L; '\' swaps U<->L, D<->R
_SLASH = (1, 0, 3, 2)
_BSLASH = (3, 2, 1, 0)


class PrismBeam(BaseGame):
    game_id = "g02"
    title = "Prism Beam"
    available_actions = (ACT_CLICK,)
    tags = ("click", "optics", "constraint-routing")

    def _trace(self, ld: dict, mirrors: tuple[int, ...]):
        m_idx = {pos: i for i, pos in enumerate(ld["mirrors"])}
        path: set[tuple[int, int]] = set()
        hit_receivers: set[tuple[int, int]] = set()
        r, c = ld["emitter"]
        d = ld["emit_dir"]
        seen = set()
        for _ in range(128):
            r += _BDR[d]
            c += _BDC[d]
            if not (0 <= r < ld["size"] and 0 <= c < ld["size"]):
                break
            if (r, c) in ld["walls"]:
                break
            if (r, c, d) in seen:
                break
            seen.add((r, c, d))
            path.add((r, c))
            if (r, c) in ld["receivers"]:
                hit_receivers.add((r, c))
                break
            if (r, c) in m_idx:
                ori = mirrors[m_idx[(r, c)]]
                d = _SLASH[d] if ori == 0 else _BSLASH[d]
        return path, hit_receivers

    def _build_level(self, idx: int, seed: int):
        rng = random.Random(seed * 53 + idx * 31 + 7)
        size = 5 if idx < 3 else 6
        # Build a guaranteed zig-zag beam path of length = 2 + idx//2 turns
        turns = min(4, 2 + (idx // 2))
        while True:
            emitter = (rng.randint(0, size - 1), 0)
            r, c = emitter
            d = 1  # right
            mirrors: list[tuple[int, int]] = []
            target_ori: list[int] = []
            visited = {emitter}
            ok = True
            for t in range(turns):
                step_len = rng.randint(1, 2 if size == 5 else 3)
                nr, nc = r + _BDR[d] * step_len, c + _BDC[d] * step_len
                if not (0 <= nr < size and 0 <= nc < size) or (nr, nc) in visited:
                    ok = False
                    break
                # Pick turn orientation leading to valid next direction
                cands = [0, 1]
                rng.shuffle(cands)
                chosen = None
                for ori in cands:
                    nd = _SLASH[d] if ori == 0 else _BSLASH[d]
                    tr, tc = nr + _BDR[nd], nc + _BDC[nd]
                    if 0 <= tr < size and 0 <= tc < size and (tr, tc) not in visited:
                        chosen = (ori, nd)
                        break
                if chosen is None:
                    ok = False
                    break
                ori, d = chosen
                mirrors.append((nr, nc))
                target_ori.append(ori)
                visited.add((nr, nc))
                r, c = nr, nc
            if not ok:
                continue
            # Receiver lies ahead along final direction
            rec = (r + _BDR[d], c + _BDC[d])
            if not (0 <= rec[0] < size and 0 <= rec[1] < size) or rec in visited:
                continue
            # Ensure decoy mirrors don't sit on critical path
            free = [(rr, cc) for rr in range(size) for cc in range(size)
                    if (rr, cc) not in visited and (rr, cc) != rec]
            rng.shuffle(free)
            n_walls = min(len(free), idx)
            walls = set(free[:n_walls])
            ld = {
                "size": size,
                "emitter": emitter,
                "emit_dir": 1,
                "receivers": {rec},
                "mirrors": tuple(mirrors),
                "walls": walls,
            }
            # Scramble mirrors so level is NOT already solved
            init = [1 - o for o in target_ori] if idx >= 2 else [(o ^ (1 if k % 2 == 0 else 0)) for k, o in enumerate(target_ori)]
            if idx == 0 and init == target_ori:
                init[0] ^= 1
            if self._trace(ld, tuple(init))[1] == ld["receivers"]:
                init = [1 - o for o in target_ori]
            if self._trace(ld, tuple(init))[1] == ld["receivers"]:
                continue
            dyn = {"mirrors": tuple(init)}
            sol = self._bfs(ld, dyn)
            if sol:
                budget = max(len(sol) + 2, int(round(len(sol) * 2.0)))
                return ld, dyn, budget

    def _cell_from_xy(self, x: int | None, y: int | None):
        if x is None or y is None:
            return None
        r0, c0, cs = _cell_layout(self.level_data["size"], self.level_data["size"])
        r = (y - r0) // cs
        c = (x - c0) // cs
        if 0 <= r < self.level_data["size"] and 0 <= c < self.level_data["size"]:
            return (r, c)
        return None

    def _apply(self, action: int, x: int | None = None, y: int | None = None) -> bool:
        if action != ACT_CLICK:
            return False
        cell = self._cell_from_xy(x, y)
        if cell is None or cell not in self.level_data["mirrors"]:
            return False
        i = self.level_data["mirrors"].index(cell)
        m = list(self.dyn["mirrors"])
        m[i] ^= 1
        self.dyn["mirrors"] = tuple(m)
        return True

    def _is_cleared(self) -> bool:
        _, hits = self._trace(self.level_data, self.dyn["mirrors"])
        return hits == self.level_data["receivers"]

    def _bfs(self, ld: dict, start_dyn: dict):
        start = start_dyn["mirrors"]
        n = len(start)
        r0, c0, cs = _cell_layout(ld["size"], ld["size"])
        q = deque([(start, [])])
        seen = {start}
        while q:
            st, path = q.popleft()
            if self._trace(ld, st)[1] == ld["receivers"]:
                return path
            for i in range(n):
                nxt = list(st)
                nxt[i] ^= 1
                t = tuple(nxt)
                if t not in seen:
                    seen.add(t)
                    mr, mc = ld["mirrors"][i]
                    cx = c0 + mc * cs + cs // 2
                    cy = r0 + mr * cs + cs // 2
                    q.append((t, path + [(ACT_CLICK, cx, cy)]))
        return None

    def solve_level(self, idx: int, seed: int):
        ld, dyn, _ = self._build_level(idx, seed)
        return self._bfs(ld, dyn) or []

    def _render_board(self) -> list[list[int]]:
        g = new_grid(0)
        ld = self.level_data
        s = ld["size"]
        r0, c0, cs = _cell_layout(s, s)
        beam, hits = self._trace(ld, self.dyn["mirrors"])
        for r in range(s):
            for c in range(s):
                y, x = r0 + r * cs, c0 + c * cs
                col = 2 if (r, c) in ld["walls"] else 1
                fill_rect(g, y, x, cs - 1, cs - 1, col)
        # Beam cells
        for (br, bc) in beam:
            y, x = r0 + br * cs, c0 + bc * cs
            fill_rect(g, y + cs // 3, x + cs // 3, max(2, cs // 3), max(2, cs // 3), 8)
        # Emitter
        er, ec = ld["emitter"]
        fill_rect(g, r0 + er * cs + 1, c0 + ec * cs + 1, cs - 3, cs - 3, 7)
        fill_rect(g, r0 + er * cs + cs // 3, c0 + ec * cs + cs // 3, max(2, cs // 3), max(2, cs // 3), 5)
        # Receivers
        for rr, rc in ld["receivers"]:
            col = 9 if (rr, rc) in hits else 6
            stroke_rect(g, r0 + rr * cs + 1, c0 + rc * cs + 1, cs - 3, cs - 3, col)
            fill_rect(g, r0 + rr * cs + 3, c0 + rc * cs + 3, max(1, cs - 7), max(1, cs - 7), col)
        # Mirrors
        for i, (mr, mc) in enumerate(ld["mirrors"]):
            y, x = r0 + mr * cs, c0 + mc * cs
            if self.dyn["mirrors"][i] == 0:
                draw_line(g, y + cs - 3, x + 1, y + 1, x + cs - 3, 11)
                draw_line(g, y + cs - 2, x + 2, y + 2, x + cs - 2, 5)
            else:
                draw_line(g, y + 1, x + 1, y + cs - 3, x + cs - 3, 14)
                draw_line(g, y + 2, x + 1, y + cs - 2, x + cs - 3, 5)
        return g


# ===========================================================================
# g03: shadow_pair — two coupled avatars (mirrored L1-3, rotated 90° L4-6)
# ===========================================================================

class ShadowPair(BaseGame):
    game_id = "g03"
    title = "Shadow Pair"
    available_actions = (ACT_UP, ACT_DOWN, ACT_LEFT, ACT_RIGHT, ACT_UNDO)
    tags = ("dual-control", "desync", "symmetry")

    def _shadow_delta(self, action: int, mode: str) -> tuple[int, int]:
        dr, dc = DIRS[action]
        if mode == "mirror_x":
            return (dr, -dc)
        # 90° clockwise rotation of movement vector
        return (dc, -dr)

    def _build_level(self, idx: int, seed: int):
        rng = random.Random(seed * 41 + idx * 23 + 3)
        size = 5 if idx < 3 else 6
        mode = "mirror_x" if idx < 3 else "rot90"
        walls: set[tuple[int, int]] = set()
        # Generate guaranteed solvable level by running a random walk backwards or forward from starts
        while True:
            walls = set()
            n_walls = 2 + idx
            cand_w = [(r, c) for r in range(size) for c in range(size)]
            rng.shuffle(cand_w)
            walls.update(cand_w[:n_walls])
            free = [p for p in cand_w[n_walls:]]
            if len(free) < 4:
                continue
            a0, b0 = free[0], free[1]
            # Walk random sequence to generate guaranteed reachable goals requiring desync
            a, b = a0, b0
            target_len = 5 + idx * 2
            for _ in range(target_len):
                act = rng.choice((ACT_UP, ACT_DOWN, ACT_LEFT, ACT_RIGHT))
                da = DIRS[act]
                db = self._shadow_delta(act, mode)
                na = (a[0] + da[0], a[1] + da[1])
                nb = (b[0] + db[0], b[1] + db[1])
                if 0 <= na[0] < size and 0 <= na[1] < size and na not in walls:
                    a = na
                if 0 <= nb[0] < size and 0 <= nb[1] < size and nb not in walls:
                    b = nb
            if (a, b) == (a0, b0) or a == b:
                continue
            ld = {"size": size, "mode": mode, "walls": walls, "goal_a": a, "goal_b": b}
            dyn = {"a": a0, "b": b0}
            sol = self._bfs(ld, dyn)
            if sol and len(sol) >= 4 + (idx // 2):
                budget = max(len(sol) + 4, int(round(len(sol) * 1.8)))
                return ld, dyn, budget

    def _apply(self, action: int, x: int | None = None, y: int | None = None) -> bool:
        if action not in DIRS:
            return False
        ld = self.level_data
        s = ld["size"]
        a, b = self.dyn["a"], self.dyn["b"]
        da = DIRS[action]
        db = self._shadow_delta(action, ld["mode"])
        na = (a[0] + da[0], a[1] + da[1])
        nb = (b[0] + db[0], b[1] + db[1])
        moved = False
        if 0 <= na[0] < s and 0 <= na[1] < s and na not in ld["walls"]:
            a = na
            moved = True
        if 0 <= nb[0] < s and 0 <= nb[1] < s and nb not in ld["walls"]:
            b = nb
            moved = True
        if moved:
            self.dyn["a"], self.dyn["b"] = a, b
        return moved

    def _is_cleared(self) -> bool:
        return self.dyn["a"] == self.level_data["goal_a"] and self.dyn["b"] == self.level_data["goal_b"]

    def _bfs(self, ld: dict, start_dyn: dict):
        s = ld["size"]
        start = (start_dyn["a"], start_dyn["b"])
        q = deque([(start, [])])
        seen = {start}
        while q:
            (a, b), path = q.popleft()
            if a == ld["goal_a"] and b == ld["goal_b"]:
                return path
            if len(path) >= 24:
                continue
            for act in (ACT_UP, ACT_DOWN, ACT_LEFT, ACT_RIGHT):
                da = DIRS[act]
                db = self._shadow_delta(act, ld["mode"])
                na = (a[0] + da[0], a[1] + da[1])
                nb = (b[0] + db[0], b[1] + db[1])
                fa = na if 0 <= na[0] < s and 0 <= na[1] < s and na not in ld["walls"] else a
                fb = nb if 0 <= nb[0] < s and 0 <= nb[1] < s and nb not in ld["walls"] else b
                nxt = (fa, fb)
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
        s = ld["size"]
        r0, c0, cs = _cell_layout(s, s)
        # Mode indicator dot in bottom bar (cyan=mirror, magenta=rot90)
        fill_rect(g, 60, 2, 3, 60, 1)
        fill_rect(g, 61, 4, 1, 10, 10 if ld["mode"] == "mirror_x" else 14)
        for r in range(s):
            for c in range(s):
                y, x = r0 + r * cs, c0 + c * cs
                if (r, c) in ld["walls"]:
                    fill_rect(g, y, x, cs - 1, cs - 1, 2)
                else:
                    fill_rect(g, y, x, cs - 1, cs - 1, 4 if (r + c) % 2 == 0 else 3)
        # Goals
        ga, gb = ld["goal_a"], ld["goal_b"]
        stroke_rect(g, r0 + ga[0] * cs, c0 + ga[1] * cs, cs - 1, cs - 1, 8)
        stroke_rect(g, r0 + gb[0] * cs, c0 + gb[1] * cs, cs - 1, cs - 1, 13)
        # Avatars
        a, b = self.dyn["a"], self.dyn["b"]
        fill_rect(g, r0 + a[0] * cs + 2, c0 + a[1] * cs + 2, cs - 5, cs - 5, 8)
        fill_rect(g, r0 + b[0] * cs + 2, c0 + b[1] * cs + 2, cs - 5, cs - 5, 13)
        set_px(g, r0 + a[0] * cs + 3, c0 + a[1] * cs + 3, 5)
        set_px(g, r0 + b[0] * cs + 3, c0 + b[1] * cs + 3, 5)
        return g


# ===========================================================================
# g04: overlay_crate — push crates onto pads; halo recolors crate active edge
# ===========================================================================

class OverlayCrate(BaseGame):
    game_id = "g04"
    title = "Overlay Crate"
    available_actions = (ACT_UP, ACT_DOWN, ACT_LEFT, ACT_RIGHT, ACT_UNDO)
    tags = ("sokoban", "overlay-state", "undo")

    def _build_level(self, idx: int, seed: int):
        rng = random.Random(seed * 73 + idx * 29 + 5)
        size = 6 if idx < 4 else 7
        n_crates = 1 if idx < 2 else (2 if idx < 5 else 2)
        walls: set[tuple[int, int]] = set()
        for r in range(size):
            for c in range(size):
                if r in (0, size - 1) or c in (0, size - 1):
                    walls.add((r, c))

        while True:
            w2 = set(walls)
            interior = [(r, c) for r in range(1, size - 1) for c in range(1, size - 1)]
            rng.shuffle(interior)
            n_obs = 1 + (idx // 2)
            for p in interior[:n_obs]:
                w2.add(p)
            free = [p for p in interior[n_obs:] if p[0] in range(2, size - 2) or p[1] in range(2, size - 2)]
            if len(free) < 1 + 2 * n_crates:
                continue
            player = free[0]
            crates = tuple(sorted(free[1 : 1 + n_crates]))
            pads = tuple(sorted(free[1 + n_crates : 1 + 2 * n_crates]))
            if set(crates) & set(pads):
                continue
            # Ensure crates aren't trapped in corners unless already on a pad
            bad = False
            for cr, cc in crates:
                if ((cr - 1, cc) in w2 or (cr + 1, cc) in w2) and ((cr, cc - 1) in w2 or (cr, cc + 1) in w2):
                    bad = True
                    break
            if bad:
                continue
            ld = {"size": size, "walls": w2, "pads": set(pads)}
            dyn = {"pos": player, "crates": crates}
            sol = self._bfs(ld, dyn, max_states=12000)
            if sol and len(sol) >= 3 + idx:
                budget = max(len(sol) + 5, int(round(len(sol) * 1.9)))
                return ld, dyn, budget

    def _apply(self, action: int, x: int | None = None, y: int | None = None) -> bool:
        if action not in DIRS:
            return False
        ld = self.level_data
        pr, pc = self.dyn["pos"]
        dr, dc = DIRS[action]
        nr, nc = pr + dr, pc + dc
        if (nr, nc) in ld["walls"]:
            return False
        crates = set(self.dyn["crates"])
        if (nr, nc) in crates:
            br, bc = nr + dr, nc + dc
            if (br, bc) in ld["walls"] or (br, bc) in crates:
                return False
            crates.remove((nr, nc))
            crates.add((br, bc))
            self.dyn["crates"] = tuple(sorted(crates))
        self.dyn["pos"] = (nr, nc)
        return True

    def _is_cleared(self) -> bool:
        return set(self.dyn["crates"]) == self.level_data["pads"]

    def _bfs(self, ld: dict, start_dyn: dict, max_states: int = 20000):
        start = (start_dyn["pos"], start_dyn["crates"])
        q = deque([(start, [])])
        seen = {start}
        while q and len(seen) < max_states:
            (pos, crates), path = q.popleft()
            if set(crates) == ld["pads"]:
                return path
            cset = set(crates)
            for act, (dr, dc) in DIRS.items():
                nr, nc = pos[0] + dr, pos[1] + dc
                if (nr, nc) in ld["walls"]:
                    continue
                if (nr, nc) in cset:
                    br, bc = nr + dr, nc + dc
                    if (br, bc) in ld["walls"] or (br, bc) in cset:
                        continue
                    ncrates = tuple(sorted((cset - {(nr, nc)}) | {(br, bc)}))
                else:
                    ncrates = crates
                nxt = ((nr, nc), ncrates)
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
        s = ld["size"]
        r0, c0, cs = _cell_layout(s, s)
        for r in range(s):
            for c in range(s):
                y, x = r0 + r * cs, c0 + c * cs
                if (r, c) in ld["walls"]:
                    fill_rect(g, y, x, cs, cs, 2)
                    fill_rect(g, y + 1, x + 1, cs - 2, cs - 2, 1)
                else:
                    fill_rect(g, y, x, cs, cs, 4 if (r + c) % 2 == 0 else 3)
        for pr, pc in ld["pads"]:
            y, x = r0 + pr * cs + 1, c0 + pc * cs + 1
            stroke_rect(g, y, x, cs - 2, cs - 2, 9)
        # Crates: white overlay edge when adjacent/on pad (tests overlay_parse!)
        pr, pc = self.dyn["pos"]
        for cr, cc in self.dyn["crates"]:
            y, x = r0 + cr * cs + 1, c0 + cc * cs + 1
            on_pad = (cr, cc) in ld["pads"]
            fill_rect(g, y, x, cs - 2, cs - 2, 9 if on_pad else 7)
            if abs(pr - cr) + abs(pc - cc) == 1:
                # Active contact edge recolored white (must still belong to crate!)
                if pr < cr:
                    fill_rect(g, y, x, 1, cs - 2, 5)
                elif pr > cr:
                    fill_rect(g, y + cs - 3, x, 1, cs - 2, 5)
                elif pc < cc:
                    fill_rect(g, y, x, cs - 2, 1, 5)
                else:
                    fill_rect(g, y, x + cs - 3, cs - 2, 1, 5)
        fill_rect(g, r0 + pr * cs + 2, c0 + pc * cs + 2, cs - 4, cs - 4, 11)
        set_px(g, r0 + pr * cs + 3, c0 + pc * cs + 3, 5)
        return g


# ===========================================================================
# g05: paint_stamp — click coupled stamps to match top target pattern (mod k)
# ===========================================================================

class PaintStamp(BaseGame):
    game_id = "g05"
    title = "Paint Stamp"
    available_actions = (ACT_CLICK,)
    tags = ("click", "lights-out", "residual-diff")

    def _stamp_cells(self, r: int, c: int, size: int, pattern: str):
        if pattern == "single":
            return [(r, c)]
        if pattern == "up":
            return [(r, c)] + ([(r - 1, c)] if r > 0 else [])
        out = [(r, c)]
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            if 0 <= r + dr < size and 0 <= c + dc < size:
                out.append((r + dr, c + dc))
        return out

    def _build_level(self, idx: int, seed: int):
        rng = random.Random(seed * 61 + idx * 19 + 13)
        size = 3 if idx < 4 else 4
        mod = 2 if idx < 4 else 3
        pattern = "single" if idx == 0 else ("up" if idx == 1 else "cross")
        target = tuple(rng.randint(0, mod - 1) for _ in range(size * size))
        # Apply k random clicks backwards (mod arithmetic guarantees exact solvability!)
        board = list(target)
        clicks = 2 + idx
        chosen = [rng.randrange(size * size) for _ in range(clicks)]
        if idx < 4:
            # Ensure non-zero difference from target
            if len(chosen) % 2 == 0:
                chosen.append(rng.randrange(size * size))
        for cell_i in chosen:
            r, c = divmod(cell_i, size)
            for rr, cc in self._stamp_cells(r, c, size, pattern):
                board[rr * size + cc] = (board[rr * size + cc] - 1) % mod
        if tuple(board) == target:
            board[0] = (board[0] - 1) % mod
        ld = {"size": size, "mod": mod, "pattern": pattern, "target": target}
        dyn = {"board": tuple(board)}
        # Build known solution hint budget via inverse clicks (mod)
        budget = max(clicks + 4, int(round(clicks * 2.0)))
        return ld, dyn, budget

    def _board_geom(self):
        s = self.level_data["size"]
        cs = 9 if s == 3 else 7
        w = cs * s
        r0 = 26
        c0 = (64 - w) // 2
        return r0, c0, cs

    def _apply(self, action: int, x: int | None = None, y: int | None = None) -> bool:
        if action != ACT_CLICK or x is None or y is None:
            return False
        ld = self.level_data
        s = ld["size"]
        r0, c0, cs = self._board_geom()
        r = (y - r0) // cs
        c = (x - c0) // cs
        if not (0 <= r < s and 0 <= c < s):
            return False
        b = list(self.dyn["board"])
        for rr, cc in self._stamp_cells(r, c, s, ld["pattern"]):
            b[rr * s + cc] = (b[rr * s + cc] + 1) % ld["mod"]
        self.dyn["board"] = tuple(b)
        return True

    def _is_cleared(self) -> bool:
        return self.dyn["board"] == self.level_data["target"]

    def solve_level(self, idx: int, seed: int):
        """Gaussian elimination over Z_mod (always exact for single/up/cross)."""
        ld, dyn, _ = self._build_level(idx, seed)
        s, mod = ld["size"], ld["mod"]
        n = s * s
        rhs = [(ld["target"][i] - dyn["board"][i]) % mod for i in range(n)]
        # Build augmented matrix [A | rhs]
        mat = []
        for row_i in range(n):
            row = [0] * (n + 1)
            for col_j in range(n):
                rr, cc = divmod(col_j, s)
                if divmod(row_i, s) in self._stamp_cells(rr, cc, s, ld["pattern"]):
                    row[col_j] = 1
            row[n] = rhs[row_i]
            mat.append(row)
        # Gauss-Jordan over GF(mod) (mod is prime: 2 or 3)
        pivots = []
        r_ptr = 0
        for col in range(n):
            piv = None
            for rr in range(r_ptr, n):
                if mat[rr][col] % mod != 0:
                    piv = rr
                    break
            if piv is None:
                continue
            mat[r_ptr], mat[piv] = mat[piv], mat[r_ptr]
            inv = pow(mat[r_ptr][col], mod - 2, mod)
            mat[r_ptr] = [(v * inv) % mod for v in mat[r_ptr]]
            for rr in range(n):
                if rr != r_ptr and mat[rr][col] != 0:
                    f = mat[rr][col]
                    mat[rr] = [(mat[rr][k] - f * mat[r_ptr][k]) % mod for k in range(n + 1)]
            pivots.append((r_ptr, col))
            r_ptr += 1
        xvec = [0] * n
        for rr, col in pivots:
            xvec[col] = mat[rr][n] % mod
        r0, c0, cs = 26, (64 - (9 if s == 3 else 7) * s) // 2, (9 if s == 3 else 7)
        actions = []
        for col, cnt in enumerate(xvec):
            rr, cc = divmod(col, s)
            cx = c0 + cc * cs + cs // 2
            cy = r0 + rr * cs + cs // 2
            for _ in range(cnt):
                actions.append((ACT_CLICK, cx, cy))
        return actions

    def _render_board(self) -> list[list[int]]:
        g = new_grid(0)
        ld = self.level_data
        s = ld["size"]
        colors = (1, 11, 8)  # dark, blue, yellow
        # Top target preview
        tcs = 4
        tr0, tc0 = 8, (64 - s * tcs) // 2
        stroke_rect(g, tr0 - 1, tc0 - 1, s * tcs + 2, s * tcs + 2, 9)
        for r in range(s):
            for c in range(s):
                fill_rect(g, tr0 + r * tcs, tc0 + c * tcs, tcs - 1, tcs - 1, colors[ld["target"][r * s + c]])
        # Main interactive board
        r0, c0, cs = self._board_geom()
        stroke_rect(g, r0 - 1, c0 - 1, s * cs + 2, s * cs + 2, 3)
        for r in range(s):
            for c in range(s):
                fill_rect(g, r0 + r * cs, c0 + c * cs, cs - 1, cs - 1, colors[self.dyn["board"][r * s + c]])
        # Stamp icon on right
        fill_rect(g, 32, 54, 7, 7, 1)
        if ld["pattern"] == "single":
            set_px(g, 35, 57, 5)
        elif ld["pattern"] == "up":
            set_px(g, 35, 57, 5)
            set_px(g, 34, 57, 8)
        else:
            for dr, dc in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
                set_px(g, 35 + dr, 57 + dc, 5 if (dr, dc) == (0, 0) else 8)
        return g
