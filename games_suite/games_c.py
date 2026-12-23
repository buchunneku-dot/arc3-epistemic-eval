"""Games 11–15. All geometry is (row, column) until the click boundary."""
from __future__ import annotations

from functools import lru_cache
from random import Random
from typing import NamedTuple

from .base import BaseGame
from .palette import (
    ACT_CLICK, ACT_DOWN, ACT_LEFT, ACT_RIGHT, ACT_UNDO, ACT_UP, ACT_USE,
    draw_line, fill_rect, new_grid, set_px, stroke_rect,
)


# Also used by games_d. Cached levels contain only immutable data. In
# particular, undo, reset and a solver for another seed can never share edits.
class _SeededGame(BaseGame):
    num_levels = 6

    @classmethod
    @lru_cache(maxsize=256)
    def _level(cls, idx, seed):
        # Some random geometries don't admit the requested depth. Limit the
        # work even on unlucky seeds, then use a reproducible reserve stream.
        for key in (seed, "reserve"):
            rng = Random(f"{cls.game_id}/{idx}/{key}")
            for _ in range(128):
                level = cls._candidate(idx, rng)
                if level is not None:
                    board, start, moves = level
                    return board, start, tuple(moves)
        raise RuntimeError(f"No certified {cls.game_id} layout for level {idx + 1}")

    def _build_level(self, idx, seed):
        board, start, moves = self._level(idx, seed)
        return board, start, len(moves) + max(4, len(moves) * 4 // 5)

    def solve_level(self, idx, seed):
        return list(self._level(idx, int(seed))[2])


_DIRS = {
    ACT_UP: (-1, 0), ACT_DOWN: (1, 0), ACT_LEFT: (0, -1), ACT_RIGHT: (0, 1),
}


def _key(action):
    return action, None, None


def _blind_win_rate(start, successors, won):
    """For acyclic puzzles, evaluate uniform choice among legal moves.

    Include losing moves (None) in the denominator. This avoids accepting
    easy boards just because a random pixel rarely hits a control.
    """
    @lru_cache(None)
    def visit(state):
        if state is None:
            return 0.0
        if won(state):
            return 1.0
        options = list(successors(state))
        return sum(map(visit, options)) / len(options) if options else 0.0

    rate = visit(start)
    visit.cache_clear()
    return rate


def _click(point):
    r, c = point
    return ACT_CLICK, c, r


def _bfs(start, edges, accept, limit, lower_bound=None):
    """Find a shortest path. A generated target can depend on first-visit depth."""
    parent = {start: None}
    layer = [start]
    for depth in range(limit + 1):
        following = []
        for state in layer:
            if accept(state, depth):
                moves = []
                end = state
                while state != start:
                    state, move = parent[state]
                    moves.append(move)
                return end, moves[::-1]
            if depth < limit and (lower_bound is None or depth + lower_bound(state) <= limit):
                for move, nxt in edges(state):
                    if nxt not in parent:
                        parent[nxt] = state, move
                        following.append(nxt)
        if not following:
            break
        layer = following
    return None


class _Grid(NamedTuple):
    n: int
    pitch: int

    def center(self, cell):
        r, c = cell
        offset = (self.n - 1) * self.pitch // 2
        return 34 - offset + r * self.pitch, 32 - offset + c * self.pitch

    def hit(self, x, y):
        if x is None or y is None:
            return None
        top, left = self.center((0, 0))
        r = (y - top + self.pitch // 2) // self.pitch
        c = (x - left + self.pitch // 2) // self.pitch
        if 0 <= r < self.n and 0 <= c < self.n:
            return r, c
        return None


def _diamond(g, r, c, radius, color):
    for dy in range(-radius, radius + 1):
        width = radius - abs(dy)
        fill_rect(g, r + dy, c - width, 1, 2 * width + 1, color)


def _chip(g, r, c, radius, color):
    """Square with clipped corners, centered on a pixel."""
    fill_rect(g, r - radius, c - radius + 1, 2 * radius + 1, 2 * radius - 1, color)
    fill_rect(g, r - radius + 1, c - radius, 2 * radius - 1, 2 * radius + 1, color)


def _cells(n):
    return [(r, c) for r in range(n) for c in range(n)]


# g11 — A moving skate chips the first crystal it hits, leaving the
# stopping square *before* the crystal. The same run goes farther next time.
class _Rink(NamedTuple):
    grid: _Grid
    rocks: frozenset
    exit: tuple


class GlacierRun(_SeededGame):
    game_id = "g11"
    title = "Glacier Run"
    available_actions = (*_DIRS, ACT_UNDO)
    tags = ("momentum", "breakable-stops", "route-planning")

    @staticmethod
    def _slide(n, rocks, state, direction):
        pos, ice = state
        dr, dc = direction
        r, c = pos
        while True:
            ahead = r + dr, c + dc
            if not (0 <= ahead[0] < n and 0 <= ahead[1] < n) or ahead in rocks:
                return (r, c), ice
            if ahead in ice:
                return (r, c), ice - {ahead} if (r, c) != pos else ice
            r, c = ahead

    @classmethod
    def _candidate(cls, idx, rng):
        n = 8 + idx // 3
        count = 4 + idx // 2
        cells = rng.sample(_cells(n), 1 + count + n * n // 5)
        start = cells[0], frozenset(cells[1:count + 1])
        rocks = frozenset(cells[count + 1:])
        target = 14 + 2 * idx

        def edges(state):
            for action, delta in _DIRS.items():
                yield action, cls._slide(n, rocks, state, delta)

        def accept(state, depth):
            pos, ice = state
            return depth == target and not ice and pos != start[0] and pos not in start[1]

        result = _bfs(start, edges, accept, target)
        if result:
            (end, _), moves = result
            return _Rink(_Grid(n, 54 // n), rocks, end), start, map(_key, moves)

    def _apply(self, action, x=None, y=None):
        b = self.level_data
        nxt = self._slide(b.grid.n, b.rocks, self.dyn, _DIRS[action])
        if nxt == self.dyn:
            return False
        self.dyn = nxt
        return True

    def _is_cleared(self):
        return self.dyn == (self.level_data.exit, frozenset())

    def _render_board(self):
        b = self.level_data
        pos, ice = self.dyn
        g = new_grid()
        p = b.grid.pitch
        h = p // 2
        top, left = b.grid.center((0, 0))
        side = b.grid.n * p
        stroke_rect(g, top - h - 2, left - h - 2, side + 4, side + 4, 11)
        for cell in _cells(b.grid.n):
            r, c = b.grid.center(cell)
            y, x = r - h, c - h
            if cell in b.rocks:
                fill_rect(g, y, x, p, p, 1)
                fill_rect(g, y + 1, x + 1, p - 3, p - 2, 2)
                fill_rect(g, y + 1, x + 1, 1, p - 3, 3)
                continue
            fill_rect(g, y, x, p, p, 4)
            set_px(g, y, x, 3)
            draw_line(g, y + 2, x + 1, y + 1, x + 2, 5)
            if cell == b.exit:
                _chip(g, r, c, h - 1, 0)
                stroke_rect(g, r - h + 1, c - h + 1, 2 * h - 1, 2 * h - 1, 9)
                if ice:
                    fill_rect(g, r, c - 1, 1, 3, 8)
                else:
                    _diamond(g, r, c, 1, 9)
            if cell in ice:
                _diamond(g, r, c, h - 1, 7)
                fill_rect(g, r - 1, c - 1, 3, 3, 7)
                draw_line(g, r + 1, c - 1, r - 1, c + 1, 15)
                set_px(g, r - 1, c - 1, 5)
            if cell == pos:
                if cell == b.exit:
                    stroke_rect(g, y, x, p, p, 8)
                _chip(g, r, c, h - 1, 0)
                _chip(g, r, c, h - 2, 11)
                fill_rect(g, r - 1, c - 1, 1, 3, 5)
                fill_rect(g, r + 1, c - 1, 1, 3, 10)
        return g


# g12 — A pour runs to the physical limit of one of its two tanks.
# Pipes connect neighbours only. Check valves make some transfers irreversible.
class _Tanks(NamedTuple):
    capacity: tuple
    valves: tuple  # -1 west only, 0 both ways, 1 east only
    target: tuple

    def center(self, i):
        return 32 + (2 * i + 1 - len(self.capacity)) * (30 // len(self.capacity))

    def hit(self, x, y):
        if x is not None and y is not None:
            for i, cap in enumerate(self.capacity):
                if abs(x - self.center(i)) <= 4 and 49 - 5 * cap <= y <= 52:
                    return i
        return None


class SluiceRow(_SeededGame):
    game_id = "g12"
    title = "Sluice Row"
    available_actions = (ACT_CLICK, ACT_UNDO)
    tags = ("conservation", "directed-flow", "measurement")

    @staticmethod
    def _pours(capacity, valves, amounts):
        for i, valve in enumerate(valves):
            for a, b in ((i, i + 1), (i + 1, i)):
                if valve and b - a != valve:
                    continue
                amount = min(amounts[a], capacity[b] - amounts[b])
                if amount:
                    after = list(amounts)
                    after[a] -= amount
                    after[b] += amount
                    yield (a, b), tuple(after)

    @classmethod
    def _candidate(cls, idx, rng):
        n = (4, 4, 5, 5, 6, 6)[idx]
        caps = tuple(rng.sample(range(3, 9), n))
        amounts = tuple(rng.randrange(1, cap) for cap in caps)
        valves = [0] * (n - 1)
        for i in rng.sample(range(n - 1), idx // 2):
            valves[i] = rng.choice((-1, 1))
        depth = 5 + idx

        def edges(state):
            return cls._pours(caps, valves, state)

        def accept(state, d):
            # Include a partial measure and at least one transfer through
            # each check valve (net flow across that cut must change).
            return (d == depth and all(a != b for a, b in zip(state, amounts))
                    and any(0 < v < cap for v, cap in zip(state, caps))
                    and all(not v or sum(state[:i + 1]) != sum(amounts[:i + 1])
                            for i, v in enumerate(valves)))

        result = _bfs(amounts, edges, accept, depth)
        if result:
            target, path = result
            b = _Tanks(caps, tuple(valves), target)
            moves = [_click((45, b.center(i))) for pair in path for i in pair]
            return b, (amounts, None), moves

    def _apply(self, action, x=None, y=None):
        b = self.level_data
        i = b.hit(x, y)
        if i is None:
            return False
        water, src = self.dyn
        pours = dict(self._pours(b.capacity, b.valves, water))
        if src == i:
            self.dyn = water, None
        elif (src, i) in pours:
            self.dyn = pours[src, i], None
        elif any(a == i for a, _ in pours):
            self.dyn = water, i
        else:
            return False
        return True

    def _is_cleared(self):
        return self.dyn[0] == self.level_data.target

    def _render_board(self):
        g = new_grid()
        b = self.level_data
        water, src = self.dyn
        reachable = {j for (i, j), _ in self._pours(b.capacity, b.valves, water) if i == src}
        for i, valve in enumerate(b.valves):
            x, y = b.center(i), b.center(i + 1)
            mid = (x + y) // 2
            fill_rect(g, 55, x, 3, y - x + 1, 2)
            fill_rect(g, 56, x, 1, y - x + 1, 3)
            for sign in (-1, 1):
                if valve in (0, sign):
                    c = mid + sign * (3 if not valve else 1)
                    for j in range(3):
                        fill_rect(g, 56 - j, c - sign * j, 2 * j + 1, 1, 7 if valve else 4)
        for i, (cap, v, goal) in enumerate(zip(b.capacity, water, b.target)):
            c = b.center(i)
            top, mark = 50 - cap * 5, 50 - goal * 5
            rim = 5 if i == src else 10 if i in reachable else 3
            fill_rect(g, 51, c - 1, 7, 3, 2)
            fill_rect(g, 51, c, 6, 1, 3)
            fill_rect(g, top, c - 3, cap * 5 + 1, 7, 1)
            fill_rect(g, 50 - 5 * v, c - 3, 5 * v, 7, 11)
            if v:
                fill_rect(g, 50 - 5 * v, c - 3, 1, 7, 10)
                fill_rect(g, 51 - 5 * v, c - 2, 5 * v - 2, 1, 12)
            for j in range(1, cap):
                fill_rect(g, 50 - j * 5, c - 3, 1, 2, 4)
            for side in (-1, 1):
                fill_rect(g, top - 1, c + side * 4, cap * 5 + 3, 1, rim)
            fill_rect(g, 51, c - 4, 1, 9, rim)
            fill_rect(g, top - 1, c - 4, 1, 9, rim)
            color = 9 if v == goal else 8
            fill_rect(g, mark - 1, c + 3, 3, 2, color)
            fill_rect(g, mark, c - 1, 1, 5, color)
            if i == src or i in reachable:
                _diamond(g, top - 4, c, 1, rim)
        return g

# g13 — Jump over a neighbour into a vacant socket. The captured peg's
# movement pattern passes to the jumper. Finish with one peg in the gold rim.
_AXES = tuple(_DIRS.values())
_DIAGONALS = ((-1, -1), (1, -1), (-1, 1), (1, 1))


class _Nest(NamedTuple):
    grid: _Grid
    holes: frozenset
    home: tuple


class LeapMolt(_SeededGame):
    game_id = "g13"
    title = "Leap Molt"
    available_actions = (ACT_CLICK, ACT_UNDO)
    tags = ("capture", "movement-inheritance", "retrograde")

    @staticmethod
    def _jumps(board, pegs, src):
        if src not in pegs:
            return
        r, c = src
        for dr, dc in (_DIAGONALS if pegs[src] else _AXES):
            over = r + dr, c + dc
            dest = r + 2 * dr, c + 2 * dc
            if over in pegs and dest in board.holes and dest not in pegs:
                yield dest, over

    @staticmethod
    def _land(pegs, src, over, dest):
        after = pegs.copy()
        del after[src]
        after[dest] = after.pop(over)
        return tuple(sorted(after.items()))

    @classmethod
    def _candidate(cls, idx, rng):
        n = (5, 5, 6, 6, 7, 7)[idx]
        grid = _Grid(n, 54 // n)
        holes = [p for p in _cells(n) if not all(x in (0, n - 1) for x in p)]
        home = rng.choice(holes)
        b = _Nest(grid, frozenset(holes), home)
        pegs = {home: rng.randrange(2)}
        jumps = []
        changes = 0
        # Split a survivor into jumper and victim. Each forward capture
        # removes exactly one peg and consumes two clicks, proving optimality.
        for _ in range(5 + 2 * idx):
            choices = []
            for end in pegs:
                r, c = end
                for kind, steps in enumerate((_AXES, _DIAGONALS)):
                    for dr, dc in steps:
                        mid = r + dr, c + dc
                        src = r + 2 * dr, c + 2 * dc
                        if (src in b.holes and mid in b.holes
                                and mid not in pegs and src not in pegs):
                            choices.append((src, mid, end, kind))
            if not choices:
                return None
            src, mid, end, kind = rng.choice(choices)
            pegs[mid] = pegs.pop(end)
            pegs[src] = kind
            changes += kind != pegs[mid]
            jumps.append((src, end))
        if changes < 2 or len(set(pegs.values())) < 2:
            return None
        if sum(1 for p in pegs for _ in cls._jumps(b, pegs, p)) < 3:
            return None
        start = tuple(sorted(pegs.items()))

        def captures(items):
            pieces = dict(items)
            for source in pieces:
                for dest, over in cls._jumps(b, pieces, source):
                    yield cls._land(pieces, source, over, dest)

        # Short capture chains can otherwise have many interchangeable
        # orders. Exhaustively screen the small boards where that matters.
        def won(items):
            return len(items) == 1 and items[0][0] == home

        if idx < 3 and _blind_win_rate(start, captures, won) > 0.05:
            return None
        moves = [_click(grid.center(p)) for pair in reversed(jumps) for p in pair]
        return b, (start, None), moves

    def _apply(self, action, x=None, y=None):
        b = self.level_data
        items, src = self.dyn
        pegs = dict(items)
        cell = b.grid.hit(x, y)
        if cell in pegs:
            self.dyn = items, None if src == cell else cell
        else:
            jumps = dict(self._jumps(b, pegs, src))
            if cell not in jumps:
                return False
            self.dyn = self._land(pegs, src, jumps[cell], cell), None
        return True

    def _is_cleared(self):
        pegs, _ = self.dyn
        return len(pegs) == 1 and pegs[0][0] == self.level_data.home

    def _render_board(self):
        g = new_grid()
        b = self.level_data
        items, src = self.dyn
        pegs = dict(items)
        targets = dict(self._jumps(b, pegs, src))
        for cell in b.holes:
            r, c = b.grid.center(cell)
            h = b.grid.pitch // 2
            _chip(g, r, c, h - 1, 1)
            _chip(g, r, c, 2, 2)
            _chip(g, r, c, 1, 0)
            if cell == b.home:
                stroke_rect(g, r - 3, c - 3, 7, 7, 8)
            if cell in pegs:
                kind = pegs[cell]
                _chip(g, r, c, 2, 14 if kind else 10)
                for dr, dc in (_DIAGONALS if kind else _AXES):
                    set_px(g, r + dr, c + dc, 5)
                    set_px(g, r + 2 * dr, c + 2 * dc, 5)
                set_px(g, r, c, 0)
            if cell == src:
                for dr, dc in _AXES:
                    set_px(g, r + 3 * dr, c + 3 * dc, 5)
            elif cell in targets:
                _diamond(g, r, c, 2, 9)
                set_px(g, r, c, 5)
        return g


# g14 — Grow through an entire connected colour in one turn. A flower
# also claims its four neighbours, which can trigger another bloom. Petals
# under the buttons are a finite resource, one per use of that colour.
class _Reef(NamedTuple):
    grid: _Grid
    colors: tuple
    flowers: int
    masks: tuple

    def center(self, i):
        return 56, 32 + 6 * (2 * i + 1 - len(self.masks))

    def grow(self, owned, color):
        n = self.grid.n
        full = (1 << (n * n)) - 1
        west = full // ((1 << n) - 1)
        east = west << (n - 1)

        def neighbours(bits):
            return ((bits & ~west) >> 1 | (bits & ~east) << 1
                    | bits >> n | bits << n) & full

        # Only newly reached flowers emit. All older ones have already
        # claimed their neighbours, so the closure is idempotent.
        frontier = neighbours(owned) & self.masks[color] & ~owned
        while frontier:
            owned |= frontier
            frontier = ((neighbours(frontier) & self.masks[color]
                         | neighbours(frontier & self.flowers)) & ~owned)
        return owned

    def bloom(self, state, color):
        owned, petals = state
        if petals[color]:
            after = self.grow(owned, color)
            if after != owned:
                return after, tuple(p - (j == color) for j, p in enumerate(petals))
        return None


class Sporefront(_SeededGame):
    game_id = "g14"
    title = "Sporefront"
    available_actions = (ACT_CLICK, ACT_UNDO)
    tags = ("territory", "chain-reaction", "resource-planning")
    _palette = (8, 14, 11, 7, 13)

    @classmethod
    def _candidate(cls, idx, rng):
        n = (5, 6, 7, 7, 8, 8)[idx]
        count = 4 if idx < 3 else 5
        root = rng.choice((0, n - 1, n * (n - 1), n * n - 1))
        colors = tuple(rng.randrange(count) for _ in range(n * n))
        flowers = rng.sample([k for k in range(n * n) if k != root], 1 + (idx >= 3))
        masks = tuple(sum(1 << j for j, col in enumerate(colors) if col == i)
                      for i in range(count))
        b = _Reef(_Grid(n, 40 // n), colors, sum(1 << j for j in flowers), masks)
        full = (1 << (n * n)) - 1

        def edges(owned):
            for i in range(count):
                yield i, b.grow(owned, i)

        # Off the flowers' immediate perimeter each remaining colour
        # needs at least one button press, regardless of the path taken.
        free = 0
        for j in flowers:
            r, c = divmod(j, n)
            for dr, dc in _AXES:
                if 0 <= r + dr < n and 0 <= c + dc < n:
                    free |= 1 << (j + n * dr + dc)
        must_cover = [mask & ~free for mask in masks]

        def remaining(owned):
            missing = full ^ owned
            return sum(bool(mask & missing) for mask in must_cover)

        def choices(state):
            owned, petals = state
            if any(not p and mask & ~owned for p, mask in zip(petals, must_cover)):
                return
            for i in range(count):
                nxt = b.bloom(state, i)
                if nxt:
                    yield nxt

        # Solve without limits first. Giving exactly the petals on this
        # shortest path can't create a shorter path, and leaves a witness.
        target = 7 + idx
        result = _bfs(1 << root, edges, lambda s, d: s == full, target, remaining)
        if result:
            _, path = result
            if len(path) == target and len(set(path)) == count:
                start = 1 << root, tuple(path.count(i) for i in range(count))
                if _blind_win_rate(start, choices, lambda s: s[0] == full) <= 0.05:
                    return b, start, [_click(b.center(i)) for i in path]

    def _apply(self, action, x=None, y=None):
        b = self.level_data
        if x is None or y is None or not 51 <= y <= 62:
            return False
        for i in range(len(b.masks)):
            if abs(x - b.center(i)[1]) <= 5:
                nxt = b.bloom(self.dyn, i)
                if nxt is None:
                    return False
                self.dyn = nxt
                return True
        return False

    def _is_cleared(self):
        return self.dyn[0].bit_count() == len(self.level_data.colors)

    def _render_board(self):
        g = new_grid()
        b = self.level_data
        owned, petals = self.dyn
        n, p = b.grid
        for j, color in enumerate(b.colors):
            r, c = b.grid.center(divmod(j, n))
            r -= 6
            h = p // 2
            if owned >> j & 1:
                fill_rect(g, r - h, c - h, p, p, 10)
                _diamond(g, r, c, 1, 9)
                set_px(g, r - 1, c - 1, 5)
            else:
                fill_rect(g, r - h, c - h, p - 1, p - 1, self._palette[color])
                if b.flowers >> j & 1:
                    _diamond(g, r, c, 2, 0)
                    for dr, dc in _AXES:
                        set_px(g, r + dr, c + dc, 5)
        for i, left in enumerate(petals):
            r, c = b.center(i)
            col = self._palette[i]
            _chip(g, r, c, 4, col if left else 2)
            _chip(g, r, c, 2, 0)
            if left:
                _diamond(g, r, c, 1, col)
            for j in range(left):
                set_px(g, 62 - (j // 5) * 2, c + 1 - min(left, 5) + 2 * (j % 5), col)
        return g

# g15 — Thrusters change velocity, not position. Survey each star by
# landing on it, then reach the hangar with both velocity components zero.
class _Orbit(NamedTuple):
    n: int
    rocks: frozenset
    hangar: tuple

    def center(self, cell):
        r, c = cell
        off = 5 * (self.n - 1) // 2
        return 34 - off + 5 * r, 26 - off + 5 * c


class DriftSurvey(_SeededGame):
    game_id = "g15"
    title = "Drift Survey"
    available_actions = (*_DIRS, ACT_USE, ACT_UNDO)
    tags = ("inertia", "braking", "waypoints")
    _thrust = {**_DIRS, ACT_USE: (0, 0)}

    @staticmethod
    def _travel(n, rocks, pos, velocity, impulse):
        dr = max(-2, min(2, velocity[0] + impulse[0]))
        dc = max(-2, min(2, velocity[1] + impulse[1]))
        r, c = pos
        end = r + dr, c + dc
        if not (0 <= end[0] < n and 0 <= end[1] < n) or end in rocks:
            return None
        # At speed two, test both sides of a half-cell midpoint so that
        # reversing the flight tests exactly the same swept cells.
        if max(abs(dr), abs(dc)) == 2:
            for bias in (0, 1):
                if (r + (dr + bias) // 2, c + (dc + bias) // 2) in rocks:
                    return None
        return end, (dr, dc)

    @classmethod
    def _candidate(cls, idx, rng):
        n = 8 + idx // 2
        count = 1 + idx // 2
        cells = rng.sample(_cells(n), 1 + count + n * n // 6)
        rocks = frozenset(cells[count + 1:])
        start = cells[0], (0, 0), frozenset(cells[1:count + 1])
        depth = 11 + 2 * idx

        @lru_cache(None)
        def flights(pos, velocity):
            choices = []
            for action, impulse in cls._thrust.items():
                result = cls._travel(n, rocks, pos, velocity, impulse)
                if result:
                    choices.append((action, *result))
            return choices

        def edges(state):
            pos, velocity, stars = state
            for action, end, speed in flights(pos, velocity):
                yield action, (end, speed, stars - {end})

        def accept(state, d):
            pos, velocity, stars = state
            return (d == depth and velocity == (0, 0) and not stars
                    and pos != start[0] and pos not in start[2])

        result = _bfs(start, edges, accept, depth)
        if result:
            (end, _, _), moves = result
            return _Orbit(n, rocks, end), start, map(_key, moves)

    def _apply(self, action, x=None, y=None):
        b = self.level_data
        pos, velocity, stars = self.dyn
        flight = self._travel(b.n, b.rocks, pos, velocity, self._thrust[action])
        if not flight or flight == (pos, velocity):
            return False
        end, speed = flight
        self.dyn = end, speed, stars - {end}
        return True

    def _is_cleared(self):
        return self.dyn == (self.level_data.hangar, (0, 0), frozenset())

    def _render_board(self):
        g = new_grid()
        b = self.level_data
        pos, velocity, stars = self.dyn
        top, left = b.center((0, 0))
        side = 5 * b.n
        stroke_rect(g, top - 3, left - 3, side + 2, side + 2, 12)
        for cell in _cells(b.n):
            r, c = b.center(cell)
            set_px(g, r, c, 2)
            if cell in b.rocks:
                _chip(g, r, c, 2, 2)
                fill_rect(g, r - 1, c - 1, 2, 2, 3)
                set_px(g, r + 1, c + 1, 1)
            elif cell in stars:
                _diamond(g, r, c, 1, 8)
                set_px(g, r, c, 5)
                for dr, dc in _AXES:
                    set_px(g, r + 2 * dr, c + 2 * dc, 7)
            elif cell == b.hangar:
                stroke_rect(g, r - 2, c - 2, 5, 5, 9 if not stars else 13)
                set_px(g, r, c, 9)
        r, c = b.center(pos)
        dr, dc = velocity
        if dr or dc:
            safe = self._travel(b.n, b.rocks, pos, velocity, (0, 0))
            color = 10 if safe else 6
            for step in range(1, 6):
                y, x = r + dr * step, c + dc * step
                if top - 2 <= y < top - 2 + side and left - 2 <= x < left - 2 + side:
                    set_px(g, y, x, color)
        _diamond(g, r, c, 2 if pos != b.hangar else 1, 11)
        _diamond(g, r, c, 1, 5)
        set_px(g, r, c, 10)
        # The gauge is a 5x5 velocity lattice. Its centre matches the hangar.
        for i in range(-2, 3):
            for j in range(-2, 3):
                set_px(g, 34 + i * 2, 58 + j * 2, 2 if i and j else 3)
        draw_line(g, 34, 58, 34 + dr * 2, 58 + dc * 2, 10)
        stroke_rect(g, 33, 57, 3, 3, 9)
        set_px(g, 34 + dr * 2, 58 + dc * 2, 5)
        for k in range(len(stars)):
            _diamond(g, 23 - k * 5, 58, 1, 8)
        return g
