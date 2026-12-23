"""Games 16–20. Click coordinates are derived from the same geometry as the art."""
from __future__ import annotations

from math import gcd
from typing import NamedTuple

from .games_c import (
    _DIRS, _Grid, _SeededGame, _bfs, _blind_win_rate, _cells, _chip, _click, _diamond, _key,
)
from .palette import (
    ACT_CLICK, ACT_UNDO, ACT_USE, draw_line, fill_rect, new_grid, set_px, stroke_rect,
)


# g16 — Pop a connected shoal of two or more. Every survivor falls in the
# indicated direction, then the current turns a quarter turn clockwise.
class _Basin(NamedTuple):
    grid: _Grid
    neighbours: tuple
    lanes: tuple

    @classmethod
    def square(cls, n):
        neighbours = []
        for r, c in _cells(n):
            neighbours.append(tuple(
                (r + dr) * n + c + dc for dr, dc in _DIRS.values()
                if 0 <= r + dr < n and 0 <= c + dc < n
            ))
        # Visit the sink end first for stable compaction.
        lanes = []
        for dr, dc in ((1, 0), (0, -1), (-1, 0), (0, 1)):
            order = range(n - 1, -1, -1) if dr + dc > 0 else range(n)
            lanes.append(tuple(tuple(j * n + i if dr else i * n + j for j in order)
                               for i in range(n)))
        return cls(_Grid(n, 44 // n), tuple(neighbours), tuple(lanes))

    def group(self, cells, start):
        color = cells[start]
        found = {start}
        queue = [start]
        for i in queue:
            for j in self.neighbours[i]:
                if j not in found and cells[j] == color:
                    found.add(j)
                    queue.append(j)
        return found

    def drop(self, state, group):
        cells, turn = state
        after = [0] * len(cells)
        for lane in self.lanes[turn]:
            dest = 0
            for j in lane:
                if cells[j] and j not in group:
                    after[lane[dest]] = cells[j]
                    dest += 1
        return tuple(after), (turn + 1) % 4


class TidalShoals(_SeededGame):
    game_id = "g16"
    title = "Tidal Shoals"
    available_actions = (ACT_CLICK, ACT_UNDO)
    tags = ("clusters", "rotating-gravity", "elimination")

    @staticmethod
    def _candidate(idx, rng):
        n = (4, 4, 5, 5, 5, 5)[idx]
        b = _Basin.square(n)
        palette = (11, 8, 14, 9, 7, 13)[:(3, 4, 4, 4, 5, 6)[idx]]
        cells = [*palette, *palette] + rng.choices(palette, k=n * n - 2 * len(palette))
        rng.shuffle(cells)
        start = tuple(cells), rng.randrange(4)
        target = 5 + idx

        def pops(state):
            tiles, _ = state
            seen = set()
            for i, color in enumerate(tiles):
                if color and i not in seen:
                    group = b.group(tiles, i)
                    seen.update(group)
                    if len(group) >= 2:
                        lost = tiles.count(color) - len(group) == 1
                        yield i, None if lost else b.drop(state, group)

        def edges(state):
            return ((i, nxt) for i, nxt in pops(state) if nxt is not None)

        def choices(state):
            return (nxt for _, nxt in pops(state))

        def cleared(state):
            return not any(state[0])

        def remaining(state):
            return len(set(state[0]) - {0})

        # A singleton of any colour can never be removed. Discarding
        # singleton-producing moves in search does not discard any solution.
        result = _bfs(start, edges, lambda s, d: cleared(s), target, remaining)
        if result:
            _, path = result
            if len(path) == target and _blind_win_rate(start, choices, cleared) <= 0.05:
                return b, start, [_click(b.grid.center(divmod(i, n))) for i in path]

    def _apply(self, action, x=None, y=None):
        b = self.level_data
        cell = b.grid.hit(x, y)
        if cell is None:
            return False
        i = cell[0] * b.grid.n + cell[1]
        if not self.dyn[0][i]:
            return False
        group = b.group(self.dyn[0], i)
        if len(group) < 2:
            return False
        self.dyn = b.drop(self.dyn, group)
        return True

    def _is_cleared(self):
        return not any(self.dyn[0])

    def _render_board(self):
        g = new_grid()
        b = self.level_data
        tiles, turn = self.dyn
        p = b.grid.pitch
        h = p // 2
        for i, color in enumerate(tiles):
            r, c = b.grid.center(divmod(i, b.grid.n))
            fill_rect(g, r - h, c - h, p - 1, p - 1, 1)
            if color:
                _chip(g, r, c, h - 1, color)
                for other in b.neighbours[i]:
                    if tiles[other] == color:
                        y, x = b.grid.center(divmod(other, b.grid.n))
                        draw_line(g, r, c, y, x, color)
                fill_rect(g, r - h + 2, c - h + 2, 1, h - 1, 5)
                set_px(g, r + h - 2, c + h - 2, 1)
        # Fixed compass with one lit bank and a smaller preview on the next.
        for j, (dr, dc) in enumerate(((1, 0), (0, -1), (-1, 0), (0, 1))):
            color = 10 if j == turn else 3 if j == (turn + 1) % 4 else 1
            for shift in (-12, 0, 12):
                r, c = 34 + 27 * dr + shift * dc, 32 + 27 * dc + shift * dr
                for k in range(-2, 3):
                    set_px(g, r - abs(k) * dr + k * dc, c - abs(k) * dc + k * dr, color)
                    if j == turn:
                        set_px(g, r - (abs(k) + 1) * dr + k * dc,
                               c - (abs(k) + 1) * dc + k * dr, 5)
        return g


# g17 — Exchange suspended masses. A beam balances on equal moments,
# not equal pip counts. Longer arms multiply the load on that side.
class _Scales(NamedTuple):
    arms: tuple

    def torque(self, weights, row):
        left, right = self.arms[row]
        return left * weights[2 * row] - right * weights[2 * row + 1]

    def pivot(self, row):
        return 10 + (4 - len(self.arms)) * 6 + 14 * row

    def center(self, weights, i):
        row, side = divmod(i, 2)
        torque = self.torque(weights, row)
        tilt = (torque > 0) - (torque < 0)
        arm = self.arms[row][side]
        offset = round(2 * arm / max(self.arms[row])) * tilt
        sign = 1 if side else -1
        return self.pivot(row) + 6 - sign * offset, 32 + sign * 3 * arm

    def solutions(self, remaining, row=0):
        """Enumerate feasible assignments, including equal-ratio alternatives."""
        if not remaining:
            yield ()
            return
        left, right = self.arms[row]
        for a in remaining:
            b, rem = divmod(left * a, right)
            if not rem and a != b and b in remaining:
                for tail in self.solutions(remaining - {a, b}, row + 1):
                    yield a, b, *tail


def _exchanges(start, target):
    # With distinct weights each exchange can split at most one permutation
    # cycle. Fixing a misplaced slot always splits one, meeting that bound.
    weights = list(start)
    swaps = []
    for i, w in enumerate(target):
        if weights[i] != w:
            j = weights.index(w)
            swaps.append((i, j))
            weights[i], weights[j] = weights[j], weights[i]
    return swaps


class Counterpoise(_SeededGame):
    game_id = "g17"
    title = "Counterpoise"
    available_actions = (ACT_CLICK, ACT_UNDO)
    tags = ("lever-arms", "mass", "assignment")

    @staticmethod
    def _candidate(idx, rng):
        n = 6 if idx < 3 else 8
        weights = rng.sample(range(1, n + 1), n)
        arms = []
        for a, b in zip(weights[::2], weights[1::2]):
            unit = gcd(a, b)
            scale = rng.randint(1, 8 // (max(a, b) // unit))
            arms.append((b // unit * scale, a // unit * scale))
        board = _Scales(tuple(arms))
        cycle = rng.sample(range(n), idx + 3)
        for a, b in zip(cycle, cycle[1:]):
            weights[a], weights[b] = weights[b], weights[a]
        if sum(board.torque(weights, i) != 0 for i in range(n // 2)) < min(idx + 2, n // 2):
            return None
        path = min((_exchanges(weights, goal) for goal in board.solutions(set(weights))), key=len)
        if len(path) != idx + 2:
            return None
        moves = []
        start = tuple(weights), None
        for a, b in path:
            # The sockets move when the balance changes.
            moves.extend([_click(board.center(weights, a)), _click(board.center(weights, b))])
            weights[a], weights[b] = weights[b], weights[a]
        return board, start, moves

    def _apply(self, action, x=None, y=None):
        b = self.level_data
        if x is None or y is None:
            return False
        weights, src = self.dyn
        for i in range(len(weights)):
            r, c = b.center(weights, i)
            if abs(r - y) <= 3 and abs(c - x) <= 3:
                if src is None or src == i:
                    self.dyn = weights, i if src is None else None
                else:
                    new = list(weights)
                    new[src], new[i] = weights[i], weights[src]
                    self.dyn = tuple(new), None
                return True
        return False

    def _is_cleared(self):
        b = self.level_data
        return all(b.torque(self.dyn[0], row) == 0 for row in range(len(b.arms)))

    def _render_board(self):
        g = new_grid()
        b = self.level_data
        weights, src = self.dyn
        pips = ((-2, -2), (2, 2), (-2, 2), (2, -2), (0, -2), (0, 2), (-2, 0), (2, 0))
        for row, arms in enumerate(b.arms):
            r = b.pivot(row)
            level = b.torque(weights, row) == 0
            color = 9 if level else 7
            for i in range(3):
                fill_rect(g, r - 1 - i, 32 - i, 1, 2 * i + 1, color)
            for side, length in enumerate(arms):
                i = 2 * row + side
                y, x = b.center(weights, i)
                draw_line(g, r, 32, y - 6, x, 10 if level else 3)
                for j in range(1, length + 1):
                    tick = r + round((y - 6 - r) * j / length)
                    set_px(g, tick + 1, 32 + (3 if side else -3) * j, 5)
                fill_rect(g, y - 6, x, 3, 1, 5)
                _chip(g, y, x, 3, 8 if src == i else 4)
                mass = weights[i]
                if mass % 2:
                    set_px(g, y, x, 0)
                for dr, dc in pips[:mass - mass % 2]:
                    set_px(g, y + dr, x + dc, 0)
            set_px(g, r, 32, color)
        return g


# g18 — Both ends can lead. Feeding a mouth keeps the opposite end
# in place for a turn, permanently extending the obstacle between them.
class _Garden(NamedTuple):
    grid: _Grid
    soil: frozenset

    def advance(self, state, action):
        body, head, food = state
        if action == ACT_USE:
            return body, 1 - head, food
        dr, dc = _DIRS[action]
        r, c = body[-head]
        dest = r + dr, c + dc
        if dest not in self.soil or (dest, 1 - head) in food:
            return None
        grows = (dest, head) in food
        # The trailing mouth may vacate a cell on the very same turn.
        if dest in body and (grows or dest != body[head - 1]):
            return None
        if head:
            body = (body if grows else body[1:]) + (dest,)
        else:
            body = (dest,) + (body if grows else body[:-1])
        return body, head, food - {(dest, head)} if grows else food


class Twinroot(_SeededGame):
    game_id = "g18"
    title = "Twinroot"
    available_actions = (*_DIRS, ACT_USE, ACT_UNDO)
    tags = ("growth", "self-collision", "lead-reversal")
    _mouths = (11, 14)

    @classmethod
    def _candidate(cls, idx, rng):
        n = (7, 7, 7, 8, 8, 9)[idx]
        cells = _cells(n)
        # Begin with a straight three-segment shoot. Keep the entire garden
        # in one component so no fruit gets stranded on an island.
        r, c = rng.randrange(1, n - 1), rng.randrange(1, n - 1)
        dr, dc = rng.choice(tuple(_DIRS.values()))
        body = ((r - dr, c - dc), (r, c), (r + dr, c + dc))
        walls = set(rng.sample([p for p in cells if p not in body], n * n // 3))
        soil = set(body)
        queue = list(body)
        for r, c in queue:
            for dr, dc in _DIRS.values():
                nxt = r + dr, c + dc
                if (0 <= nxt[0] < n and 0 <= nxt[1] < n
                        and nxt not in soil and nxt not in walls):
                    soil.add(nxt)
                    queue.append(nxt)
        if len(soil) < n * n // 2:
            return None
        garden = _Garden(_Grid(n, 54 // n), frozenset(soil))
        fruit = rng.sample(queue[3:], 3 + idx // 2)
        food = frozenset((p, i % 2) for i, p in enumerate(fruit))
        start = body, rng.randrange(2), food
        target = 12 + 2 * idx

        def edges(state):
            for action in (*_DIRS, ACT_USE):
                nxt = garden.advance(state, action)
                if nxt:
                    yield action, nxt

        def remaining(state):
            # Even a trailing end can move at most one cell per step.
            body, head, food = state
            distance = len(food)
            swap = 0
            for (r, c), side in food:
                y, x = body[-side]
                distance = max(distance, abs(r - y) + abs(c - x))
                if side != head:
                    swap = 1
            return distance + swap

        result = _bfs(start, edges, lambda s, d: not s[2], target, remaining)
        if result:
            _, path = result
            if len(path) == target:
                return garden, start, map(_key, path)

    def _apply(self, action, x=None, y=None):
        nxt = self.level_data.advance(self.dyn, action)
        if nxt is None:
            return False
        self.dyn = nxt
        return True

    def _is_cleared(self):
        return not self.dyn[2]

    def _render_board(self):
        b = self.level_data
        g = new_grid()
        body, head, food = self.dyn
        p = b.grid.pitch
        h = p // 2
        for cell in _cells(b.grid.n):
            r, c = b.grid.center(cell)
            if cell in b.soil:
                fill_rect(g, r - h, c - h, p, p, 1)
                set_px(g, r, c, 2)
            else:
                fill_rect(g, r - h, c - h, p - 1, p - 1, 2)
                fill_rect(g, r - h, c - h, 1, p - 1, 10)
                set_px(g, r - h + 1, c - h, 9)
        for cell, side in food:
            r, c = b.grid.center(cell)
            _diamond(g, r, c, 2, self._mouths[side])
            set_px(g, r - 1, c, 5)
            set_px(g, r - 2, c + 1, 9)
        for a, z in zip(body, body[1:]):
            r, c = b.grid.center(a)
            y, x = b.grid.center(z)
            fill_rect(g, min(r, y) - 1, min(c, x) - 1, abs(y - r) + 3, abs(x - c) + 3, 8)
        for cell in body[1:-1]:
            r, c = b.grid.center(cell)
            _chip(g, r, c, h - 1, 7)
            _diamond(g, r, c, 1, 8)
        for side in range(2):
            r, c = b.grid.center(body[-side])
            _chip(g, r, c, h - 1, self._mouths[side])
            if side == head:
                for dr, dc in _DIRS.values():
                    set_px(g, r + dr * h, c + dc * h, 5)
                for dx in (-1, 1):
                    fill_rect(g, r - 1, c + dx, 2, 1, 5)
            else:
                fill_rect(g, r, c - 1, 1, 3, 0)
        return g


# g19 — Flip any packet onto its neighbour. A flip reverses BOTH the
# layer order and the edge notches. Layers already joined never separate.
def _flip(packet):
    return tuple((color, 1 - face) for color, face in reversed(packet))


def _fold(packets, src, dest):
    merged = packets[dest] + _flip(packets[src])
    i = min(src, dest)
    return packets[:i] + (merged,) + packets[i + 2:]


class _Bindery(NamedTuple):
    sample: tuple

    @staticmethod
    def center(n, i):
        pitch = min(12, 50 // n)
        return 37 + (2 * i + 1 - n) * pitch // 2

    @staticmethod
    def width(n):
        return min(9, 50 // n - 1)

    def top(self, height):
        return 59 - height * (50 // len(self.sample))

    def fits(self, packet):
        # Once joined, a packet must be a contiguous piece of the sample,
        # either face up or after a later flip.
        if len(packet) == len(self.sample):
            return packet == self.sample
        inverted = _flip(packet)
        return any(self.sample[i:i + len(packet)] in (packet, inverted)
                   for i in range(len(self.sample) - len(packet) + 1))


class FoldArchive(_SeededGame):
    game_id = "g19"
    title = "Fold Archive"
    available_actions = (ACT_CLICK, ACT_UNDO)
    tags = ("layer-order", "reflection", "adjacency")

    @staticmethod
    def _candidate(idx, rng):
        n = idx + 5
        colors = rng.sample((4, 6, 7, 8, 9, 10, 11, 12, 13, 14), n)
        start = tuple(((color, rng.randrange(2)),) for color in colors)
        packets = start
        moves = []
        deep_folds = 0
        while len(packets) > 1:
            size = len(packets)
            left = rng.randrange(size - 1)
            src = left + rng.randrange(2)
            dest = left + (src == left)
            deep_folds += len(packets[src]) > 1
            for i in (src, dest):
                moves.append(_click((56, _Bindery.center(size, i))))
            packets = _fold(packets, src, dest)
        sample = packets[0]
        if (deep_folds < n // 3 or sum(a == b[0] for a, b in zip(colors, sample)) > n // 2
                or len({face for _, face in sample}) < 2):
            return None
        # Each successful fold needs two selections and reduces the packet
        # count by exactly one, so this construction is also a shortest path.
        return _Bindery(sample), (start, None), moves

    def _apply(self, action, x=None, y=None):
        packets, src = self.dyn
        b = self.level_data
        n = len(packets)
        if x is None or y is None or n < 2:
            return False
        for i, packet in enumerate(packets):
            left = b.center(n, i) - b.width(n) // 2
            arrow = src is not None and abs(src - i) == 1
            top = b.top(len(packet)) - (4 if arrow else 0)
            if left <= x < left + b.width(n) and top <= y <= 61:
                if src is None or abs(src - i) > 1:
                    self.dyn = packets, i
                elif src == i:
                    self.dyn = packets, None
                else:
                    self.dyn = _fold(packets, src, i), None
                return True
        return False

    def _is_cleared(self):
        return self.dyn[0] == (self.level_data.sample,)

    def _packet(self, g, c, packet, w):
        b = self.level_data
        left = c - w // 2
        for j, (col, face) in enumerate(packet, 1):
            top = b.top(j)
            h = b.top(j - 1) - top - 1
            fill_rect(g, top, left, h, w, col)
            side = left + (w - 1 if face else 0)
            fill_rect(g, top + 1, side, h - 2, 1, 0)
            set_px(g, top + 1, c, 5 if col != 4 else 3)

    def _render_board(self):
        g = new_grid()
        b = self.level_data
        packets, src = self.dyn
        n = len(packets)
        w = b.width(n)
        fill_rect(g, 7, 1, 55, 10, 1)
        self._packet(g, 6, b.sample, 7)
        fill_rect(g, 59, 2, 2, 9, 8)
        for j in range(1, len(b.sample) + 1):
            fill_rect(g, b.top(j) + 1, 13, 1, 49, 1)
        for i, packet in enumerate(packets):
            c = b.center(n, i)
            top = b.top(len(packet))
            left = c - w // 2
            self._packet(g, c, packet, w)
            col = 3 if len(packet) == 1 else 9 if b.fits(packet) else 6
            fill_rect(g, 59, left, 2, w, col)
            if src == i:
                stroke_rect(g, top - 1, left - 1, 60 - top, w + 2, 5)
                _diamond(g, top - 4, c, 1, 5)
            elif src is not None and abs(i - src) == 1:
                for k in range(3):
                    fill_rect(g, top - 2 - k, c - k, 1, 2 * k + 1, 8)
        return g


# g20 — The ferry needs a crew of one or two, including on the return.
# Its draft must lie in the current tidal band. Bands cycle on departure.
class _Harbour(NamedTuple):
    masses: tuple
    tides: tuple

    def berth(self, i, bank):
        return 39 + (2 * i + 1 - len(self.masses)) * 5 // 2, 55 if bank else 8

    @staticmethod
    def boat(bank):
        return 39 if bank else 24

    def can_sail(self, crew, phase):
        low, high = self.tides[phase]
        return bool(crew) and low <= sum(self.masses[i] for i in crew) <= high


class MoonFerry(_SeededGame):
    game_id = "g20"
    title = "Moon Ferry"
    available_actions = (ACT_CLICK, ACT_USE, ACT_UNDO)
    tags = ("transport", "periodic-capacity", "scheduling")

    @staticmethod
    def _candidate(idx, rng):
        n = idx + 4
        period = (2, 3, 4, 4, 5, 6)[idx]
        masses = tuple(rng.randint(1, 4) for _ in range(n))
        if len(set(masses)) < 3:
            return None
        banks = [list(range(n)), []]
        loads = [[] for _ in range(period)]
        trips = []
        # Every round trip can net at most one arrival. At least n-1 full
        # outward legs and n-2 one-person returns are needed. This itinerary
        # attains that bound in both departures and individual boardings.
        for t in range(2 * n - 3):
            side = t % 2
            crew = rng.sample(banks[side], 2 - side)
            trips.append((side, crew))
            loads[t % period].append(sum(masses[i] for i in crew))
            for i in crew:
                banks[side].remove(i)
                banks[1 - side].append(i)
        tides = tuple((min(group), max(group)) for group in loads)
        if (len(set(tides)) < min(period, 3)
                or not any(tides[t % period][0] > min(masses) for t in range(1, 2 * n - 3, 2))):
            return None
        harbour = _Harbour(masses, tides)
        moves = []
        for side, crew in trips:
            moves.extend(_click(harbour.berth(i, side)) for i in crew)
            moves.append(_key(ACT_USE))
        return harbour, (frozenset(), 0, 0, ()), moves

    def _apply(self, action, x=None, y=None):
        b = self.level_data
        far, side, phase, crew = self.dyn
        boat = b.boat(side)
        if action == ACT_CLICK:
            if x is None or y is None:
                return False
            for i in range(len(b.masses)):
                if (i in far) != bool(side):
                    continue
                r, c = b.berth(i, side)
                if abs(x - c) <= 6 and abs(y - r) <= 2:
                    if i in crew:
                        crew = tuple(j for j in crew if j != i)
                    elif len(crew) < 2:
                        crew += (i,)
                    else:
                        return False
                    self.dyn = far, side, phase, crew
                    return True
            if abs(x - boat) > 6:
                return False
            for j, i in enumerate(crew):
                if abs(y - (31 + j * 6)) <= 2:
                    self.dyn = far, side, phase, tuple(k for k in crew if k != i)
                    return True
            if not 41 <= y <= 48:
                return False
        if not b.can_sail(crew, phase):
            return False
        self.dyn = far.symmetric_difference(crew), 1 - side, (phase + 1) % len(b.tides), ()
        return True

    def _is_cleared(self):
        return len(self.dyn[0]) == len(self.level_data.masses)

    @staticmethod
    def _passenger(g, r, c, mass):
        color = (11, 10, 13, 7)[mass - 1]
        fill_rect(g, r - 2, c - 5, 4, 11, color)
        fill_rect(g, r - 1, c - 6, 2, 13, color)
        for i in range(mass):
            fill_rect(g, r - 1, c + 2 * i + 1 - mass, 2, 1, 5)

    def _render_board(self):
        g = new_grid()
        b = self.level_data
        far, side, phase, crew = self.dyn
        total = sum(b.masses[i] for i in crew)
        ready = b.can_sail(crew, phase)
        # The white frame advances around a fixed tide table. A second
        # bar underneath the current band shows the selected draft.
        period = len(b.tides)
        for j, (low, high) in enumerate(b.tides):
            x = 28 + (2 * j + 1 - period) * (30 // period)
            fill_rect(g, 9, x, 2, 8, 2)
            fill_rect(g, 9, x + low - 1, 2, high - low + 1, 9 if j == phase else 10)
            for k in range(0, 8, 2):
                set_px(g, 11, x + k, 3)
            if j == phase:
                stroke_rect(g, 7, x - 1, 9, 10, 5)
                fill_rect(g, 13, x, 1, total, 9 if ready else 8)
                if total:
                    set_px(g, 12, x + total - 1, 5)
        fill_rect(g, 17, 15, 46, 34, 1)
        for r in range(20, 63, 7):
            for c in range(17 + (r + phase) % 6, 45, 11):
                fill_rect(g, r, c, 1, 3, 2)
                set_px(g, r - 1, c + 3, 2)
        for i, mass in enumerate(b.masses):
            for bank in range(2):
                r, c = b.berth(i, bank)
                if (i in far) == bool(bank) and i not in crew:
                    self._passenger(g, r, c, mass)
                else:
                    fill_rect(g, r - 2, c - 5, 4, 11, 1)
                    fill_rect(g, r, c - 3, 1, 7, 9 if bank else 2)
        c = b.boat(side)
        for tip in range(4):
            fill_rect(g, 24 + tip, c - 1 - 2 * tip, 1, 3 + 4 * tip, 3)
        fill_rect(g, 28, c - 7, 21, 15, 2)
        fill_rect(g, 49, c - 6, 1, 13, 3)
        fill_rect(g, 50, c - 4, 1, 9, 3)
        for i in range(2):
            r = 31 + i * 6
            fill_rect(g, r - 2, c - 6, 5, 13, 0)
            if i < len(crew):
                self._passenger(g, r, c, b.masses[crew[i]])
        fill_rect(g, 41, c - 6, 7, 13, 9 if ready else 1)
        sign = 1 if side == 0 else -1
        fill_rect(g, 44, c - 3, 1, 7, 5 if ready else 3)
        for i in range(3):
            fill_rect(g, 44 - i, c + (3 - i) * sign, 2 * i + 1, 1, 5 if ready else 3)
        return g
