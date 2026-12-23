"""Base interface for all 64x64 multi-level original benchmark games."""
from __future__ import annotations

import copy
from .palette import ACT_UNDO, draw_progress_bar


class BaseGame:
    game_id: str = ""
    title: str = ""
    available_actions: tuple[int, ...] = ()
    num_levels: int = 6
    tags: tuple[str, ...] = ()

    def __init__(self, seed: int = 0):
        self.seed = int(seed)
        self.level_idx = 0
        self.level_actions = 0
        self.total_actions = 0
        self.cleared: list[dict] = []
        self.state_name = "NOT_FINISHED"
        self.undo_stack: list = []
        self.baselines: list[int] = [20] * self.num_levels
        self.level_data = None
        self.dyn = None
        self.level_budget = 60
        self._load_level(0)

    def _build_level(self, idx: int, seed: int):
        raise NotImplementedError

    def _apply(self, action: int, x: int | None = None, y: int | None = None) -> bool:
        """Mutate self.dyn. Return True if action was valid and counted."""
        raise NotImplementedError

    def _is_cleared(self) -> bool:
        raise NotImplementedError

    def _render_board(self) -> list[list[int]]:
        raise NotImplementedError

    def solve_level(self, idx: int, seed: int) -> list[tuple[int, int | None, int | None]]:
        """Reference solver proving level solvability and computing optimal action count."""
        raise NotImplementedError

    def _load_level(self, idx: int) -> None:
        self.level_idx = idx
        self.level_data, self.dyn, self.level_budget = self._build_level(idx, self.seed)
        self.level_actions = 0
        self.undo_stack = []

    def reset(self) -> list[list[int]]:
        self.state_name = "NOT_FINISHED"
        self.total_actions = 0
        self.cleared = []
        self._load_level(0)
        return self.render()

    def reset_level(self) -> list[list[int]]:
        if self.state_name == "WIN":
            return self.reset()
        self.state_name = "NOT_FINISHED"
        self._load_level(self.level_idx)
        return self.render()

    def render(self) -> list[list[int]]:
        grid = self._render_board()
        draw_progress_bar(grid, self.level_idx, self.num_levels, self.level_actions, self.level_budget)
        return grid

    def step(self, action: int, x: int | None = None, y: int | None = None) -> dict:
        if self.state_name == "WIN":
            return self._snapshot()
        if action == ACT_UNDO and ACT_UNDO in self.available_actions:
            if self.undo_stack:
                self.dyn = self.undo_stack.pop()
                self.level_actions += 1
                self.total_actions += 1
            return self._snapshot()
        if action not in self.available_actions:
            return self._snapshot()

        prev = copy.deepcopy(self.dyn)
        changed = self._apply(action, x, y)
        if changed:
            if ACT_UNDO in self.available_actions:
                self.undo_stack.append(prev)
                if len(self.undo_stack) > 80:
                    self.undo_stack.pop(0)
            self.level_actions += 1
            self.total_actions += 1
            if self._is_cleared():
                self.cleared.append({
                    "level": self.level_idx + 1,
                    "actions": self.level_actions,
                    "baseline": self.level_budget,
                })
                if self.level_idx + 1 >= self.num_levels:
                    self.state_name = "WIN"
                else:
                    self._load_level(self.level_idx + 1)
        return self._snapshot()

    def _snapshot(self) -> dict:
        return {
            "frame": self.render(),
            "level": self.level_idx + 1,
            "num_levels": self.num_levels,
            "level_actions": self.level_actions,
            "total_actions": self.total_actions,
            "state": self.state_name,
            "cleared": list(self.cleared),
            "level_budget": self.level_budget,
        }
