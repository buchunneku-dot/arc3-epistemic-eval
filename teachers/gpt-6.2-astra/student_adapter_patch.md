In each fresh Python call, load the helper from the benchmark root and reopen the episode.

```python
import sys
sys.path.insert(0, "teachers/gpt-6.2-astra")
import teacher_artifact as g
s = g.StateStore(state_path, episode_id)
```

Reuse the same writable database path and episode ID across calls. Give a reset world a fresh ID.

Before a box, clue or board decision, execute `r = g.ground(obs, s)` on the latest observation. Use the returned box and every value in each domain. If clues conflict, revisit them. For `fix`, repair exactly `cells_to_fix` and check a fresh board. For `reobserve`, refresh the board, target and diff. Only `submit` authorizes a grid submission.

Route every slot action through `g.ground(obs, s, observe=read_symbols, step=step_one)`. Read all live symbols without acting. Step one slot and return its new symbol, or propagate `None` or `TimeoutError` on a lost reply. After a timeout or `paused`, resume through the same store. On `pending`, let the helper read again. Stop if the outcome stays ambiguous. End probing on `at_target`, `unreachable` or `conflict`.
