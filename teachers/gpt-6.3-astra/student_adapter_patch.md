Run this before deciding on each supported observation. Skip skill lookup. Reopen the same writable DB path and unique run/level ID after each reset.

```python
from teacher_artifact import Store, guarded_submit
s = Store(db_path, episode_id)
if "targets" in obs:
    result = s.ground(obs, observe=env.observe_symbols,
        step=lambda i: env.step_slot(i, allow_timeout=True), limit=3, seconds=5)
else:
    result = s.ground(obs)
```

Use only current observations. Keep extra facts with s.put(key, value) and s.get(key).

- Grid with body_color and overlay_color. Use returned top, left, height and width. For tied objects supply anchor=[row,col].
- Pass variables, palette and clues each call. Keep all domains. Commit only singletons. Empty domains mean conflicting evidence.
- Probes already act. Resume on more or timeout. Stop on goal or unreachable. For uncertain or drift, check live state and pending intent via s.progress() before further action. Never replay a batch.
- Board, target and tool_diff. On fix change only cells_to_fix to target values and check again. On reobserve refresh all three. Only submit means matched. Route actual submission through guarded_submit(read_fresh_obs, submit), which checks again.
