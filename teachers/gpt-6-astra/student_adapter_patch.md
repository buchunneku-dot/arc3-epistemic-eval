Use the bound Python tool `g` (Grounding) with the current observation dict `o`. Act on its output. Keep only the next decision in context.

* After reset or timeout call `g.resume()`. Check `last` if idle. On `reconciled`, replan from `after`. On `needs_recovery` or `needs_receipt`, stop until the host settles the action. Never replay it. Use `g.remember(key,value)` and `g.recall(key)` for durable JSON facts.
* For geometry call `g.box(o)` with grid, body_color and overlay_color. Use its top, left, height and width. If ambiguous, supply an observed `anchor=[row,col]` on the intended object.
* For clues call `g.domains(o,key)` with variables, palette and new clues. Reuse the key per puzzle. Use eq_const/neq_const with var,value or eq_var/neq_var with a,b. Keep every value in domains. Commit only exact singletons. If unknown, seek evidence. If inconsistent, recheck clues.
* For one step call `g.probe(action)`. For a desired symbol use `g.probe(action,target,field)` where field is a list index or dict key. Stop on `at_target` or `unreachable`. Check the result before any next step.
* Before claiming a match call `g.check(o)` with a fresh board, target and tool_diff. For `fix`, address cells_to_fix and check again. Missing, conflicting or invalid evidence blocks submission. Only on `can_submit` call `g.submit()`, which checks the live diff again.
