# Grounding at the decision point

Historical counts come from the [recorded runtime-scaffolding failures](../../RESULTS.md).

| Observed failure | Mechanism and limit | Falsification check |
|---|---|---|
| Optional skill reads were 0/285. Prompt length rose 92.5% and unseen performance fell 2.44 points. | One required Python call routes the observation. Adoption depends on tool execution. | Count eligible decisions, executed calls and decisions following the output. Zero calls reproduces nonadoption. |
| Dropping an edge gave height 5 instead of 6. | Flood through body and overlay colors. Touching objects with the same labels can merge. | Check exact origin and size across edge orientations and detached decoys. Any discrepancy fails. |
| A single-color guess accompanied an increase from 21 to 58 actions. | Store the clues. Each allowed color needs a complete satisfying assignment. Search can be exponential. | Compare full domains. Count variables missing feasible colors and variables containing unsupported colors. |
| A timeout lost 54 actions. Forgotten cycle history cost 14 unreachable turns. | Journal each intent and reconcile from a live read. Cycle proofs require independent deterministic slots with distinguishable states. An ambiguous outcome stays pending. | Compare physical steps with an uninterrupted twin. Count duplicate steps, repeated discovery and probes after proven closure. Count lost replies separately. |
| A verbal match overrode a two-cell diff. Actions rose from 4 to 14. | Compare every cell and cross-check the tool diff. Mutually stale inputs can agree. | Any positive-diff submission or incorrect repair set fails. |

Pair raw and patched student runs at equal budgets on identical cases. Report prompt characters and the score difference with its game-cluster interval. [Comparison protocol](../../eval/evaluate.py)
