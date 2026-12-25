# Controlled maze pilot, 27 November 2026

Both methods used the same fixed four-action denoiser, 20 seeded cases per
setting, up to 128 model evaluations and 2,000 online verifier calls per case.
The VGB arm invokes the repository's `sample_vgb` with terminal rejection and
best-state tracking. The other arm fills the first mask and backtracks from
the right on failure. Runs used local CPU PyTorch, with no Modal GPU cost.

| Maze | Method | Goal reaching | Mean excess moves on success | NFE / case | Verifier calls / case |
| --- | --- | ---: | ---: | ---: | ---: |
| 5×5, 20% walls | MDM-VGB | 20/20 | 0.2 | 9.7 | 205.95 |
| 5×5, 20% walls | Left to right | 20/20 | 0.5 | 9.2 | 47.0 |
| 7×7, 30% walls | MDM-VGB | 12/20 | 0.0 | 59.1 | 969.8 |
| 7×7, 30% walls | Left to right | 20/20 | 0.5 | 11.4 | 58.0 |

The larger setting shows a negative result for MDM-VGB under this heuristic
denoiser and these budgets. The verifier computes partial-path feasibility
from the maze, while terminal checks count full-path evaluations. The denoiser
is not trained, and 20 cases are insufficient for a broad performance claim.
`easy/` and `hard/` contain exact cases, per-case rows, and comparison JSON.
