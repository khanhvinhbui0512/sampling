# Maze v3 revision 3

The experiment samples the masked model's fixed-ending left-to-right law
conditioned on exact maze validity. A virtual root draws the ending length
from the all-mask EOS scores and each subsequent model distribution is
normalized over U, D, L and R. The exact guide is the unnormalized
conditional success mass computed bottom-up on the enumerated route trie.
The evaluation board range is 200 to 50,000 valid routes for both sizes.

The primary cost is model NFE in units of the board's token horizon H.
The all-mask length row is computed once per board-checkpoint and billed once
to each stream. Every stream uses the same state-keyed proposal-row cache,
including CARS. Repeated rows and duplicate states in an SMC batch cost zero
model NFE. The cache-only stop applies at attempt boundaries once 64H
decisions have accumulated without a new model row or a new distinct valid
route. A decision is one plug-in or CARS draw iteration, one VGB transition
step, or one active particle's SMC step. An attempt that adds a row or a
distinct valid route resets the counter.
Preparation, exact-oracle construction and ε diagnostics are timed separately.
Adjusted curves add 0.1 or 1 times `value_calls`, which counts distinct partial
states evaluated by the stream. Lookahead records internal model rows as
`lookahead_rows` through a private verifier proposal. Terminal grades are free
and `terminal_checks` counts distinct terminal states graded by the stream.
Exclusion applies on the final reveal.

VGB and VGB-Momentum use λ=0 on the prefix tree. The forward edge has mass
p(t|z) times the child value and the reverse edge has mass equal to that
child value. A single chain continues through terminal visits and failed
windows of 8H transitions. VGB and SMC initialize the virtual root to one.
False-zero fixed-ending states and action prefixes permanently remove their
continuation cones for VGB and SMC.
When a noisy guide flips an impossible prefix to positive, its seed value is
the probability of one remaining suffix under uniform four-action fills.
The `const` guide equals one on every non-terminal state. An all-zero sibling
law has ε equal to one. For ε_mis, condition the exact sibling law on retaining
its nonzero estimated mass and compute TV against the estimated sibling law.
The table reports how many parents contribute to ε_mis, which is undefined for
parents whose entire true mass is removed.

SMC counts a valid output when a particle completes and a failure when a
particle dies. Each finished population contributes those events to coverage,
valid outputs per model NFE, duplicate share and failure share, including
events before intermediate resampling. Fidelity uses a systematic resample
by the final log-weights. The resample is the identity at equal weights.
A cutoff that interrupts an SMC population counts N failures at that budget
and discards that population's partial results. Other interrupted attempts
count one budget failure.

CARS learns from rejected mass at the length root and action nodes. At a
terminal parent the first visit can reject the invalid mass before drawing a
valid token. This preserves the original conditional target across lengths.
The grid skips CARS with learned pruning because the learned guide is strictly
positive. Terminal-only CARS remains in those cells.

The fidelity null is IID samples from π. Its collision test uses the exact
null expectation and variance with a conservative two-sided p-value.
The first-three-move χ² p-value uses the asymptotic reference distribution.
Inspect the reported smallest expected cell count when samples are sparse.
The expected TV uses exact binomial marginal expectations at the observed
sample count. The fidelity results are descriptive for dependent outputs.
Figures show coverage gains over plain plug-in and the change in each arm's
gain from its own exact-guide result. The paired 95% intervals bootstrap whole
boards within each side, keeping all checkpoints and draws for a board together.
Adjacent panels show the mean observed-to-expected collision ratio and valid
outputs per model NFE. Ratios require a positive expected collision count.
Figures split the q = 0 and q > 0 potentials, using ε and ε_mis respectively.
Scatter markers identify potential families, including for the reference arms.
SMC points below N·H are masked in the figures and retained in the CSVs.
Hollow markers flag points where more than 10% of the streams stopped below
the budget for a reason other than budget exhaustion. The comparison uses
each stream's final model NFE against the point's nominal budget in model rows,
including in adjusted-cost figures. Per-point shares and flags are in the
metric CSVs. `early-stops.csv` reports the pooled share and flag by arm and
budget across the grid and counts each reused control stream once.
The pilot evaluates its 15×15 board at the first checkpoint before the other
board-checkpoint units. Lookahead-8 runs first within that unit, alongside its
comparison cells. The board-bootstrap interval is degenerate for the single
15×15 pilot board.

## Run on CECS

Run these commands from the repository root with the project's CECS
environment. The manifest records the Git revision and dirty flag when
available, then falls back to `SOURCE_COMMIT` or `unknown`. Preparation keys
hash the runtime modules and experiment config. Use revision 3 prepared and
result directories for this protocol.

```bash
"$HOME/data/envs/mdmvgb/bin/python" -m unittest src.maze.v3.test_v3
"$HOME/data/envs/mdmvgb/bin/python" -m unittest discover -s tests -p 'test_vgb_terminal.py'
MAZE_V3_OUTPUT=outputs/cecs/maze_v3/pilot-r3 sbatch src/maze/v3/cecs_pilot.sbatch
sbatch src/maze/v3/cecs_full.sbatch
```

The full preparation job prints its exact `prepared_dir=` path. Use that
path for the evaluation array. Tune shard count and time using the pilot
`timing-*.jsonl` files and their `unit` events.

```bash
export MAZE_V3_PREPARED=/path/printed/by/full/preparation
export MAZE_V3_SHARD_COUNT=64
sbatch --array=0-63%2 src/maze/v3/cecs_full.sbatch
```

The pilot has a 3-hour limit and defaults to `outputs/cecs/maze_v3/pilot-<job-id>`.
Resubmit with the same `MAZE_V3_OUTPUT` path to resume it. The full array shares
`outputs/cecs/maze_v3/eval-<prepared-directory-name>` by default. Resubmitting
with the same prepared and output paths skips complete units. Each completed
board-checkpoint has an atomic JSON file under `units/`. The analysis expects
every unit in the manifest and writes potential diagnostics, early-stop, gain
and metric CSVs, and figures per board size, cost and flip group. The analysis
job requests 32 GB of host memory.

```bash
sbatch src/maze/v3/cecs_analysis.sbatch \
    --input /path/to/evaluation-output --output-dir /path/to/analysis
```

To run the analysis directly in an existing CECS allocation, use the same
arguments.

```bash
"$HOME/data/envs/mdmvgb/bin/python" -m src.maze.v3.analysis \
    --input /path/to/evaluation-output --output-dir /path/to/analysis
```
