# Maze v3 revision 1

The experiment samples the masked model's fixed-ending left-to-right law
conditioned on exact maze validity. A virtual root draws the ending length
from the all-mask EOS scores and each subsequent model distribution is
normalized over U, D, L and R. The exact guide is the unnormalized
conditional success mass computed bottom-up on the enumerated route trie.
The evaluation board range is 200 to 50,000 valid routes for both sizes.

The primary cost is model NFE in units of the board's token horizon H.
The all-mask length row is computed once per board-checkpoint and billed once
to each stream. Lookahead model rows are billed when queried during a stream.
Preparation, exact-oracle construction and ε diagnostics are timed separately.
Adjusted curves add 0.1 or 1 times the number of potential evaluations.
Terminal grades are free and counted. Exclusion applies on the final reveal.

VGB and VGB-Momentum use λ=0 on the prefix tree. The forward edge has mass
p(t|z) times the child value and the reverse edge has mass equal to that
child value. A single chain continues through terminal visits and timeout
windows. The pilot sweeps the between-output timeout at 2H and 8H, and full
uses 8H. A timeout records a failed window and retains the chain. False-zero
prefixes permanently remove their continuation cones for VGB and SMC.
When a noisy guide flips an impossible prefix to positive, its seed value is
the probability of one remaining suffix under uniform four-action fills.
An all-zero sibling law is counted as a stop at total variation distance one.
SMC returns each distinct successful particle in a population, with
multiplicities retained for duplicate counts and fidelity statistics.

CARS learns from rejected mass at the length root and action nodes. At a
terminal parent the first visit can reject the invalid mass before drawing a
valid token. This preserves the original conditional target across lengths.
A learned guide is strictly positive, so CARS with learned pruning has the
same transition law as terminal-only CARS and incurs extra value calls.

The fidelity null is IID samples from π. Its collision test uses the exact
null expectation and variance with a conservative two-sided p-value.
The first-three-move χ² p-value uses the asymptotic reference distribution.
Inspect the reported smallest expected cell count when samples are sparse.
The expected TV uses exact binomial marginal expectations at the observed
sample count. The fidelity results are descriptive for dependent outputs.
The figure bootstraps whole boards within each side, keeping all checkpoints
and draws for a board together. The pilot's single 15×15 board provides timing
and a functional check, with a degenerate board-bootstrap interval.

## Run on CECS

Run these commands from the repository root with the project's CECS
environment. A source export without Git needs a repository-root
`SOURCE_COMMIT` file containing the source revision.

```bash
"$HOME/data/envs/mdmvgb/bin/python" -m unittest src.maze.v3.test_v3
"$HOME/data/envs/mdmvgb/bin/python" -m unittest discover -s tests -p 'test_vgb_terminal.py'
sbatch src/maze/v3/cecs_pilot.sbatch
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

The full array shares `outputs/cecs/maze_v3/eval-<prepared-directory-name>`
by default. Resubmitting with the same prepared and output paths skips complete
units. Set `MAZE_V3_OUTPUT` to reuse a pilot output path across jobs or override
the full evaluation path. Each completed board-checkpoint has an atomic JSON
file under `units/`. The analysis expects every unit in the manifest.

```bash
"$HOME/data/envs/mdmvgb/bin/python" -m src.maze.v3.analysis \
    --input /path/to/evaluation-output --output-dir /path/to/analysis
```
