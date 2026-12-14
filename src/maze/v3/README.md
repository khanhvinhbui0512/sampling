# Maze v3 revision 5

The target π is the masked model's fixed-ending left-to-right law conditioned
on exact maze validity. The length root reveals the EOS position, and each
subsequent reveal chooses a direction. The exact guide V* is the base model's
probability of completing a valid route from that prefix, computed on the
enumerated route trie. The advisor's count potential is the special case of V*
where the base law is uniform over completions, up to the common normalization
for the remaining length. Both sides use boards with 200 to 50,000 valid routes.

## Matched compute and diagnostics

Budgets are 8H, 32H and 128H, with 128H primary and H the board's token
horizon. Reveals are billed over every draw, particle and chain. Length counts
as one reveal and PAD is free. VGB remasks and direction switches count only
in the decisions sensitivity. SMC charges only the particles with positive
successor mass and preserves completions that precede a budget interruption. A final
charge larger than the remainder binds the budget and records its active
particles as interrupted. Zero root mass and CARS support exhaustion are
reported separately. Memoized model rows, value calls, lookahead rows and
terminal grades are logged. The two adjusted curves add either 0.1 or 1 per
value call to reveal cost.

Whole-law TV `e` is the mean positive deficit of the likelihood ratio over
256 draws from π. An independent 256 plug-in draws estimate failure rate
`w`. Normalizing by the estimated success probability gives the conditional
distortion estimate `d` when there are successes. `m` is π's mass on routes
with zero plug-in probability. Sibling TV ε, conditional sibling TV and sibling
AUC are descriptive. Figures use `e` on the horizontal axis. Positive-q guides
use σ = 1. Flips begin after the first action reveal. H5 uses the
number of valid routes surviving every noisy prefix as the support ceiling and
reports the dead-root share.

VGB runs continuous λ=0 chains in round-robin windows of at most 8H decisions.
Excursion depth is the distance from the previous leaf to the shallowest
prefix reached before the chain next enters a leaf. Leaf re-entry is a return
to the same leaf at the end of an excursion. SMC clone samples live, unfinished
particles uniformly to fill dead slots and omits importance reweighting. CARS
with pruning is a support reference. Its learned-guide cells are redundant
with terminal-only CARS because the learned net is strictly positive.

Fidelity runs on side 10 with draw 0 and targets 512 valid outputs per stream.
The set `F` contains the exact guide and the members of `M` with tuning `d ≥ 0.1`.
Inexact cells use plug-in and SMC(N*). The exact cell also runs the other SMC
populations and descriptive VGB and VGB-Momentum batch means over leaf entries.
SMC samples one completed particle from each live population by softmax of the
final log-weights. Coverage counts every completion before resampling.
Each fidelity stream has a cap of `64 × outputs × H` reveals. A stream that
hits the cap or otherwise misses its output target drops its board from every
arm's paired fidelity statistics. H-F requires at least 75% complete boards.
Outputs include the number of unmatched streams and dropped boards, costs per
output and collision statistics. The first-three-move χ² test pools cells with
expected counts below five.

## Tuning and preregistration

Preparation trains checkpoints 461–463 for 1,200 steps each. The spatial net
uses six maze planes and six residual blocks. Its three sizes see every
prefix of nested sets of 10k, 100k and 1M rollouts, with total training weight
one per rollout. Each minibatch starts with 256 rollouts. Each size early-stops
on separate value-split boards, with a six-epoch cap for the 1M net. The
first fitted-value iteration can optionally be enabled on the prepare job
with `--fitted-value-iteration`. It uses a frozen teacher and exact terminal
grade, with model selection still based on held-out rollout labels.

The tuning array uses 16 hash-disjoint boards per side. It measures exact base
success per checkpoint, guide errors and the coverage sweep. Its merge freezes
`M`, `F`, sampler settings, board count and the preregistration code hash in
`tuning.json`. `M` requires q = 0, β = 1, tuning w ≤ 0.8 and e ≥ 0.05. The merge
aborts if `M` is empty. Learned guides also require at least two learned sizes
whose e lies strictly between lookahead-4 and const, with each size's 95% CI
disjoint from both endpoint CIs. SMC and VGB-Momentum maximize the sweep score
among configurations whose paired 90% exact-guide Δ_rel CI fits inside ±2%.
If none qualify for an arm, the merge flags the fallback and selects the smallest
absolute exact-guide Δ_rel. Vanilla VGB uses the sweep score. The tuning MDE uses
side 10, one-sided α = 0.05 and 80% power to decide between 64 and 128 boards per side.

`prereg-results.json` contains G0, H1, H2, H2s, H3, H-F, L, H4, H5 and E1.
The confirmatory tests use 10,000 paired board resamples with seed 722 and the
same per-board seeds across arms. Preregistration checks the evaluation
manifest's runtime source hash. Side 10 is confirmatory. G0 uses the side-10
fidelity collision, exact-guide band and pooled prefix χ² checks. H1 tests
SMC(N*), VGB(K*) and VGB-Momentum(χ*, K*) at V*, with side 15 reported. H3
requires positive side-10 lower bounds for SMC(N*) in both the lookahead and
noisy-q0 families. Side 15 must show
a positive H2 effect with a one-sided 95% lower bound above zero. The primary
5% estimate and all three checkpoint signs are tested on side 10. H2s keeps
the two alternate SMC population sizes and both VGB variants. H-F tests whether
SMC(N*) has smaller absolute log collision ratio than plug-in over `F`, with
one-sided p < 0.05. The other SMC populations at V* provide point estimates.
The e* fit uses `M ∪ {exact}`. Its isotonic bootstrap interval has an open upper
endpoint when enough resamples never cross 5%.

## Run on CECS

Run from the `sampling/` repository root. Each stage prints `quota -s` and
requires at least 10 GB free against the 80 GB soft quota. The pilot has a
three-hour allocation and uses its own board seed (20261215), one checkpoint,
two tuning boards and one eval board per side, and 32 fidelity outputs per
stream. It runs prepare, two concurrent tuning shards, tune merge, eval,
fidelity, preregistration and analysis. The Slurm log and `pilot-timings.json`
report seconds for the side-15 lookahead-8 cell, one eval unit and one fidelity
unit. A unit is one board and checkpoint. The full-run estimates scale to both
board counts using pilot stage timings, training work and output counts. The
report shows serial and ideal four-way packing estimates, which can differ
from actual GPU-hours when the shards contend for the GPU or full tuning
selects a different fidelity set. Pilot verdicts carry `dry_run: true`.

```bash
mkdir -p "$HOME/data/logs"
"$HOME/data/envs/mdmvgb/bin/python" -m unittest src.maze.v3.test_v3
MAZE_V3_OUTPUT=outputs/cecs/maze_v3/pilot-r5 sbatch src/maze/v3/cecs_pilot.sbatch
```

The full run opens eval boards after the tuning merge. Use one root for the
full chain. Each GPU array task packs four single-threaded shard processes
onto one GPU, with four CPUs and 22 GB RAM. The `%2` limit permits two GPU
array tasks at a time. `MAZE_V3_ARRAY_SIZE` specifies the original number of
array indices, so the shard count is four times that value.

```bash
export MAZE_V3_ROOT=outputs/cecs/maze_v3/full-r5
prep=$(sbatch --parsable src/maze/v3/cecs_prepare.sbatch)
tune=$(MAZE_V3_ARRAY_SIZE=24 sbatch --parsable --dependency=afterok:"${prep%%;*}" --array=0-23%2 src/maze/v3/cecs_tune.sbatch)
merge=$(sbatch --parsable --dependency=afterok:"${tune%%;*}" src/maze/v3/cecs_tune_merge.sbatch)
eval_job=$(MAZE_V3_ARRAY_SIZE=256 sbatch --parsable --dependency=afterok:"${merge%%;*}" --array=0-255%2 src/maze/v3/cecs_full.sbatch)
fidelity=$(MAZE_V3_ARRAY_SIZE=256 sbatch --parsable --dependency=afterok:"${eval_job%%;*}" --array=0-255%2 src/maze/v3/cecs_fidelity.sbatch)
prereg=$(sbatch --parsable --dependency=afterok:"${fidelity%%;*}" src/maze/v3/cecs_prereg.sbatch)
sbatch --dependency=afterok:"${prereg%%;*}" src/maze/v3/cecs_analysis.sbatch
```

The prepare job records the exact prepared directory in `prepared-path.json`.
Preparation resumes at saved checkpoints. Calibration, coverage and fidelity
resume at atomic board-checkpoint files. Resubmit a failed stage with the same
root and submit downstream stages using the new dependency ID. Keep the shard
count fixed when retrying specific array indices. `tuning-timing-*.jsonl` in the
prepared directory and the per-shard eval and fidelity logs contain unit wall
times. The final CPU jobs write `prereg-results.json`, CSVs and figures.
