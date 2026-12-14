# Maze v3 revision 4

The target π is the masked model's fixed-ending left-to-right law conditioned
on exact maze validity. The length root reveals the EOS position, and each
subsequent reveal chooses a direction. The exact guide V* is the base model's
probability of completing a valid route from that prefix, computed on the
enumerated route trie. The advisor's count potential is the special case of V*
where the base law is uniform over completions, up to the common normalization
for the remaining length. Both sides use boards with 200 to 50,000 valid routes.

## Matched compute and diagnostics

Primary budgets are 8H, 32H, 128H and 512H, where H is the board's token
horizon. Reveals are billed over every draw, particle and chain. Length counts
as one reveal and PAD is free. VGB remasks and direction switches count only
in the decisions sensitivity. SMC charges a batch of active particles on each
step and preserves completions that precede a budget interruption. A final
batch larger than the remainder binds the budget and records its active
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
are shown separately. Flips begin after the first action reveal. H5 uses the
number of valid routes surviving every noisy prefix as the support ceiling and
reports the dead-root share.

VGB runs continuous λ=0 chains in round-robin windows of at most 8H decisions.
Excursion depth is the distance from the previous leaf to the shallowest
prefix reached before the chain next enters a leaf. Leaf re-entry is a return
to the same leaf at the end of an excursion. SMC clone resamples surviving
particles uniformly to fill dead slots and omits importance reweighting. CARS
with pruning is a support reference. Its learned-guide cells are redundant
with terminal-only CARS because the learned net is strictly positive.

The separate fidelity pass collects 512 valid outputs per full stream. SMC
samples one completed particle from each live population according to the
softmax of its final log-weights. Coverage counts every completion before
resampling. VGB fidelity is descriptive and uses batch means over leaf entries.
Fidelity files include reveal, decision, value-call and memoized row costs per
output. An empty guided support yields an unmatched stream and is visible in
the fidelity summary.

## Tuning and preregistration

Preparation trains checkpoints 461–463 for 1,200 steps each. The spatial net
uses six maze planes and six residual blocks. Its three sizes see every
prefix of nested sets of 10k, 100k and 1M rollouts, with total training weight
one per rollout. Each size early-stops on separate value-split boards. The
first fitted-value iteration can optionally be enabled on the prepare job
with `--fitted-value-iteration`. It uses a frozen teacher and exact terminal
grade, with model selection still based on held-out rollout labels.

Tuning uses 16 hash-disjoint boards per side. It measures exact base success
per checkpoint, guide errors, and the coverage sweep. It freezes `M`, the
H-F potential set, SMC's primary population size, VGB settings, board count
and the preregistration code hash in `tuning.json`. For `M`, q and β refer to
the potential definitions in the hypothesis table. The low/high learned
acceptance endpoints are lookahead-4 and const. The learned gate uses pooled,
side-stratified board intervals and requires two separated learned intervals
between those endpoint intervals. The tuning MDE is the side-10 paired ratio
standard error projected to 64 boards using one-sided α = 0.05 and 80% power.
An empty M leaves the MDE undefined and retains 64 boards per side.

`prereg-results.json` contains G0, H1, H2, H2s, H3, H-F, L, H4, H5 and E1.
The confirmatory tests use 10,000 paired board resamples with seed 722 and the
same per-board seeds across arms. Side 10 is confirmatory. Side 15 must show
a positive H2 effect with a one-sided 95% lower bound above zero. The primary
5% estimate and all three checkpoint signs are tested on side 10. H2s keeps
the two alternate SMC population sizes and both VGB variants. H-F compares the
absolute log of the ratio of pooled observed to expected collision pairs. It
tests SMC against plug-in and the ordering across population sizes on the
frozen distortion set. The isotonic e* interval reports an open upper endpoint
when sufficient bootstrap resamples fail to cross 5%.

## Run on CECS

Run from the `sampling/` repository root. The pilot runs every stage, including
the preregistration dry run and plots. It uses all three checkpoints with two
draw seeds, reduced training and diagnostic samples, two tuning boards and one
eval board per side, and 32 matched fidelity outputs. It runs the side-15
lookahead-8 timing cell first in coverage evaluation. Pilot verdicts carry
`dry_run: true`.

```bash
"$HOME/data/envs/mdmvgb/bin/python" -m unittest src.maze.v3.test_v3
MAZE_V3_OUTPUT=outputs/cecs/maze_v3/pilot-r4 sbatch src/maze/v3/cecs_pilot.sbatch
```

The full run opens eval boards after the tuning freeze. Run each stage below
using one root for the entire run. `afterok` dependencies also wait for every
task in the preceding array. The array limit keeps GPU concurrency at two.

```bash
export MAZE_V3_ROOT=outputs/cecs/maze_v3/full-r4
export MAZE_V3_SHARD_COUNT=256
prep=$(sbatch --parsable src/maze/v3/cecs_prepare.sbatch)
tune=$(sbatch --parsable --dependency=afterok:"${prep%%;*}" src/maze/v3/cecs_tune.sbatch)
eval_job=$(sbatch --parsable --dependency=afterok:"${tune%%;*}" --array=0-255%2 src/maze/v3/cecs_full.sbatch)
fidelity=$(sbatch --parsable --dependency=afterok:"${eval_job%%;*}" --array=0-255%2 src/maze/v3/cecs_fidelity.sbatch)
prereg=$(sbatch --parsable --dependency=afterok:"${fidelity%%;*}" src/maze/v3/cecs_prereg.sbatch)
sbatch --dependency=afterok:"${prereg%%;*}" src/maze/v3/cecs_analysis.sbatch
```

The prepare job records the exact prepared directory in `prepared-path.json`.
Preparation resumes at saved checkpoints. Calibration, coverage and fidelity
resume at atomic board-checkpoint files. Resubmit a failed stage with the same
root and submit downstream stages using the new dependency ID. Keep the shard
count fixed when retrying specific array indices. `tuning-timing.jsonl` in the
prepared directory and the per-shard eval and fidelity logs contain unit wall
times. The final CPU jobs write `prereg-results.json`, CSVs and figures.

Planning estimates are in RTX 5090 GPU-hours. The r3 pilot predates reveal
billing, the spatial value net and matched fidelity, so use the r4 timing
logs to revise these ranges before sizing array tasks.

| Stage | Estimated GPU-hours |
|---|---:|
| Pilot, all stages | 0.5–3 |
| Full preparation | 6–24 |
| Full tuning | 8–24 |
| Full coverage, 64 boards per side | 48–192 |
| Full fidelity, 64 boards per side | 96–384 |
| Preregistration and analysis | 0 |

The coverage and fidelity ranges assume 384 board-checkpoint units. At 128
boards per side, double those ranges. The fidelity estimate depends on how many
potentials qualify in tuning and how often they produce valid outputs.
