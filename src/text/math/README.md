# LLaDA-8B-Base on MATH

M1 tests whether a trained value head improves accuracy per unit of total
compute on MATH. The main evaluation uses 200 stratified MATH-500 questions.
Calibration and the optional oracle use a nested 50-question cohort. The
10-question pilot is sampled from the remaining questions. All stages share
a four-shot prompt. Generated solutions stop at the first of `Problem:`,
`<|eot_id|>` or `<|endoftext|>` for grading. Raw evaluations keep the full
token state, decoded completion, extracted answer and stop flag. The asset
and run manifests record the installed `math_verify` version.

## Pin the code before submitting

From the local `sampling` repository, after the M1 commit is on `nam`,
create a detached worktree, package it as a portable one-commit Git
checkout, and transfer the tarball. The portable checkout includes the Git
objects needed to verify `SOURCE_COMMIT` on CECS.

```bash
commit=$(git rev-parse nam)
scratch=$(mktemp -d)
git worktree add --detach "$scratch/worktree" "$commit"
name="sampling-math-$commit"
git init -q "$scratch/$name"
git -C "$scratch/$name" config core.autocrlf false
git -C "$scratch/$name" fetch --depth=1 --no-tags "$scratch/worktree" "$commit"
git -C "$scratch/$name" checkout --detach "$commit"
printf '%s\n' "$commit" > "$scratch/$name/SOURCE_COMMIT"
tar -C "$scratch" -czf "$scratch/$name.tar.gz" "$name"
scp "$scratch/$name.tar.gz" USER@CECS_HOST:~/data/
git worktree remove "$scratch/worktree"
```

On CECS, replace `COMMIT` with the full hash. Keep the checkout immutable.
For source changes, package a new commit and extract it under its own name.
Slurm jobs validate the pinned commit and clean Git status before running,
and keep caches, results and logs outside the checkout.

```bash
name=sampling-math-COMMIT
tar -C "$HOME/data" -xzf "$HOME/data/$name.tar.gz"
export MATH_CODE_ROOT="$HOME/data/$name"
export MATH_OUTPUT_ROOT="$HOME/data/outputs/cecs/math"
export MATH_HF_CACHE="$HOME/data/hf_cache"
mkdir -p "$HOME/data/logs" "$MATH_OUTPUT_ROOT"
jobs="$MATH_CODE_ROOT/src/text/math"
runs="$MATH_OUTPUT_ROOT"
```

The jobs use `$HOME/data/envs/mdmvgb/bin/python`, the `rtx5090` partition
and the `student` QoS. The report uses Matplotlib in that Python environment.
GPU stages request one GPU and 24 GB of host RAM. The default arrays have 20
shards with one active shard per job.

## Submit the reduced grid

Wait for each input-producing job to finish before submitting its consumers.
Replace the job ID placeholders with the actual numeric IDs. The B1 array and
B2 rollout/feature chain can run concurrently.

```bash
# B0 and pilot
sbatch "$jobs/cecs_assets.sbatch"
export MATH_ASSETS="$runs/<assets-id>"
MATH_PILOT_NFE=256 MATH_PILOT_DRAWS=4 sbatch "$jobs/cecs_pilot.sbatch"
export MATH_TIMING="$runs/<pilot-id>/length-256/timing.json"

# B1
MATH_ARMS=base,tlc MATH_DRAWS=8 sbatch "$jobs/cecs_b1.sbatch"

# B2 rollout, features and CPU training
export MATH_ROLLOUT_NFE=32
MATH_TRAIN_PROBLEMS=4096 MATH_ROLLOUT_DRAWS=2 sbatch "$jobs/cecs_b2.sbatch" rollout
MATH_ROLLOUTS="$runs/<rollout-id>" sbatch "$jobs/cecs_b2.sbatch" features --scales 2000 8000 16000
MATH_FEATURES="$runs/<features-id>" sbatch --gres=none --array=0-0 \
    "$jobs/cecs_b2.sbatch" train --scales 2000 8000 16000
training="$runs/<training-id>"
export MATH_VALUE="$training/16000/value.pt"

# B2 guided and final-state scoring can run after the head is trained.
MATH_ARMS=vgb,vgb_momentum,vgb_const MATH_CAPS=64 MATH_DRAWS=2 MATH_VALUE_GAMMA=1 \
    sbatch "$jobs/cecs_b2.sbatch" guided
MATH_BASELINE="$runs/<b1-id>" sbatch "$jobs/cecs_b2.sbatch" score_final

# B3 matched-policy calibration with all three heads
MATH_CALIBRATION_DRAWS=4 \
    MATH_VALUES="$training/2000/value.pt $training/8000/value.pt $training/16000/value.pt" \
    sbatch "$jobs/cecs_b3.sbatch" calibrate

# B4 report with both baseline selection methods, the guided arms, and H2.
sbatch "$jobs/cecs_report.sbatch" "$runs/<b1-id>" "$runs/<scores-id>" \
    "$runs/<guided-id>" "$runs/<calibration-id>"
```

B0 honors `CECS_PROXY_URL`, `MATH_BASE_REVISION`, `MATH_TRAIN_REVISION` and
`MATH_EVAL_REVISION`. It freezes source metadata, file hashes and the Base
checkpoint. Use a fresh B0 directory for M1's disjoint pilot. Subsequent
stages use the local checkpoint and assets in offline mode.

The one-hour pilot runs the CPU tests and uses length 256 with four draws
per problem. It reports Base Pass@1 at 256 and 32 NFE and saves 20 decoded
Base samples to `length-256/pilot_samples.jsonl`. The gate fails below 10%
Base Pass@1 at 256 NFE or above 20% pilot rows with neither a stop marker nor
a `\boxed` command. The paper figure and protocol are recorded in
[report_config.json](report_config.json). The pilot publishes
`length-256/timing.json` once and reuses it on resume. Use that same file for
all evaluated arms and scoring. Raw rows also record measured in-run
denoiser seconds per NFE.

The main decode budget defaults to 256. `MATH_ARMS` and `MATH_CAPS` accept
comma-separated lists. At 256 NFE a guided comparison at cap 128 can be
submitted separately with `MATH_CAPS=128`. `MATH_DRAWS` controls B1 and
guided draws. `MATH_VALUE_GAMMA` defaults to 1 and raises values to that
power inside the walk weighting. The report records the exponent.

## Labels and calibration

B2 selects 4,096 gradeable training problems after deduplicating normalized
problem text and removing overlaps with MATH-500. It draws two Base
trajectories per problem at 32 NFE, alternating 32-token semi-AR blocks
and a full-answer block. Snapshots at mask ratios 0, 0.25, 0.50 and 0.75
share the graded terminal outcome. The pilot's 32-vs-256 result informs
whether to raise `MATH_ROLLOUT_NFE`. Apply the same value to rollout and
calibration.

Feature extraction assigns each training problem to an 80/10/10 hash
split. It produces nested training sets of 2,000, 8,000 and 16,000 states,
plus 2,048 validation and 2,048 test states by default. The frozen backbone
conditions on the same prompt and partial answer and mean-pools visible
answer tokens before EOS. The LayerNorm–MLP heads train on the cached fp16
features with BCE and select the best epoch by validation BCE. Use
`MATH_FEATURE_BATCH` and `MATH_VALUE_EPOCHS` to adjust batching and training.

B3 estimates H2 on the held-out MATH-500 cohort using eight continuations
per partial state. Each continuation calls the Base fill policy with
`round(rollout_nfe * mask_ratio)` steps and the block size that generated the
snapshot. Ratio 0 uses graded correctness and costs zero MC rows. The
report gives AUC, ECE and Spearman overall and by mask ratio for each head.
B3 optionally accepts a process-reward model through
`MATH_PRM=module:factory` or `MATH_PRM=hf-seqcls:/snapshot#1`.

## Walk and compute diagnostics

- H1 reports Base Pass@1 through Pass@8 and headroom at the largest
  available draw count.
- H3 compares VGB with the constant-value walk and paired Base draws. VGB
  and VGB-Momentum use λ=0, and the constant walk scores every state at 0.5
  with zero value-model cost. Each draw logs child-value spread for each
  proposal, revealed and remasked positions, backtracks, empirical
  P(back) per proposal, move rate and terminal accept rate. Terminal
  accept rate is undefined when the walk makes no terminal checks.
- H5 reports paired TLC-minus-Base Pass@k deltas and question-bootstrap
  intervals for k=1–8. The gap ratio is Δ(k)/Δ(1), undefined when Δ(1) is
  zero. The report also records per-position token entropy.

Oracle VGB is optional. It runs only at cap 64 with λ=0 and uses the same
semi-AR MC policy as calibration, with the walk's block size. The optional
stage pairs it with a shortened learned walk. With fewer than 16 walks it
is underpowered and must not be read as evidence for H3. The oracle
caches repeated requests and bills all MC forward rows as model NFE.

```bash
MATH_ORACLE_DRAWS=1 MATH_ORACLE_WALKS=16 MATH_CAPS=64 \
    sbatch "$jobs/cecs_b3.sbatch" oracle
```

`score_final` evaluates the selected head on each saved Base and TLC final
state with one value-model forward per state. The report verifies that each
score matches the state and prompt in B1. Majority vote groups equivalent
boxed answers. RM-BoN selects the candidate with the highest head score.
Both break ties by earliest draw. The JSON and `compute_efficiency.png`
compare their k=1–8 curves with Base Pass@1 and the guided arms.

The value ledger records the scores, extra and reused rows, and elapsed time
for each call. The report adds denoiser NFE and value time in pilot
NFE-equivalents. It charges head training once per question in each curve,
using 1/5,000 of the selected head's total acquisition and training cost in
the amortised view and the full cost in the unamortised view. Headless arms
have zero training cost. JSON also includes inference-only compute and a
full-collection sensitivity. Adjust common compute caps with
`MATH_REPORT_CONFIG` pointing to a copy of the checked-in configuration.

## Resuming

Jobs write atomic task files under `$MATH_OUTPUT_ROOT/<id>/shard-N/tasks/`.
Stage wall seconds and return codes go in `docs/04_runtime_log.md` inside
each run or shard. Slurm stdout goes to `$HOME/data/logs`. Resume with the
original `MATH_RUN_ID`, pinned checkout, stage options and `MATH_SHARDS`,
and select missing array IDs with `--array`. To use five shards from the
start, set `MATH_SHARDS=5` and submit with `--array=0-4%1`. Use a fresh run ID
for protocol changes. Downstream stages check that all source shards have
completed.
