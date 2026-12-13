# LLaDA MATH sampler diagnostics

Run the commands on CECS from the root of the sampling repository. The jobs use
`$HOME/data/envs/mdmvgb/bin/python`, the `rtx5090` partition and the
`student` QoS. Create the Slurm log directory before submitting.

```bash
mkdir -p "$HOME/data/logs"
job_dir=src/text/math
math_out=outputs/cecs/math

# B0. Inherit the CECS proxy or export CECS_PROXY_URL before submitting.
sbatch "$job_dir/cecs_assets.sbatch"
export MATH_ASSETS="$math_out/<assets-job-id>"

# After B0 has completed, run the CPU tests and the 10-question pilot.
sbatch "$job_dir/cecs_pilot.sbatch"

# B1. Base and five TLC settings on the same 200 questions.
sbatch "$job_dir/cecs_b1.sbatch"

# B2. After rollout completion, train and evaluate the verifier on a single GPU.
sbatch "$job_dir/cecs_b2.sbatch" rollout
export MATH_ROLLOUTS="$math_out/<base-rollout-array-id>"
sbatch --array=0-0 "$job_dir/cecs_b2.sbatch" train
export MATH_VERIFIER="$math_out/<base-training-array-id>/verifier.pt"
sbatch "$job_dir/cecs_b2.sbatch" guided

# B3. Calibrate learned values, then compare live MC guidance with its controls.
sbatch "$job_dir/cecs_b3.sbatch" calibrate
sbatch "$job_dir/cecs_b3.sbatch" oracle

# Train a verifier from Instruct rollouts for the matched Instruct repeat.
MATH_MODEL=instruct sbatch "$job_dir/cecs_b2.sbatch" rollout
MATH_ROLLOUTS="$math_out/<instruct-rollout-array-id>" sbatch --array=0-0 "$job_dir/cecs_b2.sbatch" train
MATH_VERIFIER="$math_out/<instruct-training-array-id>/verifier.pt" sbatch "$job_dir/cecs_b3.sbatch" repeat

# Merge after all evaluation and calibration shards have completed.
"$HOME/data/envs/mdmvgb/bin/python" -m src.text.math.diagnostics \
    "$math_out/<B1-array-id>" "$math_out/<B2-guided-array-id>" \
    "$math_out/<B3-calibration-array-id>" "$math_out/<B3-oracle-array-id>" \
    "$math_out/<B3-instruct-repeat-array-id>" --out "$math_out/<B1-array-id>/summary.json"
```

The asset job checks the model snapshot through the existing text downloader.
It saves the 7,500 training rows and all MATH-500 rows with stable IDs.
`eval200.jsonl`, `oracle50.jsonl` and `pilot10.jsonl` are fixed, nested where
applicable, and stratified by subject and level. The asset manifest records
dataset revisions when pinned, the checkpoint path and file hashes. The
dataset-viewer fallback freezes the returned data via hashes and records the
Hub head separately. `MATH_BASE_REVISION`, `MATH_TRAIN_REVISION` and
`MATH_EVAL_REVISION` can pin the source revisions at B0. The Instruct jobs
default to the snapshot pinned in `src/text/cecs_extension.sbatch`. Set
`MATH_INSTRUCT_CHECKPOINT` to another locally cached Instruct snapshot if needed.

The sample stages use 256 generated tokens and 256 denoiser rows per draw by
default. Use `MATH_LENGTH=512` consistently across rollout, training inputs
and evaluation if comparing at 512 tokens. Keep `MATH_DRAWS` identical across
paired arms. The 16-draw default supports all Pass@k values through 16.
Reducing draws leaves Pass@k undefined above the available sample count.
The pilot uses the same ten questions and two draws at each length, with 32
denoiser rows per draw. Set `MATH_PILOT_NFE` to change its budget. The pilot
prints Base Pass@1 as a fraction at each length. If a paper reference has
been verified, set `MATH_PAPER_ACCURACY` for the pilot and pass the same
fraction to the merge command with `--paper-accuracy`. The ±3-point check is
descriptive on this subset and should be interpreted in light of differences
in benchmark, prompt and decode settings. The available local LLaDA citation
does not provide the Base MATH score or the evaluation protocol.

Rollouts default to two traces for each of 512 stratified MATH training
problems, with 64 denoiser rows per trace. Training excludes duplicate
questions, exact overlap with MATH-500 and rows without a reference. Override the defaults with
`MATH_ROLLOUT_DRAWS`, `MATH_TRAIN_PROBLEMS`, `MATH_ROLLOUT_NFE` and
`MATH_VERIFIER_EPOCHS`. Snapshots are taken at mask ratios 0.25, 0.5 and 0.75
using blockwise and full-answer low-confidence trajectories on alternating
draws. They inherit the terminal correctness of their own rollout. The
verifier uses the repository's QM9 Transformer with the question tokens and
generated state as input, sigmoid outputs, MSE, AdamW and gradient clipping.
It reports held-out AUROC overall and at each mask ratio. The validation
split is by problem, so snapshots and repeated draws stay together.

Each task's JSONL is written atomically under
`outputs/cecs/math/<array-or-job-id>/shard-N/tasks/`. Per-stage timings go
under the job or shard's `docs/04_runtime_log.md` using the repository timing
helper. To resume a subset of shards, submit with the same options and
`MATH_RUN_ID=<original-array-id>`, passing `--array=<failed-shard-ids>`.
Keep the original `MATH_SHARDS` value, which defaults to 20. Complete problem
files are reused. A partially computed problem is restarted with the same
seeds. The merge checks the protocol and requires all shards and expected
rows. Use a new job ID when changing the protocol.

## Measurements

- **H1** reports unbiased Pass@1 through Pass@16, with Pass@1 equal to mean
  correct draws per question divided by draws. Headroom is the difference
  between Pass@16 and Pass@1.
- **H2** compares learned scores with the success fraction of eight
  low-confidence continuations on each sampled state. Calibration uses
  `MATH_MC_STEPS=16` by default and also measures the short horizon used by
  the oracle. The report includes trial-level ROC AUC, tied-rank Spearman,
  score variation, reliability bins, ECE and value MSE by mask ratio.
- **H3** uses the existing state-value VGB and VGB-Momentum kernels after a
  blockwise partial draft, then completes with the low-confidence kernel.
  Completion NFE includes draft and tail. Search caps at length 256 are 64
  and 128, with nominal completion budgets of 192 and 128. A transition
  reveals or remasks one token. The resulting mask count always leaves
  enough tokens to spend the remaining completion budget. The log records
  actual search, oracle, completion and learned-verifier costs, move
  acceptance, terminal acceptance when defined, remask positions and
  backward moves. Right-then-wrong counts include lost or invalidated
  complete boxes in the partial trajectory and final answer. The report also
  counts final-answer flips against paired Base draws.
- **H3 oracle** starts from a completed low-confidence draft, remasks eight
  tokens, and compares one VGB transition guided by MC, the learned
  verifier, or a constant. All three evaluate and pay for eight seeded
  continuations at each of the four states queried by the transition. They
  share the same draft, remask positions and denoiser budget. The default
  three-step full-answer MC horizon (`MATH_ORACLE_STEPS`) uses 96 denoiser
  rows, plus one proposal row. At length 256, the draft and tail use 152 and
  7 rows. B3 also runs regular Base and full learned VGB on the same 50
  questions. The late-repair experiment tests a single decision with a
  finite MC sample. Its result has limited reach for long VGB walks.
- **H4** uses the same four worked examples and budgets for both checkpoints
  and applies the chat template to Instruct. It measures the Shannon entropy
  of sampled tokens at each live position with at least two observations,
  per question, and reports how many questions contribute. Normalized,
  nonempty correct reasoning texts count as distinct solutions.
- **H5** uses TLC's paper settings of token temperature 0.8, position
  temperature 1 and 32-token blocks. The sweep varies position temperature
  (0.5, 1, 2) and token temperature (0.6, 0.8, 1). It reports paired
  Pass@k differences, question-bootstrap intervals, and the first k with a
  positive TLC difference after a nonpositive Pass@1 difference.
  [A Tale of Two Temperatures, Section 4.1](https://arxiv.org/abs/2604.09921)

The full grid uses more draws and decoder arms than the eight-draw cost
estimate. Use the pilot's collected wall time and NFE to estimate allocation.
Longer responses can hit the generation limit, especially at 256 tokens.
The symbolic grader uses `math_verify` when available. Its fallback covers
normalized LaTeX and exact rational equality. Review the grader identifier
and completion logs when comparing results.
