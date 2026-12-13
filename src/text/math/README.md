# LLaDA-8B-Base on MATH

This workstream tests whether a trained value head makes inference with
`GSAI-ML/LLaDA-8B-Base` more compute-efficient on MATH. The primary grid uses
200 stratified MATH-500 questions. The oracle and calibration use a nested
50-question subset. All outputs use the same four worked examples and
last-boxed-answer grader. The grader records whether `math_verify` is available
and otherwise uses normalized LaTeX and exact rational equality.

## Run on CECS

Submit from the sampling repository root. These jobs use
`$HOME/data/envs/mdmvgb/bin/python`, `rtx5090`, and the `student` QoS. GPU
stages request one GPU per job. Array jobs default to 20 shards with one
running shard at a time.

```bash
mkdir -p "$HOME/data/logs"
jobs=src/text/math
runs=outputs/cecs/math
# Set this to a writable cache location with enough quota before B0.
export MATH_HF_CACHE=/path/to/hf_cache

# B0. Wait for each dependency before submitting its consumers.
sbatch "$jobs/cecs_assets.sbatch"
export MATH_ASSETS="$runs/<assets-id>"
sbatch "$jobs/cecs_pilot.sbatch"
export MATH_TIMING="$runs/<pilot-id>/length-256/timing.json"

# B1 can run alongside the B2 data stages.
sbatch "$jobs/cecs_b1.sbatch"

# B2 acquires trajectories, then features, then trains all three heads.
sbatch "$jobs/cecs_b2.sbatch" rollout
export MATH_ROLLOUTS="$runs/<rollout-id>"
sbatch "$jobs/cecs_b2.sbatch" features
export MATH_FEATURES="$runs/<features-id>"
sbatch --gres=none --array=0-0 "$jobs/cecs_b2.sbatch" train
training="$runs/<training-id>"

# Submit one guided grid for each head after training.
for scale in 2000 8000 32000; do
    MATH_VALUE="$training/$scale/value.pt" sbatch "$jobs/cecs_b2.sbatch" guided
done

# B3 shares the same MC targets across the H2 scorers.
export MATH_VALUES="$training/2000/value.pt $training/8000/value.pt $training/32000/value.pt"
sbatch "$jobs/cecs_b3.sbatch" calibrate
MATH_VALUE="$training/32000/value.pt" sbatch "$jobs/cecs_b3.sbatch" oracle

# B4 after the selected sampling and calibration arrays complete.
sbatch "$jobs/cecs_report.sbatch" "$runs/<b1-id>" \
    "$runs/<guided-2000-id>" "$runs/<guided-8000-id>" "$runs/<guided-32000-id>" \
    "$runs/<calibration-id>" "$runs/<oracle-id>"
```

B0 inherits the CECS proxy or uses `CECS_PROXY_URL`. It freezes the checkpoint
and the MATH train and MATH-500 assets, including stable problem IDs, source
metadata and file hashes. Use `MATH_BASE_REVISION`, `MATH_TRAIN_REVISION` and
`MATH_EVAL_REVISION` to pin revisions. The dataset viewer fallback records the
Hub head and hashes the materialized data. Run B0 into a fresh output ID for
the Base-only asset manifest. All later stages use local assets and cache.
The cache precedence is `MATH_HF_CACHE`, `HF_HOME`, then
`$HOME/data/hf_cache`. B0 reports quota and checks space for missing weights.

The pilot has a 30-minute Slurm limit. It runs the unit tests on CPU, then
samples ten fixed questions with two draws each at 256 and 512 answer tokens.
It prints measured 4-shot Base accuracy for each length and writes a paired
backbone timing reference for each length. The default pilot uses 32
denoiser rows per draw. The local references cite the LLaDA paper without its
Base MATH accuracy or protocol. Supply both fields in
[report_config.json](report_config.json) or point `MATH_REPORT_CONFIG` at a
copy. The ±3-point comparison prints when a paper number is supplied. Compare
prompt, dataset, sampling and grading protocols before interpreting the
small-pilot result. The main summary also reports the gate on all Base
questions at the main decode budget.

Use `MATH_LENGTH` consistently across stages if choosing length 512, with the
corresponding pilot timing file. `MATH_BUDGET` defaults to the answer length
for B1, B2 guided and B3 oracle. `MATH_DRAWS` defaults to 16 for the main
grid. Increase it for higher-budget ceilings or for more precise estimates.
B3 defaults to four draws per question for calibration and the oracle.
`MATH_VALUE_DEVICE=cuda` uses the head-training job's GPU if submitted with
its default GPU request.

## Value model and disk use

B2 draws four trajectories per problem on 4,096 stratified MATH train
problems with 32 denoiser rows per trajectory. It excludes ungradeable
references, duplicate problem text and exact normalized problem overlap
with MATH-500. Alternating 32-token blockwise and full-answer low-confidence
trajectories provide some variation in reveal order. Each exact mask ratio
0.25, 0.50 and 0.75 receives the terminal correctness label of its trajectory.
Override collection size with `MATH_ROLLOUT_DRAWS`,
`MATH_TRAIN_PROBLEMS` and `MATH_ROLLOUT_NFE`. Collection must cover the
largest requested scale and both held-out sets.

The feature stage assigns each problem deterministically to train, validation
or test with an 80/10/10 hash split. It extracts all three nested training
scales from one 32,000-state training cache, plus 2,048 states each for
validation and test. The frozen Base forward conditions on the four-shot
prompt and the full partially masked answer. Its final hidden states are
mean-pooled over revealed answer tokens before the first visible EOS. For
states without such tokens the pool uses all answer positions. Pooled
features are stored as fp16 and shared across heads. The job prints expected
payload bytes and remaining bytes before writing. At width 4,096 the default
36,096 vectors take about 282 MiB before serialization metadata. Budget
additional space for rollout files and per-call RM ledgers, particularly
for the guided arrays.

Each scale trains a separate LayerNorm–MLP with BCE and selects the epoch by
validation BCE. The frozen backbone is absent from the training job. Use
`MATH_VALUE_EPOCHS` for head training and `MATH_FEATURE_BATCH` for cache
extraction. Each scale saves `value.pt`, `training.json` and `heldout.jsonl`.
Validation and test reports include ROC AUC, 10-bin ECE, reliability bins
and label counts overall and by mask ratio.

B3 optionally accepts `MATH_PRM=module:factory`. The local factory receives
`device=` and returns a callable that takes `(problem, revealed_text)` and
returns a probability. Revealed spans keep a `[MASK]` separator at gaps.
A local binary Transformers process-reward classifier can also be supplied
as `hf-seqcls:/absolute/snapshot/path#1`, with the positive label index after
the hash. Use the factory for models that require special step delimiters,
prompting or score aggregation. This reference is off by default and runs
only in calibration.

## Compute and hypotheses

- **H1.** Base accuracy is Pass@1. Its headroom is the difference between
  unbiased Pass@16 and Pass@1. The report contains every k from 1 to 16 when
  enough draws are saved.
- **H2.** Calibration scores every head on the same Base snapshots and
  compares it with the success fraction of eight independent full-answer
  low-confidence continuations per state. Metrics include ROC AUC, ECE,
  rank correlation and reliability bins by mask ratio. The 8-step default
  MC continuation budget is configurable via `MATH_MC_STEPS`.
- **H3.** The primary VGB and VGB-Momentum grid uses 64/192 and 128/128
  proposal/completion rows at the 256-row decode budget. BoN splits its
  decode budget across four independently seeded Base candidates and ranks
  their complete states with the same head. Use `MATH_BON_N` to change the
  pool size. Complete states give BoN a mask ratio outside the head's
  training grid. The oracle uses the actual correctness fraction from
  eight seeded Base continuations per queried state. It caches repeated
  queries within the walk and pays the resulting MC rows in model NFE.
  It and the short learned control run four proposal moves by default
  under both draft configurations. Use `MATH_ORACLE_WALKS` to vary the
  short-walk length. This ceiling is conditional on the continuation
  policy, sample size and search horizon. The report logs accept rates,
  backtracks, remask positions, right-then-wrong flips, paired outcome
  changes and the search/completion split.
- **H5.** TLC uses the paper's 0.8 token temperature, 1.0 position temperature
  and 32-token blocks at length 256. The sweep varies position temperature
  over 0.5, 1 and 2 and token temperature over 0.6, 0.8 and 1. The report
  includes paired Pass@k deltas, question-bootstrap intervals, the first
  crossover after a nonpositive Pass@1 delta, distinct correct reasoning
  counts and token entropy by position. [A Tale of Two Temperatures, §4.1](https://arxiv.org/abs/2604.09921)

Every raw output records model NFE, including oracle continuations where
applicable. The learned head reuses the current state's last hidden tensor
from the denoiser when the inputs match. Candidate states without a shared
forward are evaluated in extra RM rows. The ledger records each call's
state count, extra and reused rows, and synchronized wall seconds. Shared
forward overhead is estimated from paired pilot timings. Inference RM
NFE-equivalents are measured RM seconds divided by the pilot's plain
single-row denoiser seconds. Extra RM rows are also reported as counts.

Training NFE-equivalents are measured rollout, feature and head wall seconds
divided by the same reference. A scale charges each rollout used by that
scale once, plus every used feature and the common validation/test cost.
The full collection view additionally charges surplus rollouts and cached
features shared across the sweep. Both costs are reported unamortised and
divided by the number of evaluated questions. The one-time per-question
share is paid once, regardless of k. CPU-head time is counted as elapsed
seconds in the same units.

The report gives ordinary unbiased fixed-k estimates alongside their
measured total compute and evaluates all arms under each common all-in
budget. Under each cap it uses the chronological prefix of whole completed
draws that the cap funds, with zero success for a question with no completed
draw. It reports accuracy, success within budget, Pass@up-to-k on that
prefix, and exact-k estimates on questions that can fund k draws. Compare
the all-question metrics across arms. Use exact-k estimates at caps where
all arms have full k coverage. Sample exhaustion and affordable k coverage
are logged, so a flat curve above the observed draw budget is visible.
The report includes an inference-only view and the full collection
sensitivity. Oracle comparisons use the same 50 questions for all arms.
Set `compute_caps` in the report config to choose common budgets in
NFE-equivalents.

## Resuming and estimating runtime

Each sampling task is an atomic JSONL file and each cached problem is an
atomic fp16 tensor file under `outputs/cecs/math/<id>/shard-N/tasks/`.
Stage wall seconds and return codes go in `docs/04_runtime_log.md` within
the job or shard directory. Slurm stdout goes to `$HOME/data/logs`.
Use the original `MATH_RUN_ID` and original options with
`--array=<missing-shard-ids>` to resume. Keep `MATH_SHARDS` at the original
total. Completed problems and completed head scales are reused. Incomplete
problems restart from the same seeds. Downstream stages check that all shards
have completed. Use a fresh run ID when changing a protocol.

The pilot's wall time should replace these planning estimates. At 30–80 ms
per backbone row, the default B1 sweep is about 41–109 GPU-hours, B2
rollouts about 4.4–11.7, and B2 features about 0.3–0.8 before batching.
The guided grid is about 65–173 GPU-hours per scale at single-row prices
before batching and synchronization effects. B3 calibration is about
0.4–1.0 GPU-hours and the shared-budget oracle diagnostics about 5.2–13.8.
B0, CPU head training, and B4 can use CPU resources.
