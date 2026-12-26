# Text generation paper settings

The earlier 100-question GSM8K pilot in `reports/modal-text-2026-11-25/` used
64 output tokens, 32 denoising steps, four samples per question, and the first
100 test rows. It is a pilot, not a reproduction of either paper.

## Setting 1: Two-Temperatures, original GSM8K experiment

`run_paper_two_temperatures.py` checks out the authors' code at commit
`23e6d8831c7e81fa98365ebfc4fe123a43280230`. Base runs their
`low_confidence-K256` decoder; TLC runs their `TLC` decoder. The official
loader fixes the same random 300-question GSM8K subset (subsample seed 42),
zero-shot boxed-answer prompt, and answer parser. The code uses
LLaDA-8B-Instruct, 256 output tokens, blocks of 32, token temperature 0.8,
TLC position temperature 1, and 64 seeds per question. Each seed is one
sample per question. The local aggregator reports pass@1/pass@4 using the
unbiased subsampling estimator and checks that every seed has all questions.

Smoke test:

```bash
modal run modal/run_paper_two_temperatures.py \
  --questions 1 --samples 1 --seeds-per-job 1 \
  --methods Base,TLC \
  --output-dir outputs/text/paper-two-temperatures-smoke
```

Full paper protocol (large GPU job; runs in seed chunks and can be resumed
with the same output path):

```bash
modal profile activate rlwithnam
modal deploy modal/run_paper_two_temperatures.py
python modal/dispatch_paper_gsm8k.py \
  --questions 300 --samples 64 --seeds-per-job 4 \
  --methods Base,TLC \
  --output-dir outputs/text/paper-two-temperatures-300x64
```

Results: `paper_comparison.json` and each seed's official
`gsm8k_*_generations.json` under the `sampling-data` Modal volume.
The deployed app keeps queued chunks alive after the CLI exits. Repeating the
dispatch command resumes an interrupted submission from its local manifest.
At most four GPU containers run at once. Use the same arguments with
`--status` to count completed seeds. Once all 64 seeds finish for each method,
use `--summarize` to create `paper_comparison.json`.

## Setting 2: ReMDM, paper Countdown protocol

`run_paper_remdm.py` uses the paper's LLaDA/ReMDM-loop structure: 32-token
answer, 28 initial reveals, 32 loop iterations, one low-confidence token
remasked and one high-confidence masked token revealed per iteration, then
four final reveals. The paper reports 256 Countdown questions, four-shot
prompts, ten samples per question and 20 seeds. The runner supports those
counts, saves every seed separately, and checks arithmetic answers using all
three given numbers exactly once.

The authors publish their LLaDA evaluation code in
[ReMDM-LLaDA](https://github.com/guanghanwang/ReMDM-LLaDA) and the four-shot
prompt and scoring task in their
[lm-evaluation-harness fork](https://github.com/guanghanwang/lm-evaluation-harness/tree/main/lm_eval/tasks/countdown3).
Its task configuration references local Countdown JSON files that are not
bundled in either repository. The local runner currently uses different
prompt wrapping, remasking decisions, and answer checking, so it does **not**
reproduce their reported 45.2%/46.1% scores even if the 256 input rows become
available. Each JSONL row for this runner supplies `id`, `numbers` (three
integers), `target` (integer), and `prompt` (the full four-shot prompt). The
included `config/text/countdown_example.jsonl` is a smoke fixture only.

Smoke test:

```bash
modal run modal/run_paper_remdm.py \
  --count 1 --samples 1 --seeds 1 \
  --dataset-path config/text/countdown_example.jsonl
```

With the original 256-row input in the volume:

```bash
modal volume put sampling-data ./countdown_paper_256.jsonl /datasets/countdown_paper_256.jsonl
modal run modal/run_paper_remdm.py \
  --dataset-path datasets/countdown_paper_256.jsonl \
  --count 256 --samples 10 --seeds 20 --seeds-per-job 1 \
  --output-dir outputs/text/paper-remdm-countdown-256
```

The paper also evaluates TruthfulQA with six-shot prompts and delta ROUGE;
that task is not represented by the Countdown result.

## Setting 3: same GSM8K questions for all three samplers

This extends Setting 1 with `ReMDM-Loop` using the same official 300-question
subset, prompt, parser, 256-token length, 32-token blocks, and token
temperature 0.8. It applies the 32-token ReMDM loop to each block. This is
an adaptation for a paired GSM8K comparison, **not** a ReMDM paper result.
It uses 512 model evaluations per sample versus 256 for Base and TLC, so
compare pass@k together with the recorded NFE.

```bash
modal profile activate rlwithnam
modal deploy modal/run_paper_two_temperatures.py
python modal/dispatch_paper_gsm8k.py \
  --questions 300 --samples 64 --seeds-per-job 4 \
  --methods Base,TLC,ReMDM-Loop \
  --output-dir outputs/text/shared-gsm8k-300x64
```

For a small paired check, use `--questions 1 --samples 1` and omit `--detach`.
The full three-method setting requires roughly 19.7 million model evaluations;
run the smoke first and budget GPU time accordingly.

The 2026-11-27 run on `rlwithnam` uses
`outputs/text/shared-gsm8k-300x64-rlwithnam-2026-11-27` with all three
methods. Its 48 submitted call IDs are in
`reports/modal-text-2026-11-27/shared-gsm8k-dispatch.json`. Check progress:

```bash
python modal/dispatch_paper_gsm8k.py \
  --questions 300 --samples 64 --methods Base,TLC,ReMDM-Loop \
  --output-dir outputs/text/shared-gsm8k-300x64-rlwithnam-2026-11-27 \
  --status
```

After all three methods reach 64 complete seeds, replace `--status` with
`--summarize` to write the paired comparison into the same volume directory.
Use `--check-calls` with the same arguments to inspect the 48 submitted calls;
`--retry-failed` resubmits only failed chunks and records their previous IDs.

### Cost-capped continuation

The `rlwithnam` workspace passed $30 of GPU usage before its full run finished,
so its deployed app was stopped. A separate continuation on `khanhvinhbuilhp`
starts with zero prior GPU usage. It submits one GPU function call, with one
RTX PRO 6000, a seven-hour timeout, and at most one container. The call runs
up to two 300-question seeds per method in order: Base, TLC, ReMDM-Loop. It
commits each seed separately and stops starting new seeds after 5.5 hours.
At $3.03/GPU-hour, seven execution hours plus one hour of startup/idle margin
are $24.24 GPU, below the $30 workspace allowance. The dispatcher rechecks
the workspace's month-to-date GPU usage and current rate before submitting.

```bash
modal profile activate khanhvinhbuilhp
modal deploy modal/run_paper_two_temperatures.py
python modal/dispatch_capped_gsm8k.py
modal app logs sampling-paper-two-temperatures --profile khanhvinhbuilhp --tail 30
modal billing report --for 'this month' --show-resources --profile khanhvinhbuilhp
```

The submitted call ID is saved in
`reports/modal-text-2026-11-27/capped-khanhvinhbuilhp-dispatch.json` to prevent
duplicate submission. This two-seed continuation is a paired partial result;
it cannot estimate the paper's pass@4 or pass@64. The original 300 × 64 ×
three-method protocol needs substantially more than $30 of GPU on one
workspace.

### Seed-sliced continuation on a new workspace

The capped function accepts `first_seed` so a new workspace can run the next
two seeds without repeating earlier generations. Its summary records the
actual seed IDs. For example, after seeds 0–1 finish, run seeds 2–3 on a
workspace with zero month-to-date GPU usage:

```bash
modal profile activate reinforcement
modal deploy modal/run_paper_two_temperatures.py --profile reinforcement
python modal/dispatch_capped_continuation.py \
  --profile reinforcement --first-seed 2 \
  --output-dir outputs/text/shared-gsm8k-300x2-reinforcement-seeds-02-03-2026-11-28
```

The dispatcher rejects duplicate local submissions, active workspace tasks,
and any case where recorded GPU spend plus the seven-hour limit and one-hour
margin exceeds $30 at the current Modal rate. Each workspace has its own
`sampling-data` volume, so paired seed slices must be downloaded and merged
before calculating pass@4 or a larger `pass@k` across workspaces.

Paper sources: [Two-Temperatures](https://arxiv.org/html/2604.09921),
[official code](https://github.com/metodj/2-temps-dLLM/tree/23e6d8831c7e81fa98365ebfc4fe123a43280230),
and [ReMDM](https://arxiv.org/html/2503.00307).
