# Future Plan steps 2 and 3

## Step 2: feedback training versus inference guidance

Use the same 300 GSM8K questions, prompt, seed IDs, batch size 8, 256 tokens,
32-token blocks and 256 model NFE per response as step 1.

| Checkpoint | Base sampler | VGB with the existing train-only verifier |
| --- | --- | --- |
| LLaDA-8B-Instruct | `Base` (step-1 data) | `VGB` (step-1 data) |
| Feedback checkpoint | `Feedback-Base` | `Feedback-VGB` |

The sampler sees the prompt and partial tokens. The evaluator checks the final
answer after generation. A preflight compares model type, tokenizers, chat
templates, mask IDs and the verifier fingerprint before loading model weights.
Each completed arm and seed is saved to the volume so a retry can reuse it.

The [LLaDA 1.5 manifest](../config/text/llada15_vrpo_manifest.json) pins a
public preference optimization checkpoint. The authors report about 405 H100
GPU hours and describe internal training data whose GSM8K test overlap cannot
be verified from the public description. GPU dollars are recorded as unknown.
The manifest's base revision pins the evaluation reference from step 1. The
paper identifies LLaDA-Instruct as the starting model without a Git revision.
The comparison calls this checkpoint **VRPO**. For a strict RLHF comparison,
provide a compatible pinned checkpoint with documented human preference data
using the [manifest template](../config/text/feedback_training_manifest.example.json).
[LLaDA 1.5 paper, Appendix D.3](https://arxiv.org/html/2505.19223#A4.SS3).

An RTX PRO 6000 job can generate the two feedback arms for up to two seeds.
The dispatcher checks current GPU spend and the execution timeout plus one
hour of margin against the $30 workspace cap. Use `--timeout-minutes` to set
the enforced timeout and `--billing-start YYYY-MM-DD` to include prior
billing periods when a run crosses a month boundary. The workspace needs
`outputs/text/paper-vgb/verifier_train.json` in `sampling-data`.

```bash
modal deploy modal/run_paper_vgb.py --profile optimization
MODAL_PROFILE=optimization python modal/dispatch_paper_feedback.py \
  --profile optimization --mode smoke \
  --training-manifest config/text/llada15_vrpo_manifest.json \
  --output-dir outputs/text/future-plan-step2-vrpo-smoke-8 \
  --dispatch-record reports/future-plan-feedback-2026-12-01/vrpo-smoke-dispatch.json
```

The smoke uses the first eight questions and seed 0. For the full comparison,
use `--mode evaluate --first-seed START --seed-count COUNT`, a distinct volume
output path and a distinct dispatch record for the slice. Keep the same
checkpoint manifest in every slice. Download `Feedback-Base/` and
`Feedback-VGB/` into the same local seed roots used for step 1, then merge:

```bash
report=reports/modal-text-2026-11-29
python -m src.text_generation.merge_paper_slices --feedback-comparison \
  --slice "0:1:$report/raw-00-01" \
  --slice "2:3:$report/raw-02-03" \
  --slice "4:5:$report/raw-04-05/shared-gsm8k-300x2-numerical-seeds-04-05-2026-11-29" \
  --slice "6:7:$report/raw-06-07" \
  --output reports/future-plan-feedback-2026-12-01/vrpo-2x2-seeds-00-07.json
```

To evaluate VGB-Momentum on the feedback checkpoint, add `--momentum-only`
to the dispatcher and choose a new output path and dispatch record. This
uses the step-1 VGB-Momentum sampler and writes `Feedback-VGB-Momentum/`.
Download it into the same seed roots. Add `--include-vgb-momentum` to the
merge command and choose a new JSON output to compare all six configurations.

The same dispatcher accepts repeated `--baseline TLC:SEED` and
`--baseline ReMDM-Loop:SEED` arguments. It loads the feedback checkpoint
once per call and saves each sampler and seed independently. It enforces the
workspace cap against the execution timeout and `--margin-minutes`
(60 by default). Add `--include-feedback-baselines` to the merge command
after downloading both new methods into the seed roots. The combined
report compares Pass@8 for the 256-NFE samplers with Pass@4 for the
512-NFE ReMDM-Loop at a common 2,048 model NFE per question.

The summary records Pass@1/4/8, distinct correct reasonings, answer extraction
rate, model NFE, verifier calls and measured generation time. Paired bootstrap
estimates separate the checkpoint change, VGB's effect on each checkpoint,
and their interaction. Model training cost appears once in the manifest.
The older short-prompt pilot is available through `compare_feedback.py`.

## Step 3: controlled maze task

Paths are fixed-length strings of `U`, `D`, `L`, `R`; `?` is a mask. Each case
starts from a shortest path with an early action corrupted and later positions
masked. The verifier computes the exact probability that uniform assignments
to remaining masks reach the goal. It receives the maze map and candidate path,
never a stored target path. Both methods use the same fixed four-action local
denoiser, model NFE cap, verifier-call cap, and cases.

The pure-Python controlled pilot runs immediately:

```bash
python -m src.maze.benchmark --count 20 --size 5 --obstacle-rate 0.2
python -m src.maze.benchmark --count 20 --size 7 --obstacle-rate 0.3 \
  --output outputs/maze/harder
```

It compares a greedy any-position forward/backward candidate walk with a
left-to-right fill/backtrack baseline. The main MDM-VGB experiment calls the
repository's `sample_vgb` implementation, including terminal rejection and
best-state tracking, through a maze adapter:

```bash
python -m src.maze.mdm_vgb --count 20 --size 5 --obstacle-rate 0.2
```

`mdm_vgb.py` requires PyTorch. Both runners write case-level JSONL and a
comparison with goal-reaching rate, path validity, mean excess length among
successful paths, model NFE, and verifier calls. Increase maze size and
obstacle rate when both methods saturate. The denoiser is a fixed heuristic,
so this is a controlled search study, not a learned maze MDM or a GSM8K result.
The checked-in [20-case pilot report](../reports/future-plan-maze-2026-11-27/README.md)
includes both the 5×5 saturation case and the harder 7×7 case.
