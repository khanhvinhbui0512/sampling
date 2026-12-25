# Text generation benchmark: GSM8K with LLaDA

For the separate paper-aligned Two-Temperatures, ReMDM Countdown, and shared
GSM8K settings, see [the Modal reproduction guide](../../modal/PAPER_REPRODUCTION.md).
The pipeline below describes the earlier pilot configuration.

This is step 1 of the [18 November Future Plan](../../latex/6afd319822624bda375c71d9/sections/18112026.tex): move the sampler comparison from QM9 to a text task with an exact validity check. The selected task is GSM8K. A generated answer is valid when its extracted final number equals the dataset answer. The same prompt, pretrained `GSAI-ML/LLaDA-8B-Instruct` checkpoint, generation length, token temperature, and sampler forward-pass cap are used for all five methods.

The task choice follows the published evaluations: [ReMDM](https://arxiv.org/html/2503.00307) studies text generation quality and downstream reasoning, while [Two-Temperatures](https://arxiv.org/html/2604.09921) and its [reference code](https://github.com/metodj/2-temps-dLLM) evaluate GSM8K, MATH, HumanEval and MBPP using pass@k and pass@NFE. GSM8K provides an exact check without executing generated programs. This implementation reuses the repository's ReMDM posterior, TLC position sampler, MDM-VGB state-graph sampler, and its momentum variant. The Base decoder is a confidence-based LLaDA decoder, following the [official LLaDA generation example](https://github.com/ML-GSAI/LLaDA/blob/main/generate.py).

## Run

Install the project dependencies in a Python environment with PyTorch, Transformers, Datasets and a suitable GPU for the 8B checkpoint. The model and GSM8K dataset are downloaded by Hugging Face on the first run. Then run from the repository root:

```bash
python -m src.text_generation.run --config config/text/gsm8k_llada.yaml --count 8
```

The config contains a small pilot (`8` questions, `4` samples each). Increase `data.count` for a larger comparison. Set `model.name` to a local copy of the same checkpoint if downloads are unavailable. `--device cpu` requires `model.dtype: fp32` and is generally impractical for the 8B model.

The command writes one JSONL file and one metrics JSON per method plus `comparison.json` under `output_dir`. `pass_at_1` is the fraction of correct draws; `pass_at_k` is the fraction of questions with at least one correct draw among the configured samples. `distinct_valid_reasonings` counts different whitespace/case-normalized correct explanations **within each question**, after removing a trailing final-answer line. It is a lexical diversity measure, not a semantic equivalence test.

`sampler_nfe` counts model evaluations attributable to the sampler, and `verifier_model_nfe` counts completion-model evaluations used by VGB and VGB-Momentum's online verifier. `exact_checks` counts ground-truth answer checks. All methods have the same **sampler** forward-pass cap (`generation.steps`); verifier work is additional and reported explicitly. Wall time is also recorded. The JSONL files retain outputs and per-output costs for later compute-matched analysis.

## VGB feedback protocol

The step-1 VGB verifier estimates the value of a partial response by completing it with the same LLaDA checkpoint and checking the answer. It is an **oracle-feedback setting**: VGB and VGB-Momentum can query the held-out answer during sampling, while Base, ReMDM and TLC only see the answer during final evaluation. Thus their pass@k is not a blind benchmark score comparable to those three methods. Keep `verifier_access` in reports and account for every verifier rollout and model evaluation. The separate [step-2 protocol](../../docs/future_plan_steps_2_3.md) uses a train-only learned verifier and hides test answers from the sampler.

VGB and VGB-Momentum use the first half of the configured sampler steps for their value-guided graph walk, then spend any remaining sampler steps on confidence-based completion of an unfinished state. This keeps the *total* sampler NFE within the same cap as the other methods. `graph_nfe` and `completion_nfe` are recorded per sample. If masks remain, the output is empty and scored invalid. This budgeted completion is a local adaptation of the VGB pipeline, rather than a result reported in the VGB paper. VGB-Momentum uses `chi: 1.0` and a strict graph-step cap. ReMDM's use of LLaDA follows the pretrained-model adaptation; LLaDA does not expose a timestep input, so the ReMDM time parameter controls only the posterior schedule.

Run focused tests with:

```bash
python -m unittest discover -s tests -p 'test_text_generation.py' -v
```

## LLaDA-8B-Base math comparison

The paired Base-checkpoint benchmark supports `gsm8k` (the same 300-question
test subset), `math` (MATH-500), and `aime24` and `aime25` (30 questions,
both exams for each year). It pins the Hugging Face model and dataset
revisions, uses completion-style two-shot prompts, and applies Base, TLC,
ReMDM-Loop, VGB, and VGB-Momentum to identical questions and seed IDs.
Generation limits are 256 tokens for GSM8K and 512 for the competition sets.
ReMDM-Loop uses two model evaluations per token and the other methods use one.
A single verifier fitted on GSM8K train with the Base tokenizer guides VGB
and VGB-Momentum. For MATH-500 and AIME, this measures transfer of the GSM8K
verifier. The reference answer enters the evaluation after sampling.

Deploy `modal/run_math_base.py` in each selected profile. The dispatcher
supports repeated `--dataset NAME[:COUNT]`, `--seed`, and `--method`
options. With `--prepare`, it caches public inputs on CPU. Add
`--train-verifier` on one profile and copy the resulting
`outputs/text/llada-base-math/verifier_train.json` to the same path on
each participating `sampling-data` volume. Use explicit GPU timeouts and
billing start dates to enforce the workspace cap.
For an assignment with cached inputs, `--cached-timeout-seconds` uses a
worker with a 45-second startup limit. The dispatcher reserves 65 seconds
for startup, scale-down, and platform overhead before checking the cap.

After collecting the result directories locally, install
`math-verify[antlr4_13_2]==0.9.0` and run the scorer. Each repeated
`--input` supplies a directory with `<dataset>-<count>/<method>/seed-XX.json`
(or legacy pilot `<dataset>/<method>/seed-XX.json`) files. The scorer requires
the same cohort and the requested draws for all samplers and reports eligible
Pass@k and the success rate at a common model NFE budget.

For resumable and sharded large-cohort runs (`gsm8k:300`, `math:500`), the
runner writes per-batch artifacts under
`<output-dir>/<dataset>-<count>/<method>/seed-XX.batches/batch-SSSS-EEEE.json`
after every batch with deterministic per-batch RNG seeding (keeping batch 0
identical to `seed`). When all batches exist in the same output directory, the
runner merges and verifies them automatically. For slices split across
workspaces via `--question-start` and `--question-end` (batch-aligned), merge
and verify downloaded batch directories before scoring:

```bash
python -m src.text_generation.math_base_benchmark --merge \
  --input ws1/raw --input ws2/raw \
  --dataset math:500 --seed 0 --method ReMDM-Loop \
  --output merged/raw
```

```bash
python -m src.text_generation.math_base_benchmark \
  --input reports/llada-base-math-2026-12-12/raw \
  --input reports/llada-base-math-2026-12-12/backup/raw \
  --dataset gsm8k:8 --dataset math:8 --dataset aime24:8 --dataset aime25:8 \
  --seed 0 --output reports/llada-base-math-2026-12-12/pilot-results.json
```

For the five-seed GSM8K comparison, set an exact budget of 1,024 model
evaluations per question. This gives four draws for the 256-NFE samplers
and two for ReMDM-Loop. Pass@5 measures coverage using all five saved draws.
An explicit `--nfe-budget` must be achievable by every requested sampler
using a whole number of available draws.

```bash
python -m src.text_generation.math_base_benchmark \
  --input reports/llada-base-math-2026-12-12/raw \
  --input reports/llada-base-math-2026-12-12/gsm8k-seed-01/raw \
  --input reports/llada-base-math-2026-12-12/gsm8k-continuation/raw \
  --input reports/llada-base-math-2026-12-12/gsm8k-seed-04/raw \
  --dataset gsm8k:8 --seed 0 --seed 1 --seed 2 --seed 3 --seed 4 \
  --nfe-budget 1024 --output reports/llada-base-math-2026-12-12/gsm8k-seed-04/results.json
```
