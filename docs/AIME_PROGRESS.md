# AIME inference-time sampler study: progress

Last updated: 2026-12-31.

**Goal.** Pick a masked diffusion model (MDM) whose AIME accuracy is low but not zero. Build a verifier for it, then compare inference-time samplers (VGB, VGB-Momentum, ReMDM, TLC) on AIME 2024 and 2025. AIME 2024/25 is never used for training or validation.

## 1. Model: SDAR-8B-Chat-b64 (done)

- **Model:** `JetLM/SDAR-8B-Chat-b64`, revision `421b64ca04e1ca4d84faddb0fc7ab89e1dc25066`. This is a block-diffusion MDM.
- **Settings:** block size 64, 64 steps, temperature 0.6, confidence threshold 0.85, `low_confidence_dynamic` remasking, KV cache. The mask token is id 151669.
- **Code:** `src/text_generation/aime_screen.py`.
  - Default mode keeps token parity with the official SDAR generation.
  - `--prompt-style rcd` reproduces the RCD paper protocol.

### Paper reproduction

- **Paper:** RCD, arXiv 2601.22954, Table 1, row "SDAR-8B-b64 Chat".
- **Protocol:** 1024 new tokens, avg@16, lighteval AIME prompt under the chat template.
- **Data:** AIME25 is `yentinglin/aime_2025`.
- **Run:** CECS job 6875, `jobs/cecs_aime_screen.sbatch --rcd`.

| Benchmark | Ours avg@16 | Paper | pass@16 | Parse rate | Truncated at 1024 |
|---|---|---|---|---|---|
| AIME24 | **5.83%** | 5.20% | 5/30 | 0.69 | 0.27 |
| AIME25 | **2.50%** | 2.50% | 5/30 | 0.77 | 0.17 |

- **Verdict:** our numbers match the paper. The AIME24 gap is 0.6 points, about one correct sample out of 480.
- **Scorer:** standalone math-verify. The strict last-`\boxed` grader gives 5.62% / 2.08%. Raw outputs are kept, so the runs can be rescored with the paper's lighteval scorer once it is installed.
- **Spread over questions:** most correct samples come from about 5 questions. Two AIME24 questions contribute 14/16 and 11/16. So differences between samplers will mostly show on a small set of borderline questions.
- **Cost:** mean output about 790 tokens, mean NFE about 240, 4–5 minutes per 5 questions × 16 samples on one RTX 5090.

### Output-length check

- **Run:** VinUni job 71607, one H100. Default SDAR prompt, 8 samples per question.

| Max new tokens | AIME24 avg@8 | AIME24 pass@8 | AIME25 avg@8 | AIME25 pass@8 |
|---|---|---|---|---|
| 2048 | 2.9% | 2/30 | 1.7% | 4/30 |
| 4096 | 2.9% | 2/30 | 1.7% | 4/30 |

- **Result:** going from 2048 to 4096 tokens changes nothing. Samples that are cut off at 2048 are still cut off at 4096 (12–45% per shard), which looks like looping rather than running out of room.
- **Decision:** the sampler study uses 1024 tokens, the paper setting.

## 2. Verifiers (trained and evaluated)

Both verifiers are scored on the same held-out SDAR rollouts: 316 test problems (AIME 1983–2023 and MATH Level 5, no AIME 2024/25), 4 rollouts each at 2,048 tokens. SDAR's mean accuracy on these rollouts is 18.2% (validation 22.9%). The aggregation for each verifier was chosen on the validation split; the test split is reported once.

### A. Public PRM: `Qwen/Qwen2.5-Math-PRM-7B` (revision `0610740…`)

- **Input:** the decoded answer, split into steps at blank lines and joined with `<extra_0>`, as on the model card. Each step gets P(correct). Code: `src/text_generation/sdar_value/prm.py`.
- **Sanity check:** a correct toy solution scores ≥ 0.999 on every step. In a wrong one, the wrong step scores 0.026.
- **Finished answers:**

| Aggregate | Val AUROC | Val ECE | Test AUROC | Test ECE |
|---|---|---|---|---|
| min step | 0.837 | 0.064 | 0.829 | 0.062 |
| last step | **0.888** | 0.370 | **0.869** | 0.411 |
| mean | 0.864 | 0.547 | 0.855 | 0.589 |
| product | 0.869 | **0.085** | 0.858 | **0.064** |

- **Which aggregate:** use the last step to rank answers, and the product as a calibrated probability.
- **Limit:** these scores are for finished answers only. Partly decoded states are tested in the sampler pilot.

### B. Our own: SDAR value head (MDM-VGB recipe)

- **Code:** `src/text_generation/sdar_value/` (`data`, `collect`, `features`, `train`). Protocol `sdar-8b-value-v2`.
- **Data:**
  - 2,994 problems (2,368 train / 310 val / 316 test, split by id hash).
  - 4 rollouts each.
  - Snapshots: every clean block boundary, plus 8 of SDAR's own intermediate denoising states, evenly spaced with MDM-VGB's `_snapshot_indices` rule.
  - Labels: final correctness of the rollout.
  - Recording the states leaves generation unchanged: it was checked token for token (16/16 rollouts).
- **Model:** LayerNorm + 2-layer MLP on frozen SDAR hidden states (8,192 dims). Sigmoid output, MSE loss, no class reweighting, AdamW at lr 1e-4, checkpoint chosen by lowest validation MSE. This is the MDM-VGB recipe (`MDM-VGB/src/tasks/*/train_verifier.py`).
- **Learning rate:** at lr 1e-3, sigmoid + MSE saturated from the first epoch and predicted 0 everywhere. At the paper's lr 1e-4 it trains normally. The best epoch was 2, with validation MSE 0.106 and AUROC 0.841. 1e-4 is now the default.
- **Test snapshots (28,998 states):**

| State | Visible answer | AUROC | ECE |
|---|---|---|---|
| clean boundary | 0–25% | 0.806 | 0.066 |
| clean boundary | 75–100% | 0.880 | 0.040 |
| mid-denoising (VGB-like) | 0–25% | 0.835 | 0.028 |
| mid-denoising | 75–100% | 0.870 | 0.056 |
| all | | **0.858** | **0.044** |

  The visible-length baseline reaches AUROC 0.672, so the head carries far more signal than answer length.
- **BCE ablation (lr 1e-4):** best validation AUROC 0.842, test best-of-4 20.3%. This is about the same as MSE.

### Best-of-4 on the test split (pick 1 of 4 rollouts per problem)

| Method | Accuracy |
|---|---|
| mean of one rollout | 18.2% |
| value head (MSE) | 21.2% |
| majority vote | 24.7% |
| PRM, last step | **27.8%** |
| PRM, last-step weighted vote | 28.8% |
| oracle (any of 4 correct) | 32.9% |

**Reading.** The value head is well calibrated and already informative early in decoding. However, much of its AUROC comes from telling easy problems from hard ones. Inside a single problem, it ranks rollouts worse than majority vote. The PRM ranks rollouts within a problem better (+3.1 points over majority vote). For VGB, which compares states of the same problem, the PRM is the primary verifier, and the value head is a comparison arm. A constant-value VGB is a control.

## 3. Partial-state verifier gate (completed)

Both verifiers were evaluated at approximately half visibility using 316 held-out problems and four rollouts per problem. The gate requires at least 0.55 within-problem AUROC and complete score coverage. CECS job `7029` passed all 57 CPU tests. The gate ran on one Modal H100 from commit `10c5d57`. [Modal run](https://modal.com/apps/thomasdavid0917/main/ap-SBkYLFezqjTWRDrfxiRT9t)

| Score at half visibility | Rollouts scored | Correct/incorrect pairs | Within-problem AUROC (95% CI) | Gate |
|---|---:|---:|---:|---|
| Qwen PRM product, text prefix | 1,264 / 1,264 | 280 | **0.620** (0.541–0.694) | Passed |
| Custom value head, recorded masked state | 1,163 / 1,264 | 254 | **0.555** (0.470–0.641) | Inconclusive |

Qwen passes for prefix ranking. Check its ability to distinguish live proposals in the pilot. The custom head remains exploratory because 101 rollouts lacked a recorded masked state within ten percentage points of half visibility.

## 4. Validation pilot and AIME queue

The 20-question, four-draw validation pilot finished. CECS job `7030` validated all 1,120 measured rollouts and confirmed token parity for the 80 shared Base and reranking draws. At search budget 128, Qwen-guided VGB averaged **67.50%** accuracy and **315.56** forward-equivalents, while Base averaged **73.75%** and **116.95**. The pilot fixed TLC at 24 and 39 steps and PRM reranking at k = 2 and k = 3 for search budgets 64 and 128, respectively. The Qwen-guided cost relative to Base and the constant-value control is measured again on AIME; matched-compute claims depend on the realized ratios.

The AIME24/25 grid uses 1,024 tokens and 16 draws per arm. VinUni accepted the first 16 arrays, `72189`–`72204`, and then accepted the remaining 12 as slots opened under the site's 100-task submission limit. This batch uses code `10c5d57`, the frozen pilot cost matches, and the complete held-out verifier report. CPU job `72384` depends on both streams and will produce the paired analysis with avg@n, unbiased pass@k, maj@k, parse and truncation rates, NFE, verifier calls, wall time, and paired intervals.

## 5. Verified AIME results through the BoN check

VinUni job `72385` verified all 960 Base candidates and their token-identical reranker runs. The Base, Qwen BoN, Qwen-guided VGB and constant-value VGB results cover both years, with the search arms complete at S = 64 and 128. At the 31 December snapshot, 12 of 28 arrays had finished and all 28 had been submitted.

| Answer selection method | AIME24 | AIME25 | Pooled | Mean cost per answer |
|---|---:|---:|---:|---:|
| Base, one draw | 5.21% | 1.46% | 3.33% | 241.21 |
| Qwen BoN@2 | 7.33% | 2.50% | 4.92% | 484.27 |
| Qwen BoN@3 | 8.80% | 3.24% | 6.02% | 726.41 |
| Qwen-guided VGB, S = 128 | 4.38% | 2.08% | 3.23% | 525.13 |
| Constant-value VGB, S = 128 | 4.79% | 1.67% | 3.23% | 320.60 |

BoN returns a single candidate selected by Qwen. The frozen S = 128 BoN@3 control had a guided-to-reranker cost ratio of 0.723, outside the preregistered 0.90–1.10 interval. BoN@2 has a closer realized cost to S = 128 VGB and is descriptive at that budget. The other AIME sampler arrays remain in progress or queued.

## 6. Exploratory controls from the 26 December comparison

The extension adds VGR with and without replacement, Temperature-only with SDAR's native threshold decoder at temperature 0.75, VGB-Momentum with constant value 0.5, CARS repair using a boxed-integer format constraint, and BoN-MMR from the scored Base draws. CECS jobs `7047` and `7049` passed 76 CPU tests. The Modal validation pilot uses the original 20 validation questions and four draws per question. Temperature-only is shared across the two proposal budgets.

VinUni job `72392` evaluated BoN-MMR on the cached 960 scored AIME draws, with one archive per question and 64 seeded permutations of disjoint candidate groups. Ordinary BoN was evaluated on the same groups for the paired comparison.

| Candidate group | BoN-MMR | BoN on the same groups | Forward-equivalents per selected answer |
|---|---:|---:|---:|
| 2 | 4.12% | 5.01% | 484.27 |
| 3 | 4.56% | 6.15% | 726.41 |
| 4 | 4.96% | 6.91% | 968.55 |
| 8 | 6.22% | 8.57% | 1,937.10 |
| 16 | 10.00% | 10.00% | 3,874.20 |

With a single group of 16, the archive is empty when the only answer is selected, so the two selectors agree.

## Infrastructure

- **CECS:**
  - Hardware and limits: 4 × RTX 5090, at most 2 GPUs per user.
  - Environment: `~/data/envs/mdmvgb`.
  - Status at the 2026-12-30 preflight: all four GPUs were allocated. The user queue was empty before submitting CPU tests.
- **VinUni:**
  - Hardware: H100, partition `main`.
  - Environment: `~/envs/aime`.
  - Storage: the model cache and outputs live in `/mnt/data/namn` (linked from `~/hf_aime` and `~/outputs`).
  - GPU budget: at most 0.4 × November usage (82.9 GPU-h per month), enforced by `~/vin_gpu_budget.sh`. The preflight reported 6.42 GPU-hours used and zero reserved. All eight GPUs on the active worker were allocated.
- **Modal:**
  - App: `modal/aime_app.py` (volume `nam-aime` in each workspace; use `--spawn` for detached runs).
  - Spend guard: `modal/budget.py` refuses a launch whose worst case would leave less than $2.
  - Workspaces: teleport, lmc-transformer, lmc-attention, onebillionword, thomasdavid0917.
