# AIME inference-time sampler study: progress

Last updated: 2026-12-28.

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

## 2. Verifiers (in progress)

There are two tracks, and both will be compared as guidance for the samplers.

### A. Public PRM: `Qwen/Qwen2.5-Math-PRM-7B`

- **What it is:** a process reward model that scores each solution step. Steps are separated by `<extra_0>`, the context limit is 4096 tokens, and it reads text re-tokenized from the SDAR output.
- **Status:** CECS space has been freed (19.5 GB) and the download job is running.
- **Next:** check AUROC / ECE / Brier against final correctness on non-AIME problems before using it.

### B. Our own: SDAR value head

- **Code:** `src/text_generation/sdar_value/` (`data`, `collect`, `features`, `train`).
- **Training data:**
  - Problems: AIME 1983–2023 (`di-zhang-fdu/AIME_1983_2024`, Year ≤ 2023) and MATH Level 5 train (`EleutherAI/hendrycks_math`).
  - Overlap: problems matching AIME24/25 are removed.
  - Split: 80/10/10 by id hash, giving 2,368 train / 310 val / 316 test (2,994 problems).
- **Features:**
  - Source: frozen SDAR hidden states, from one block-causal forward over each finished rollout.
  - Clean block boundaries: the running mean over answer tokens concatenated with the block's last position (8,192 dims).
  - Masked mid-block snapshots: these let VGB score states that are still being decoded.
- **Labels:** the final correctness of the rollout, as in MDM-VGB.
- **Model:** LayerNorm + 2-layer MLP trained with BCE. It reports AUROC, ECE, Brier and best-of-N.
- **Status:**
  - CPU tests pass (15).
  - The first GPU check flagged a mismatch, but it was confined to padding positions after the answer. On decoded positions the full forward and the block-by-block decode agree at cosine ≥ 0.996, so the check now compares decoded positions only.
  - The corrected GPU check is queued: CECS 6909 and VinUni 71783.
- **Next:** pass the GPU check → collect 2,994 problems × 4 samples at 2,048 tokens → train → report AUROC / ECE / BoN on the held-out split.

## 3. Next steps

1. Pass the verifier GPU check, commit and push the value-head code, then collect data and train.
2. Download and validate the public PRM.
3. Pre-register the sampler grid (VGB, VGB-Momentum, ReMDM, TLC) on SDAR, AIME24/25, 1024 tokens, and audit it before the full runs.
4. Report standard metrics only: avg@n, pass@k (unbiased), maj@k, parse / truncation rate, NFE, wall time.

## Infrastructure

- **CECS:**
  - Hardware and limits: 4 × RTX 5090, at most 2 GPUs per user.
  - Environment: `~/data/envs/mdmvgb`.
  - Status: all GPUs were busy with other users' 24-hour jobs on 2026-12-28.
- **VinUni:**
  - Hardware: H100, partition `main`.
  - Environment: `~/envs/aime`.
  - Storage: the model cache and outputs live in `/mnt/data/namn` (linked from `~/hf_aime` and `~/outputs`).
  - GPU budget: at most 0.4 × November usage (82.9 GPU-h per month), enforced by `~/vin_gpu_budget.sh`. Used so far in December: 0.51 GPU-h.
