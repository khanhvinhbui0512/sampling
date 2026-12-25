# LLaDA-8B-Base math sampling comparison

All five samplers use the pretrained `GSAI-ML/LLaDA-8B-Base` checkpoint at `0f2787f2d87eac5eed8a087d5ecd24277e6255b2`. In addition to the eight-question pilots (eight seeds `0–7` on GSM8K and MATH-500; seed `0` on AIME24 and AIME25), we completed the **full 300-question GSM8K evaluation across four seeds (`0–3`, 6,000 generations)** using a newly trained task-specific Logistic Regression v2 process verifier (`gsm8k-logistic-v2.json`). Scores from the earlier LLaDA-8B-Instruct runs used a different checkpoint and zero-shot chat prompt on the exact same 300 GSM8K questions and seeds. [Model card](https://huggingface.co/GSAI-ML/LLaDA-8B-Base) · [GSM8K-300 analysis](gsm8k-300/analysis-seeds-0-3.json)

| Benchmark | Configured evaluation pool | Pilot questions | Model NFE per answer for Base, TLC, VGB, and VGB-Momentum | Model NFE per answer for ReMDM-Loop |
| --- | ---: | ---: | ---: | ---: |
| GSM8K | 300 from the test split | 8 | 256 | 512 |
| MATH-500 | 500 from the test split | 8 | 512 | 1,024 |
| AIME24 | 30 from AIME I and II | 8 | 512 | 1,024 |
| AIME25 | 30 from AIME I and II | 8 | 512 | 1,024 |

GSM8K uses the public Two-Temperatures evaluation selection. The other pools use a fixed seed 42 ordering before taking their pilot prefix. All samplers run in batches of eight with a block size of 32 and token temperature 0.8. TLC uses position temperature 1.0. Each VGB variant budgets up to eight graph steps per block before confidence-based completion. VGB-Momentum uses `chi = 1.0`. Pass@1 is the fraction of draws with a correct final answer. A one-draw pilot can report only Pass@1. A comparison at equal model NFE that includes ReMDM-Loop requires more draws.

The grader extracts explicit final answers. It checks numerical equality for GSM8K and AIME and uses Math-Verify for symbolic equivalence on MATH-500. Each raw result records the generated solution, NFE, verifier calls, and elapsed inference time. The sum of the per-question inference times equals the elapsed time across batches, excluding model loading and GPU scheduling. [Math-Verify](https://github.com/huggingface/Math-Verify)

## Pass@1 on seed 0

| Benchmark | Base | TLC | ReMDM-Loop | VGB | VGB-Momentum |
| --- | ---: | ---: | ---: | ---: | ---: |
| GSM8K | 5/8 | 3/8 | 8/8 | 4/8 | 5/8 |
| MATH-500 | 4/8 | 4/8 | 5/8 | 0/8 | 2/8 |
| AIME24 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| AIME25 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 |

ReMDM-Loop obtained the highest score on GSM8K and MATH-500 at twice the model NFE per answer. Among the methods with the lower NFE budget, Base tied with VGB-Momentum on GSM8K and with TLC on MATH-500. VGB-Momentum improved on VGB by one answer on GSM8K and two on MATH-500. Across AIME24 and AIME25, the final-answer parser accepted 50 of 80 outputs and all accepted answers were incorrect. Each correct solution moves a dataset score by 12.5 percentage points. [Seed 0 metrics](pilot-results.json)

### Final-answer checks

Each row pools the five samplers. A missing answer means the grader found no explicit answer marker with usable content. An unparseable answer has a marker, but the extracted value failed the dataset's format check. Both cases count as failures. The results below use the original prompts and grading rules.

| Benchmark | Draws | Correct | Parsed but wrong | Missing answer | Unparseable value |
| --- | ---: | ---: | ---: | ---: | ---: |
| GSM8K, seeds 0–7 | 320 | 224 | 82 | 5 | 9 |
| MATH-500, seeds 0–7 | 320 | 120 | 160 | 39 | 1 |
| AIME24, seed 0 | 40 | 0 | 24 | 15 | 1 |
| AIME25, seed 0 | 40 | 0 | 26 | 12 | 2 |

## GSM8K with seeds 0–3

Each sampler generated four solutions for each of the same eight questions. At a common budget of 1,024 model NFE per question, Base, TLC, VGB, and VGB-Momentum use four draws. ReMDM-Loop uses two draws, with its Pass@2 estimated over the six possible pairs from the four saved draws. [Four-seed metrics](gsm8k-continuation/results.json)

| Sampler | Correct draws | Pass@1 | Pass@4 | Pass at 1,024 NFE/question | Generation time for all four batches |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 25/32 | 78.1% | 87.5% | 87.5% | 403.7 s |
| TLC | 17/32 | 53.1% | 75.0% | 75.0% | 352.8 s |
| ReMDM-Loop | 30/32 | 93.8% | 100.0% | 97.9% | 665.8 s |
| VGB | 21/32 | 65.6% | 100.0% | 100.0% | 361.0 s |
| VGB-Momentum | 21/32 | 65.6% | 87.5% | 87.5% | 344.4 s |

ReMDM-Loop had the most correct draws. VGB covered all eight questions at the common model NFE budget. The learned verifier contributed 11,988 calls for VGB and 10,123 for VGB-Momentum over the four seeds. These calls are separate from LLaDA forward passes. [Two-seed metrics](gsm8k-seed-01/results.json)

## GSM8K with seeds 0–4

The fifth seed completed on 13 December 2026 ICT. Each sampler now has 40 saved draws on the same eight questions. Pass@4 averages over the five possible four-draw subsets for each question. For the 1,024-NFE comparison, the ReMDM-Loop rate uses two draws sampled from the same five. [Five-seed metrics](gsm8k-seed-04/results.json)

| Sampler | Correct draws | Pass@1 | Pass@4 | Pass@5 | Pass at 1,024 NFE/question | Generation time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 31/40 | 77.5% | 87.5% | 87.5% | 87.5% | 503.7 s |
| TLC | 22/40 | 55.0% | 72.5% | 75.0% | 72.5% | 453.7 s |
| ReMDM-Loop | 37/40 | 92.5% | 100.0% | 100.0% | 98.75% | 844.0 s |
| VGB | 25/40 | 62.5% | 95.0% | 100.0% | 95.0% | 463.1 s |
| VGB-Momentum | 25/40 | 62.5% | 87.5% | 87.5% | 87.5% | 446.8 s |

ReMDM-Loop and VGB each solved all eight questions at least once. VGB's advantage over Base on Pass@5 came from a single question, `gsm8k-1046`. VGB solved it once, ReMDM-Loop solved it three times, and the other methods missed it in all five draws. ReMDM-Loop used 2,560 model NFE per question across all five draws. Each other method used 1,280.

The five draws yielded an average of 3.625 distinct correct explanations per question for ReMDM-Loop, 3.25 for Base, 3.125 for each VGB variant, and 2.625 for TLC. This metric counts distinct text after removing explicit answers and any subsequent generated problem, then normalizing case and whitespace. Different wording can express the same reasoning.

For seed 4, samplers ran in separate workspaces with a 45-second startup limit and fixed execution limits. The first TLC job reached its timeout before committing output. The completed TLC artifact came from the curvature workspace. [Seed 4 dispatch status](gsm8k-seed-04/status.json)

## MATH-500 with seeds 0–4

Seeds 1–4 completed on 13 December 2026 ICT across four workspaces (`lmc-transformer`, `optimization`, `curvature`, `lmc-attention`) using the same eight pilot questions (`math:8`), batch size 8, and shared GSM8K-trained verifier (`e7d92a0e...`). Each sampler now has 40 saved draws. At the common budget of 2,048 model NFE per question, Base, TLC, VGB, and VGB-Momentum use four draws while ReMDM-Loop uses two draws sampled from its five. [Five-seed MATH-500 metrics](handoff-runs/math8-results-5seeds.json)

| Sampler | Correct draws | Pass@1 | Pass@2 | Pass@4 | Pass@5 | Pass at 2,048 NFE/question | Parse rate | Verifier calls | Generation time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 18/40 | 45.0% | 53.75% | 60.0% | 62.5% | 60.0% | 82.5% | 0 | 1,583.9 s |
| TLC | 16/40 | 40.0% | 53.75% | 62.5% | 62.5% | 62.5% | 90.0% | 0 | 1,505.0 s |
| ReMDM-Loop | 21/40 | 52.5% | 61.25% | 62.5% | 62.5% | 61.25% | 97.5% | 0 | 2,894.4 s |
| VGB | 9/40 | 22.5% | 33.75% | 45.0% | 50.0% | 45.0% | 80.0% | 28,647 | 1,528.0 s |
| VGB-Momentum | 14/40 | 35.0% | 47.5% | 60.0% | 62.5% | 60.0% | 82.5% | 24,281 | 1,544.5 s |

ReMDM-Loop led on Pass@1 (52.5%) and final-answer parse rate (97.5%) at twice the model NFE per draw. At equal 2,048 model NFE per question, TLC edged ahead at 62.5%, followed closely by ReMDM-Loop (61.25%), Base (60.0%), and VGB-Momentum (60.0%). Under zero-shot transfer of the GSM8K verifier, VGB-Momentum outperformed VGB across all metrics (Pass@1 35.0% vs. 22.5%, Pass@5 62.5% vs. 50.0%) and was the only sampler to solve `math-394` (1/5 draws). Neither `math-361` nor `math-104` was solved by any method in 25 draws. Total Modal monthly credit spent for seeds 1–4 (GPU, CPU, RAM, and loading) was USD 9.43 with USD 0.00 billed. [MATH-500 continuation status](handoff-runs/status.json)

## GSM8K and MATH-500 with seeds 0–7

Seeds 5–7 for both GSM8K (`gsm8k:8`) and MATH-500 (`math:8`) completed on 13 December 2026 ICT across three workspaces (`lmc-transformer`, `optimization`, `curvature`; 39 min wall time; USD 7.76 settled monthly credits, USD 0.00 billed). Each sampler now has 64 saved draws per dataset (320 draws per dataset across all five methods), enabling `Pass@8` and equal-NFE comparisons at both 4-draw and 8-draw budgets for the 1x-NFE methods (2-draw and 4-draw budgets for ReMDM-Loop). [8-seed status](pilot-8seeds/status.json)

### GSM8K, seeds 0–7 (8 questions, 64 draws/method)

[1,024 NFE metrics](pilot-8seeds/gsm8k8-results-8seeds-1024nfe.json) · [2,048 NFE metrics](pilot-8seeds/gsm8k8-results-8seeds-2048nfe.json)

| Sampler | Correct draws | Pass@1 | Pass@2 | Pass@4 | Pass@5 | Pass@8 | Pass @ 1,024 NFE | Pass @ 2,048 NFE | Parse rate | Verifier calls | Generation time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 54/64 | 84.38% | 92.86% | 97.32% | 98.66% | 100.00% | 97.32% (4x) | 100.00% (8x) | 96.88% | 0 | 805.4 s |
| TLC | 36/64 | 56.25% | 68.75% | 79.46% | 82.37% | 87.50% | 79.46% (4x) | 87.50% (8x) | 98.44% | 0 | 707.0 s |
| ReMDM-Loop | 59/64 | 92.19% | 97.32% | 99.82% | 100.00% | 100.00% | 97.32% (2x) | 99.82% (4x) | 100.00% | 0 | 1,333.6 s |
| VGB | 33/64 | 51.56% | 69.64% | 88.93% | 93.53% | 100.00% | 88.93% (4x) | 100.00% (8x) | 87.50% | 24,100 | 722.4 s |
| VGB-Momentum | 42/64 | 65.62% | 83.48% | 93.57% | 95.31% | 100.00% | 93.57% (4x) | 100.00% (8x) | 95.31% | 20,448 | 705.6 s |

ReMDM-Loop led on Pass@1 (92.19%) and parse rate (100.0%). At equal 1,024 model NFE/question, Base (4 draws) tied ReMDM-Loop (2 draws) at 97.32%, followed by VGB-Momentum (93.57%). At 2,048 NFE/question, Base, VGB, and VGB-Momentum reached 100.00% (8 draws) versus 99.82% for ReMDM-Loop (4 draws). Mean distinct correct explanations per question were 5.375 (ReMDM-Loop), 5.125 (VGB-Momentum), 4.625 (Base), 4.250 (TLC), and 4.000 (VGB).

### MATH-500, seeds 0–7 (8 questions, 64 draws/method)

[2,048 NFE metrics](pilot-8seeds/math8-results-8seeds-2048nfe.json) · [4,096 NFE metrics](pilot-8seeds/math8-results-8seeds-4096nfe.json)

| Sampler | Correct draws | Pass@1 | Pass@2 | Pass@4 | Pass@5 | Pass@8 | Pass @ 2,048 NFE | Pass @ 4,096 NFE | Parse rate | Verifier calls | Generation time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 28/64 | 43.75% | 54.02% | 59.82% | 61.16% | 62.50% | 59.82% (4x) | 62.50% (8x) | 87.50% | 0 | 2,483.0 s |
| TLC | 25/64 | 39.06% | 52.23% | 61.25% | 62.28% | 62.50% | 61.25% (4x) | 62.50% (8x) | 90.62% | 0 | 2,404.6 s |
| ReMDM-Loop | 30/64 | 46.88% | 57.14% | 61.61% | 62.28% | 62.50% | 57.14% (2x) | 61.61% (4x) | 98.44% | 0 | 4,624.8 s |
| VGB | 14/64 | 21.88% | 31.25% | 40.89% | 43.97% | 50.00% | 40.89% (4x) | 50.00% (8x) | 76.56% | 46,354 | 2,442.3 s |
| VGB-Momentum | 23/64 | 35.94% | 49.55% | 62.14% | 65.62% | 75.00% | 62.14% (4x) | 75.00% (8x) | 84.38% | 39,167 | 2,459.0 s |

On MATH-500 across eight seeds, ReMDM-Loop still led on Pass@1 (46.88%) and parse rate (98.44%), while VGB-Momentum achieved the highest coverage and NFE-matched pass rate at every multi-draw budget: Pass@4 62.14% (2,048 NFE), Pass@5 65.62%, and Pass@8 75.00% (4,096 NFE, 6/8 questions solved — solving both `math-377` and `math-394`, the latter unsolved by all other samplers in 32 draws). Neither `math-361` nor `math-104` was solved in 40 draws across all five methods.

## Task-specific neural process verifiers (`Qwen/Qwen2.5-0.5B`)

On 14 December 2026 ICT, two separate neural process verifiers (`gsm8k-neural-v1` and `math-neural-v1`) were trained on `Qwen/Qwen2.5-0.5B` (`060db6499f32faf8b98477b0a26969ef7d8b9987`) using strictly deduplicated train splits (`openai/gsm8k` train: 7,473 kept, 0 test overlap; `DigitalLearningGmbH/MATH-lighteval` train: 7,495 kept, 1 test overlap removed), combining real on-policy `LLaDA-8B-Base` train rollouts (384 GSM8K rollouts at 75.8% accuracy; 192 MATH rollouts at 29.7% accuracy) with 2,500 process-corrupted gold train problems and post-hoc temperature calibration. [Training & eval status](neural-verifiers/eval-8seeds/status.json) · [GSM8K manifest](neural-verifiers/gsm8k-neural-v1/manifest.json) · [MATH manifest](neural-verifiers/math-neural-v1/manifest.json)

| Verifier | Train rollouts | Held-out Val Acc | Held-out AUROC | Held-out Brier | Real Rollout AUROC | Rollout Pairwise Acc | Calibrated T | Train time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Old logistic (`verifier_train.json`) | 0 | 72.82% | — | 0.1607 | — | — | — | CPU |
| `gsm8k-neural-v1` (`Qwen2.5-0.5B`) | 384 | 92.13% | 0.9600 | 0.0627 | 0.5950 | 51.19% | 1.4852 | 367 s |
| `math-neural-v1` (`Qwen2.5-0.5B`) | 192 | 82.28% | 0.9053 | 0.1226 | 0.5959 | 70.31% | 1.5189 | 662 s |

Re-evaluating `VGB` and `VGB-Momentum` across all eight seeds (`0–7`) on the identical eight-question GSM8K and MATH-500 cohorts showed minimal inference overhead (+2.7% to +5.6% wall time vs. CPU logistic) and mixed task-dependent gains: [GSM8K neural metrics](neural-verifiers/eval-8seeds/gsm8k8-neural-v1-8seeds-2048nfe.json) · [MATH neural metrics](neural-verifiers/eval-8seeds/math8-neural-v1-8seeds-4096nfe.json)

| Dataset | Method & Verifier | Correct | Pass@1 | Pass@2 | Pass@4 | Pass@5 | Pass@8 | Parse rate | Wall time (8 seeds) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GSM8K | VGB (old logistic) | 33/64 | 51.56% | 69.64% | 88.93% | 93.53% | 100.00% | 87.50% | 722.4 s |
| GSM8K | **VGB (`gsm8k-neural-v1`)** | **34/64** | **53.12%** | 67.41% | 79.46% | 82.37% | 87.50% | **90.62%** | 794.0 s |
| GSM8K | VGB-Momentum (old logistic) | 42/64 | 65.62% | 83.48% | 93.57% | 95.31% | 100.00% | 95.31% | 705.6 s |
| GSM8K | **VGB-Momentum (`gsm8k-neural-v1`)** | **45/64** | **70.31%** | **84.82%** | 93.39% | 95.31% | **100.00%** | 95.31% | 724.4 s |
| MATH-500 | VGB (old logistic, zero-shot) | 14/64 | 21.88% | 31.25% | 40.89% | 43.97% | 50.00% | 76.56% | 2,442.3 s |
| MATH-500 | **VGB (`math-neural-v1`)** | **16/64** | **25.00%** | **33.48%** | **42.68%** | **45.09%** | 50.00% | 67.19% | 2,580.3 s |
| MATH-500 | VGB-Momentum (old logistic, zero-shot) | 23/64 | 35.94% | 49.55% | 62.14% | 65.62% | 75.00% | 84.38% | 2,459.0 s |
| MATH-500 | **VGB-Momentum (`math-neural-v1`)** | 19/64 | 29.69% | 40.62% | 52.68% | 56.25% | 62.50% | **87.50%** | 2,563.1 s |

On GSM8K, `gsm8k-neural-v1` raised VGB-Momentum Pass@1 by +4.69 percentage points (65.62% to 70.31%) while keeping 100% Pass@8 and raised VGB Pass@1 (+1.56 pp) and parse rate (+3.12 pp). On MATH-500, `math-neural-v1` improved VGB across Pass@1/2/4/5 (+3.12 pp on Pass@1) and raised VGB-Momentum parse rate (+3.12 pp), while VGB-Momentum Pass@1 and Pass@8 declined relative to the flatter logistic verifier (`math-394` dropped from 1/8 to 0/8). Held-out rollout AUROC (~0.595) indicates that synthetic corruptions (AUROC 0.91–0.96) are much easier to classify than subtle single-token on-policy LLaDA choices inside active 32-token blocks.

## Full GSM8K 300 questions, seeds 0–3 (6,000 generations, Logistic v2 verifier)

On 14–15 December 2026 ICT, we trained two upgraded CPU Logistic Regression v2 process verifiers (`DIM_V2=16,384` hashed math/LaTeX features, nested `\boxed{...}` extraction, inline arithmetic consistency checks, repetition/format-drift penalties, cosine-LR SGD, temperature calibration) on zero-test-overlap training questions plus real `LLaDA-8B-Base` rollouts (`gsm8k-logistic-v2.json`: 3,500 GSM8K train questions + 384 rollouts, 18 s CPU, Val Acc 75.09%, Val AUROC 0.8054, Rollout AUROC 0.5924, Rollout Brier 0.1772, `T=1.4852`, SHA-256 `7a401c9e...`; `math-logistic-v2.json`: 3,500 MATH train questions + 192 rollouts, 24 s CPU, Val Acc 61.73%, Val AUROC 0.6763, Rollout AUROC 0.5942, Rollout Brier 0.2400, `T=2.3308`, SHA-256 `6edc12aa...`). [Logistic v2 summary](logistic-v2/summary.json)

We then evaluated all five samplers on the **full 300-question GSM8K benchmark across four seeds (`0–3`, 1,200 draws per method, 6,000 draws total)** across three new Modal Starter workspaces (`trainmodel`, `finetunellm`, `bichkieunguyen0937`; USD 79.68 total compute credits, USD 19.92/seed, USD 0.00 billed, 0 active tasks). [512 NFE metrics](gsm8k-300/results-seeds-0-3-512nfe.json) · [1,024 NFE metrics](gsm8k-300/results-seeds-0-3-1024nfe.json) · [Bootstrap CI & Instruct comparison](gsm8k-300/analysis-seeds-0-3.json) · [Status](gsm8k-300/status.json)

| Sampler | Correct / 1,200 | Pass@1 | Pass@2 | Pass@3 | Pass@4 | Pass @ 512 NFE | Pass @ 1,024 NFE | Parse rate | Mean distinct correct | Wall time (4 seeds) | Verifier calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 892 | 74.33% | 82.56% | 85.92% | 87.67% | **82.56%** (2x) | **87.67%** (4x) | 98.50% | 2.56 | 12,083 s (50.4 m/seed) | 0 |
| TLC | 690 | 57.50% | 72.61% | 79.83% | 84.33% | 72.61% (2x) | 84.33% (4x) | 98.33% | 2.26 | 12,032 s (50.1 m/seed) | 0 |
| ReMDM-Loop | **917** | **76.42%** | **83.56%** | **87.00%** | **89.00%** | 76.42% (1x) | 83.56% (2x) | **98.92%** | **2.66** | 23,249 s (96.9 m/seed) | 0 |
| VGB (Logistic v2) | 648 | 54.00% | 70.22% | 77.83% | 83.00% | 70.22% (2x) | 83.00% (4x) | 92.00% | 2.08 | 12,396 s (51.6 m/seed) | 453,186 |
| VGB-Momentum (Logistic v2) | 758 | 63.17% | 77.56% | 83.50% | 86.67% | 77.56% (2x) | 86.67% (4x) | 97.42% | 2.43 | 12,311 s (51.3 m/seed) | 381,955 |

- **Equal-NFE comparison (10,000-resample paired bootstrap 95% CIs over 300 questions):** At 1,024 NFE/question, **Base (4x = 87.67%)** significantly outperforms **ReMDM-Loop (2x = 83.56%)** by **+4.11 pp** (`ReMDM-Loop − Base = −4.11 pp`, 95% CI `[−6.89, −1.56]`). **VGB-Momentum (4x = 86.67%)** ranks second at equal 1,024 NFE (+3.11 pp vs. ReMDM-Loop, 95% CI `[−0.39, +6.61]`; −1.00 pp vs. Base, 95% CI `[−4.33, +2.33]`).
- **Single-draw Pass@1 and within-256-NFE comparisons:** ReMDM-Loop is the only method above Base on Pass@1 (+2.08 pp, 95% CI `[+0.00, +4.17]`) at 2x model NFE (512 vs. 256) and 1.92x GPU time. Among 256-NFE samplers, **VGB-Momentum** significantly outperforms **VGB** (+9.17 pp Pass@1, 95% CI `[+5.83, +12.50]`; +3.67 pp Pass@4, `[−0.33, +8.00]`; +5.42 pp parse rate; 15.7% fewer verifier calls) and **TLC** (+5.67 pp Pass@1, `[+2.33, +9.08]`; +2.33 pp Pass@4, `[−2.00, +6.67]`).
- **Base (2-shot) vs. Instruct (0-shot) on identical 300 GSM8K questions and seeds `0–3`:** Whereas the 8-question pilot favored Base due to small-sample variance (`gsm8k-610`, `gsm8k-1046`), on the full 300-question cohort `LLaDA-8B-Instruct` ([report](../modal-text-2026-11-29/REPORT.md)) outperforms `LLaDA-8B-Base` across every method: Base 74.33% vs. 79.25% (−4.92 pp Pass@1; 87.67% vs. 91.33% Pass@4), ReMDM-Loop 76.42% vs. 79.92% (−3.50 pp; 89.00% vs. 93.00%), TLC 57.50% vs. 73.08% (−15.58 pp; 84.33% vs. 93.00%), VGB 54.00% vs. 73.75% (−19.75 pp; 83.00% vs. 93.00%), and VGB-Momentum 63.17% vs. 79.33% (−16.17 pp; 86.67% vs. 94.00%).
- **Constant-0.5 verifier ablation on GSM8K-300 (Seed 0, 300 questions, [status](ablations/status.json)):** `VGB-Momentum` with a noise-free constant `0.5` verifier scored **194/300 (64.67%, parse rate 99.00%)** versus `Base` **222/300 (74.00%)** (`Constant 0.5 − Base = −9.33 pp`, 95% CI `[−15.00, −4.00]`) and `VGB-Momentum (Logistic v2)` **184/300 (61.33%)** (`Logistic v2 − Constant 0.5 = −3.33 pp`, 95% CI `[−9.00, +2.33]`), confirming that most of the Pass@1 drop on `LLaDA-8B-Base` stems from search/remasking under Base's higher entropy rather than Logistic v2 noise.
- **MATH-500 pilot 8-seed (`0–7`) three-way verifier comparison (`math-logistic-v2.json`, [2,048 NFE](ablations/math8-logistic-v2-8seeds-2048nfe.json) · [4,096 NFE](ablations/math8-logistic-v2-8seeds-4096nfe.json)):** Switching from Logistic v1 / `math-neural-v1` to CPU-trained `math-logistic-v2.json` lifted `VGB` from 21.88% / 25.00% to **32.81% Pass@1** (Pass@8 50.00% → **62.50%**, 5/8 questions solved) and lifted `VGB-Momentum` from 35.94% / 29.69% to **40.62% Pass@1**, **54.46% Pass@2**, **65.89% Pass@4 (@2,048 NFE, #1 overall)**, **68.97% Pass@5**, **75.00% Pass@8 (@4,096 NFE, #1 overall, 6/8 questions solved — first method to solve `math-104`)**, and **92.19% parse rate**.

## Full MATH-500 100-question evaluation, seeds 0–3 (2,000 generations, `math-logistic-v2`)

On 15–16 December 2026 ICT, we evaluated all five samplers on the first **100 MATH-500 questions across four seeds (`0–3`, 400 draws per method, 2,000 total)** using `LLaDA-8B-Base`, `math-logistic-v2.json` (SHA-256 `6edc12aa…`), 512 NFE/sample (1,024 for ReMDM-Loop), and `Math-Verify` grading across four Modal workspaces (`neuraltangent`, `aopssearch1`, `conversationlaws`, `convexrefomulation`; USD 107.24 / 120.00 credits, USD 0.00 billed, 0 active tasks). [1,024 NFE](math-100/results-seeds-0-3-1024nfe.json) · [2,048 NFE](math-100/results-seeds-0-3-2048nfe.json) · [Bootstrap CI analysis](math-100/analysis-seeds-0-3.json) · [Status](math-100/status.json)

| Sampler | Correct / 400 | Pass@1 | Pass@2 | Pass@3 | Pass@4 | Pass @ 1,024 NFE | Pass @ 2,048 NFE | Parse rate | Distinct / q | Wall time (4 seeds) | Verifier calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 132 | 33.00% | 41.83% | **47.00%** | **51.00%** | **41.83%** (2x) | **51.00%** (4x) | 87.75% | 1.18 | 16,073 s (67.0 m/seed) | 0 |
| TLC | 93 | 23.25% | 31.17% | 36.75% | 41.00% | 31.17% (2x) | 41.00% (4x) | 88.50% | 0.92 | 15,963 s (66.5 m/seed) | 0 |
| ReMDM-Loop | **136** | **34.00%** | **42.17%** | 45.75% | 48.00% | 34.00% (1x) | 42.17% (2x) | 87.75% | **1.22** | 30,709 s (128.0 m/seed) | 0 |
| VGB (`math-logistic-v2`) | 89 | 22.25% | 33.17% | 39.50% | 44.00% | 33.17% (2x) | 44.00% (4x) | 75.25% | 0.88 | 16,251 s (67.7 m/seed) | 286,026 |
| VGB-Momentum (`math-logistic-v2`) | 110 | 27.50% | 37.33% | 43.00% | 47.00% | 37.33% (2x) | 47.00% (4x) | **89.25%** | 1.07 | 16,137 s (67.2 m/seed) | 242,439 |

At an equal 2,048 NFE/question budget, **Base (4x = 51.00%)** significantly outperformed **ReMDM-Loop (2x = 42.17%; `−8.83 pp`, 95% CI `[−15.50, −2.67]`)** and **TLC (4x = 41.00%; `−10.00 pp`, `[−19.00, −2.00]`)**. **VGB-Momentum (4x = 47.00%)** ranked second at both equal-NFE budgets (ahead of ReMDM-Loop by `+4.83 pp` `[−1.50, +11.50]` at 2,048 NFE and ahead of TLC by `+6.00 pp`), achieved the highest final-answer parse rate (89.25%), and significantly outperformed VGB on Pass@1 (`+5.25 pp`, `[+0.50, +10.25]`) with 15.2% fewer verifier calls.

## Inference time on seed 0

The table gives wall seconds for generating a batch of eight solutions. The metrics JSON also records the number of verifier calls and the final-answer extraction rate for every method.

| Benchmark | Base | TLC | ReMDM-Loop | VGB | VGB-Momentum |
| --- | ---: | ---: | ---: | ---: | ---: |
| GSM8K | 100.2 | 84.2 | 162.7 | 86.0 | 85.9 |
| MATH-500 | 317.1 | 300.6 | 577.9 | 305.5 | 322.4 |
| AIME24 | 465.0 | 448.3 | 873.2 | 454.0 | 466.8 |
| AIME25 | 374.3 | 357.5 | 691.8 | 362.6 | 362.7 |

## Learned verifier

VGB and VGB-Momentum share a logistic verifier with 4,096 hashed features. Training used the Base tokenizer and GSM8K training solutions with synthetic incorrect final answers. The fit used 39,600 records from 1,800 questions. A held-out set of 4,400 records from the remaining 200 training questions yielded 72.8% accuracy and a Brier score of 0.161. The guidance evaluates partial solutions without access to benchmark reference answers. On MATH-500 and AIME the verifier is evaluated in zero-shot transfer. [Verifier checkpoint](verifier_train.json)

## Modal runs

Each GPU dispatch used the workspace's live GPU rate and cumulative GPU charges since 1 November 2026. The dispatcher checked the USD 30 limit after reserving time for startup and scale-down. Every completed sampler writes its own artifact to the workspace's volume.

The earlier billing check summed GPU charges across November and December 2026 (`--billing-start 2026-11-01`). Re-checking Modal's monthly Starter cycle (`modal billing summary --for "this month"`, reset on 1 December 2026) on 14 December 2026 ICT after completing MATH-500 seeds 1–4, the 8-seed expansion, 576 train rollouts (USD 15.93), training two `Qwen2.5-0.5B` neural process verifiers (USD 1.24), and re-evaluating 8 seeds of VGB and VGB-Momentum (USD 7.70) confirmed **USD 152.10** in free December credits remaining across the 10 workspaces with USD 0.00 billed and zero active tasks. The dispatcher guards total monthly compute credits (GPU + 8 vCPU + 32 GiB RAM = USD 4.0244/hour). [December 2026 credits](monthly-credits-2026-12.json) · [Historical Nov–Dec GPU snapshot](gpu-billing.json)

At the observed RTX PRO 6000 rate of USD 3.39 per GPU hour, adding seeds 1–4 to the same eight questions per competition dataset would require approximately 7.42 GPU hours, or USD 25.16 in generation charges. This projection multiplies the seed 0 generation time across all five samplers by four. Model loading, failed attempts and scheduling variability can increase the total. The estimates are USD 6.87 for MATH-500, USD 10.20 for AIME24 and USD 8.09 for AIME25.

| Benchmark | Workspace | Maximum execution | Projected cap with margin |
| --- | --- | ---: | ---: |
| GSM8K | `lmc-transformer` | 14 min | $29.95 |
| MATH-500 | `lmc-attention` | 29 min | $29.96 |
| AIME24 | `teleport` | 38 min | $29.95 |
| AIME25 | `khanhvinhbui0512` | 39 min | $29.98 |
| AIME24 VGB-Momentum | `curvature` | 12 min | $29.92 |
| MATH-500 VGB-Momentum | `curvature` | 6 min | $29.98 |

[Seed 0 dispatch status](status.json) · [GSM8K seeds 2–3 dispatch status](gsm8k-continuation/status.json) · [MATH-500 seeds 1–4 status](handoff-runs/status.json) · [December 2026 credits](monthly-credits-2026-12.json) · [Configuration and scoring guide](../../src/text_generation/README.md#llada-8b-base-math-comparison)
