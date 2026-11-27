# Testing inference-time scaling beyond QM9

Section 1.2 asks whether the ability to change an earlier decision buys more correct, distinct outputs at a fixed cost. Two CECS jobs implement the first measurements. The text job runs four decoders on one LLaDA checkpoint. The maze sweep trains a proposal for each grid and seed and compares two edit policies on paired held-out boards. Section 3 records the completed maze pilot. Runtime estimates and the feedback checkpoint verification remain provisional. [Weekly report, §1.2](../../inference_time_scaling.pdf)

## 1. Text generation with executable validity checks

| Prior work | Tasks and measures relevant to this experiment |
|---|---|
| ReMDM | Unconditional OpenWebText generation uses generative perplexity, token entropy and MAUVE to examine sample quality and diversity as the denoising schedule changes. A low perplexity alone can reward repetition. [Wang et al.](https://arxiv.org/abs/2503.00307) |
| Two-Temperatures | The prior survey identifies GSM8K and MATH-500 reasoning and HumanEval and MBPP code generation, with task success/pass@k against samples and denoiser evaluations. TLC varies the randomness of the reveal position independently of token temperature. The exact benchmark splits and paper settings are **to verify** against the release. [Olausson et al.](https://arxiv.org/abs/2604.09921) |
| MDM-VGB | The paper studies letter avoidance, Dyck grammar generation and editing, Sudoku, QM9 and scientific design tasks. Measures include constraint satisfaction, editing cost, validity, mean QED and unique molecules passing the QED threshold. The QM9 result motivates counting distinct successes per unit of compute. [Jeon, Vuong and Tao, §5](https://arxiv.org/abs/2606.28301) |

**Pilot benchmark.** Use official HumanEval/0–3, two draws per task per decoder. The four problems cover close pairs, parenthesis grouping, a fractional part and a running balance. Each accepts multiple implementations and has a deterministic `check(candidate)` suite. All arguments and returns in this slice can cross a JSON pipe. The prompt requests a full function, includes the official specification and imports, and omits the reference solution and official test code. Only preflight uses the reference implementation to confirm the checker, imports and public examples. [HumanEval data and evaluation](https://github.com/openai/human-eval) · [LLaDA generation reference](https://github.com/ML-GSAI/LLaDA/blob/main/generate.py)

| Decoder | Policy under a 32-model-NFE cap per draw |
|---|---|
| Base | Fill one 128-token answer block over 32 steps. Sample clean tokens at temperature 0.8 and reveal the four highest-confidence positions per step. This is LLaDA's low-confidence remasking rule, implemented by the repo's TLC kernel at position temperature zero. |
| ReMDM | Apply the repo's remasking posterior to the editable suffix using 32 steps, a linear reveal schedule, rescaled sigma with eta 0.1, and clean-token temperature 0.8. |
| Two-Temperatures | Use the same reveal quota and token temperature as Base. TLC samples positions without replacement with position temperature 1. |
| VGB | Spend 16 NFE on a Base draft. If it fails the public examples, mask up to eight random positions through its first EOS, then run the repo's VGB state-value walk for at most 16 more NFE. It can edit any answer position. Two-token blocks, two candidates and two shortlisted positions in each direction keep scoring tractable. Return a completed edit when its public score equals or exceeds the draft's, otherwise return the draft. Log draft reuse. |

For partial VGB states, fill remaining masks from the frozen draft. The guide assigns 0.02 if the code cannot be parsed with the requested top-level function, 0.2 for a parseable candidate and 1 for passing the public examples. Terminal acceptance requires passing the public examples. Cache guide scores by extracted source for each draw. This is a code-repair adaptation of VGB. The official suite has no role in proposals, early stopping or candidate selection.

**Budget and metrics.** Pair problem, model snapshot, prompt token IDs, context length, answer length, seed and batch size one. Count each denoiser input row, including draft generation, even when the draw fails. Record actual NFE, partial and terminal guide queries, uncached public suite executions, final public and official suite executions, sampling time including guidance, and grading time. Final grading applies the same public reward and official suite to every structurally eligible output. Incomplete and malformed outputs stay in the pass-rate denominator.

- Report the fraction passing every official assertion, the number of tasks solved at least once in two draws, and the mean binary public reward. On a larger sample with n draws and c passes, estimate pass@k per problem as `1 − C(n−c,k)/C(n,k)`.
- Hash the parsed program after removing comments, formatting and docstrings. Count distinct passing ASTs **within each task**, then sum. Also report distinct/passing with a null fraction when nothing passes. This measures structural variation. Renaming a variable can produce another hash.
- The summary includes equal draw counts at equal per-draw caps, a common cumulative NFE cap **per task**, and a common elapsed-time cap including guidance and grading. Each cumulative view takes the smallest total measured across policies, then counts each policy's longest completed draw prefix that fits. Costs of earlier failed draws consume the cap. The summaries include achieved spend. Model loading and cache preparation are shared startup costs.
- Decoder order rotates across tasks and repetitions to reduce timing bias. Before making comparative claims, expand the held-out problem set, freeze development prompts separately, increase draws, and bootstrap paired differences over problems. For larger HumanEval/MBPP slices, validate the sandbox's argument and return encoding on each reference first. Tasks using mutation, custom objects or non-JSON values need a different bridge.

**Execution boundary.** Bubblewrap starts the candidate and the official checker under different PID, mount and network namespaces. The candidate receives only its program, allowed prompt imports and test arguments. The checker evaluates the actual assertions and alone reports pass. Both run system Python with an empty environment, read-only runtime mounts, process/file/memory limits, a two-CPU-second limit per process and a four-second wall deadline per suite. Unit tests exercise an early exit, a wrong answer, a timeout and isolation from a host file. The text job requires functioning unprivileged bubblewrap and system Python on the compute node. A failed sandbox preflight ends the job before fetching weights. Syntax and entry-point failures are recorded without starting a runner.

**Job 1661.** Of eight draws per decoder, Base passed 1, ReMDM 0, Two-Temperatures 2 and VGB 1. Four tasks at 32 NFE establish that the pipeline runs. The scale-up below measures decoder performance.

### Paired scale-up on CECS

Use 256 answer tokens in eight consecutive 32-token blocks, matching the block size in the LLaDA generation example. Each denoiser call sees the whole masked suffix and completed blocks. Base, ReMDM and Two-Temperatures spend 16 or 32 steps per block at the 128 and 256 NFE caps. VGB uses the same Base block schedule for a 64- or 128-NFE draft and can spend the remaining 64 or 128 evaluations repairing the whole answer. Public success can stop repair early. The pilot's proposal temperatures, remasking parameters and initial eight-position repair mask carry over. [LLaDA generation reference](https://github.com/ML-GSAI/LLaDA/blob/main/generate.py)

The preflight covers all 164 HumanEval and all 257 sanitized MBPP test records. Each shard runs its reference solutions through the actual checker before loading weights. The audit records each reference failure, including timeouts, and the task ID. Each official HumanEval suite stays private. Guidance uses only independently specified examples from the prompt. A task with a passing official reference and no usable public example stays eligible, with structural guidance and an unavailable public score. For MBPP the first published assertion appears in the prompt and guide. Official grading requires the entire published assertion list, including the held-out remainder. Each eligible task keeps its global index across shards, exclusions, caps and checkpoints. Draw seeds are `100003 * index + draw`; decoder order rotates by `index + draw`. [Sanitized MBPP test split](https://huggingface.co/datasets/google-research-datasets/mbpp/viewer/sanitized/test)

**Allocation.** At 0.08 s/NFE, use two draws on every HumanEval task, one on every MBPP task, and a second draw on 40 MBPP tasks selected by a fixed hash of their IDs. Before bridge exclusions, this gives 625 task-draws per policy at each cap, or 240,000 NFE per policy over both caps. The four-policy parent costs an estimated **21.33 GPU-hours** and the two-policy child **10.67 GPU-hours**. The combined 32 GPU-hours leave 8 hours for startup, grading and rate variation within the 40-hour allocation. Four sequential shards receive 6 h 40 min each on the parent and 3 h 20 min each on the child. Run the arrays in dependency order so they share one GPU slot.

On CECS the planner first checks job 1661's sample or summary JSONL and its Slurm log. Set `TEXT_PILOT_LOG` for another location. It divides total sampling and grading seconds by actual model rows. If timing is unavailable, it uses the 0.08 s/NFE assumption for 8B bf16 at roughly 600 tokens. It prints the source, rate, and both checkpoint estimates. With a different measured rate it keeps full HumanEval coverage, assigns paired second draws to up to 16 tasks per suite, fills MBPP coverage, then fills the remaining HumanEval and MBPP second draws in fixed hash order until the joint 32-hour estimate is spent. The plan records every draw count before reference exclusions. If even full HumanEval plus a pass@2 cohort on each suite cannot fit, the preflight reports the incompatible rate.

**Summary.** For each dataset, cap and policy, report the task mean of the unbiased pass@k estimator above for k = 1 and 2. Each estimate includes only tasks with at least k draws and reports that denominator. Also report raw draw counts, tasks solved, passing AST counts per task, summed distinct ASTs and paired task-bootstrap intervals for differences against Base. The common-NFE and common-time summaries charge every draw in order and show the achieved spend. `shard-*/preflight.json` records exclusions and public-example coverage. `samples.jsonl` marks a complete shard and contains the prompt-token hashes, seeds, actual row counts, guide and grading calls, and timings. A retry reuses completed shards and atomically saved task files. Use the original array ID in `TEXT_RUN_ID` to retry under a new Slurm allocation.

## 2. Feedback training versus inference-time VGB

**Public checkpoint — to verify.** LLaDA 1.5 is reported as a preference-optimized LLaDA using variance-reduced preference optimization (VRPO). The candidate release ID is `GSAI-ML/LLaDA-1.5`. Availability of downloadable weights, exact parent/SFT stage, preference source (human, model or verifiable feedback), reward, license, tokenizer/template, training cost and Transformers 4.57 compatibility are **to verify**. A preference objective alone does not establish human feedback or use of the code reward. The offline workspace contained the weekly report and VGB materials. There was no model-card or weight check here. [Candidate model card](https://huggingface.co/GSAI-ML/LLaDA-1.5) · [LLaDA authors' repository](https://github.com/ML-GSAI/LLaDA)

On the CECS login node, `src.text.verify_checkpoint` reads both model cards, configurations, tokenizer artifacts, templates and Hub file listings at their resolved SHAs. It writes `docs/llada15_checkpoint.json` and `docs/llada15_checkpoint.md`. The note includes file sizes, the card-declared parent and license, tokenizer and chat-template equality, and card evidence for reviewing the lineage. Missing declarations remain unknown. Inspect the parent revision, any intermediate SFT and evidence for the reward before interpreting the comparison. The array uses the recorded SHA for each Hub ID. An existing snapshot directory is also accepted through `LLADA_CHECKPOINT`. Set `TEXT_POLICIES="base vgb"` for an unidentified local child.

| Weights | Base decoding | VGB decoding |
|---|---|---|
| Documented pre-feedback parent | Reference | Inference-time intervention |
| Feedback-trained child | Training-time intervention | Does VGB still improve the child? |

Define the common reward R(x,y) as one for passing every public example for x and zero otherwise. Use the identical scorer implementation, resource limits and preprocessing for both rows. Score the official suites separately to detect overfitting to sparse public examples. Freeze the prompt token IDs and check their logged hashes across checkpoints. When combining jobs, take the smallest per-task total NFE across all four cells. Report public reward, official pass rate, distinct passing programs, NFE, suite calls and elapsed time for each cell. List preference examples, feedback collection, training updates, hardware and GPU-hours as a separate one-time cost. Mark unreleased costs unknown. For deployment volume M, report training GPU-hours divided by M alongside inference GPU-hours per output.

A public child trained on a different reward supports a **transfer comparison** under the common evaluator. A same-training-reward claim needs evidence that its feedback optimized that reward. If the released lineage or reward differs, retain the transfer rows and plan a separate small adapter experiment using disjoint training prompts, preference pairs constructed with the frozen R, and held-out evaluation prompts. Label machine test feedback as such. Full 8B RL training is outside the pilot. One feedback-trained snapshot and its parent can exceed the entire available disk together. Use shared snapshots or run sequentially when space is available, keeping only the small results in the comparison directory.

Run these commands from the CECS login node with the campus HTTPS proxy exported. The check uses the existing environment. The first merge summarizes all four parent policies. The paired merge checks the two audits, prompts, seeds and budgets and computes the common per-task caps across the four checkpoint/decoder combinations.

```bash
cd "$HOME/data/sampling"
mkdir -p "$HOME/data/logs"
export HF_HOME="$HOME/data/hf_cache" PYTHONDONTWRITEBYTECODE=1
if [[ -n ${CECS_PROXY_URL:-} ]]; then export https_proxy="$CECS_PROXY_URL" HTTPS_PROXY="$CECS_PROXY_URL"; fi
py="$HOME/data/envs/mdmvgb/bin/python"
"$py" -m src.text.verify_checkpoint
parent=$(LLADA_CHECKPOINT=GSAI-ML/LLaDA-8B-Instruct sbatch --parsable src/text/cecs.sbatch)
parent=${parent%%;*}
child=$(LLADA_CHECKPOINT=GSAI-ML/LLaDA-1.5 sbatch --parsable --dependency="afterok:$parent" --time=03:20:00 src/text/cecs.sbatch)
child=${child%%;*}
echo "Parent $parent, child $child"
```

After both arrays finish, run the merges in the same shell using the printed job IDs.

```bash
root=outputs/cecs/text_v2
"$py" -m src.text.merge "$root/$parent"
"$py" -m src.text.merge "$root/$child"
"$py" -m src.text.merge "$root/$parent" --child "$root/$child"
```

For example, retry shard 2 of the parent with `TEXT_RUN_ID="$parent" LLADA_CHECKPOINT=GSAI-ML/LLaDA-8B-Instruct sbatch --array=2%1 src/text/cecs.sbatch`. A failed parent dependency needs the child resubmitted against the successful retry after the other parent shards finish. Each run writes under `outputs/cecs/text_v2/<array-job-id>/`. Each shard keeps stage timings in `docs/04_runtime_log.md` inside its output directory. The shared HF cache holds weights and benchmark downloads. Existing datasets can be supplied with `HUMANEVAL_FILE` (official JSONL or gzip) and `MBPP_FILE` (JSON array for the sanitized test split).

## 3. Maze repair on a learned proposal

### Protocol v1 and results

**CECS job 1662.** On 6 × 6, 8 × 8 and 10 × 10 grids with 216 held-out boards per size and three seeds, L2R regeneration reached approximately 100% goals at matched cost. On 10 × 10 `corrupt_early` at B = 1,024 the reported goal rates were 0.076 for any-position VGB and 1.0 for L2R. The suffix was disposable and the metric stopped at the first goal. L2R could erase the damaged draft and repeatedly produce a high-ranked feasible shortest path. Exact completion lookahead made each greedy extension viable, so these goal rates alone cannot establish the accuracy of the unaided learned proposal or the benefit of earlier edits for distinct outputs.

**CECS job 1639.** Both policies reached the goal on all 16 held-out 4 × 4 boards in both conditions. Goal rate saturated at the pilot cap of 64 model rows. Left-to-right returned shorter paths and spent fewer verifier calls. Entries are means per board. Excess counts moves to first arrival minus BFS distance.

| Start | Policy | Goal rate | Excess moves | Model NFE | Verifier calls | Backward edits |
|---|---|---:|---:|---:|---:|---:|
| Masked | Any-position | 1.0 | 3.125 | 13.9 | 382 | 1.94 |
| Masked | Left-to-right | 1.0 | 0.125 | 10 | 52 | — |
| Corrupt prefix | Any-position | 1.0 | 3.0 | 11 | 283 | — |
| Corrupt prefix | Left-to-right | 1.0 | 0.125 | 10 | 55 | 3 |

A dash marks a mean absent from the supplied results. The pilot scorer correctly subtracted BFS distance. The demonstrations included detours and random directions after arrival. Every first arrival earned the same reward. Any-position sampled among such routes. Left-to-right chose the highest-ranked feasible extension. The results do not quantify the contribution of each mechanism.

**Grids and training.** The sweep accepts `--grids SIDE:DENSITY:MAX_LEN ...`. Defaults are 6 × 6 at 0.30 with 17 slots, 8 × 8 at 0.34 with 23, and 10 × 10 at 0.38 with 29. Sample exactly `round(density × side²)` walls, excluding the opposite corners S and G. Require space for a shortest route and EOS, at least three distinct BFS-shortest routes, and at least two non-endpoint cul-de-sacs reachable before visiting G. Layout hashes partition training and evaluation independently of the seeds. Each board set contains distinct layouts.

Train one width-64, two-layer masked Transformer per grid and seed on 3,000 boards for 1,200 AdamW updates of 64 traces. Sample uniformly among shortest demonstrations by weighting each next move by its number of shortest continuations. Each target occupies `max_len` slots with directions, one EOS and trailing PAD. A collision, an action after first arrival, an absent EOS or any non-PAD tail makes the output invalid. A legal path ending before G is a valid miss. For a success, excess is its number of directions before EOS minus BFS distance. A successful detour still earns full goal reward.

**Paired starts.** Use the same 216 held-out boards per size for the three training and sampling seeds (461, 462, 463). Each policy receives the same checkpoint and input per board, case and seed.

| Case | Input to both policies |
|---|---|
| `masked` | All `max_len` slots are MASK. |
| `corrupt_prefix` | Reveal the first half of a good path's moves (at least two). Replace the first move with a boundary collision and mask the remainder after the revealed prefix. |
| `corrupt_early` | Start from a complete good path. Replace every direction in the first 30% of its moves, rounding up and preserving at least one suffix move. The first replacement collides. Keep all subsequent directions, EOS and PAD visible. |

Only the evaluator retains the clean path and corruption boundary. Any-position can restore earlier moves while preserving the suffix. Left-to-right must pop through the suffix to change the first move. Record all pops, action-only pops and distinct originally visible suffix actions removed, so EOS and padding can be accounted for separately. Several wrong moves can leave the verifier at zero after any single removal. Whether the sampler finds the local repair under budget is an empirical question.

**Search and verifier calls.** For a partial state, dynamic programming counts successful completions over the current cell and remaining tokens. Divide by six to the power of the mask count for the exact success probability under independent uniform U, D, L, R, EOS and PAD fills. Both policies use this value and binary terminal reward. Left-to-right ranks feasible next tokens by proposal probability times value. Every positive-value prefix has a feasible extension. On an infeasible prefix, the control pops one token at a time and spends no model rows on those pops.

In job 1639, with `m` masks, any-position scored four reveals at each mask and one removal at each revealed position, or `4m + (10 − m)` candidate queries per model row. It also requested the current state again, checked terminal rewards repeatedly and used no cache. The new walk reuses the shared singleton VGB candidate weights with λ = γ = 1 and backward multiplier 0.25. The current value cancels in the draw. Shortlist up to three random positions per direction, score all six tokens for each reveal, and score one parent for each removal (at most 21 candidate queries per row). Set `--shortlist` to the grid's `max_len` for exhaustive positions. The maze adapter preserves positive probabilities below the generic adapter's 10⁻⁸ floor. A 10⁻³⁰⁰ sampling floor permits edits on all-zero shortlists. Both policies cache identical queries within a draw. Comparing distinct any-position candidates still incurs verifier cost.

**Matched budgets.** Charge one NFE per denoiser row and one verifier call per uncached evaluation, including a fresh final grade reserved at every cap. Report `NFE + w × verifier_calls` at unit weight and at an explicit default `w = 0.25` for sensitivity. Measure sampling seconds separately. At caps 32, 64, 128, 256, 512 and 1,024, report goal rate, successes, denominator, mean actual spend, mean NFE, mean verifier calls, backward edits, lost suffix actions and mean BFS excess among affordable successes (null for zero successes). Stop on the first completed success. Budget-independent proposals allow one trajectory to supply both curves. Take its longest affordable sequence of calls, counting work spent on a partially scored shortlist. Only commit an edit after scoring its candidates. All failed and incomplete returns stay in the denominator.

Under `outputs/maze/<job-id>/`, `summary.jsonl` contains per-seed and pooled curve points, and `goal-rate-*.png` plots the pooled curves by grid, case and weight. Each pooled point covers 648 board-seed draws on 216 distinct boards. `paths.jsonl` records paired inputs, output and counters at the largest cap under the cheaper weight, and the cost and outcome at every curve point. Raw counters distinguish verifier requests, cache hits, value calls, reward calls and final grading. Use the board index and seed to compare repairs on the same input.

### Protocol v2

**Hypothesis.** At 128 model NFE, the ability to revise an early move while retaining later draft moves will yield more distinct correct repairs per board than regenerating the mutable prefix L2R with the suffix in view. Repeated recovery of one easy path earns one distinct output. Regeneration may win if sampling fresh prefixes explores more alternatives per row. A second comparison measures the cost of ignoring the required suffix during generation.

**Paired inputs.** Use the v1 10 × 10 grid (0.38 walls, 29 slots) to revisit the 0.076 versus 1.0 result. In the fixed v1 pool of 216 test layouts (board seed 1901), draw one uniform shortest demonstration per board using a separate deterministic board-index seed. Split its actions after the first half (round down). Lock the remaining actions, EOS and PAD at their original indices. Count successful completions of the entirely masked prefix with the exact verifier. Take the first 64 boards with at least three such routes, or all qualifying boards if fewer. Report the pool and retained counts. This filter ensures that the suffix itself permits diversity. In the mutable half, replace action zero with a boundary collision, mask odd indices and keep the other draft moves visible. After correcting the early error, multiple slots still need to be filled. All seeds and arms receive the same board, damaged draft and boundary. The clean prefix is withheld from search.

**Arms.** Fit the v1 proposal at the original strength (3,000 training boards, 1,200 updates) for each seed 461–463. Use the same checkpoint and draw seed within each board/seed pair. All arms know the route length through the fixed EOS/PAD tail. All use the same exact completion value, binary goal reward and proposal temperature 1.

| Arm | One attempt |
|---|---|
| L2R regenerate | Erase all actions, reveal from the left, then grade the completed route against the original locked suffix. A goal with a different suffix earns zero. |
| L2R constrained | Erase the damaged prefix. The collision in slot zero forces a prefix decoder to roll back to the start. Keep the full locked suffix in every model and verifier input. Sample the next token with weight equal to its model probability times the child completion value, as in the regenerate arm. |
| Any-position VGB | Start from the damaged draft. Apply the v1 singleton reveal/remask kernel anywhere in the mutable prefix, considering every editable position, with λ = γ = 1 and backward multiplier 0.25. Keep the locked suffix in every model and verifier input. |

**Budget and metrics.** For each board, seed and arm, spend exactly 32, 128 and 256 cumulative model rows along one stream. Each selected edit uses one denoiser row. Grade every completed attempt, then restart from that arm's starting state even after a duplicate. Count only selected complete outputs. An unfinished attempt consumes its rows. Count distinct accepted direction strings separately within each board/seed stream, through first arrival at G. Also report completed attempts, raw goals before suffix grading, accepted outputs including duplicates, fraction of streams with any accepted output, actual NFE and verifier calls (uncached partial values, terminal rewards and fresh grades). An early remask counts a selected removal at slot zero while a later mutable action is still visible. Cache search values within each stream. Input construction and training are outside inference cost. Separate verifier counts expose the extra work of scoring many VGB candidates.

**Inference and decision.** Average within-board paired differences in distinct counts over the three seeds, then average boards equally. Resample whole boards with replacement 2,000 times (seed 1901), keeping all seeds and arms together, for percentile 95% intervals. The single primary contrast is VGB minus constrained L2R at 128 NFE. A lower endpoint above zero supports the hypothesis under this model-NFE budget. An upper endpoint below zero favors constrained L2R. An interval touching or crossing zero is inconclusive. Other budgets and both contrasts with full regeneration (VGB and constrained L2R) are descriptive. Keep the selection, primary budget and rule fixed when reporting results.

From the repository root with the CECS log directory in place, run `sbatch src/maze/cecs_v2.sbatch`. Under `outputs/cecs/maze_v2/$SLURM_JOB_ID/`, `summary.json` and `table.txt` contain arm means, paired contrasts and the primary decision. `boards.jsonl` retains the paired inputs, first discovery of each accepted route and cumulative counters. The job runs CPU tests before training. With 64 boards the sweep uses 147,456 inference rows and three fits. Budget roughly 0.5–2 hours on one RTX 5090 assuming 5–35 ms per inference row plus training and setup. This estimate awaits CECS stage timings.

### Protocol v2.1 — pre-registered addendum

**Hypothesis.** Remembering paths across attempts will help VGB find more distinct suffix-preserving goal paths than constrained L2R with the same accepted-path memory at 128 model NFE. On QM9, Round 4 VGB-Tree matched Momentum's distinct passes at about 66% of its model NFE. The maze experiment applies the three memory mechanisms to the v2 maze walk. [Round 4](TREE_BACKTRACK.md#round-4)

**Pairing.** Rerun the three v2 arms and add the two arms below. Use the same first 64 eligible 10 × 10 boards, damage, locked suffix, draw seeds, proposal seeds 461–463 and checkpoints as v2. Each board/seed/arm starts with empty memory and keeps it across attempts and budget readings. Only selected, graded paths enter the archive.

| New arm | Search and duplicate handling |
|---|---|
| `vgb_tree` | Use the v2 any-position kernel. On a repeated accepted direction string, retain the completed state. Its next ordinary VGB edit can only remask a mutable slot. A new goal enters the archive and starts a fresh attempt. For a partial candidate with at least one valid completion, count compatible archived paths. If that count equals its exact number of valid completions, divide its raw completion value by one plus the count. Apply this penalty after reading the raw value, including on cache hits. |
| `l2r_constrained_excl` | Use the v2 constrained prefix draw and the same archive. Reject a repeated accepted direction string and resample from the fully masked prefix. Keep the v2 extension weights. |

**Cost.** Both new arms cache model logits and raw verifier answers by exact token state within the stream, including the locked suffix. Terminal grading reuses the exact goal reward. Each hit is free and counted. The caps of 32, 128 and 256 apply to physical model rows. Include all subsequent cached edits through the next model miss at each cap. End a stream once all suffix-compatible routes have been found or after 256 consecutive edits using cached logits, so a closed cycle of free edits terminates. Carry its observed counts and actual spend forward to larger caps. Report cumulative attempts, accepted and distinct paths, duplicate rejections, duplicate-triggered remasks, model and verifier hits, actual calls and both stopping indicators. Record the physical model NFE of each first discovery.

**Decision.** The single primary contrast is `vgb_tree` minus `l2r_constrained_excl` in distinct paths per board at 128 NFE. Use v2's paired board bootstrap with all three seeds together, 2,000 resamples, seed 1901 and a percentile 95% interval. A lower endpoint above zero supports VGB-Tree. An upper endpoint below zero favors constrained L2R with exclusion. An interval touching or crossing zero is inconclusive. Also report Tree minus plain constrained L2R and Tree minus v2 VGB, and show every contrast at all three caps.

Run `sbatch src/maze/cecs_v21.sbatch` from the CECS checkout. The job runs the maze CPU tests first, reuses each available `maze-<seed>.pt` from `MAZE_V2_DIR` (default `outputs/cecs/maze_v2/1677`) and trains any missing seed with the v2 settings. Read `boards.jsonl`, `summary.json` and `table.txt` under `outputs/cecs/maze_v21/$SLURM_JOB_ID/`.

### Protocol v2 results (CECS job 1677)

On 64 boards and three seeds, constrained L2R found 4.85 distinct suffix-preserving goal paths per board at 128 NFE, VGB found 2.08 and L2R regenerate found 1.95. VGB accepted 19.6 paths per board, including repeats. The pre-registered v2 decision favors constrained L2R.

## CECS cost and execution

| Stage | Work on one RTX 5090, 4 CPUs, 24 GiB host memory | Planning estimate |
|---|---|---|
| Maze | Nine fits of 1,200 batches and 11,664 draws (3 sizes × 3 seeds × 216 boards × 3 starts × 2 policies) | One GPU, four-hour allocation. End-to-end runtime awaits CECS measurement. |
| Text, warm cache | 4 problems × 2 draws × 4 methods × at most 32 NFE = 1,024 denoiser rows. Base alone uses 256. BF16 weights occupy about 16 GB of the 32 GB GPU. | Assuming 0.1–0.6 s per row, roughly 2–10 min of sampling before grader and startup overhead. Allow 5–30 min warm for the job. |
| First asset fetch | About 16 GB at an assumed 10–100 MB/s, plus small configs, tokenizer and HumanEval | Roughly 3–27 min additional, with a 90 min total text allocation |
| Feedback comparison | Two rows × 2 decoders × 4 tasks × 2 draws × 32 NFE = at most 1,024 rows across sequential jobs | Similar warm inference scale to the four-decoder pilot, plus one model load per checkpoint. Prior training cost is separate. |

Use the stage times in `docs/04_runtime_log.md` and the row-level durations to replace these assumptions. The long tail is repeated sandbox timeouts during VGB, cold downloads, or unavailable cluster user namespaces. The four public problems may be in pretraining data. Two draws can easily yield zero distinct passing solutions or obscure a genuine difference.

In a CECS login shell, with the reviewed files in `$HOME/data/sampling` on `nam`, run the following in order. Slurm inherits the site's exported HTTPS proxy. For a cold cache with no proxy in the environment, the commands read the actual CECS proxy URL from the operator. A complete local snapshot and official JSONL or JSONL.GZ can also be supplied via `LLADA_CHECKPOINT` and `HUMANEVAL_FILE`. To pin a Hub revision on first download, export `LLADA_REVISION` to its SHA.

```bash
(
  set -eu
  cd "$HOME/data/sampling"
  test "$(git branch --show-current)" = nam
  mkdir -p "$HOME/data/logs" "$HOME/data/hf_cache"
  df -h "$HOME/data/hf_cache"
  maze_job=$(sbatch --wait --parsable src/maze/cecs.sbatch)
  cat "outputs/maze/${maze_job%%;*}/summary.jsonl"

  proxy_url=${CECS_PROXY_URL:-${https_proxy:-${HTTPS_PROXY:-}}}
  if [[ -z $proxy_url && ( -z ${LLADA_CHECKPOINT:-} || -z ${HUMANEVAL_FILE:-} ) ]]; then
    read -rsp 'CECS HTTPS proxy URL (Enter for a prepared cache): ' CECS_PROXY_URL
    echo
    export CECS_PROXY_URL
    proxy_url=$CECS_PROXY_URL
  fi
  text_job=$(sbatch --wait --parsable src/text/cecs.sbatch)
  out="outputs/text/${text_job%%;*}"
  cat "$out/summary.jsonl"
  if [[ -n $proxy_url ]]; then
    export https_proxy="$proxy_url" HTTPS_PROXY="$proxy_url" NO_PROXY= no_proxy=
    curl -fsSL --max-time 45 \
      https://huggingface.co/api/models/GSAI-ML/LLaDA-1.5 -o "$out/feedback-metadata.json"
    revision=$("$HOME/data/envs/mdmvgb/bin/python" -c \
      'import json, sys; print(json.load(open(sys.argv[1]))["sha"])' "$out/feedback-metadata.json")
    curl -fsSL --max-time 45 \
      "https://huggingface.co/GSAI-ML/LLaDA-1.5/raw/$revision/README.md" -o "$out/feedback-card.md"
    cat "$out/feedback-card.md"
  fi
)
```

The asset stage checks free bytes on the cache filesystem against the sizes of uncached Hub files plus a 2 GiB reserve, counting an incomplete shard at its full size. Check the account's disk quota separately if it is smaller than filesystem availability. It resolves one Hub revision, downloads one weight format with its model code and tokenizer into `$HOME/data/hf_cache/hub`, and loads directly from that snapshot. The job records the resolved paths, dataset hash, prompt hashes and library versions. An already cached standard Hub snapshot can be passed directly by path. Inspect `$HOME/data/logs/nam_{maze,llada}-<job-id>.out` for stage failures. Maze raw paths, training loss and weights are in `outputs/maze/<id>/`. Text source, statuses and costs are in `outputs/text/<id>/samples.jsonl`.
