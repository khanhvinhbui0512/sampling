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

## 2. Feedback training versus inference-time VGB

**Public checkpoint — to verify.** LLaDA 1.5 is reported as a preference-optimized LLaDA using variance-reduced preference optimization (VRPO). The candidate release ID is `GSAI-ML/LLaDA-1.5`. Availability of downloadable weights, exact parent/SFT stage, preference source (human, model or verifiable feedback), reward, license, tokenizer/template, training cost and Transformers 4.57 compatibility are **to verify**. A preference objective alone does not establish human feedback or use of the code reward. The offline workspace contained the weekly report and VGB materials. There was no model-card or weight check here. [Candidate model card](https://huggingface.co/GSAI-ML/LLaDA-1.5) · [LLaDA authors' repository](https://github.com/ML-GSAI/LLaDA)

First check the card, release history, parent revision and paper/training recipe through the CECS proxy. Pin the repository and commit SHA, and inspect file sizes before fetching a shard. Record any intermediate SFT, prompt or data changes. The following paired design can reuse the text job with `TEXT_POLICIES="base vgb"` and a supplied local `LLADA_CHECKPOINT` for each row.

| Weights | Base decoding | VGB decoding |
|---|---|---|
| Documented pre-feedback parent | Reference | Inference-time intervention |
| Feedback-trained child | Training-time intervention | Does VGB still improve the child? |

Define the common reward R(x,y) as one for passing every public example for x and zero otherwise. Use the identical scorer implementation, resource limits and preprocessing for both rows. Score the official suites separately to detect overfitting to sparse public examples. Freeze the prompt token IDs and check their logged hashes across checkpoints. When combining jobs, take the smallest per-task total NFE across all four cells. Report public reward, official pass rate, distinct passing programs, NFE, suite calls and elapsed time for each cell. List preference examples, feedback collection, training updates, hardware and GPU-hours as a separate one-time cost. Mark unreleased costs unknown. For deployment volume M, report training GPU-hours divided by M alongside inference GPU-hours per output.

A public child trained on a different reward supports a **transfer comparison** under the common evaluator. A same-training-reward claim needs evidence that its feedback optimized that reward. If the released lineage or reward differs, retain the transfer rows and plan a separate small adapter experiment using disjoint training prompts, preference pairs constructed with the frozen R, and held-out evaluation prompts. Label machine test feedback as such. Full 8B RL training is outside the pilot. One feedback-trained snapshot and its parent can exceed the entire available disk together. Use shared snapshots or run sequentially when space is available, keeping only the small results in the comparison directory.

## 3. Maze repair on a learned proposal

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
