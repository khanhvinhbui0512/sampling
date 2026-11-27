# Testing inference-time scaling beyond QM9

Section 1.2 asks whether the ability to change an earlier decision buys more correct, distinct outputs at a fixed cost. Two CECS jobs implement the first measurements. The text job runs four decoders on one LLaDA checkpoint. The maze job trains one proposal model and compares two edit policies on the same held-out boards. All runtime ranges below are planning estimates. The pilot results and checkpoint verification are pending. [Weekly report, §1.2](../../inference_time_scaling.pdf)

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

Generate connected start-to-goal tasks on 4 × 4 grids with independent wall probability 0.22, start in the upper left and goal in the lower right. A reverse BFS supplies distances and successful training demonstrations. The horizon is ten actions for **every** 4 × 4 board. Keep only boards reachable within the horizon. Board hashes assign training and evaluation partitions, and exact boards are deduplicated within each partition.

Train a width-64, two-layer bidirectional Transformer on 256 training boards for 400 AdamW updates of 64 traces. Each trace samples legal actions that leave enough steps to finish, then fills unused slots with random directions. Mask with a random per-trace noise level and train cross-entropy on masked positions. The model sees the wall map and noisy path. Its four possible predictions are U, D, L and R. MASK is an input/edit symbol. Both policies load the same trained checkpoint.

Evaluate 16 held-out boards. Start each from all masks and from a partial demonstration whose first action has been replaced by an immediate boundary collision. Pair the initial path and seed across policies. Log results by initial condition.

- **Any-position VGB** considers singleton reveals and removals anywhere, with all four actions and all available positions shortlisted. It uses the learned logits, the exact uniform-completion value, parent weighting λ = 1 and backward multiplier 0.25. It stops on a successful terminal path or at its 64-row model cap.
- **Left-to-right backtracking** ranks feasible extensions of the first mask by model probability times the same value. It stores remaining alternatives on the prefix, and pops only the last revealed action when a branch is infeasible or exhausted. A cached pop uses zero model calls. An initial invalid first move can require several pops. The exact oracle makes this a strong control.

The value function propagates probability mass through the grid for independent uniform fills of all masks. A collision loses its mass and the first goal visit absorbs it. This oracle is exact for the stated fill distribution. Terminal grading requires a fully specified action array and simulates only through the first goal visit. Report legal path rate (including legal misses), goal-reaching rate over all returns, and mean moves to first goal minus BFS optimum **among successes**, with success count and null for no successes. Report actual denoiser rows, partial-value calls, terminal-reward calls, the final grading call, their verifier-call total, backward edits and sampling seconds. No free forced completion occurs at the cap.

The corner start, early corruption and exact oracle make this an intentionally narrow test. If both policies saturate, vary the corrupted position with paired seeds, then increase side length, obstacle density or tighten the NFE cap. Train a checkpoint for each new grid shape. Recheck attainable horizon, success counts and training/evaluation board disjointness before interpreting an excess-length mean.

## CECS cost and execution

| Stage | Work on one RTX 5090, 4 CPUs, 24 GiB host memory | Planning estimate |
|---|---|---|
| Maze | 400 small training batches and 16 boards × 2 initial states × 2 policies × at most 64 inference rows | Roughly 2–15 min, 30 min allocation |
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
