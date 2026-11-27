# Tree-Backtrack for masked QM9 generation

Tree-Backtrack searches for distinct valid canonical SMILES with QED ≥ 0.5614854131280362. It shares one confidence-ordered reveal tree across the unconditional generation slots, reuses neural predictions at shared states, and can remask several recent assignments when the verifier identifies a better ancestor. This is a **coverage heuristic**. The shortlist, adaptive remasking, exclusion of successful leaves, and finite stopping rule all affect the output distribution.

## Design iterations

1. **Which trajectories share work?** The first design attached a rejection trie to random MDM reveal histories. Two trajectories could reveal the same atoms in opposite orders and miss each other's trie entries. The prior MDM experiment saw little effective pruning. A fixed left-to-right order would share paths, but the corrected AR experiment gained only 1.5 distinct Pass95 at the full budget. **Revision.** Choose the next position deterministically from the MDLM's confidence over all masks. At any given state every candidate assigns the same position, while different states can reveal chemically relevant positions in different orders. Key predictions by the entire masked token vector. Even when output slots choose different first tokens, the second slot reuses the root. [Decision log](../../cars-mdm-smc/docs/03_decision_log.md) · [Corrected AR results](../../cars-mdm-smc/docs/RESULTS.md)

2. **When is it worth undoing work?** An unconditional edit near every leaf adds cost to good paths. In the ten-seed CECS comparison, SMC plus a late edit averaged 1,462.2 distinct Pass95 at adjusted cost 200,000 versus 1,507.7 for plain SMC. Always undoing the last reveal could also miss an earlier bad choice. **Revision.** Compare the current verifier value with those of recent ancestors that have an alternative. A large relative drop permits an immediate remask to the highest-valued such ancestor. A failed exact terminal check also permits recovery. After a remask the first refill must use a sibling. Cap both the lookback and the number of repairs. The VGB inspiration is the use of values on masked parents to choose a backward move. [CECS results](../../cars-mdm-smc/docs/RESULTS.md) · [MDM-VGB, §4.1](../../cars-mdm-smc/results/source_papers/mdm_vgb.pdf)

3. **What can a rejection safely remove?** A weak verifier score can hide a passing descendant. A shortlist of four may omit a fifth feasible token. Conversely, closing just the token string for `OCC` still allows `CCO` to return the same molecule. **Revision.** A verifier drop triggers a one-move detour. Permanent closure requires a completed leaf or exhaustion of every token in the parent's finite model support. Keep a separate set of canonical identities from the exact scorer. An unfamiliar spelling can still cost a first visit. Once detected, the alias is suppressed and its token path is also closed. Process slots serially so discoveries affect the very next draw and costs have an unambiguous output prefix. [Original CARS, §3](../2510.01902v2.pdf) · [Reference trie](../../refs/cars/cars/oracle_trie.py) · [QM9 scoring](../src/qm9/task.py)

## Search policy

The pilot uses one frozen model, one verifier in evaluation mode and a 32-position all-mask root. A tree belongs to the task's declared reward context, prompt and initial token tuple. QM9 validation IDs are interchangeable generation slots. Fixed input positions stay fixed. The denoiser receives the usual noise level determined by the current mask fraction, so its input is the same whenever a state recurs. A task without a context-sharing declaration receives a separate tree per example.

1. At each masked position compute the non-mask token distribution at temperature `T`. Reveal the position with the highest single-token probability, breaking ties by lowest position. Keep that position and its ranked token log probabilities in the CPU cache. Two visits to the same state get the same reveal position even if some children have since closed.
2. Take the top `K` open tokens at that position, breaking probability ties by token ID. Lower-ranked tokens enter as earlier ones close. Batch the missing learned verifier values for these children, including terminal candidates. Draw one child with weight `p(token | state) × max(V(child), 1e-8)`. Only the selected, fully revealed leaf gets an exact chemistry evaluation.
3. Retain each parent and its verifier value along the active path. Among the last four parents with an available sibling, consider those for which `V(current) < 0.5 × V(parent)`. Choose the highest-valued qualifying parent, preferring the nearest on ties. A failed leaf makes all recent parents with siblings eligible. Restore that partial assignment, discard its later reveals, and temporarily exclude the undone edge for one refill. If a failed leaf has no available repair, restart at the root while budget remains.
4. Every reached leaf closes its raw token path when exclusion is enabled. Closure propagates to the root only through exhausted parents. This implements visited-leaf exclusion. Partially depleted branches retain their original token weight until closure. Every valid exact-scored leaf enters the canonical archive, including a valid leaf below threshold. The first eligible passing molecule ends the slot. At the cap or root exhaustion, return the first eligible valid nonpass from this slot, or an empty failure row. A partial assignment never counts as a molecule.

The default move cap is three times the initial number of masks (96 moves on QM9), with at most two remasks per slot. One reveal or one multi-token remask consumes a move. Before a repair or root restart, the sampler checks that the remaining moves can refill every resulting mask. The final reveal can earn a pass at the exact cap. Positional confidence and forward value weighting also run in the forward-only ablation. Defaults and all three switches live in `algorithms.Tree-Backtrack`. [Sampler](../src/algorithms/tree_backtrack.py) · [Configuration](../src/algorithms/config.py)

## Accounting

Each JSONL row pays for the work done since the previous output. This includes unsuccessful attempts, discarded shortlist candidates and work preceding a fallback. The runner preserves the existing `output`, `canonical_smiles`, `valid`, `qed`, `pass95`, and `stats.nfe` fields.

| Per-output field in `stats` | Unit |
|---|---|
| `nfe` | Actual denoiser state rows, one per missed model lookup |
| `verifier_nfe`, `verifier_batches` | Learned verifier state rows and calls to its batch API, respectively |
| `model_cache_hits`, `verifier_cache_hits`, `cache_hits` | Avoided neural rows by network and their sum. Each contributes zero NFE |
| `scorer_evaluations`, `invalid_leaves`, `canonical_duplicates` | Exact terminal scoring requests, invalid results and previously encountered valid identities |
| `excluded_tokens` | Previously closed token choices encountered over all expansions. The same closed edge can be counted at different visits |
| `backward`, `partial_backtracks`, `remasked_tokens`, `restarts` | Local repairs, repairs before reaching a leaf, number of undone reveals, and root restarts |
| `budget_exhausted`, `exhausted` | Remaining move budget cannot reach another eligible leaf, or the context ran out of token leaves. The final passing leaf can also exhaust the tree |

Reading a value already carried on the active path takes no neural call. The runner checks the sum of `verifier_nfe` against the verifier's independent state counter. Compute **U95(B)** as the distinct passing canonical identities in the longest completed output prefix with cumulative cost ≤ B. Report both model NFE and `C = nfe + 0.1367 × verifier_nfe`. The multiplier comes from the prior CECS batch-one latency measurement. Batched verifier rows, RDKit work, CPU bookkeeping and cache memory affect elapsed time differently. Report sampling seconds alongside the proxy. The cache and the exclusion sets grow with the number of states visited in one run. Each expanded state's cached model prediction occupies one position's vocabulary vector. [Cost convention](../../cars-mdm-smc/docs/RESULTS.md) · [Prefix metric](../src/qm9/compare_results.py)

## Hypotheses and ablations

The weekly comparison found 3,993 distinct Pass95 among 5,895 passing VGB-Momentum outputs, at 2,016,442 logged model NFE for 6,695 slots. The 1,902 repeat passes and 301.19 NFE per slot give the tree two opportunities to gain coverage. For scale, that run found 1.98 distinct passes per 1,000 model NFE. At 96 NFE per slot, a distinct pass in just over 19% of slots would clear that historical full-run rate. Cache reuse can lower the break-even fraction. Verifier cost can raise it. VGR found 1,509 distinct passes at the smallest common model budget of 214,240, versus 588 for Momentum. The old rows omit their sampling seed and verifier totals. [Weekly report](../../inference_time_scaling.pdf) · [Full comparison](../reports/modal-comparison-2026-11-18/comparison.csv) · [Common budget](../reports/modal-comparison-2026-11-18/common_budget.csv)

| Seed-1 pilot arm | Prediction and what would challenge it |
|---|---|
| Full method | Shared ancestors produce model and verifier hits. Across 512 unconditional slots, retained valid canonical identities are unique. The primary efficiency prediction is higher U95 at equal adjusted cost than either structural ablation below. Equality or a reversal fails that prediction for this seed. |
| `cache: false` | Recompute all requested neural predictions while retaining the tree's exclusion and path records. Expect zero cache hits and higher charged cost. With deterministic predictions and the same random draws, the ordered outputs should match. The binary-tree test requires this equality. A QM9 divergence warrants checking batch-dependent verifier numerics. |
| `exclusion: false` | Keep caching and repairs. Disable both raw-path closure and canonical rejection, counting repeats for diagnosis. Expect more returned duplicate passes and lower matched-cost U95. Few duplicates or higher U95 would undercut the case for exclusion. |
| `backtracking: false` | Keep the same forward guidance, closure, move cap and root retries. Disable local remasking and the root-value query used only to choose repairs. Expect zero remasks. Full should show some partial-state repairs and higher matched-cost U95. Cost without a coverage gain repeats the failure mode seen for late SMC edits. |

The direct Momentum prediction is higher distinct Pass95 per unit of adjusted cost on the **same checkpoint, scorer, seed and output protocol**. A paired comparison of complete runs can use each run's total verifier evaluations and model NFE. A matched adjusted-cost *prefix* also needs per-output verifier counts for Momentum. The four-arm CECS pilot tests the mechanisms on CECS assets. The historical Modal table uses other weights and lacks those verifier counts. A single seed or a comparison with that table alone cannot establish a head-to-head win. Further failure modes include poor verifier calibration on confidence-ordered partials, alias-heavy EOS suffixes and low GPU utilization from serial model expansion.

## CECS pilot

From a CECS login shell with the reviewed files in `$HOME/data/sampling`, submit the four arms in one allocation. The first stage runs the unit suite under `tests/`, including the tiny-model tests for reuse, remasking and canonical exclusion. Each fresh inference process then uses `config-cecs/qm9_inference.yaml`, seed 1 and the first 512 validation slots.

```bash
cd "$HOME/data/sampling"
mkdir -p "$HOME/data/logs"
job_id=$(sbatch --parsable --wait jobs/cecs_tree_backtrack.sbatch)
job_id=${job_id%%;*}
```

After the job finishes, inspect the exit code and pilot comparison. Each arm also has a JSONL and log in the same directory. The CSV includes full-run metrics and U95 at the minimum total cost covered by all four arms, computed independently for the two cost definitions. Stage durations are appended to `docs/04_runtime_log.md`.

```bash
sacct -j "$job_id" --format=JobID,State,ExitCode,Elapsed
cat "outputs/cecs/tree_backtrack/$job_id/comparison.csv"
```

## Tóm tắt tiếng Việt

Tree-Backtrack chọn vị trí mở mặt nạ theo độ tin cậy của mô hình. Những lượt sinh đi qua cùng trạng thái dùng lại dự đoán đã lưu. Khi giá trị verifier giảm mạnh hoặc phân tử ở lá không đạt yêu cầu, thuật toán có thể quay về trạng thái tổ tiên có giá trị cao và thử nhánh khác. Cây đóng đường đi đã duyệt, còn canonical SMILES giúp nhận ra hai cách viết của cùng một phân tử. Pilot trên CECS so sánh phương pháp đầy đủ với ba biến thể lần lượt tắt bộ nhớ đệm, loại trùng và quay lui. Tiêu chí chính là số phân tử Pass95 khác nhau ở cùng chi phí mô hình và verifier. Ưu thế so với VGB-Momentum vẫn là giả thuyết cần kiểm chứng trên cùng checkpoint.
