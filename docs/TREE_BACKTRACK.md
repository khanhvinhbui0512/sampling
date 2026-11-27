# Tree-Backtrack for masked QM9 generation

Tree-Backtrack searches for distinct valid canonical SMILES with QED ≥ 0.5614854131280362. The tree shares model predictions and visited paths across unconditional generation slots. The primary coverage metric is now distinct Pass95 with at most nine heavy atoms. [Round 2](#round-2) describes the current defaults, pilot decision and CECS jobs. The design and hypotheses below record the original confidence-ordered search.

## Design iterations

1. **Which trajectories share work?** The first design attached a rejection trie to random MDM reveal histories. Two trajectories could reveal the same atoms in opposite orders and miss each other's trie entries. The prior MDM experiment saw little effective pruning. A fixed left-to-right order would share paths, but the corrected AR experiment gained only 1.5 distinct Pass95 at the full budget. **Revision.** Choose the next position deterministically from the MDLM's confidence over all masks. At any given state every candidate assigns the same position, while different states can reveal chemically relevant positions in different orders. Key predictions by the entire masked token vector. Even when output slots choose different first tokens, the second slot reuses the root. [Decision log](../../cars-mdm-smc/docs/03_decision_log.md) · [Corrected AR results](../../cars-mdm-smc/docs/RESULTS.md)

2. **When is it worth undoing work?** An unconditional edit near every leaf adds cost to good paths. In the ten-seed CECS comparison, SMC plus a late edit averaged 1,462.2 distinct Pass95 at adjusted cost 200,000 versus 1,507.7 for plain SMC. Always undoing the last reveal could also miss an earlier bad choice. **Revision.** Compare the current verifier value with those of recent ancestors that have an alternative. A large relative drop permits an immediate remask to the highest-valued such ancestor. A failed exact terminal check also permits recovery. After a remask the first refill must use a sibling. Cap both the lookback and the number of repairs. The VGB inspiration is the use of values on masked parents to choose a backward move. [CECS results](../../cars-mdm-smc/docs/RESULTS.md) · [MDM-VGB, §4.1](../../cars-mdm-smc/results/source_papers/mdm_vgb.pdf)

3. **What can a rejection safely remove?** A weak verifier score can hide a passing descendant. A shortlist of four may omit a fifth feasible token. Conversely, closing just the token string for `OCC` still allows `CCO` to return the same molecule. **Revision.** A verifier drop triggers a one-move detour. Permanent closure requires a completed leaf or exhaustion of every token in the parent's finite model support. Keep a separate set of canonical identities from the exact scorer. An unfamiliar spelling can still cost a first visit. Once detected, the alias is suppressed and its token path is also closed. Process slots serially so discoveries affect the very next draw and costs have an unambiguous output prefix. [Original CARS, §3](../2510.01902v2.pdf) · [Reference trie](../../refs/cars/cars/oracle_trie.py) · [QM9 scoring](../src/qm9/task.py)

## Round 1 search policy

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

## Round 1 hypotheses and ablations

The weekly comparison found 3,993 distinct Pass95 among 5,895 passing VGB-Momentum outputs, at 2,016,442 logged model NFE for 6,695 slots. The 1,902 repeat passes and 301.19 NFE per slot give the tree two opportunities to gain coverage. For scale, that run found 1.98 distinct passes per 1,000 model NFE. At 96 NFE per slot, a distinct pass in just over 19% of slots would clear that historical full-run rate. Cache reuse can lower the break-even fraction. Verifier cost can raise it. VGR found 1,509 distinct passes at the smallest common model budget of 214,240, versus 588 for Momentum. The old rows omit their sampling seed and verifier totals. [Weekly report](../../inference_time_scaling.pdf) · [Full comparison](../reports/modal-comparison-2026-11-18/comparison.csv) · [Common budget](../reports/modal-comparison-2026-11-18/common_budget.csv)

| Seed-1 pilot arm | Prediction and what would challenge it |
|---|---|
| Full method | Shared ancestors produce model and verifier hits. Across 512 unconditional slots, retained valid canonical identities are unique. The primary efficiency prediction is higher U95 at equal adjusted cost than either structural ablation below. Equality or a reversal fails that prediction for this seed. |
| `cache: false` | Recompute all requested neural predictions while retaining the tree's exclusion and path records. Expect zero cache hits and higher charged cost. With deterministic predictions and the same random draws, the ordered outputs should match. The binary-tree test requires this equality. A QM9 divergence warrants checking batch-dependent verifier numerics. |
| `exclusion: false` | Keep caching and repairs. Disable both raw-path closure and canonical rejection, counting repeats for diagnosis. Expect more returned duplicate passes and lower matched-cost U95. Few duplicates or higher U95 would undercut the case for exclusion. |
| `backtracking: false` | Keep the same forward guidance, closure, move cap and root retries. Disable local remasking and the root-value query used only to choose repairs. Expect zero remasks. Full should show some partial-state repairs and higher matched-cost U95. Cost without a coverage gain repeats the failure mode seen for late SMC edits. |

The direct Momentum prediction is higher distinct Pass95 per unit of adjusted cost on the **same checkpoint, scorer, seed and output protocol**. A paired comparison of complete runs can use each run's total verifier evaluations and model NFE. A matched adjusted-cost *prefix* also needs per-output verifier counts for Momentum. The four-arm CECS pilot tests the mechanisms on CECS assets. The historical Modal table uses other weights and lacks those verifier counts. A single seed or a comparison with that table alone cannot establish a head-to-head win. Further failure modes include poor verifier calibration on confidence-ordered partials, alias-heavy EOS suffixes and low GPU utilization from serial model expansion.

## Round 2

### What CECS measured

Jobs 1660 (Tree) and 1627 (comparators) used the same config-cecs checkpoint, seed 0 and 6,695 validation slots. U95 counts distinct passing canonical molecules. The size-restricted column counts those with at most nine RDKit heavy atoms. A molecule within that limit can still be absent from QM9.

| Method | U95 ≤9 | U95 unrestricted | Model NFE | Learned verifier rows | Scaffolds | IntDiv | Mean heavy atoms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original Tree, with repairs | 157 | 2,216 | 9,173 | 46,374 | 604 | 0.867 | 10.0 |
| Original Tree, forward only | 227 | 2,706 | 10,568 | ~56k | 683 | 0.869 | 10.0 |
| VGB-Momentum | 3,905 | 3,990 | 1.70M | unlogged per slot | 238 | 0.892 | 8.9 |
| SMC-one, 16 particles | 3,667 | 3,939 | 3.38M | 3.38M | 307 | 0.892 | 8.9 |
| VGR | 1,817 | 2,015 | 214k | unlogged per slot | 208 | 0.893 | 9.0 |

Of the original Tree's 2,216 distinct passes, **2,059 (92.9%) exceeded nine heavy atoms**. Its validity was 51% and its mean QED among valid outputs was 0.568. The reported roughly 20–70× efficiency at matched model NFE used unrestricted coverage. Size drift accounts for most of those passes and undermines a claim of improved QM9 coverage. The supplied aggregates do not reconstruct the individual heavy-atom bins or token histories for job 1660.

### Why size drift can occur

The native absorbing diffusion process gives masked positions the same chance to reveal at a given timestep. The old Tree instead takes the position with the largest single-token probability among all masks. An atom at a confident position can be fixed before the model resolves an uncertain EOS boundary. At the selected position, top-K can discard EOS or PAD completely. Even when they survive, multiplying by the child verifier value can shift their mass into content tokens. At decoding, QM9 truncates at the first literal `<eos>` and erases individual PADs. The old tree continued scoring and branching through the entire 32-position buffer, including positions whose tokens the scorer would ignore. This explains concrete routes to long strings and suffix aliases. The earlier runs do not isolate the contribution of each route. [QM9 harness](../src/qm9/harness.py) · [QM9 scorer](../src/qm9/task.py) · [CECS tokenizer audit](../../cars-mdm-smc/docs/RESULTS.md#corrected-ar-and-verifier-audit)

The new `prefix` policy reveals the leftmost remaining mask. It recognizes the configured EOS ID and, for the CECS tokenizer with that ID unset, SEP **only when its literal token is** `<eos>` (ID 1 here). Each open EOS and PAD choice keeps its individual model probability at the configured temperature, even below rank K. The top K ordinary tokens share the entire remaining content mass in proportion to their model probability times verifier value. Previously closed or temporarily excluded choices are removed before normalization. A PAD consumes one position and the prefix continues. EOS fills the remaining masked suffix with PAD and preserves fixed input tokens. Closure can then retire the whole ignored suffix in one visit.

This corrects the local boundary probabilities. Different prefix states, open-edge exclusions and selection of passing outputs can still change the final size distribution. The seed-1 pilot measures the valid-output histogram against native Base on the same slots. No heavy-atom cutoff is applied during sampling. Valid Tree rows carry `heavy_atoms`. The comparisons report the mean and integer-bin histogram over **all valid outputs**, plus a separate histogram over **distinct Pass95**. For returned valid Tree rows they also report the first EOS position (zero-based), its reveal step (one-based), counts without EOS and reveals to the right of the first EOS. These diagnostics include the old-policy pilot arms.

### When to repair

Job 1660 made **13,390 partial backtracks = 2 × 6,695 slots**, consuming the entire two-repair allowance before terminal scoring in every slot. A single low partial prediction relative to any eligible recent ancestor could trigger the 0.5 drawdown rule. This repeatedly discarded unfinished prefixes, used moves on refills, and left no local repair for an actual failed leaf. Forward-only Tree won at matched model and adjusted cost in the reported seed-0 comparison and produced 70 more distinct size-restricted passes over the full slots.

Round 2 defaults to forward-only. The experimental `terminal` trigger permits a repair only after an exact-scored invalid leaf, below-threshold leaf or excluded canonical repeat. It retains the ancestor window, sibling requirement, move budget and repair cap. The old confidence and drawdown settings remain available for replay. The seed-1 pilot compares terminal repair with forward-only at the smaller of the two arms' total costs, separately for each cost definition. **Retain terminal repair only for a strict gain in U95 ≤9 at matched adjusted cost and no loss at matched model NFE.** A tie at adjusted cost selects forward-only. The pilot writes the counts and verdict to `decision.txt` and the seed-0 job reads the selected arm. The pilot has not run in this workspace. The benefit of terminal repair and the achieved size distribution remain unmeasured.

### Cost and replay checks

VGB, VGB-Momentum and VGR now count the state rows actually passed to the learned verifier for each output slot. This includes current states, repeated proposals and discarded candidates. Exact terminal rewards bypass the counter. The counting wrapper passes each existing batch through once in its original order, returns the original scores, and updates integer counts without a random draw. BoN records zero after selecting its winner because it uses exact reward only. Each completed inference run reconciles the sum against the independent verifier state counter. A local syntax-tree comparison against branch HEAD confirmed that removing the added logging statements reproduces the original BoN and value-guided runner bodies.

The pilot unit suite runs paired seeded guided samplers with and without the wrapper, comparing every prior row field, ordered verifier state and owner batches, and the final Torch and Python RNG states. A BoN test checks the exact winner and final RNG state for a candidate stream that crosses batch boundaries. The full comparison also compares each seed-0 Momentum and VGR JSONL against its job 1627 counterpart, stripping only the new statistic, when the archived JSONLs are present. `replay_vs_1627` reports the count of differing rows or the absence of the archive.

### CECS jobs

The pilot runs the unit suite followed by eight seed-1, 512-slot arms. Two reproduce the original Tree with and without drawdown repair. Four use the new prefix policy with terminal repair, cache disabled, exclusion disabled and backtracking disabled, respectively. VGB-Momentum provides the guided comparison and native Base the size reference. The full job runs only the pilot-selected new Tree, VGB-Momentum and VGR, each with seed 0 and 6,695 slots on config-cecs. Each job checks the method, seed, row count, ordered validation IDs and verifier totals. The comparison CSV reports U95 ≤9 and unrestricted U95 at whole-run and matched prefix costs. Invalid and oversized outputs still consume their full cost. Adjusted cost uses `model_nfe + 0.1367 × verifier_nfe`.

Submit from the sampling checkout on CECS. Stage times use `jobs/_timing.sh`. Pilot artifacts go to `outputs/cecs/tree_backtrack/<job-id>/`, and full results go to `outputs/cecs/tree_full/<job-id>/`. Both contain `comparison.csv` and per-arm JSONLs and logs.

```bash
cd "$HOME/data/sampling"
mkdir -p "$HOME/data/logs"
pilot=$(sbatch --parsable jobs/cecs_tree_backtrack.sbatch)
pilot=${pilot%%;*}
sbatch --dependency="afterok:$pilot" --export="ALL,TREE_PILOT_JOB_ID=$pilot" jobs/cecs_tree_full.sbatch
```

## Tóm tắt tiếng Việt

Ở seed 0, Tree cũ tìm được 2.216 phân tử Pass95 khác nhau nhưng chỉ 157 phân tử có tối đa 9 nguyên tử nặng. Khi tắt quay lui, con số này tăng lên 227. Round 2 dùng số phân tử Pass95 khác nhau có tối đa 9 nguyên tử nặng làm chỉ số chính. Tree mở mặt nạ từ trái sang phải, giữ xác suất EOS và PAD của mô hình trên các lựa chọn còn mở, rồi dừng mở rộng hậu tố khi gặp EOS. Pilot seed 1 so sánh phân bố kích thước với Base và quyết định có giữ quay lui sau thất bại ở lá hay không. Kết quả Round 2 đang chờ chạy trên CECS.
