# SDAR completion value for math rollouts

The problem pool combines the pinned `di-zhang-fdu/AIME_1983_2024` CSV (1983–2023,
numeric grading) and Level 5 problems from all seven training configs of
`EleutherAI/hendrycks_math` at `21a5633873b6a120296cce3e2df9d5550074f4a3`
(last boxed answer, `math-verify` grading). Rows without a usable gold answer
are skipped. The filter removes known AIME 2024/2025 entries from the CSV and
matches against the pinned HuggingFaceH4, OpenCompass, and yentinglin holdouts
before assigning any split. It compares lowercase problem text after removing
whitespace, dollar delimiters, and LaTeX spacing, and excludes exact held-out
year and numeric answer pairs. Duplicate normalized questions in the remaining
pool are kept once. The split uses a SHA-256 bucket of the problem ID with
80/10/10 train, validation, and test ranges. All rollouts and snapshots of a
problem share its split.

## Collect and train on CECS

```bash
cd "${SAMPLING_REPO:-$HOME/data/sampling}"
mkdir -p "$HOME/data/logs"
export HF_HOME="$HOME/data/hf_cache"
export HF_HUB_CACHE="$HF_HOME/hub" HF_DATASETS_CACHE="$HF_HOME/datasets"
export SDAR_VALUE_DATA_DIR="$HOME/data/outputs/cecs/sdar_value/collection_v2"
python="${SAMPLING_PYTHON:-$HOME/data/envs/mdmvgb/bin/python}"

# Optional data-only preparation and exact array sizing.
"$python" -m src.text_generation.sdar_value.collect --prepare-only --output-dir "$SDAR_VALUE_DATA_DIR"
count=$("$python" -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["problems"]))' \
    "$SDAR_VALUE_DATA_DIR/problems.json")
collect=$(sbatch --parsable --array="0-$(((count - 1) / 25))%1" jobs/cecs_sdar_value_collect.sbatch)
sbatch --dependency="afterok:${collect%%;*}" jobs/cecs_sdar_value_train.sbatch
```

The defaults are one batch of four samples with a 2,048-token budget and up to
eight masked trajectory snapshots per sample. Resubmit the same settings to skip
completed questions. V2 collection directories are separate from v1 directories.
Training can read a complete v1 collection on its own. To reproduce the original
synthetic masks in a new collection, use `--masked-source random --masked-snapshots 2`.
The CLI takes zero-based `--question-start` and exclusive `--question-end`
indices. Use `--batch` to split draws into smaller batches. For an offline
collection, set `HF_HUB_OFFLINE=1` and use a prepared pool plus a cached SDAR
checkpoint, tokenizer, and remote model code. `AIME_MODEL_REVISION` defaults to
`421b64ca04e1ca4d84faddb0fc7ab89e1dc25066`. The training CLI accepts `--device cpu`
and uses the saved collection on disk. It requires all questions in the manifest.

## MDM-VGB training recipe

As in the local MDM-VGB Dyck and QM9 reference implementations, each snapshot
takes its own base rollout’s terminal reward, which is 0/1 correctness for SDAR.
We capture the inputs to SDAR’s denoising forwards. Among the steps with at least
one mask in the row’s trimmed answer span, we select up to eight using Dyck’s
even spacing rule `round(i * (n - 1) / (k - 1))`, deduplicating repeated indices.
For `k = 1` we select the last eligible step. SDAR ends a row after its EOS
block commits. `trajectory_step` records the zero-based denoising forward index
across blocks and is `-1` for clean and synthetic snapshots.

The head outputs `sigmoid(logit)` and trains with unweighted MSE on the terminal
reward, as in Dyck and QM9. Like Dyck, we select the epoch with the lowest
validation loss and report its AUROC, ECE, and Brier score. `--loss bce` uses
unweighted BCE for training and validation selection. Validation holds out whole
problems by ID hash. [MDM-VGB Appendix B](https://arxiv.org/html/2606.28301v1#A2)

## Features and evaluation

Clean features come from one frozen bf16 decoder forward per rollout, including
the full final block committed by SDAR. At each boundary
we concatenate the FP32 mean of generated answer hidden states through that
block with its last physical position’s hidden state. EOS and tokens past the
cutoff are excluded from the answer mean. Block-causal attention keeps every
query’s visible keys identical to those in its committed-prefix decode, at
every layer. The CPU test compares both layouts with a two-layer fake decoder.

Each masked snapshot reuses the earlier clean KV with `store_kv=False` and runs
its active block once. The representation concatenates the mean of visible answer
hidden states so far (zero if empty) and the mean over all 64 active-block hidden
states. `mask_frac` is the number masked divided by 64. `prefix_frac` is visible
answer tokens divided by the final trimmed answer length. An empty terminal
answer has fraction 1 for the clean endpoint and 0 for any synthetic masked views.
Features are stored as fp16.

Test AUROC measures ranking. ECE is the weighted calibration gap across 15
equal-width bins. Brier is mean squared probability error. `report.json` gives
overall and clean/masked results by prefix-fraction bin alongside
visible-token-count logistic regression. A token
confidence column appears when per-snapshot confidence is present. Best-of-N
uses each sample’s final clean block, with ties resolved by sample order. It
compares against a uniform draw and majority vote over parsed answers. Votes
use numeric equality for AIME and normalized answer text for MATH.

Use `ValueHead.load(path, device=...)` from `train.py` and `head.score(features)`
for batched correctness probabilities. `features.live_features` scores the
current physical block using its clean prefix KV and FP32 running sum/count of
committed answer hidden states. Compute those stats with
`features.generated_stats` and maintain them alongside the decode KV. Use
`features.block_features` when the current block’s normalized last hidden
states are already available.
