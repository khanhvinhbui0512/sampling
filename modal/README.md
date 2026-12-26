# QM9 inference on Modal

For paper-aligned LLaDA text experiments, see [PAPER_REPRODUCTION.md](PAPER_REPRODUCTION.md).
For the earlier GSM8K/LLaDA pilot, see [Text generation on Modal](#text-generation-on-modal) below.

Run these commands from the repository root. Only one persistent volume is
used: `sampling-data`, mounted at `/mnt/data2/vinhbk/sampling-25000`.
This matches the existing paths in `config-25000/qm9/qm9_inference.yaml`.

## 1. Download the Hugging Face assets once

Install the CLI and authenticate if needed:

```bash
pip install modal
modal setup
```

The private Hugging Face repository requires a Modal secret named
`huggingface` with an `HF_TOKEN` key that has read access. Configure it in the
Modal dashboard. To use another secret name, set `HF_SECRET_NAME` locally.
The token belongs in the Modal secret, never in these files.

```bash
modal run modal/download_data.py
```

This CPU job creates the volume if missing, downloads the entire
`khanhvinh9/sampling-data` dataset repository directly into it, and commits
the files. Running it again reuses previously downloaded files.
For a specific Hugging Face commit, add `--revision COMMIT_SHA`.

The volume contains `data/qm9/dataset`, `model_data/qm9/mdlm_qm9/last`,
`model_data/qm9/qm9-tokenizer`, and `outputs/qm9/verifier-200/verifier.pt`,
along with the other files from Hugging Face.

## 2. Run inference

Run all ten methods sequentially on one `RTX-PRO-6000` GPU:

```bash
modal run --detach modal/run_inference.py
```

Or select one method per invocation:

```bash
modal run --detach modal/run_inference.py --algorithm Base
modal run --detach modal/run_inference.py --algorithm BoN
modal run --detach modal/run_inference.py --algorithm VGR
modal run --detach modal/run_inference.py --algorithm VGB
modal run --detach modal/run_inference.py --algorithm VGB-Momentum
modal run --detach modal/run_inference.py --algorithm ReMDM
modal run --detach modal/run_inference.py --algorithm Two-Temperatures
modal run --detach modal/run_inference.py --algorithm Temperature
modal run --detach modal/run_inference.py --algorithm VGR-SWR
modal run --detach modal/run_inference.py --algorithm BoN-MMR
```

Each invocation in the second block allocates its own GPU. Omit `--detach`
to keep the command attached. Set `MODAL_GPU` locally to select a different
GPU, for example `MODAL_GPU=A100 modal run modal/run_inference.py`.

For a small check of all ten methods:

```bash
modal run modal/run_inference.py --count 2 --output-dir outputs/modal-smoke
```

The uploaded source includes `unique_valid_pass95`, which appears with the
other metrics at the end of each method's log. No count limit is applied
unless `--count` is specified.

## 3. Read results

Normal runs save JSONL outputs, logs, and `.metrics.json` files under
`outputs/modal-comparison/` inside the same volume. Each method writes its
own files, for example `base.jsonl`, `base.log`, and `base.metrics.json`. Repeating a run
with the same output directory overwrites that method's files. Set
`--output-dir outputs/another-run` to keep multiple runs.

```bash
modal volume ls sampling-data /outputs/modal-comparison
mkdir -p ./modal-results
modal volume get sampling-data /outputs/modal-comparison ./modal-results
```

The runner uses the existing config and overrides the output path, keeping
new inference results separate from the original Hugging Face outputs.

## 4. ReMDM and Two Temperatures

Both use the existing pretrained QM9 MDLM, tokenizer, dataset, and pass95
threshold. Their core sampling is unconditional and uses no learned verifier.
`--candidates N` adds exact-reward best-of-N selection to either sampler;
all candidates, including failures and discarded candidates, are charged to NFE.
The paper's classifier-based / classifier-free guidance is not implemented here.

ReMDM implements the paper's posterior with a linear alpha schedule, rescale
or cap remasking, optional confidence weighting, and a switch time. These
settings live under `algorithms.ReMDM`; loop schedules are not included.
The default is rescale with eta=0.1, temperature=1, and N=1. It runs every
scheduled denoiser pass and the final step reaches a fully unmasked state.

Two Temperatures implements TLC and TCT. The default TLC uses token
temperature=1 and position temperature=1. Confidence is computed from the
untempered model distribution, independently of token temperature. TLC
samples positions without replacement. TCT uses independent sigmoid
inclusion and the authors' per-row argmax fallback. Already committed
tokens are preserved; here "remasking" means deferring provisional token
predictions at positions still masked. It does not undo committed tokens.
Incomplete results at the step cap emit an empty output and count as invalid.

Run only the two new methods:

```bash
modal run --detach modal/run_inference.py --algorithm new --seed 0 \
  --steps 32 --candidates 1 --output-dir outputs/new-seed0
```

Run TCT with the position temperature used in the paper:

```bash
modal run --detach modal/run_inference.py --algorithm Two-Temperatures \
  --two-temperatures-mode tct --token-temperature 0.8 --position-temperature 0.1 \
  --steps 32 --seed 0 --output-dir outputs/tct-seed0
```

For local GPU execution, the equivalent entry points are:

```bash
CUDA_VISIBLE_DEVICES=0 python src/qm9/inference.py --config config-25000/qm9/qm9_inference.yaml --algorithm ReMDM --steps 32 --N 16 --seed 0
CUDA_VISIBLE_DEVICES=0 python src/qm9/inference.py --config config-25000/qm9/qm9_inference.yaml --algorithm Two-Temperatures --steps 32 --N 16 --seed 0
```

`--steps` controls ReMDM's schedule and the TLC/TCT forward-pass cap.
TLC cannot use more than L passes to commit L positions, and TCT may finish
early. The recorded NFE is the actual number of per-state denoiser evaluations.
There are no uncounted force-completion passes. `--candidates` in Modal
applies to BoN, BoN-MMR, Temperature, ReMDM and Two-Temperatures;
VGB's budget multiplier is unchanged.

## 5. Temperature, sampling without replacement and archive/MMR

Run just these three methods with their YAML defaults:

```bash
modal run --detach modal/run_inference.py --algorithm diversity --seed 0 \
  --output-dir outputs/diversity-seed0
```

`Temperature` uses the native MDLM reverse process with
`softmax(logits / temperature)` for clean-token predictions. The default
is temperature=1.25 and N=1. Zero temperature takes the argmax token;
the reveal schedule remains stochastic. `--token-temperature` also now
works for Base and BoN; their default is unchanged at 1. Actual model calls
are counted, including cache reuse, rather than assuming one call per step.
Older Base/BoN logs may therefore overestimate NFE relative to these runs.

`VGR-SWR` keeps VGR's position selection, verifier and value-weighted choice,
and replaces token draws with Gumbel-top-k sampling without replacement
**within each position's candidate pool**. Defaults: K=8, L_f=8,
temperature=1. K is capped at the finite non-mask vocabulary support;
temperature=0 selects the top K tokens deterministically. This changes
the proposal distribution and removes repeated candidate states within a
step. It does not guarantee distinct molecules across outputs and is not
the full sequence-level stochastic beam search from Kool et al.
The log includes `candidate_proposals` and `candidate_duplicates`.

`BoN-MMR` generates N=16 native MDLM proposals per output and selects online:

1. Keep valid pass95 candidates and deduplicate by canonical SMILES.
2. Prefer molecules absent from the archive whenever available.
3. Maximize `lambda * QED - (1 - lambda) * max_archive_Tanimoto`.

The default lambda is 0.5. Similarity uses chiral Morgan fingerprints,
radius=2, 2048 bits, against the last 2048 archived fingerprints. Canonical
SMILES memory has no size limit, so fingerprint eviction never permits a
previously seen molecule to become unseen again. `--archive-size 0` keeps
all fingerprints. Lambda=1 still prefers unseen pass95 molecules and
therefore does not reproduce ordinary BoN's selection rule.

If the pool has no valid pass95 candidate, selection falls back to the valid
candidate with the best reward/QED, or the best invalid candidate if all are
invalid. If all pass95 candidates were already seen, a duplicate is allowed.
There are no extra retries. All N proposals are charged to model NFE.
The archive contains selected pass95 molecules, resets on each invocation,
and is shared across batches in output order. BoN-MMR requires one process.
It saves `bon_mmr.archive.json`, per-output selection metadata, and aggregate
`archive_unique_size` / `archive_duplicates_selected` metrics.

Example overrides on Modal:

```bash
modal run --detach modal/run_inference.py --algorithm Temperature \
  --token-temperature 1.5 --candidates 1 --seed 0 --output-dir outputs/temp15
modal run --detach modal/run_inference.py --algorithm VGR-SWR \
  --candidate-k 8 --token-temperature 1 --seed 0 --output-dir outputs/swr
modal run --detach modal/run_inference.py --algorithm BoN-MMR \
  --candidates 16 --mmr-lambda 0.5 --archive-size 2048 --seed 0 \
  --output-dir outputs/mmr
```

Equivalent local GPU commands:

```bash
CUDA_VISIBLE_DEVICES=0 python src/qm9/inference.py --config config-25000/qm9/qm9_inference.yaml --algorithm Temperature --token-temperature 1.25 --N 1 --seed 0
CUDA_VISIBLE_DEVICES=0 python src/qm9/inference.py --config config-25000/qm9/qm9_inference.yaml --algorithm VGR-SWR --K 8 --seed 0
CUDA_VISIBLE_DEVICES=0 python src/qm9/inference.py --config config-25000/qm9/qm9_inference.yaml --algorithm BoN-MMR --N 16 --mmr-lambda 0.5 --seed 0
```

## 6. Comparison and tests

Launch one ten-method comparison with a shared seed and best-of-16 for
the proposal samplers, matching BoN's candidate count:

```bash
bash modal/benchmark.sh 0
```

Repeat with seeds 1 and 2 to measure variability. Each launch uses one GPU;
several detached launches may run concurrently. This is a same-output-count
benchmark; best-of-N does not make all methods use equal compute.
This script tests Temperature with N=16. For pure temperature sampling,
run it separately with `--candidates 1`; its YAML default is also N=1.

Each metrics JSON includes `unique_valid_pass95`, `total_model_nfe`,
`verifier_evaluations` (number of partial states scored), `sampling_seconds`,
and the seed. The new samplers also include their full `sampler_config`.
Sampling time includes proposal generation, reward scoring and row building;
model/verifier loading and the final dataset novelty metric are excluded.

After downloading a completed run, compare prefixes at a common model-NFE
budget; by default the smallest complete-run total is used:

```bash
python src/qm9/compare_results.py --input-dir ./modal-results
```

This counts returned outputs in saved order, charging all attempts, without
skipping expensive or invalid rows. It uses logged per-output model NFE;
it does not reconstruct wall-clock output availability or include verifier
compute. Use the extra time and verifier counters when discussing total cost.

Run the unit tests in the same image on a CPU container:

```bash
modal run modal/run_inference.py::run_tests
```

Paper references: [ReMDM](https://arxiv.org/abs/2503.00307),
[Two Temperatures](https://arxiv.org/abs/2604.09921),
[Gumbel-top-k / Stochastic Beams](https://proceedings.mlr.press/v97/kool19a.html),
[MMR](https://doi.org/10.1145/290941.291025).

References: [Modal Volumes](https://modal.com/docs/guide/volumes),
[Hugging Face downloads](https://huggingface.co/docs/huggingface_hub/guides/download).

## MATH on Modal

From the repository root with an authenticated Modal CLI, launch the full
MATH pipeline with 20 shards per GPU array. The one-shard pilot runs the
CECS tests and sanity gate before the arrays start.

```bash
run=math-m2-01
modal run --detach modal/math_app.py::pipeline --run "$run" --shards 20
```

The app bakes `src`, `jobs`, and `SOURCE_COMMIT` into a single image from
`git archive 83a35bdbec00f2e7d720dda30389293586ad4a93`. It creates the
`nam-math` Volume v2 for the Hugging Face cache and `/vol/outputs/<run>`.
`pipeline.json` records the source commit, GPU, shard count and stage paths.
The detached run coordinates stages in Modal, so it can continue after the
terminal disconnects. [Modal run CLI](https://modal.com/docs/cli/latest/run)

To run or resume one stage, keep the run name, shard count and GPU from the
original launch. Start with `assets` and `pilot` when running stages on a
fresh run. The available stages are `assets`, `pilot`, `b1`, `rollout`,
`features`, `train`, `guided64`, `guided128`, `score_final`, `calibrate`,
`report` and the optional `oracle`. Select the GPU with `MODAL_GPU` before
launching a fresh run. The default is `H100`.

```bash
modal run --detach modal/math_app.py::pipeline --run "$run" --shards 20 --stage guided64
```

After the report completes, set `math_b` to your local `research/math_b`
directory and download the manifest, summary and figure.

```bash
math_b=../research/math_b
dest="$math_b/modal_$run"
mkdir -p "$dest"
modal volume get nam-math "/outputs/$run/pipeline.json" "$dest/pipeline.json"
modal volume get nam-math "/outputs/$run/report/summary.json" "$dest/summary.json"
modal volume get nam-math "/outputs/$run/report/compute_efficiency.png" "$dest/compute_efficiency.png"
```

## Maze v3

From the repository root, select the `reinforcement` profile and launch the
full chain or the pilot with a separate run name.

```bash
export MODAL_PROFILE=reinforcement
modal run modal/maze_app.py::pipeline --run full-r6
modal run modal/maze_app.py::pipeline --run pilot-r6 --stage pilot
```

Keep the local command running while it advances the stages. To run or resume
one stage after its prerequisites finish, reuse the same `--run` and select
`prepare`, `tune`, `tune-merge`, `evaluate`, `fidelity`, `prereg`, or `analysis`.

```bash
MODAL_MAX_CONTAINERS=32 MODAL_GPU=L4 \
  modal run modal/maze_app.py::pipeline --run full-r6 --stage evaluate
```

The image uses `src/` from Git commit `2a08bf5` and records it in `SOURCE_COMMIT`.
The arrays default to 64 concurrent containers on L4, with four subprocesses
per task and the CECS shard counts of 96 for tuning and 1,024 each for evaluation
and fidelity. Preparation uses L40S. The app creates the `nam-maze-v3` Volume v2
and stores each run under `/outputs/maze_v3/<run>`.

After the full chain completes, download the three outputs from the same profile.
Tuning is also available in the prepared directory recorded in
`prepared-path.json` as soon as `tune-merge` finishes.

```bash
run=full-r6
remote="/outputs/maze_v3/$run"
local_dir="./modal-results/$run"
mkdir -p "$local_dir"
modal volume get nam-maze-v3 "$remote/prereg-results.json" "$local_dir/prereg-results.json"
modal volume get nam-maze-v3 "$remote/tuning.json" "$local_dir/tuning.json"
modal volume get nam-maze-v3 "$remote/analysis/" "$local_dir/analysis"
```

## Text generation on Modal

Run the five-sampler GSM8K smoke test on one RTX-PRO-6000. The public LLaDA
checkpoint and GSM8K dataset download to the existing `sampling-data` volume;
this does not require the private QM9 asset download step.

```bash
modal run modal/run_text_generation.py::run_tests
modal run modal/run_text_generation.py
```

The default smoke uses one problem, one sample per method, 32 generated
tokens, and eight sampler steps. For the configured pilot with eight problems
and four samples per method:

```bash
modal run --detach modal/run_text_generation.py --count 8 --samples 4 \
  --length 64 --steps 32 --output-dir outputs/text/gsm8k-pilot
```

The VGB and VGB-Momentum verifier is much more expensive than the other samplers because it
runs extra LLaDA completions for partial states. Its graph walk uses half the
sampler step cap and reserves the remainder for confidence-based completion;
`graph_nfe` and `completion_nfe` are recorded per output. Extra verifier model
evaluations and exact answer checks are recorded separately. Both methods have access to the GSM8K
answer during sampling, so this is an oracle-feedback pilot rather than a
blind comparison.

Read smoke results with:

```bash
modal volume ls sampling-data /outputs/text/gsm8k-modal-smoke
mkdir -p ./modal-text-results
modal volume get sampling-data /outputs/text/gsm8k-modal-smoke/ ./modal-text-results/
```

The output directory contains a JSONL file and metrics JSON for each method,
plus `comparison.json`. Use a new `--output-dir` for each run to preserve old
results. Set `MODAL_GPU` locally to choose another available Modal GPU.
