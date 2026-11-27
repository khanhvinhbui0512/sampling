# QM9 SMC comparison, 27 November 2026

These settings were chosen before the GPU smoke or benchmark. Neither SMC run had been submitted at registration.

| Run | Returned outputs | Particles per population | Terminal output rule | Scheduled model NFE/output |
|---|---:|---:|---|---:|
| SMC (one draw) | 6,695 | 16 | Run one independent population per example. Draw one index with probability proportional to its final SMC weight. | 512 |
| SMC (all particles) | 6,695 | 16 | Return every final particle in slot order. The last population contains seven particles. | 32 |

Both runs use the historical QM9 validation examples in order, seed 0, 32 MDLM steps, bf16, temperature 1, a particle batch size of 256, systematic resampling below ESS 0.5 times population size, and a potential floor of 0.000001. Forced final population resampling is disabled. Record the measured model rows spent before each output becomes available, including particles replaced during resampling. A particle that finishes early can lower the measured cost. Count learned verifier state evaluations separately. Sampling seconds span generation, terminal selection, scoring and row construction in the existing runner.

Use the 25k comparison assets from Vinh's `khanhvinh9/sampling-data` snapshot or the corresponding Modal volume export, including `model_data/qm9/mdlm_qm9/last`, `model_data/qm9/qm9-tokenizer`, `outputs/qm9/verifier-200/verifier.pt` and `data/qm9/dataset`. Establish the source of the CECS copy before submission and record SHA-256 digests of the files actually used. The historical comparison contains an ordered-example digest but no weight digests. A similarly named checkpoint from another training run cannot establish a match. The prepared smoke alone uses the earlier CECS assets.

Score sanitized canonical SMILES using the repository's RDKit QED scorer. Pass95 requires validity and QED at least 0.5614854131280362. Reconcile all 6,695 rows with the completion log and the historical ordered-example digest. Rank each SMC setting separately against the ten historical rows by distinct Pass95 (rank 1 + number strictly greater). Preserve ties and native baseline settings. Also evaluate ordered prefixes at the published 214,240-model-NFE budget, charging shared populations before their first returned particle. Preserve outcomes at both budgets regardless of yield.

## CECS execution

From a CECS login shell in `~/data/sampling`, check the student account's allocations with `squeue -u "$USER" -o '%i %T %C %m %b'`. Each job requests one RTX 5090, four CPUs and 24 GiB. Submit `sbatch jobs/cecs_smc_smoke.sbatch` when the account has capacity. Its three methods write exit codes and elapsed times to `outputs/cecs-smoke/<job-id>/timing.json`.

For an exported copy of the comparison assets, set `SMC_ASSET_ROOT` to its top directory and `SMC_ASSET_SOURCE` to its historical volume or snapshot provenance. The original volume mount uses the paths in the comparison YAML directly. Submit `sbatch --dependency=afterok:<smoke-job-id> jobs/cecs_smc_comparison.sbatch` with the actual smoke job ID. Both settings run sequentially in that allocation. The job writes the effective config, provenance, compressed JSONL and logs under `raw/<comparison-job-id>/` in this report directory.

The report stage writes `comparison.csv`, `common_budget.csv`, `table1.tex`, `figure1.pdf`, `figure1.png` and `smc-results.tex` here. It compiles `weekly.tex` if a LaTeX engine is present. To rebuild from a completed run on CECS, invoke `build_report.py` with the path to its raw job directory using a Python environment with Matplotlib. Job wall times are recorded in `docs/04_runtime_log.md` in the repository root.
