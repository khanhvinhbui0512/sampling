# GSM8K continuation, 29 November 2026

Seeds 0–1 finished on `khanhvinhbuilhp`; seeds 2–3 finished on
`reinforcement`. The 12 generation JSON files were downloaded under `raw-*`.
The local aggregator checked both two-seed slices against their Modal summaries
before combining them. All methods use the same 300 questions and seed IDs.

| Method | pass@1, four seeds | pass@4 | Model NFE/output |
| --- | ---: | ---: | ---: |
| Base | 79.25% | 91.33% | 256 |
| TLC | 73.08% | 93.00% | 256 |
| ReMDM-Loop | 79.92% | 93.00% | 512 |

The paired pass@4 differences versus Base are +1.67 percentage points for
TLC (bootstrap 95% interval −1.33 to +4.67) and +1.67 for ReMDM-Loop
(−0.67 to +4.33). These four-seed estimates are preliminary; the paper uses
64 seeds. TLC and Base use the Two-Temperatures authors' pinned code.
ReMDM-Loop is a local GSM8K adaptation, not an official paper result.
The LLaDA Hugging Face cache points to revision
`08b83a6feb34df1a6011b80c3c00c7563e963b07` on all three workspaces
used for seeds 0–5.

Seeds 4–5 are now running on `numerical` in call
`fc-01M8K0GNR2N3WMWQP9QSQ9XDJQ`. The log confirmed Base seed 4, and the app
has one active task. GPU spend on that workspace was $0.00 at submission;
the seven-hour timeout plus one-hour pricing margin was $24.24, below $30.
The Modal output folder is
`sampling-data/outputs/text/shared-gsm8k-300x2-numerical-seeds-04-05-2026-11-29`.

```bash
modal app logs sampling-paper-two-temperatures \
  --function-call fc-01M8K0GNR2N3WMWQP9QSQ9XDJQ --tail 30 --profile numerical
modal billing report --for 'this month' --show-resources --profile numerical
```

Full metrics and intervals: `combined-seeds-00-03.json`.

Recompute the merged report from downloaded generations:

```bash
python -m src.text_generation.merge_paper_slices \
  --slice 0:1:reports/modal-text-2026-11-29/raw-00-01 \
  --slice 2:3:reports/modal-text-2026-11-29/raw-02-03 \
  --output reports/modal-text-2026-11-29/combined-seeds-00-03.json
```
