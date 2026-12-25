# GSM8K text-generation pilot on Modal

Run date: 24 November 2026 (Asia/Bangkok). One LLaDA-8B-Instruct checkpoint; eight GSM8K test problems, four draws each, 64 generation tokens, seed 42, 32 sampler NFE per draw. GPU: RTX-PRO-6000.

| Method | Correct draws | pass@1 | pass@4 | Distinct correct reasonings | Sampler NFE | Verifier model NFE | Total model NFE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 16/32 | 50.0% | 50.0% | 14 | 1024 | 0 | 1024 |
| ReMDM | 14/32 | 43.8% | 75.0% | 14 | 1024 | 0 | 1024 |
| Two-Temperatures | 18/32 | 56.2% | 62.5% | 18 | 1024 | 0 | 1024 |
| VGB | 16/32 | 50.0% | 62.5% | 15 | 1024 | 4936 | 5960 |

VGB used 16 graph-walk NFE and 16 confidence-completion NFE per draw. It had access to the ground-truth answer during inference through the online verifier. Its correctness score is an oracle-feedback result and must not be interpreted as a blind comparison with the other three methods. The first VGB run in `gsm8k-pilot-2026-11-24/vgb.jsonl` is a diagnostic: all 32 states were still masked at the 32-step cap. The budgeted VGB run in `gsm8k-vgb-budgeted-2026-11-24/` is the result included in this table.

This is a small pilot, so differences of one or two problems are not strong evidence of method ranking. Lexical reasoning diversity is counted within each problem after normalizing case and whitespace and removing the final-answer line.

Modal runs: [three blind samplers and initial VGB diagnostic](https://modal.com/apps/teleport/main/ap-F90pErxqWyVlcI9Ee599t8); [budgeted VGB rerun](https://modal.com/apps/teleport/main/ap-JkeyXxRW7XUZk2OQOLlFEB).

Source metrics: `gsm8k-pilot-2026-11-24/{base,remdm,two_temperatures}.metrics.json` and `gsm8k-vgb-budgeted-2026-11-24/vgb.metrics.json`. Full per-output costs and text are in the matching JSONL files. `comparison-budgeted.json` combines the four metrics files.
