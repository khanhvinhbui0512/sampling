# CECS experiment results

[Read the audited report](cecs-experiment-report.pdf) from CECS job 1780. It covers maze repair, executable code generation, and QM9 molecular discovery.

| Evidence | CECS jobs |
| --- | --- |
| [Maze v2.2](evidence/maze-v2.2-1764.json) and [Maze v2.3](evidence/maze-v2.3-1778.json) | 1764 added VGB-Momentum, and 1778 added CARS on the same held-out boards. |
| [Six LLaDA-8B-Instruct decoders](evidence/llada-six-decoders-1779.jsonl) | 1779 added VGB-Momentum and CARS to the four controls from 1678. |
| [LLaDA checkpoint comparison](evidence/llada-checkpoints-1770.jsonl) | 1770 ran LLaDA-1.5 and paired its results with 1678. The merged output retained the run tag 1765. |
| [HumanEval draft audit](evidence/humaneval-draft-audit-1779.json) | 1779 and 1678, matched on task and draw seed. |

The checked-in LaTeX tables and figures are the inputs used for the audited PDF. Run `latexmk -pdf main.tex` from this directory to rebuild it from those inputs.
