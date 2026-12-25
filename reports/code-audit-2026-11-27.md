# ReMDM and Two-Temperatures source comparison

Checked against these upstream revisions on 2026-11-27:

- Two-Temperatures: [`metodj/2-temps-dLLM@23e6d883`](https://github.com/metodj/2-temps-dLLM/tree/23e6d8831c7e81fa98365ebfc4fe123a43280230)
- ReMDM-LLaDA: [`guanghanwang/ReMDM-LLaDA@169c9b91`](https://github.com/guanghanwang/ReMDM-LLaDA/tree/169c9b9198dc1979582900cc6bb888d308bf9304)
- ReMDM core: [`kuleshov-group/remdm@f830d659`](https://github.com/kuleshov-group/remdm/tree/f830d659fb98d9b2c79ff71bfa12d578312b688a)
- Countdown task: [`guanghanwang/lm-evaluation-harness@32f0c9bb`](https://github.com/guanghanwang/lm-evaluation-harness/tree/32f0c9bb02b92aa0567443fc3fb8f1910bab63d5/lm_eval/tasks/countdown3)

| Local path | Assessment | Important difference |
| --- | --- | --- |
| `modal/run_paper_two_temperatures.py` Base/TLC | Uses the exact pinned authors' generation and GSM8K loader code | Local wrapper controls dispatch, output volume, and aggregation; its generation does not reimplement Base or TLC. |
| `src/algorithms/diffusion_baselines.py::sample_two_temperatures` | Related implementation, not paper code | Samples positions over the entire unfinished sequence; upstream evaluates 32-token blocks in order. Local token and position RNG and floating-point operations also differ. |
| `src/algorithms/diffusion_baselines.py::sample_remdm` | Matches the published cap/rescale posterior formulas in structure | Local model interface, token sampling and optional confidence schedule are adaptations. It is not the LLaDA ReMDM-loop evaluated in Table 3. |
| `src/algorithms/diffusion_baselines.py::sample_remdm_loop` | Not equivalent to official ReMDM-LLaDA | Official code caches each revealed token's confidence and remasks the lowest cached token **before** the next model call. Local code recomputes confidence for existing tokens from current logits and remasks **after** the model call. |
| `src/text_generation/shared_paper.py::generate_remdm_loop` | GSM8K adaptation, not an official ReMDM benchmark | Same remask-order/cache difference; runs the 32-token loop on each of eight blocks, at token temperature 0.8 rather than the official Countdown's 32-token single block and categorical sampling. |
| `src/text_generation/remdm_countdown.py` | Not equivalent to official Countdown evaluation | Local harness wraps prompts in a chat template; official code tokenizes the evaluation harness's prompt directly. Local checker rejects the official valid example `44/11=4,22+4=26` for inputs `[22,11,44]` and target `26`. |
| `config/text/gsm8k_llada.yaml` pilot | Not a paper protocol | 8 questions, 4 samples, 64 output tokens, 32 steps, token temperature 0.7 and TLC position temperature 0.5. |

The official ReMDM-LLaDA code and four-shot template are public. Its Countdown
task config points to `/home/ubuntu/LLaDA/data/cd3_test.json`, which is absent
from the public repository. The published `countdown_llada_remdm.sh` script
currently loops over seeds 1 and 2 only, whereas the paper states 20 seeds.

The 2026-11-27 Modal run used the pinned authors' Base/TLC code and a local
ReMDM GSM8K adaptation. Its partial Base result can be compared tentatively
with the Two-Temperatures table; the ReMDM arm cannot be described as a
reproduction of ReMDM Table 3.
