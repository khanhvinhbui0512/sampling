# GSM8K continuation: seeds 2–3

- Workspace: `reinforcement` (active Modal profile).
- App: `sampling-paper-two-temperatures`.
- Call: `fc-01M8FAN7N8689EXWHBBBMH5F5Q`.
- Volume output: `sampling-data/outputs/text/shared-gsm8k-300x2-reinforcement-seeds-02-03-2026-11-28`.
- Protocol: 300 GSM8K questions × seeds 2 and 3, sequentially for Base, TLC,
  ReMDM-Loop. Results commit after each method/seed.
- Budget check at submission: $0.00 GPU already spent; RTX PRO 6000 rate
  $3.03/hour; seven-hour function timeout plus one-hour margin gives a
  $24.24 GPU budget estimate, below the $30 workspace limit.

The call was confirmed running Base seed 2. Results for seeds 2–3 are pending.
The completed seed 0–1 comparison from `khanhvinhbuilhp` is archived in
`seeds-00-01-comparison.json`; those seeds were not resubmitted.

Inspect the live call with:

```bash
modal app logs sampling-paper-two-temperatures \
  --function-call fc-01M8FAN7N8689EXWHBBBMH5F5Q --tail 30 --profile reinforcement
modal billing report --for 'this month' --show-resources --profile reinforcement
```
