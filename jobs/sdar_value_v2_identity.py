"""Check that v2 (trajectory) collection reproduces the v1 rollouts token for token."""

import json
import sys
from pathlib import Path

import numpy as np

v1, v2 = Path(sys.argv[1]), Path(sys.argv[2])
files = sorted((v2 / "questions").glob("*.jsonl"))
ok = bool(files)
for path in files:
    old = [json.loads(line) for line in (v1 / "questions" / path.name).read_text().splitlines()]
    new = [json.loads(line) for line in path.read_text().splitlines()]
    same = [a["token_ids"] == b["token_ids"] and a["label"] == b["label"] for a, b in zip(old, new)]
    with np.load(path.with_suffix(".npz")) as data:
        masked = data["is_masked"]
        steps = data["trajectory_step"][masked]
        per_rollout = np.bincount(data["sample_index"][masked])
        print(path.name, "identical", same, "masked/rollout", per_rollout.tolist(),
              "mask_frac", np.round(data["mask_frac"][masked][:8], 2).tolist(), "steps", steps[:8].tolist())
    ok &= all(same) and len(old) == len(new)
print("IDENTITY", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
