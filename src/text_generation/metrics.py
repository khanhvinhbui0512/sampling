"""Per-method quality, valid-output diversity, and cost summaries."""

import re
from collections import defaultdict


def canonical_reasoning(text):
    """Light normalization; diversity is lexical, not semantic equivalence."""
    text = re.sub(r"(?i)(?:final answer|answer)\s*(?:is|:|=)?\s*\$?\s*[-+]?\d[\d,]*(?:\.\d+)?\s*$", "", text.strip())
    return " ".join(text.lower().split())


def summarize(rows, samples_per_question):
    if not rows:
        raise ValueError("Cannot summarize an empty run")
    groups = defaultdict(list)
    for row in rows:
        groups[row["id"]].append(row)
    k = int(samples_per_question)
    if any(len(group) != k for group in groups.values()):
        raise ValueError("Every problem needs the same number of samples")
    successful = [row for row in rows if row["valid"]]
    diversity = [
        len({canonical_reasoning(row["output"]) for row in group if row["valid"]})
        for group in groups.values()
    ]
    cost_keys = ("sampler_nfe", "verifier_model_nfe", "verifier_rollouts", "exact_checks")
    totals = {key: sum(int(row["cost"][key]) for row in rows) for key in cost_keys}
    totals["total_model_nfe"] = totals["sampler_nfe"] + totals["verifier_model_nfe"]
    return {
        "problems": len(groups), "samples": len(rows), "samples_per_problem": k,
        "pass_at_1": len(successful) / len(rows),
        "pass_at_k": sum(any(row["valid"] for row in group) for group in groups.values()) / len(groups),
        "valid_outputs": len(successful),
        "distinct_valid_reasonings": sum(diversity),
        "distinct_valid_reasonings_per_problem": sum(diversity) / len(groups),
        "unique_valid_fraction": sum(diversity) / len(successful) if successful else 0.0,
        "cost": totals,
        "model_nfe_per_output": totals["total_model_nfe"] / len(rows),
    }
