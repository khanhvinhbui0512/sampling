"""Audit and summarize the exploratory AIME arms and the BoN-MMR control."""

import argparse
from itertools import combinations
from pathlib import Path
import random
from statistics import mean

from .aime_analysis import RERANK, paired_bootstrap, read_run, reranked_accuracy
from .aime_samplers import EXTENSION_ARMS
from .aime_screen import DATASETS, summarize, write_json


MMR_REPLICATES = 64
MMR_SEED = 42


def token_trigrams(tokens):
    return frozenset(zip(tokens, tokens[1:], tokens[2:])) or frozenset({tuple(tokens)})


def mmr_selection(rows, k):
    """Simulate disjoint candidate pools with a fresh archive on each repeat."""
    rows = sorted(rows, key=lambda row: row["sample_index"])
    if not 1 <= k <= len(rows):
        raise ValueError("BoN-MMR requires at least k scored candidates")
    tokens = [tuple(row["token_ids"]) for row in rows]
    fingerprints = [token_trigrams(token_ids) for token_ids in tokens]
    similarities = [[1.0] * len(rows) for _ in rows]
    for i, j in combinations(range(len(rows)), 2):
        a, b = fingerprints[i], fingerprints[j]
        similarities[i][j] = similarities[j][i] = len(a & b) / len(a | b)

    order = list(range(len(rows)))
    rng = random.Random(MMR_SEED)
    mmr_correct = bon_correct = selected = 0
    for _ in range(MMR_REPLICATES):
        rng.shuffle(order)
        archive = []
        seen = set()
        for offset in range(0, len(order) - k + 1, k):
            pool = order[offset:offset + k]
            best = max(pool, key=lambda i: (rows[i]["prm_last"], -i))
            unseen = [i for i in pool if tokens[i] not in seen]

            def priority(i):
                score = rows[i]["prm_last"]
                similarity = max((similarities[i][j] for j in archive), default=0.0)
                return (0.5 * score - 0.5 * similarity, score, -i)

            chosen = max(unseen or pool, key=priority)
            if tokens[chosen] not in seen:
                seen.add(tokens[chosen])
                archive.append(chosen)
            mmr_correct += rows[chosen]["correct"]
            bon_correct += rows[best]["correct"]
            selected += 1
    return mmr_correct / selected, bon_correct / selected


def summarize_mmr(problems, k):
    selections = [mmr_selection(rows, k) for rows in problems.values()]
    draws = [row for rows in problems.values() for row in rows]
    return {
        "questions": len(problems),
        "k": k,
        "outputs_per_repeat": len(next(iter(problems.values()))) // k,
        "mmr_accuracy": mean(mmr for mmr, _ in selections),
        "bon_accuracy_same_pools": mean(bon for _, bon in selections),
        "bon_accuracy_all_subsets": mean(reranked_accuracy(rows, k) for rows in problems.values()),
        "mmr_minus_bon": paired_bootstrap([mmr - bon for mmr, bon in selections]),
        "sdar_nfe_per_output": k * mean(row["sdar_nfe"] for row in draws),
        "verifier_calls_per_output": k,
        "cost_per_output": k * mean(row["total_cost"] for row in draws),
        "candidate_wall_seconds_per_output": k * mean(row["seconds"] for row in draws),
    }


def summaries(problems, pilot):
    result = {"pooled": summarize([row for rows in problems.values() for row in rows])}
    if not pilot:
        for dataset in DATASETS:
            result[dataset] = summarize([row for key, rows in problems.items() if key[0] == dataset for row in rows])
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("pilot", "aime"), required=True)
    parser.add_argument("--reference", type=Path, required=True, help="The registered last-step reranking run.")
    parser.add_argument("--run", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    pilot = args.stage == "pilot"
    label, reference_manifest, reference = read_run(args.reference, pilot)
    if label != RERANK:
        raise ValueError("The reference must contain the frozen Qwen reranker scores")
    common = ("protocol", "model_revision", "decode", "dtype", "batch_size", "seed", "samples",
              "max_new_tokens", "dataset_revisions", "prompt_style", "rcd_query_template",
              "primary_grader", "secondary_grader", "pilot")
    result = {"stage": args.stage, "reference_run": str(args.reference), "exploratory": True,
              "mmr_repeats": MMR_REPLICATES, "mmr_seed": MMR_SEED, "arms": {}}
    for path in args.run:
        arm, metadata, problems = read_run(path, pilot)
        budget = metadata["sampler"]["search_budget"]
        name = f"{arm}-s{budget}"
        if arm not in EXTENSION_ARMS or budget not in (64, 128) or name in result["arms"]:
            raise ValueError(f"Unexpected or duplicate extension run {path}")
        if problems.keys() != reference.keys() or any(metadata.get(key) != reference_manifest.get(key)
                                                       for key in common):
            raise ValueError(f"Mismatched settings or problem cohort in {path}")
        result["arms"][name] = {"sampler": metadata["sampler"], **summaries(problems, pilot)}
    groups = {"pooled": reference}
    if not pilot:
        groups.update({dataset: {key: rows for key, rows in reference.items() if key[0] == dataset}
                       for dataset in DATASETS})
    result["bon_mmr"] = {group: {str(k): summarize_mmr(problems, k) for k in ((2, 3, 4) if pilot else (2, 3, 4, 8, 16))}
                         for group, problems in groups.items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)


if __name__ == "__main__":
    main()
