"""Check paired SDAR runs and analyse the preregistered AIME comparisons."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np

from src.algorithms.vgb_candidates import value_epsilon

from .aime_samplers import ARMS, GUIDE
from .aime_screen import (
    BENCHMARKS, DATASETS, chunk_seed, question_path, read_rows, summarize, validate_study_ledger, write_json,
)


RERANK = "base_prm_rerank"
MATCH_PROTOCOL = "aime-pilot-cost-match-v1"
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 42


def read_run(root, pilot):
    metadata = json.loads((root / "run.json").read_text())
    arm = metadata["sampler"]["arm"]
    if arm == "base" and metadata["sampler"].get("prm", {}).get("aggregate") == "last":
        arm = RERANK
    samples = 4 if pilot else 16
    if (
        metadata["protocol"] != "aime-sampler-study-v1"
        or metadata["samples"] != samples
        or metadata["seed"] != 0
        or metadata["batch_size"] != 1
        or metadata["max_new_tokens"] != 1024
        or metadata.get("prompt_style") != "rcd"
        or ("pilot" in metadata) != pilot
    ):
        raise ValueError(f"{root} does not use the prespecified study settings")

    if pilot:
        if metadata["pilot"]["count"] != 20 or metadata["pilot"]["split"] != "val":
            raise ValueError(f"{root} does not use the 20-question validation pilot")
        counts = {"pilot-val": 20}
    else:
        counts = {name: BENCHMARKS[name].count for name in DATASETS}

    problems = {}
    for dataset, count in counts.items():
        for index in range(count):
            path = question_path(root / dataset, index)
            rows = read_rows(path)
            if len(rows) != samples:
                raise ValueError(f"{path} needs all {samples} samples")
            prompt_id = rows[0]["prompt_id"]
            if (dataset, prompt_id) in problems:
                raise ValueError(f"Repeated problem at {path}")
            if pilot and prompt_id != metadata["pilot"]["problem_ids"][index]:
                raise ValueError(f"Unexpected pilot problem at {path}")
            for draw, row in enumerate(rows):
                if (row["prompt_id"], row["sample_index"], row["seed"]) != (
                    prompt_id, draw, chunk_seed(0, prompt_id, draw)
                ):
                    raise ValueError(f"Invalid problem, sample or seed at {path}")
                validate_study_ledger(row, metadata["sampler"]["arm"])
                if (not math.isfinite(row["total_cost"]) or row["total_cost"] <= 0
                        or not math.isfinite(row["seconds"]) or row["seconds"] < 0):
                    raise ValueError(f"Invalid measured cost at {path}")
                if (arm == RERANK) != ("prm_last" in row):
                    raise ValueError(f"Unexpected reranking receipt at {path}")
                if arm == RERANK and not 0 <= row["prm_last"] <= 1:
                    raise ValueError(f"Invalid PRM score at {path}")
            problems[dataset, prompt_id] = rows
    return arm, metadata, problems


def match_rerank_size(guided_cost, candidate_cost):
    """Choose k using validation costs only, with a lower-k tie break."""
    return min(range(1, 17), key=lambda k: abs(k * candidate_cost - guided_cost))


def reranked_accuracy(rows, k):
    """Expected top-score accuracy across uniformly chosen subsets of size k."""
    ranked = sorted(rows, key=lambda row: (-row["prm_last"], row["sample_index"]))
    denominator = math.comb(len(ranked), k)
    # A candidate wins when every other draw in the subset ranks below it.
    return sum(row["correct"] * math.comb(len(ranked) - rank - 1, k - 1)
               for rank, row in enumerate(ranked[:len(ranked) - k + 1])) / denominator


def paired_bootstrap(differences):
    deltas = np.asarray(differences, dtype=float)
    effect = float(deltas.mean())
    generator = np.random.default_rng(BOOTSTRAP_SEED)
    indices = generator.integers(len(deltas), size=(BOOTSTRAP_DRAWS, len(deltas)))
    estimates = deltas[indices].mean(axis=1)
    # Recenter at the null to obtain the one-sided bootstrap p-value.
    exceedances = np.count_nonzero(estimates - effect >= effect - 1e-12)
    return {"difference": effect, "ci95": np.percentile(estimates, [2.5, 97.5]).tolist(),
            "p_one_sided": (1 + int(exceedances)) / (BOOTSTRAP_DRAWS + 1)}


def holm_adjust(p_values):
    adjusted = {}
    previous = 0.0
    for rank, name in enumerate(sorted(p_values, key=p_values.get)):
        previous = max(previous, min(1.0, (len(p_values) - rank) * p_values[name]))
        adjusted[name] = previous
    return adjusted


def compare(runs, k, budget, gate_passed):
    cohort = sorted(runs["vgb_prm"])
    guided = runs["vgb_prm"]
    guided_accuracy = [mean(row["correct"] for row in guided[key]) for key in cohort]
    guided_cost = mean(row["total_cost"] for rows in guided.values() for row in rows)
    comparisons = {}
    for hypothesis, arm in (("H1", "base"), ("H2", "vgb_const"), ("H3", RERANK)):
        reference = runs[arm]
        reranked = arm == RERANK
        accuracy = [reranked_accuracy(reference[key], k) if reranked
                    else mean(row["correct"] for row in reference[key]) for key in cohort]
        reference_cost = mean(row["total_cost"] for rows in reference.values() for row in rows)
        reference_cost *= k if reranked else 1
        cost_ratio = guided_cost / reference_cost
        result = paired_bootstrap([a - b for a, b in zip(guided_accuracy, accuracy, strict=True)])
        comparisons[hypothesis] = {
            **result, "reference": arm, "guided_accuracy": mean(guided_accuracy), "reference_accuracy": mean(accuracy),
            "guided_mean_cost": guided_cost, "reference_mean_cost": reference_cost, "cost_ratio": cost_ratio,
            "cost_eligible": cost_ratio <= 1.10 and (not reranked or cost_ratio >= 0.90),
        }
    adjusted = holm_adjust({name: row["p_one_sided"] for name, row in comparisons.items()})
    for name, row in comparisons.items():
        row["p_holm"] = adjusted[name]
        row["confirmed"] = (budget == 128 and gate_passed and row["cost_eligible"]
                            and row["p_holm"] <= 0.05 and row["ci95"][0] > 0)
    return comparisons


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("pilot", "aime"), required=True)
    parser.add_argument("--run", type=Path, action="append", required=True, help="Run root containing run.json")
    parser.add_argument("--match", type=Path, help="Pilot analysis JSON for this search budget")
    parser.add_argument("--gate", type=Path, help="Partial-state verifier report")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    pilot = args.stage == "pilot"
    if not pilot and (args.match is None or args.gate is None):
        parser.error("AIME analysis requires a pilot cost match and a verifier gate report")

    runs, metadata = {}, {}
    for root in args.run:
        arm, manifest, problems = read_run(root, pilot)
        if arm in runs:
            raise ValueError(f"Duplicate arm {arm}")
        runs[arm], metadata[arm] = problems, manifest
    if set(runs) != set(ARMS) | {RERANK}:
        raise ValueError(f"Expected all study arms and the reranker; missing {sorted((set(ARMS) | {RERANK}) - runs.keys())}")
    base = metadata["base"]
    budget = metadata["vgb_prm"]["sampler"]["search_budget"]
    common = ("protocol", "model", "model_revision", "decode", "dtype", "batch_size", "seed", "samples",
              "max_new_tokens", "dataset_revisions", "prompt_style", "rcd_query_template", "primary_grader",
              "secondary_grader", "pilot")
    expected = tuple(base.get(field) for field in common)
    for arm, manifest in metadata.items():
        if (tuple(manifest.get(field) for field in common) != expected
                or (arm not in ("base", RERANK) and manifest["sampler"]["search_budget"] != budget)
                or runs[arm].keys() != runs["base"].keys()):
            raise ValueError(f"Settings, search budget or question cohort differ for {arm}")
    for key, rows in runs["base"].items():
        for plain, reranked in zip(rows, runs[RERANK][key], strict=True):
            fields = ("token_ids", "correct", "sdar_nfe", "stop_token_id")
            if any(plain[field] != reranked[field] for field in fields):
                raise ValueError(f"Base and reranker disagree on the underlying sample for {key}")
    summaries = {}
    for arm, problems in runs.items():
        pooled = [row for rows in problems.values() for row in rows]
        summaries[arm] = {"pooled": summarize(pooled)}
        if not pilot:
            for dataset in DATASETS:
                summaries[arm][dataset] = summarize([row for key, rows in problems.items()
                                                      if key[0] == dataset for row in rows])
    report = {"stage": args.stage, "budget": budget, "arms": summaries}
    guided_prm = metadata["vgb_prm"]["sampler"]["prm"]
    if pilot:
        guided_cost = summaries["vgb_prm"]["pooled"]["mean_total_cost"]
        candidate_cost = summaries[RERANK]["pooled"]["mean_total_cost"]
        report["cost_match"] = {
            "protocol": MATCH_PROTOCOL, "budget": budget, "k": match_rerank_size(guided_cost, candidate_cost),
            "guided_cost": guided_cost, "rerank_candidate_cost": candidate_cost,
            "model_revision": base["model_revision"], "prm_revision": guided_prm["revision"],
            "pilot_pool_sha256": base["pilot"]["pool_sha256"],
        }
    else:
        match = json.loads(args.match.read_text())["cost_match"]
        if (match["protocol"] != MATCH_PROTOCOL or match["budget"] != budget
                or match["model_revision"] != base["model_revision"]
                or match["prm_revision"] != guided_prm["revision"]
                or match["k"] != match_rerank_size(match["guided_cost"], match["rerank_candidate_cost"])):
            raise ValueError("Pilot cost match does not correspond to this budget and models")
        receipt = json.loads(args.gate.read_text())
        gate = receipt["verifier_gate"]
        if (receipt["sdar_tokenizer_revision"] != base["model_revision"]
                or receipt["prm_revision"] != guided_prm["revision"]
                or receipt["prm_max_context"] != guided_prm["max_context"]
                or receipt["prm_truncate_left"] is not True
                or receipt["head_sha256"] != metadata["vgb_head"]["sampler"]["value_head"]["sha256"]
                or gate["value_floor"] != value_epsilon(GUIDE)
                or (gate["split"], gate["fraction"], gate["threshold"]) != ("test", 0.5, 0.55)):
            raise ValueError("Verifier gate does not correspond to this study")
        gate_passed = gate["verifiers"]["prm_search"]["passed"] is True
        report["cost_match"] = match
        report["verifier_gate"] = gate
        report["comparisons"] = compare(runs, match["k"], budget, gate_passed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)


if __name__ == "__main__":
    main()
