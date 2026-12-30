"""Evaluate value-head and PRM ranking of clean SDAR rollout prefixes."""

import argparse
from collections import Counter, defaultdict
from functools import cache
import hashlib
from inspect import signature
import json
import math
from pathlib import Path

import numpy as np
import torch

from src.algorithms.vgb_candidates import value_epsilon

from ..aime_samplers import GUIDE
from ..aime_screen import atomic_write, file_lock, read_rows, write_json
from .collect import PROTOCOL, SDAR_REVISION, SETTINGS, pool_digest, question_path
from .data import HELD_OUT_YEARS, Problem
from .prm import MAX_CONTEXT, PRM_NAME, PRM_REVISION, PRMScorer, aggregate, split_steps
from .train import ValueHead, _vote_key, auroc, metrics

SCORERS = ("value", "masked_value", "prm_last", "prm_prod", "prm_search", "prm_min", "length")
SEARCH_FLOOR = value_epsilon(GUIDE)
MASKED_WINDOW = 0.10
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 0
# Older revisions of PRMScorer only provide the finished-answer context policy.
PRM_TRUNCATE_LEFT = "truncate_left" in signature(PRMScorer.score).parameters


def select_snapshot(prefix_frac, block_index, is_masked, fraction):
    """Return the clean boundary at or just above the target, or None if absent."""
    clean = np.flatnonzero(~is_masked)
    if not clean.size:
        return None
    if fraction == 1.0:
        return int(clean[block_index[clean].argmax()])
    eligible = clean[prefix_frac[clean] >= fraction]
    if not eligible.size:
        return None
    order = np.lexsort((block_index[eligible], prefix_frac[eligible]))
    return int(eligible[order[0]])


def select_masked_snapshot(prefix_frac, is_masked, fraction):
    """Use an actual denoising state within ten percentage points of the target."""
    distance = np.abs(prefix_frac - fraction)
    eligible = np.flatnonzero(is_masked & (distance <= MASKED_WINDOW + 1e-7))
    return int(eligible[distance[eligible].argmin()]) if eligible.size else None


def within_problem_auroc(groups):
    """Pool same-problem pairs from (labels, scores) groups; bootstrap mixed problems."""
    wins, pairs = [], []
    for labels, scores in groups:
        positives = int(np.sum(labels))
        count = positives * (len(labels) - positives)
        if count:
            wins.append(auroc(labels, scores) * count)
            pairs.append(count)
    if not pairs:
        return {"auroc": None, "pairs": 0, "mixed_problems": 0, "ci95": None}
    pair_counts = np.asarray(pairs)
    win_counts = np.asarray(wins)
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(len(pairs), size=(BOOTSTRAP_RESAMPLES, len(pairs)))
    bootstrap = win_counts[draws].sum(axis=1) / pair_counts[draws].sum(axis=1)
    return {"auroc": float(win_counts.sum() / pair_counts.sum()), "pairs": int(pair_counts.sum()),
            "mixed_problems": len(pairs), "ci95": np.percentile(bootstrap, [2.5, 97.5]).tolist()}


def load_prm_cache(handle):
    """Recover a torn final JSONL record before appending to the open binary file."""
    done = {}
    while line := handle.readline():
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            if line.endswith(b"\n"):
                raise
            handle.seek(-len(line), 1)
            handle.truncate()
            break
        done[row["problem_id"], row["sample_index"], row["prefix_tokens"]] = row
        if not line.endswith(b"\n"):
            handle.write(b"\n")
            handle.flush()
    return done


def score_prm(scorer, question, prefix):
    # PRMScorer uses its standard (empty) step when the decoded prefix is blank.
    options = {"truncate_left": True} if PRM_TRUNCATE_LEFT else {}
    try:
        step_scores, kept, total = scorer.score(question, prefix, **options)
    except ValueError as error:
        if str(error) != "No step separator survived encoding":
            raise
        step_scores, kept, total = [], 0, len(split_steps(prefix))
    return {"step_scores": step_scores, "steps": total, "steps_scored": kept if step_scores else 0,
            "empty_prefix": not prefix.strip(), "prm": aggregate(step_scores) if step_scores else None}


def score_snapshots(path, problem, samples, fractions, head):
    rows = read_rows(path.with_suffix(".jsonl"))
    keys = [(row["problem_id"], row["sample_index"], row["split"]) for row in rows]
    if keys != [(problem.id, i, problem.split) for i in range(samples)]:
        raise ValueError(f"Unexpected rollout log at {path}")
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as data:
        sample_index, prefix_frac, block_index, is_masked = (
            data[key] for key in ("sample_index", "prefix_frac", "block_index", "is_masked")
        )
        selections = []
        for row in rows:
            indices = np.flatnonzero(sample_index == row["sample_index"])
            for fraction in fractions:
                clean = select_snapshot(prefix_frac[indices], block_index[indices], is_masked[indices], fraction)
                masked = select_masked_snapshot(prefix_frac[indices], is_masked[indices], fraction)
                selections.append((row, fraction, None if clean is None else int(indices[clean]),
                                   None if masked is None else int(indices[masked])))
        expected_labels = {index: row["label"] for row, _, clean, masked in selections
                           for index in (clean, masked) if index is not None}
        indices = list(expected_labels)
        if (not np.all(data["problem_id"][indices] == problem.id)
                or not np.array_equal(data["labels"][indices], list(expected_labels.values()))):
            raise ValueError(f"Snapshot problem or labels do not match the rollout log at {path}")
        values = dict(zip(indices, head.score(data["features"][indices]).cpu().tolist())) if indices else {}
    for row, fraction, clean, masked in selections:
        length = math.floor(fraction * len(row["token_ids"]))
        yield row, {
            "fraction": fraction, "prefix_tokens": length,
            "clean_fraction": None if clean is None else float(prefix_frac[clean]),
            "masked_fraction": None if masked is None else float(prefix_frac[masked]),
            "value": values.get(clean), "masked_value": values.get(masked),
        }


def score_collection(root, problems, samples, fractions, head, device, cache_path):
    @cache
    def load_prm():
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(SETTINGS.hub, revision=SDAR_REVISION, code_revision=SDAR_REVISION,
                                                  trust_remote_code=True)
        return tokenizer, PRMScorer(device=device)

    records = []
    forwards = 0
    with cache_path.open("a+b") as handle:
        handle.seek(0)
        done = load_prm_cache(handle)
        for position, (index, problem) in enumerate(problems, 1):
            path = question_path(root, index)
            for row, snapshot in score_snapshots(path, problem, samples, fractions, head):
                length = snapshot["prefix_tokens"]
                key = (problem.id, row["sample_index"], length)
                tokens = row["token_ids"][:length]
                # A reused output directory may contain the same key for different rollout text.
                payload = (SDAR_REVISION, PRM_REVISION, MAX_CONTEXT, PRM_TRUNCATE_LEFT, problem.question, tokens)
                prefix_sha256 = hashlib.sha256(json.dumps(payload).encode()).hexdigest()
                saved = done.get(key)
                if saved is None or saved["prefix_sha256"] != prefix_sha256:
                    tokenizer, scorer = load_prm()
                    prefix = tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                    saved = {"problem_id": problem.id, "sample_index": row["sample_index"], "prefix_tokens": length,
                             "prefix_sha256": prefix_sha256, **score_prm(scorer, problem.question, prefix)}
                    handle.write(json.dumps(saved).encode() + b"\n")
                    handle.flush()
                    done[key] = saved
                    forwards += 1
                records.append({**saved, **snapshot, **{key: row[key] for key in (
                    "split", "label", "grader", "parsed", "extracted_answer",
                )}})
            if position % 25 == 0:
                print(f"Scored {position}/{len(problems)} problems | new PRM forwards {forwards}", flush=True)
    return records, forwards


def summarize_fraction(rows, expected_rollouts, fraction):
    groups = defaultdict(list)
    for row in rows:
        groups[row["problem_id"]].append(row)
    results = {"problems": len(groups), "rollouts": len(rows), "missing_snapshots": expected_rollouts - len(rows),
               "empty_prefixes": sum(row["empty_prefix"] for row in rows), "scorers": {}}
    for name in SCORERS:
        score_groups = []
        for rollouts in groups.values():
            if name == "prm_search":
                scored = [(row["label"], max(row["prm"]["prod"], SEARCH_FLOOR))
                          for row in rollouts if row["prm"] is not None]
            elif name.startswith("prm_"):
                scored = [(row["label"], row["prm"][name[4:]]) for row in rollouts if row["prm"] is not None]
            elif name == "masked_value":
                scored = [(row["label"], max(row[name], SEARCH_FLOOR)) for row in rollouts if row[name] is not None]
            else:
                field = "prefix_tokens" if name == "length" else name
                scored = [(row["label"], row[field]) for row in rollouts if row[field] is not None]
            if scored:
                score_groups.append((np.asarray([label for label, _ in scored]),
                                     np.asarray([score for _, score in scored])))
        labels = np.asarray([label for group, _ in score_groups for label in group])
        scores = np.asarray([score for _, group in score_groups for score in group])
        best = [group[values.argmax()] for group, values in score_groups]
        results["scorers"][name] = {
            "global": {"auroc": auroc(labels, scores)} if name == "length" else metrics(labels, scores),
            "within_problem": within_problem_auroc(score_groups), "best_of_n": float(np.mean(best)) if best else None,
            "rollouts": len(labels), "problems": len(score_groups),
        }
    for field in ("clean_fraction", "masked_fraction"):
        visible = [row[field] for row in rows if row[field] is not None]
        results[field] = {"rollouts": len(visible), "quantiles_10_50_90":
                          np.percentile(visible, [10, 50, 90]).tolist() if visible else None}
    if fraction == 1.0:
        mean_accuracy, majority = [], []
        for rollouts in groups.values():
            mean_accuracy.append(np.mean([row["label"] for row in rollouts]))
            keys = [_vote_key(row) for row in rollouts]
            votes = Counter(key for key in keys if key is not None)
            majority.append(rollouts[keys.index(votes.most_common(1)[0][0])]["label"] if votes else 0)
        results["references"] = {"mean_accuracy": float(np.mean(mean_accuracy)) if mean_accuracy else None,
                                 "majority_vote": float(np.mean(majority)) if majority else None}
    return results


def verifier_gate(test_half, cohort_complete):
    threshold = 0.55
    results = {}
    for name in ("masked_value", "prm_search"):
        result = test_half["scorers"][name] if test_half else None
        auc = result["within_problem"]["auroc"] if result else None
        complete = cohort_complete and result and not test_half["missing_snapshots"]
        # A sampled set of archived masked states can omit rollouts. Report the estimate
        # and its coverage, and leave the gate inconclusive unless every rollout is covered.
        full_scores = complete and result["rollouts"] == test_half["rollouts"]
        results[name] = {"auroc": auc, "passed": auc >= threshold if full_scores and auc is not None else None,
                         "scored_rollouts": result["rollouts"] if result else 0}
    notes = ["The test split excludes AIME 2024/25 and includes historical AIME.",
             "PRM product scores the first floor(fraction × length) committed tokens. "
             "This is a text-prefix proxy for the live masked-state score.",
             "The value head scores the nearest recorded masked state within 10 percentage points. "
             "Clean-boundary head scores are diagnostics. The gate uses the sampler's value floor.",
             "A null gate result indicates incomplete coverage or an undefined within-problem AUROC. "
             "Only an affirmative pass qualifies an arm for confirmatory analysis."]
    if not PRM_TRUNCATE_LEFT:
        notes.append("This PRMScorer drops trailing steps before left-truncation above the context limit. "
                     "Section 4 specifies left-truncation of the full input.")
    return {"section": "8.1", "split": "test", "fraction": 0.5, "threshold": threshold, "value_floor": SEARCH_FLOOR,
            "verifiers": results, "notes": notes}


def print_table(report):
    def fmt(value):
        return f"{value:.3f}" if value is not None else "--"

    print(f"{'Split':<6} {'Target':>6} {'Scorer':<9} {'AUROC':>6} {'ECE':>6} {'Brier':>6} "
          f"{'Within':>6} {'95% CI':>13} {'Pairs':>6} {'Mixed':>5} {'Best@n':>6}")
    for split, fractions in report["splits"].items():
        for fraction, part in fractions.items():
            target = f"{100 * float(fraction):g}%"
            for name, row in part["scorers"].items():
                overall, within = row["global"], row["within_problem"]
                ci = "–".join(map(fmt, within["ci95"])) if within["ci95"] else "--"
                print(f"{split:<6} {target:>6} {name:<9} {fmt(overall['auroc']):>6} "
                      f"{fmt(overall.get('ece')):>6} {fmt(overall.get('brier')):>6} {fmt(within['auroc']):>6} "
                      f"{ci:>13} {within['pairs']:>6} {within['mixed_problems']:>5} {fmt(row['best_of_n']):>6}")
            if "references" in part:
                refs = part["references"]
                print(f"{split} at 100% | majority {fmt(refs['majority_vote'])} | mean accuracy {fmt(refs['mean_accuracy'])}")
    print(f"New PRM forwards {report['prm_forwards']}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--head", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--splits", default="test", help="Comma-separated problem splits")
    parser.add_argument("--fractions", default="0.25,0.5,0.75,1.0", help="Comma-separated visible fractions")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--limit", type=int, default=0, help="Score the first N problems after filtering by split")
    args = parser.parse_args(argv)
    splits = list(dict.fromkeys(split.strip() for split in args.splits.split(",")))
    if not set(splits).issubset({"train", "val", "test"}):
        parser.error("--splits must contain train, val, or test")
    try:
        fractions = list(dict.fromkeys(float(value) for value in args.fractions.split(",")))
    except ValueError:
        parser.error("--fractions must contain comma-separated numbers")
    if any(not 0.0 <= fraction <= 1.0 for fraction in fractions) or args.limit < 0:
        parser.error("Fractions must be in [0, 1] and --limit must be nonnegative")

    manifest = json.loads((args.input_dir / "run.json").read_text(encoding="utf-8"))
    pool = json.loads((args.input_dir / "problems.json").read_text(encoding="utf-8"))
    if manifest["protocol"] != PROTOCOL or pool["protocol"] != PROTOCOL:
        raise ValueError(f"Expected a {PROTOCOL} collection")
    pool_problems = [Problem(**row) for row in pool["problems"]]
    if manifest.get("model_revision") != SDAR_REVISION or manifest.get("problem_pool_sha256") != pool_digest(pool_problems):
        raise ValueError("Collection model revision or problem-pool digest differs from the pinned protocol")
    if any(problem.year in HELD_OUT_YEARS for problem in pool_problems):
        raise ValueError("The verifier collection contains a reserved AIME year")
    problems = [(index, problem) for index, problem in enumerate(pool_problems) if problem.split in splits]
    selected = problems[:args.limit] if args.limit else problems
    if not selected:
        raise ValueError("No collection problems match the selected splits")
    counts = Counter(problem.split for _, problem in selected)
    test_complete = "test" in counts and counts["test"] == sum(problem.split == "test" for _, problem in problems)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with file_lock(args.output_dir / "partial_eval.lock"):
        head = ValueHead.load(args.head, device=args.device)
        records, forwards = score_collection(args.input_dir, selected, manifest["samples"], fractions, head, args.device,
                                             args.output_dir / "partial_prm_scores.jsonl")
        grouped = defaultdict(list)
        for row in records:
            grouped[row["split"], row["fraction"]].append(row)
        results = {split: {str(fraction): summarize_fraction(grouped[split, fraction],
                                                           counts[split] * manifest["samples"], fraction)
                           for fraction in fractions} for split in splits}
        report = {"collection": manifest, "head": str(args.head),
                  "head_sha256": hashlib.sha256(args.head.read_bytes()).hexdigest(),
                  "sdar_tokenizer_revision": SDAR_REVISION,
                  "prm": PRM_NAME, "prm_revision": PRM_REVISION, "prm_max_context": MAX_CONTEXT, "prm_forwards": forwards,
                  "prm_truncate_left": PRM_TRUNCATE_LEFT,
                  "bootstrap": {"resamples": BOOTSTRAP_RESAMPLES, "seed": BOOTSTRAP_SEED, "unit": "mixed problem"},
                  "best_of_n_policy": "Rank available scores and break ties by sample order.",
                  "splits": results, "verifier_gate": verifier_gate(results.get("test", {}).get("0.5"), test_complete)}
        atomic_write(args.output_dir / "partial_scores.jsonl", "".join(json.dumps(row) + "\n" for row in records))
        write_json(args.output_dir / "partial_report.json", report)
    print_table(report)


if __name__ == "__main__":
    main()
