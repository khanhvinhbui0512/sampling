"""Merge complete shards and report the H1–H5 measurements."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import mean, pstdev

import numpy as np

from ..experiment import atomic_text
from ..merge import pass_at_k as code_pass_at_k
from .decoder import BASELINES, RATIOS


def pass_at_k(n, c, k):
    if not (n >= c >= 0 and k > 0):
        raise ValueError("Invalid Pass@k counts.")
    if k == 1 and n:
        return c / n
    return code_pass_at_k(n, c, k)


def auc(predictions, probabilities):
    """AUROC over MC trial labels or individual binary labels, with half credit for ties."""
    if len(predictions) != len(probabilities):
        raise ValueError("Predictions and labels have different lengths.")
    positive = sum(probabilities)
    negative = len(probabilities) - positive
    if not positive or not negative:
        return None
    wins = negatives_below = 0.0
    groups = defaultdict(list)
    for score, probability in zip(predictions, probabilities):
        groups[score].append(probability)
    for score in sorted(groups):
        pos = sum(groups[score])
        neg = len(groups[score]) - pos
        wins += pos * (negatives_below + neg / 2)
        negatives_below += neg
    return wins / (positive * negative)


def ranks(values):
    by_value = defaultdict(list)
    for index, value in enumerate(values):
        by_value[value].append(index)
    result = [0.0] * len(values)
    offset = 0
    for value in sorted(by_value):
        indices = by_value[value]
        rank = offset + (len(indices) + 1) / 2
        for index in indices:
            result[index] = rank
        offset += len(indices)
    return result


def spearman(x, y):
    rx, ry = ranks(x), ranks(y)
    if len(set(rx)) < 2 or len(set(ry)) < 2:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def calibration(rows, fields):
    result = []
    for ratio in (None, *RATIOS):
        group = [row for row in rows if ratio is None or row["mask_ratio"] == ratio]
        if not group:
            continue
        predictions = [row["v_hat"] for row in group]
        for field in fields:
            observed = [row[field] for row in group]
            buckets = defaultdict(list)
            for pred, value in zip(predictions, observed):
                buckets[min(9, int(pred * 10))].append((pred, value))
            bins = [dict(bin_start=index / 10, n=len(values),
                         v_hat=mean(p for p, _ in values), v_mc=mean(v for _, v in values))
                    for index, values in sorted(buckets.items())]
            result.append(dict(mask_ratio=ratio, target=field, states=len(group), mean_v_mc=mean(observed),
                               mean_v_hat=mean(predictions), std_v_hat=pstdev(predictions),
                               auc=auc(predictions, observed), spearman=spearman(predictions, observed),
                               value_mse=mean((p - v) ** 2 for p, v in zip(predictions, observed)),
                               mean_constant_auc=auc([0.5] * len(group), observed),
                               constant_0_5_mse=mean((0.5 - v) ** 2 for v in observed),
                               ece=sum(b["n"] * abs(b["v_hat"] - b["v_mc"]) for b in bins) / len(group),
                               bins=bins))
    return result


def entropy(tokens):
    counts = Counter(tokens)
    n = sum(counts.values())
    return -sum((count / n) * math.log2(count / n) for count in counts.values()) if n else None


def problem_metrics(rows):
    length = rows[0]["length"]
    correct = sum(row["passed"] for row in rows)
    live = [row["live_tokens"] for row in rows]
    tokens = [[draw[pos] for draw in live if pos < len(draw)] for pos in range(length)]
    return dict(draws=len(rows), correct=correct, pass_at_k=[pass_at_k(len(rows), correct, k) for k in range(1, 17)],
                distinct_correct=len({row["reasoning"] for row in rows if row["passed"] and row["reasoning"]}),
                mean_live_tokens=mean(map(len, live)), eos_rate=mean(row["ended"] for row in rows),
                entropy_bits=[entropy(position) if len(position) >= 2 else None for position in tokens],
                live_at_position=list(map(len, tokens)),
                costs={key: sum(row[key] for row in rows) for key in ("model_nfe", "search_nfe",
                       "completion_nfe", "draft_nfe", "tail_nfe", "walk_nfe", "oracle_nfe",
                       "verifier_nfe", "wall_seconds")},
                backtracks=sum(row["backtracks"] for row in rows),
                flips=sum(row["right_then_wrong_flips"] for row in rows),
                overwritten_boxes=sum(row["correct_to_different_box"] for row in rows),
                correct_draws={row["draw"]: row["passed"] for row in rows})


def aggregate(problems, rows):
    entropy_by_position = []
    for pos in range(rows[0]["length"]):
        data = [p["entropy_bits"][pos] for p in problems if p["entropy_bits"][pos] is not None]
        entropy_by_position.append(dict(position=pos, mean_bits=mean(data) if data else None, questions=len(data),
                                        live_draws=sum(p["live_at_position"][pos] for p in problems)))
    moves = [row["move_accept_rate"] for row in rows if row["move_accept_rate"] is not None]
    terminal = [row["walk_stats"] for row in rows if "walk_stats" in row]
    checks = sum(walk["terminal_checks"] for walk in terminal)
    positions = Counter(pos for row in rows for event in row["remasks"] for pos in event["positions"])
    curve = [mean(values) if all(v is not None for v in values) else None
             for values in zip(*(p["pass_at_k"] for p in problems))]
    return dict(questions=len(problems), pass_at_k=curve,
                headroom_at_16=curve[15] - curve[0] if curve[15] is not None else None,
                mean_distinct_correct=mean(p["distinct_correct"] for p in problems),
                mean_live_tokens=mean(p["mean_live_tokens"] for p in problems),
                eos_rate=mean(p["eos_rate"] for p in problems), token_entropy=entropy_by_position,
                per_question_cost={key: mean(p["costs"][key] for p in problems) for key in problems[0]["costs"]},
                move_accept_rate=mean(moves) if moves else None, terminal_checks=checks,
                terminal_accept_rate=sum(w["terminal_accepts"] for w in terminal) / checks if checks else None,
                backtracks=sum(p["backtracks"] for p in problems), remask_positions=dict(sorted(positions.items())),
                right_then_wrong_flips=sum(p["flips"] for p in problems),
                draft_right_final_wrong=sum(row.get("draft_right_final_wrong", False) for row in rows),
                correct_to_different_box=sum(p["overwritten_boxes"] for p in problems))


def paired_curve(left, right):
    ids = sorted(left.keys() & right.keys())
    if not ids:
        return []
    left_draw_ids = set.intersection(*(set(left[key]["correct_draws"]) for key in ids))
    right_draw_ids = set.intersection(*(set(right[key]["correct_draws"]) for key in ids))
    draws = sorted(left_draw_ids & right_draw_ids)
    if not draws:
        return []
    rng = np.random.default_rng(20261214)
    samples = rng.integers(0, len(ids), size=(2000, len(ids)))
    a = [sum(left[key]["correct_draws"][draw] for draw in draws) for key in ids]
    b = [sum(right[key]["correct_draws"][draw] for draw in draws) for key in ids]
    curve = []
    for k in range(1, min(len(draws), 16) + 1):
        delta = np.array([pass_at_k(len(draws), c, k) - pass_at_k(len(draws), d, k) for c, d in zip(a, b)])
        interval = np.quantile(delta[samples].mean(axis=1), [0.025, 0.975]).tolist()
        curve.append(dict(k=k, delta=float(delta.mean()), ci95=interval, questions=len(ids),
                          draws_per_question=len(draws)))
    return curve


def paired_flips(left, right):
    pairs = [(right[key]["correct_draws"][draw], left[key]["correct_draws"][draw])
             for key in left.keys() & right.keys()
             for draw in left[key]["correct_draws"].keys() & right[key]["correct_draws"].keys()]
    return dict(paired_draws=len(pairs), base_right_arm_wrong=sum(a and not b for a, b in pairs),
                base_wrong_arm_right=sum(not a and b for a, b in pairs))


def compare(data):
    results = []
    for (model, cohort, arm, cap), problems in sorted(data.items()):
        if arm == "base":
            continue
        preferred = (model, cohort, "base", 0)
        comparator = preferred if preferred in data else (model, "eval200", "base", 0)
        baseline = data.get(comparator, {})
        curve = paired_curve(problems, baseline)
        result = dict(model=model, cohort=cohort, arm=arm, search_cap=cap, versus="base",
                      paired_pass_delta=curve, **paired_flips(problems, baseline))
        if arm.startswith("tlc") and curve:
            result["crossover_k"] = next((item["k"] for item in curve if item["delta"] > 0), None) if curve[0]["delta"] <= 0 else None
            result["leads_at_k1"] = curve[0]["delta"] > 0
            result["first_positive_ci_k"] = next((item["k"] for item in curve if item["ci95"][0] > 0), None)
        results.append(result)
        if arm == "vgb_oracle":
            for control in ("vgb_oracle_constant", "vgb_short", "vgb"):
                matches = data.get((model, cohort, control, cap), {})
                results.append(dict(model=model, cohort=cohort, arm=arm, search_cap=cap, versus=control,
                                    paired_pass_delta=paired_curve(problems, matches)))
    return results


def instruct_comparison(data, summaries):
    comparisons = []
    for model, cohort, arm, cap in sorted(data):
        base_key = ("base", cohort, arm, cap)
        instruct_key = ("instruct", cohort, arm, cap)
        if model != "base" or instruct_key not in data:
            continue
        parent, child = data[base_key], data[instruct_key]
        if parent.keys() != child.keys() or any(
                parent[key]["correct_draws"].keys() != child[key]["correct_draws"].keys() for key in parent):
            raise ValueError("Base vs Instruct requires matching problems and draws.")
        row = dict(cohort=cohort, arm=arm, search_cap=cap, paired_pass_delta=paired_curve(parent, child),
                   base_minus_instruct_distinct_correct=mean(parent[key]["distinct_correct"] -
                                                              child[key]["distinct_correct"] for key in parent))
        if arm != "base" and ("base", cohort, "base", 0) in data and ("instruct", cohort, "base", 0) in data:
            base_delta = paired_curve(parent, data["base", cohort, "base", 0])
            instruct_delta = paired_curve(child, data["instruct", cohort, "base", 0])
            row["base_minus_instruct_gain"] = [dict(k=a["k"], delta=a["delta"] - b["delta"])
                                               for a, b in zip(base_delta, instruct_delta)]
        length = len(summaries[base_key]["token_entropy"])
        row["base_minus_instruct_entropy_bits"] = []
        for pos in range(length):
            deltas = [parent[key]["entropy_bits"][pos] - child[key]["entropy_bits"][pos]
                      for key in sorted(parent)
                      if parent[key]["entropy_bits"][pos] is not None
                      and child[key]["entropy_bits"][pos] is not None]
            row["base_minus_instruct_entropy_bits"].append(dict(
                position=pos, mean_bits=mean(deltas) if deltas else None, paired_questions=len(deltas)))
        comparisons.append(row)
    return comparisons


def report(roots, paper_accuracy):
    from .run import DATASETS, completed_shards

    groups, calibrations, protocols = defaultdict(list), [], []
    comparison_protocol = None
    verifier_by_model = {}
    for root in roots:
        run_protocol = None
        for protocol, rows in completed_shards(root):
            run_protocol = protocol
            verifier = protocol["verifier_sha256"]
            if verifier and verifier_by_model.setdefault(protocol["model"], verifier) != verifier:
                raise ValueError("A checkpoint's evaluation runs use different verifier weights.")
            if protocol["mode"] == "calibrate":
                calibrations.extend(rows)
            elif protocol["arms"]:
                signature = tuple(protocol[k] for k in ("asset_sha256", "code_sha256", "grader",
                                                        "seed", "length", "budget", "block_size"))
                if comparison_protocol is not None and signature != comparison_protocol:
                    raise ValueError("Evaluation runs differ in assets, code, grading, seed, horizon or budget.")
                comparison_protocol = signature
                for row in rows:
                    key = row["model"], DATASETS[protocol["mode"]], row["arm"], row["search_cap"]
                    groups[key].append(row)
            else:
                raise ValueError("Rollouts are inputs to verifier training, not evaluation.")
        protocols.append(dict(root=str(root), **run_protocol))
    per_arm, aggregate_by_key, output = {}, {}, []
    for key, rows in sorted(groups.items()):
        by_question = defaultdict(list)
        seen = set()
        for row in rows:
            identifier = row["id"], row["draw"]
            if identifier in seen:
                raise ValueError(f"Repeated question and draw under {key}: {identifier}")
            seen.add(identifier)
            by_question[row["id"]].append(row)
        problems = {key_id: problem_metrics(draws) for key_id, draws in sorted(by_question.items())}
        per_arm[key] = problems
        aggregate_by_key[key] = aggregate(list(problems.values()), rows)
        model, cohort, arm, cap = key
        row = dict(model=model, cohort=cohort, arm=arm, search_cap=cap, **aggregate_by_key[key])
        row["temperatures"] = BASELINES.get(arm)
        row["per_question"] = {
            key_id: {name: value for name, value in problem.items()
                     if name not in ("correct_draws", "entropy_bits", "live_at_position")}
            for key_id, problem in problems.items()
        }
        output.append(row)
    gate = [dict(cohort=cohort, accuracy=metrics["pass_at_k"][0], paper_accuracy=paper_accuracy,
                 within_3_points=(abs(metrics["pass_at_k"][0] - paper_accuracy) <= 0.03
                                  if paper_accuracy is not None else None))
            for (model, cohort, arm, _), metrics in aggregate_by_key.items() if model == "base" and arm == "base"]
    if len({(r["id"], r["draw"], r["mask_ratio"]) for r in calibrations}) != len(calibrations):
        raise ValueError("Calibration inputs contain repeated states.")
    return dict(protocols=protocols, arms=output, sanity_gate=gate, paired=compare(per_arm),
                base_vs_instruct=instruct_comparison(per_arm, aggregate_by_key),
                calibration=calibration(calibrations, ("v_mc", "v_mc_short")),
                calibration_model_nfe=sum(r["mc_nfe"] + r["trajectory_nfe"] for r in calibrations))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--paper-accuracy", type=float, help="Verified LLaDA Base MATH reference as a fraction.")
    args = parser.parse_args()
    if args.paper_accuracy is not None and not 0 <= args.paper_accuracy <= 1:
        parser.error("The paper accuracy is a fraction within [0, 1].")
    summary = report(args.runs, args.paper_accuracy)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    atomic_text(args.out, json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(sanity_gate=summary["sanity_gate"], summary=str(args.out)), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
