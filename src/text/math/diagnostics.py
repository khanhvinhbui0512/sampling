"""Report MATH hypotheses and accuracy at shared total-compute caps."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import mean, pstdev

import numpy as np

from ..experiment import atomic_text
from ..merge import pass_at_k as code_pass_at_k
from .compute import total_cost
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
                         mean_score=mean(p for p, _ in values), mean_target=mean(v for _, v in values))
                    for index, values in sorted(buckets.items())]
            result.append(dict(mask_ratio=ratio, target=field, states=len(group), mean_target=mean(observed),
                               target_sum=sum(observed),
                               mean_v_hat=mean(predictions), std_v_hat=pstdev(predictions),
                               auc=auc(predictions, observed), spearman=spearman(predictions, observed),
                               value_mse=mean((p - v) ** 2 for p, v in zip(predictions, observed)),
                               mean_constant_auc=auc([0.5] * len(group), observed),
                               constant_0_5_mse=mean((0.5 - v) ** 2 for v in observed),
                               ece=sum(b["n"] * abs(b["mean_score"] - b["mean_target"]) for b in bins) / len(group),
                               bins=bins))
    return result


def entropy(tokens):
    counts = Counter(tokens)
    n = sum(counts.values())
    return -sum((count / n) * math.log2(count / n) for count in counts.values()) if n else None


COST_KEYS = ("model_nfe", "search_nfe", "completion_nfe", "draft_nfe", "tail_nfe", "walk_nfe", "oracle_nfe",
             "rm_calls", "rm_states", "rm_extra_forward_rows", "rm_reused_forward_rows", "rm_shared_forward_rows",
             "rm_call_wall_seconds", "rm_shared_forward_seconds", "rm_wall_seconds", "rm_nfe_equivalents",
             "wall_seconds")
KS = (1, 2, 4, 8, 16)


def average_pass(rows, k):
    values = [pass_at_k(len(draws), sum(row["passed"] for row in draws), k) for draws in rows]
    return mean(values) if all(value is not None for value in values) else None


def cost_frontier(by_question, caps, training_share):
    """Apply the same all-in cap to ordered output prefixes on every question."""
    cumulative = []
    for draws in by_question.values():
        spent, hits = training_share, 0
        prefix = []
        for row in draws:
            spent += row["model_nfe"] + row["rm_nfe_equivalents"]
            hits += row["passed"]
            prefix.append((spent, hits))
        cumulative.append(prefix)
    results = []
    for cap in caps:
        entries = []
        for prefix in cumulative:
            available = bisect_right(prefix, (cap, math.inf))
            cost, hits = prefix[available - 1] if available else (training_share if training_share <= cap else 0, 0)
            entries.append((available, hits, cost, len(prefix)))
        curve = {}
        for k in KS:
            funded = [pass_at_k(n, c, k) for n, c, _, _ in entries if n >= k]
            curve[k] = dict(
                pass_at_up_to_k=mean(pass_at_k(n, c, min(n, k)) if n else 0.0 for n, c, _, _ in entries),
                pass_at_k_on_funded_questions=mean(funded) if funded else None,
                fraction_with_k_draws=mean(n >= k for n, _, _, _ in entries),
                fraction_exhausting_saved_draws_before_k=mean(n == size and n < k for n, _, _, size in entries),
            )
        results.append(dict(total_compute_cap=cap, accuracy=curve[1]["pass_at_up_to_k"],
                            training_affordable=training_share <= cap,
                            mean_draws=mean(n for n, _, _, _ in entries),
                            fraction_exhausting_saved_draws=mean(n == size for n, _, _, size in entries),
                            mean_completed_prefix_cost=mean(cost for _, _, cost, _ in entries),
                            pass_within_budget=mean(c > 0 for _, c, _, _ in entries),
                            pass_at_k=curve))
    return results


def ordered_questions(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["id"]].append(row)
    return {key: sorted(draws, key=lambda row: row["draw"]) for key, draws in sorted(groups.items())}


def arm_metrics(questions, scale, timing, caps, value, include_entropy):
    draws = list(questions.values())
    rows = [row for group in draws for row in group]
    if len({len(group) for group in draws}) != 1:
        raise ValueError("Every problem needs the same number of saved draws within an arm.")
    per_draw = {key: mean(row[key] for row in rows) for key in COST_KEYS}
    train = value["training_cost"] if value else None
    seconds_per_nfe = timing["seconds_per_nfe"]
    training_nfe = train["total_seconds"] / seconds_per_nfe if train else 0.0
    full_nfe = train["full_collection_seconds"] / seconds_per_nfe if train else 0.0
    inference_nfe = per_draw["model_nfe"] + per_draw["rm_nfe_equivalents"]
    costs_at_k = []
    for k in KS:
        if k <= len(draws[0]):
            costs_at_k.append(dict(k=k, accuracy_or_pass_at_k=average_pass(draws, k),
                                   inference_nfe_equivalents=k * inference_nfe,
                                   total_nfe_equivalents=total_cost(k * per_draw["model_nfe"],
                                                                  k * per_draw["rm_nfe_equivalents"],
                                                                  training_nfe, len(questions))))
    curve = [average_pass(draws, k) for k in range(1, 17)]
    positions = Counter(pos for row in rows for event in row["remasks"] for pos in event["positions"])
    moves = sum(r["walk_nfe"] for r in rows)
    accepted = sum(r.get("walk_stats", {}).get("forward", 0) + r["backtracks"] for r in rows)
    checks = sum(r.get("walk_stats", {}).get("terminal_checks", 0) for r in rows)
    calls = sum(r["rm_calls"] for r in rows)
    result = dict(questions=len(questions), draws_per_question=len(draws[0]), accuracy=curve[0],
                  pass_at_k=curve, headroom_at_16=curve[-1] - curve[0] if curve[-1] is not None else None,
                  mean_distinct_correct=mean(len({r["reasoning"] for r in group if r["reasoning"]}) for group in draws),
                  eos_rate=mean(r["ended"] for r in rows), per_draw_cost=per_draw,
                  mean_rm_seconds_per_call=sum(r["rm_call_wall_seconds"] for r in rows) / calls if calls else None,
                  mean_rm_extra_rows_per_call=sum(r["rm_extra_forward_rows"] for r in rows) / calls if calls else None,
                  training_cost_unamortised=train, training_nfe_equivalents_unamortised=training_nfe,
                  training_nfe_equivalents_amortised_per_question=training_nfe / len(questions),
                  full_collection_nfe_equivalents_unamortised=full_nfe,
                  full_collection_nfe_equivalents_amortised_per_question=full_nfe / len(questions),
                  fixed_k_cost_points=costs_at_k,
                  matched_total_compute=cost_frontier(questions, caps, training_nfe / len(questions)),
                  matched_inference_compute=cost_frontier(questions, caps, 0),
                  move_accept_rate=accepted / moves if moves else None,
                  terminal_checks=checks,
                  terminal_accept_rate=(sum(r.get("walk_stats", {}).get("terminal_accepts", 0) for r in rows) / checks
                                        if checks else None),
                  backtracks=sum(r["backtracks"] for r in rows), remask_positions=dict(sorted(positions.items())),
                  right_then_wrong_flips=sum(r["right_then_wrong_flips"] for r in rows),
                  correct_to_different_box=sum(r["correct_to_different_box"] for r in rows))
    if scale is not None:
        result["matched_total_compute_full_collection"] = cost_frontier(questions, caps, full_nfe / len(questions))
    if include_entropy:
        by_position = []
        for pos in range(rows[0]["length"]):
            tokens = [[r["live_tokens"][pos] for r in group if len(r["live_tokens"]) > pos] for group in draws]
            entropies = [entropy(group) for group in tokens if len(group) >= 2]
            by_position.append(dict(position=pos, mean_bits=mean(entropies) if entropies else None,
                                    questions=len(entropies), live_draws=sum(map(len, tokens))))
        result["token_entropy"] = by_position
    return result


def paired(left, right):
    ids = sorted(left.keys() & right.keys())
    if not ids:
        return {}
    pairs = []
    for key in ids:
        a = {r["draw"]: r["passed"] for r in left[key]}
        b = {r["draw"]: r["passed"] for r in right[key]}
        pairs.append([(a[draw], b[draw]) for draw in sorted(a.keys() & b.keys())])
    n, = {len(group) for group in pairs}
    if not n:
        return {}
    rng = np.random.default_rng(20261214)
    bootstrap = rng.integers(0, len(ids), size=(2000, len(ids)))
    curve = []
    for k in range(1, min(n, 16) + 1):
        delta = np.array([pass_at_k(n, sum(a for a, _ in group), k) - pass_at_k(n, sum(b for _, b in group), k)
                          for group in pairs])
        curve.append(dict(k=k, delta=float(delta.mean()),
                          ci95=np.quantile(delta[bootstrap].mean(axis=1), [0.025, 0.975]).tolist()))
    return dict(paired_pass_delta=curve, questions=len(ids), paired_draws_per_question=n,
                comparator_right_arm_wrong=sum(b and not a for group in pairs for a, b in group),
                comparator_wrong_arm_right=sum(a and not b for group in pairs for a, b in group))


def report(roots, config, caps):
    from .run import completed_shards

    groups, values, calibrations = defaultdict(list), {}, {}
    compatibility, protocols, timing = None, [], None
    for root in roots:
        for plan, rows in completed_shards(root):
            key = tuple(plan[field] for field in ("asset_sha256", "code_sha256", "checkpoint", "seed",
                                                "grader", "length"))
            if compatibility is not None and key != compatibility:
                raise ValueError("Report inputs use different assets, code, Base checkpoint, seed, grader or length.")
            compatibility = key
            if plan["timing"] is not None:
                if timing is not None and timing != plan["timing"]:
                    raise ValueError("Use the same pilot timing reference for every sampling arm.")
                timing = plan["timing"]
            if plan["mode"] == "calibrate":
                for row in rows:
                    for name, score in row["scores"].items():
                        source = plan["prm"] if name == "prm" else plan["values"][name]["weights_sha256"]
                        state_key = (name, source, plan["mc_steps"], plan["budget"], row["id"], row["draw"],
                                     row["mask_ratio"])
                        if state_key in calibrations:
                            raise ValueError(f"Repeated calibration state {state_key}")
                        calibrations[state_key] = dict(row, v_hat=score)
                continue
            if not plan["arms"]:
                raise ValueError("Reports accept sampled arms and calibration runs.")
            for row in rows:
                arm = row["arm"]
                value = (next(iter(plan["values"].values()))
                         if arm in ("bon", "vgb", "vgb_momentum", "vgb_short") else None)
                scale = value["train_states"] if value else 0
                identity = (plan["cohort"], plan["budget"], arm, row["search_cap"], scale)
                if identity in values and values[identity] != value:
                    raise ValueError(f"Conflicting value heads at {identity}")
                values[identity] = value
                row.pop("rm_call_log", None)
                row.pop("completion", None)
                groups[identity].append(row)
        protocols.append(dict(root=str(root), **plan))
    if not groups or timing is None:
        raise ValueError("Include at least one sampling run with its timing reference.")
    questions = {}
    for identity, rows in groups.items():
        if len({(r["id"], r["draw"]) for r in rows}) != len(rows):
            raise ValueError(f"Repeated draws for {identity}.")
        questions[identity] = ordered_questions(rows)
    # Evaluate the oracle and every comparator on the same nested 50-problem cohort.
    oracle_ids = set().union(*(set(by_id) for key, by_id in questions.items() if key[0] == "oracle50"))
    for key, by_id in list(questions.items()):
        if key[0] == "eval200" and oracle_ids:
            subset = {id_: draws for id_, draws in by_id.items() if id_ in oracle_ids}
            if set(subset) != oracle_ids:
                raise ValueError("Missing oracle-cohort problems in the main evaluation.")
            subset_key = ("oracle50", *key[1:])
            if subset_key in questions:
                raise ValueError(f"Duplicate oracle-cohort arm {subset_key}")
            questions[subset_key], values[subset_key] = subset, values[key]
    records, comparisons, gate = [], [], []
    by_arm = {}
    cohorts = {}
    for key, by_id in sorted(questions.items()):
        cohort, budget, arm, cap, scale = key
        if set(by_id) != cohorts.setdefault(cohort, set(by_id)):
            raise ValueError(f"Arms for {cohort} must use identical questions.")
        metrics = arm_metrics(by_id, scale or None, timing, caps, values[key], arm in BASELINES)
        by_arm[key] = metrics
        records.append(dict(cohort=cohort, denoiser_budget=budget, arm=arm, search_cap=cap,
                            value_train_states=scale or None, temperatures=BASELINES.get(arm), **metrics))
        if arm == "base":
            target = config["paper_base_accuracy"]
            gate.append(dict(cohort=cohort, denoiser_budget=budget, questions=len(by_id), shots=4,
                             accuracy=metrics["accuracy"], paper_accuracy=target,
                             paper_protocol=config["paper_base_protocol"],
                             within_3_points=abs(metrics["accuracy"] - target) <= 0.03 if target is not None else None))
            continue
        checks = [("base", (cohort, budget, "base", 0, 0))]
        if arm == "vgb_oracle":
            checks.extend((f"vgb_short_{other[4]}", other) for other in questions
                          if other[:4] == (cohort, budget, "vgb_short", cap))
        for label, comparator in checks:
            comparison = paired(by_id, questions.get(comparator, {}))
            if not comparison:
                continue
            if arm.startswith("tlc"):
                curve = comparison["paired_pass_delta"]
                comparison["crossover_k"] = (next((point["k"] for point in curve if point["delta"] > 0), None)
                                             if curve[0]["delta"] <= 0 else None)
            comparisons.append((key, comparator, dict(cohort=cohort, denoiser_budget=budget, arm=arm,
                                search_cap=cap, value_train_states=scale or None, versus=label, **comparison)))
    for key, comparator, comparison in comparisons:
        left = by_arm[key]["matched_total_compute"]
        right = by_arm[comparator]["matched_total_compute"]
        comparison["matched_total_compute_delta"] = [
            dict(total_compute_cap=a["total_compute_cap"], accuracy_delta=a["accuracy"] - b["accuracy"],
                 pass_within_budget_delta=a["pass_within_budget"] - b["pass_within_budget"],
                 pass_at_up_to_k_delta={k: a["pass_at_k"][k]["pass_at_up_to_k"] - b["pass_at_k"][k]["pass_at_up_to_k"]
                                        for k in KS})
            for a, b in zip(left, right)
        ]
    calibrated = defaultdict(list)
    for key, row in calibrations.items():
        calibrated[key[:4]].append(row)
    return dict(config=config, protocols=protocols, timing_reference=timing, compute_caps=caps, arms=records,
                sanity_gate=gate, paired=[comparison for _, _, comparison in comparisons],
                calibration=[dict(source=key[0], model_id=key[1], mc_steps=key[2], trajectory_nfe=key[3],
                                  mc_draws=rows[0]["mc_draws"], metrics=calibration(rows, ("v_mc",)),
                                  diagnostic_score_wall_seconds=sum(row["score_seconds"][key[0]] for row in rows),
                                  shared_diagnostic_feature_seconds=sum(row["feature_seconds"] for row in rows),
                                  mc_nfe=sum(row["mc_nfe"] for row in rows),
                                  trajectory_model_nfe=sum(row["trajectory_nfe"] for row in rows))
                             for key, rows in sorted(calibrated.items())])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("report_config.json"))
    parser.add_argument("--compute-caps", type=float, nargs="+")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    for key, value in dict(config["reference_accuracies"], paper_base_accuracy=config["paper_base_accuracy"]).items():
        if value is not None and not 0 <= value <= 1:
            parser.error(f"{key} must be a fraction within [0, 1].")
    caps = sorted(set(args.compute_caps or config["compute_caps"]))
    if not caps or any(not math.isfinite(cap) or cap <= 0 for cap in caps):
        parser.error("Compute caps must be positive and finite.")
    summary = report(args.runs, config, caps)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    atomic_text(args.out, json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(sanity_gate=summary["sanity_gate"], summary=str(args.out)), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
