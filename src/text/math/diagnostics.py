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
from .grading import equivalent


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
             "wall_seconds", "denoiser_seconds", "denoiser_seconds_per_nfe")
KS = tuple(range(1, 9))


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


def arm_metrics(questions, scale, timing, caps, value, include_entropy, n_amort):
    draws = list(questions.values())
    rows = [row for group in draws for row in group]
    if len({len(group) for group in draws}) != 1:
        raise ValueError("Every problem needs the same number of saved draws within an arm.")
    per_draw = {key: mean(row[key] for row in rows) for key in COST_KEYS}
    train = value["training_cost"] if value else None
    seconds_per_nfe = timing["seconds_per_nfe"]
    training_nfe = train["total_seconds"] / seconds_per_nfe if train else 0.0
    full_nfe = train["full_collection_seconds"] / seconds_per_nfe if train else 0.0
    max_k = len(draws[0])
    curve = [average_pass(draws, k) for k in range(1, max_k + 1)]
    costs_at_k = [dict(k=k, accuracy_or_pass_at_k=curve[k - 1],
                       **compute_point(k * per_draw["model_nfe"], k * per_draw["rm_nfe_equivalents"],
                                       training_nfe, n_amort))
                  for k in KS if k <= max_k]
    positions = Counter(pos for row in rows for event in row["remasks"] for pos in event["positions"])
    revealed = Counter(pos for row in rows for event in row["reveals"] for pos in event["positions"])
    spreads = [spread for row in rows for spread in row["value_spread"]]
    moves = sum(r["walk_nfe"] for r in rows)
    accepted = sum(r.get("walk_stats", {}).get("forward", 0) + r["backtracks"] for r in rows)
    checks = sum(r.get("walk_stats", {}).get("terminal_checks", 0) for r in rows)
    calls = sum(r["rm_calls"] for r in rows)
    result = dict(questions=len(questions), draws_per_question=len(draws[0]), accuracy=curve[0],
                  pass_at_k=curve, headroom_k=max_k, headroom_at_k=curve[-1] - curve[0],
                  mean_distinct_correct=mean(len({r["reasoning"] for r in group if r["reasoning"]}) for group in draws),
                  eos_rate=mean(r["ended"] for r in rows), per_draw_cost=per_draw,
                  mean_rm_seconds_per_call=sum(r["rm_call_wall_seconds"] for r in rows) / calls if calls else None,
                  mean_rm_extra_rows_per_call=sum(r["rm_extra_forward_rows"] for r in rows) / calls if calls else None,
                  training_cost_unamortised=train, training_nfe_equivalents_unamortised=training_nfe,
                  training_nfe_equivalents_amortised_per_question=training_nfe / n_amort,
                  full_collection_nfe_equivalents_unamortised=full_nfe,
                  full_collection_nfe_equivalents_amortised_per_question=full_nfe / n_amort,
                  fixed_k_cost_points=costs_at_k,
                  matched_total_compute=cost_frontier(questions, caps, training_nfe / n_amort),
                  matched_unamortised_compute=cost_frontier(questions, caps, training_nfe),
                  matched_inference_compute=cost_frontier(questions, caps, 0),
                  move_rate=accepted / moves if moves else None,
                  p_back=sum(r["backtracks"] for r in rows) / moves if moves else None,
                  mean_value_spread=mean(spreads) if spreads else None,
                  terminal_checks=checks,
                  terminal_accept_rate=(sum(r.get("walk_stats", {}).get("terminal_accepts", 0) for r in rows) / checks
                                        if checks else None),
                  backtracks=sum(r["backtracks"] for r in rows), remask_positions=dict(sorted(positions.items())),
                  reveal_positions=dict(sorted(revealed.items())),
                  right_then_wrong_flips=sum(r["right_then_wrong_flips"] for r in rows),
                  correct_to_different_box=sum(r["correct_to_different_box"] for r in rows))
    if scale is not None:
        result["matched_total_compute_full_collection"] = cost_frontier(questions, caps, full_nfe / n_amort)
    if include_entropy:
        by_position = []
        for pos in range(rows[0]["length"]):
            tokens = [[r["live_tokens"][pos] for r in group if len(r["live_tokens"]) > pos] for group in draws]
            entropies = [entropy(group) for group in tokens if len(group) >= 2]
            by_position.append(dict(position=pos, mean_bits=mean(entropies) if entropies else None,
                                    questions=len(entropies), live_draws=sum(map(len, tokens))))
        result["token_entropy"] = by_position
    return result


def compute_point(model_nfe, value_nfe, training_nfe, n_amort):
    return dict(model_nfe=model_nfe, value_nfe_equivalents=value_nfe,
                inference_nfe_equivalents=model_nfe + value_nfe,
                total_nfe_equivalents=total_cost(model_nfe, value_nfe, training_nfe, n_amort),
                unamortised_nfe_equivalents=total_cost(model_nfe, value_nfe, training_nfe, 1))


def majority_winner(draws):
    groups = []
    for row in draws:
        if not row["answer"]:
            continue
        for group in groups:
            if equivalent(group[0]["answer"], row["answer"]):
                group.append(row)
                break
        else:
            groups.append([row])
    return max(groups, key=len)[0] if groups else None


def selection_curve(questions, scores, timing, n_amort, value=None):
    """Score chronological prefixes, breaking vote and RM ties by earliest draw."""
    methods = []
    groups = list(questions.values())
    training_nfe = value["training_cost"]["total_seconds"] / timing["seconds_per_nfe"] if value else 0
    for k in KS[:len(groups[0])]:
        prefixes = [draws[:k] for draws in groups]
        model_nfe = mean(sum(row["model_nfe"] for row in prefix) for prefix in prefixes)
        if value is None:
            winners = [majority_winner(prefix) for prefix in prefixes]
            rm_nfe = 0
        else:
            scored = [[scores[row["id"], row["draw"]] for row in prefix] for prefix in prefixes]
            winners = [prefix[max(range(k), key=lambda i: score_rows[i]["score"])]
                       for prefix, score_rows in zip(prefixes, scored)]
            rm_nfe = mean(sum(row["rm_nfe_equivalents"] for row in prefix) for prefix in scored)
        methods.append(dict(k=k, accuracy=mean(bool(row and row["passed"]) for row in winners),
                            **compute_point(model_nfe, rm_nfe, training_nfe, n_amort)))
    return methods


def pilot_gate(rows, config):
    base = [row for row in rows if row["arm"] == "base" and row["denoiser_budget"] == 256]
    low = [row["passed"] for row in rows if row["arm"] == "base" and row["denoiser_budget"] == 32]
    accuracy = mean(row["passed"] for row in base) if base else None
    missing = mean(not row["stopped"] and r"\boxed" not in row["completion"] for row in rows)
    return dict(base_pass_at_1_256=accuracy, unstopped_no_box_fraction=missing,
                base_pass_at_1_32=mean(low) if low else None,
                paper_accuracy=config["paper_base_accuracy"], paper_protocol=config["paper_base_protocol"],
                passed=accuracy is not None and accuracy >= 0.10 and missing <= 0.20)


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
    for k in KS[:n]:
        delta = np.array([pass_at_k(n, sum(a for a, _ in group), k) - pass_at_k(n, sum(b for _, b in group), k)
                          for group in pairs])
        curve.append(dict(k=k, delta=float(delta.mean()),
                          ci95=np.quantile(delta[bootstrap].mean(axis=1), [0.025, 0.975]).tolist()))
    return dict(paired_pass_delta=curve, questions=len(ids), paired_draws_per_question=n,
                comparator_right_arm_wrong=sum(b and not a for group in pairs for a, b in group),
                comparator_wrong_arm_right=sum(a and not b for group in pairs for a, b in group))


def report(roots, config, caps):
    from .run import completed_shards, tokens_digest

    groups, values = defaultdict(list), {}
    calibrations, final_scores, score_heads = defaultdict(list), defaultdict(dict), {}
    compatibility, protocols, timing = None, [], None
    for root in roots:
        for plan, rows in completed_shards(root):
            key = tuple(plan[field] for field in ("asset_sha256", "code_sha256", "checkpoint", "seed",
                                                 "grader", "math_verify_version", "length"))
            if compatibility is not None and key != compatibility:
                raise ValueError("Report inputs use different assets, code, checkpoint, seed, grader or length.")
            compatibility = key
            if plan["timing"] is not None:
                if timing is not None and timing != plan["timing"]:
                    raise ValueError("Use the same pilot timing reference for every sampling arm.")
                timing = plan["timing"]
            if plan["mode"] == "calibrate":
                for row in rows:
                    for name, score in row["scores"].items():
                        source = plan["prm"] if name == "prm" else plan["values"][name]["weights_sha256"]
                        calibrations[name, source, plan["budget"]].append(dict(row, v_hat=score))
                continue
            if plan["mode"] == "score_final":
                value, = plan["values"].values()
                for row in rows:
                    identity = (plan["cohort"], row["denoiser_budget"], row["arm"], value["train_states"])
                    draw = (row["id"], row["draw"])
                    if (identity in score_heads and score_heads[identity] != value) or draw in final_scores[identity]:
                        raise ValueError(f"Conflicting or repeated final score for {identity} {draw}")
                    score_heads[identity] = value
                    final_scores[identity][draw] = row
                continue
            if not plan["arms"]:
                raise ValueError("Reports accept sampled arms, final scores and calibration runs.")
            for row in rows:
                arm = row["arm"]
                value = (next(iter(plan["values"].values()))
                         if arm in ("vgb", "vgb_momentum", "vgb_short") else None)
                scale = value["train_states"] if value else 0
                identity = (plan["cohort"], row["denoiser_budget"], arm, row["search_cap"], scale, plan["value_gamma"])
                if identity in values and values[identity] != value:
                    raise ValueError(f"Conflicting value heads at {identity}")
                values[identity] = value
                groups[identity].append(row)
        protocols.append(dict(root=str(root), **plan))
    if not groups or timing is None:
        raise ValueError("Include at least one sampling run with its timing reference.")
    questions = {}
    for identity, rows in groups.items():
        if len({(r["id"], r["draw"]) for r in rows}) != len(rows):
            raise ValueError(f"Repeated draws for {identity}.")
        questions[identity] = ordered_questions(rows)

    score_curves = defaultdict(dict)
    n_amort = config["N_AMORT"]
    for score_key, scores in final_scores.items():
        cohort, budget, arm, scale = score_key
        key = (cohort, budget, arm, 0, 0, 1.0)
        if key not in questions:
            raise ValueError(f"Missing B1 draws for final scores {score_key}.")
        rows = {(row["id"], row["draw"]): row for group in questions[key].values() for row in group}
        if set(scores) != set(rows):
            raise ValueError(f"Final scores do not cover the B1 draws for {score_key}.")
        for draw, row in rows.items():
            if (scores[draw]["state_sha256"] != tokens_digest(row["state"])
                    or scores[draw]["prompt_ids_sha256"] != row["prompt_ids_sha256"]):
                raise ValueError(f"Final score refers to a different input for {score_key} {draw}.")
        score_curves[key][scale] = selection_curve(questions[key], scores, timing, n_amort, score_heads[score_key])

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
            for (cohort, budget, arm, scale), scores in final_scores.items():
                if (cohort, budget, arm, 0, 0, 1.0) == key:
                    score_curves[subset_key][scale] = selection_curve(
                        subset, scores, timing, n_amort, score_heads[cohort, budget, arm, scale])

    records, comparisons = [], []
    by_arm, cohorts = {}, {}
    pilot_rows = [row for (cohort, *_), rows in groups.items() if cohort == "pilot10" for row in rows]
    gate = pilot_gate(pilot_rows, config) if pilot_rows else None
    for key, by_id in sorted(questions.items()):
        cohort, budget, arm, cap, scale, gamma = key
        if set(by_id) != cohorts.setdefault(cohort, set(by_id)):
            raise ValueError(f"Arms for {cohort} must use identical questions.")
        metrics = arm_metrics(by_id, scale or None, timing, caps, values[key], arm in BASELINES, n_amort)
        if arm in BASELINES:
            metrics["maj_at_k"] = selection_curve(by_id, None, timing, n_amort)
            metrics["rm_bon_at_k"] = score_curves.get(key, {})
        by_arm[key] = metrics
        records.append(dict(cohort=cohort, denoiser_budget=budget, arm=arm, search_cap=cap, value_gamma=gamma,
                            value_train_states=scale or None, temperatures=BASELINES.get(arm), **metrics))
        if arm == "base":
            continue
        checks = [("base", (cohort, budget, "base", 0, 0, 1.0))]
        if arm == "vgb":
            checks.append(("vgb_const", (cohort, budget, "vgb_const", cap, 0, gamma)))
        if arm == "vgb_oracle":
            checks.extend((f"vgb_short_{other[4]}", other) for other in questions
                          if other[:4] == (cohort, budget, "vgb_short", cap) and other[5] == gamma)
        for label, comparator in checks:
            comparison = paired(by_id, questions.get(comparator, {}))
            if not comparison:
                continue
            if arm.startswith("tlc"):
                curve = comparison["paired_pass_delta"]
                delta_one = curve[0]["delta"]
                for point in curve:
                    point["gap_ratio"] = point["delta"] / delta_one if delta_one else None
            comparisons.append((key, comparator, dict(cohort=cohort, denoiser_budget=budget, arm=arm,
                                search_cap=cap, value_train_states=scale or None, value_gamma=gamma,
                                versus=label, **comparison)))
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
    calibrated = []
    for (name, source, budget), rows in sorted(calibrations.items()):
        if len({(row["id"], row["draw"], row["mask_ratio"]) for row in rows}) != len(rows):
            raise ValueError(f"Repeated calibration states for {name}, {source}, budget {budget}")
        calibrated.append(dict(source=name, model_id=source, trajectory_nfe=budget, split="test",
                               mc_steps_by_ratio={ratio: round(budget * ratio) for ratio in RATIOS},
                               mc_draws=rows[0]["mc_draws"], metrics=calibration(rows, ("v_mc",)),
                               diagnostic_score_wall_seconds=sum(row["score_seconds"][name] for row in rows),
                               shared_diagnostic_feature_seconds=sum(row["feature_seconds"] for row in rows),
                               mc_nfe=sum(row["mc_nfe"] for row in rows),
                               trajectory_model_nfe=sum(row["trajectory_nfe"] for row in rows)))
    return dict(config=config, protocols=protocols, timing_reference=timing, compute_caps=caps, arms=records,
                sanity_gate=gate, paired=[comparison for _, _, comparison in comparisons], calibration=calibrated)


def plot_compute(arms, n_amort, path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(12, 5), layout="constrained")
    FigureCanvasAgg(figure)
    panels = figure.subplots(1, 2)
    guided = defaultdict(list)
    series = {}
    for arm in arms:
        if arm["cohort"] != "eval200":
            continue
        name, budget = arm["arm"], arm["denoiser_budget"]
        if name in BASELINES:
            if name == "base":
                point = arm["fixed_k_cost_points"][0]
                series[f"Base Pass@1 ({budget} NFE)"] = [dict(point, accuracy=arm["accuracy"])]
            series[f"{name} maj@k ({budget} NFE)"] = arm["maj_at_k"]
            for scale, points in arm["rm_bon_at_k"].items():
                series[f"{name} RM-BoN@k ({budget} NFE, {scale} states)"] = points
        elif name in ("vgb", "vgb_momentum", "vgb_const"):
            label = f"{name} Pass@1 ({budget} NFE)"
            if arm["value_train_states"]:
                label += f', {arm["value_train_states"]} states'
            if arm["value_gamma"] != 1:
                label += f', gamma={arm["value_gamma"]:g}'
            point = arm["fixed_k_cost_points"][0]
            guided[label].append(dict(point, accuracy=arm["accuracy"], cap=arm["search_cap"]))
    for panel, cost, title in zip(panels, ("total_nfe_equivalents", "unamortised_nfe_equivalents"),
                                  (f"Training amortised over {n_amort:,} questions", "Full training charged")):
        for label, points in series.items():
            panel.plot([point[cost] for point in points], [point["accuracy"] for point in points],
                       marker="o", label=label)
        for label, points in guided.items():
            panel.scatter([point[cost] for point in points], [point["accuracy"] for point in points],
                          marker="D", label=label)
        panel.set(title=title, xscale="log", xlabel="Total compute (denoiser NFE equivalents)", ylabel="Accuracy")
        panel.grid(alpha=0.25)
    if series or guided:
        panels[0].legend(fontsize=8)
        figure.savefig(path, dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("report_config.json"))
    parser.add_argument("--compute-caps", type=float, nargs="+")
    args = parser.parse_args()
    if args.out.resolve().name == "timing.json" or args.out.name == "timing.json":
        parser.error("The report cannot overwrite the frozen pilot timing.json.")
    config = json.loads(args.config.read_text())
    if type(config["N_AMORT"]) is not int or config["N_AMORT"] < 1:
        parser.error("N_AMORT must be a positive integer.")
    caps = sorted(set(args.compute_caps or config["compute_caps"]))
    if not caps or any(not math.isfinite(cap) or cap <= 0 for cap in caps):
        parser.error("Compute caps must be positive and finite.")
    summary = report(args.runs, config, caps)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    atomic_text(args.out, json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(sanity_gate=summary["sanity_gate"], summary=str(args.out)), allow_nan=False), flush=True)
    if summary["sanity_gate"] and not summary["sanity_gate"]["passed"]:
        raise SystemExit("Pilot sanity gate failed.")
    if any(arm["cohort"] == "eval200" for arm in summary["arms"]):
        plot = args.out.with_name("compute_efficiency.png")
        plot_compute(summary["arms"], config["N_AMORT"], plot)
        print(f"Compute efficiency plot: {plot}", flush=True)


if __name__ == "__main__":
    main()
