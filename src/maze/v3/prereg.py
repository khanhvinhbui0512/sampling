"""Apply the frozen Maze v3 r4 hypothesis tests to completed board units."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .artifacts import load_grid, prereg_hash, write_json
from .potentials import spearman
from .samplers import CONTROL_ARMS, CORRECTION_ARMS, SMC_ARMS
from .tuning import BOOTSTRAPS, BOOTSTRAP_SEED, PRIMARY_BUDGET, SESOI, board_bootstrap, mean_present


ALPHA = 0.05
EXACT_MARGIN = 0.02
COLLISION_BAND = (0.9, 1.1)
TEST_BUDGETS = (8, 32, 128)


def primary_points(rows):
    points = {}
    for key, row in rows.items():
        for point in row["curve"]:
            if point["cost_mode"] == "reveals" and point["verifier_weight"] == 0:
                points[(*key, point["budget_h"])] = point
    return points


class BoardEstimates:
    def __init__(self, manifest, rows):
        self.checkpoints = manifest["checkpoints"]
        self.draws = manifest["draws"]
        self.boards = sorted(manifest["boards"], key=lambda entry: (entry["side"], entry["board"]))
        self.sides = np.asarray([entry["side"] for entry in self.boards])
        self.points = primary_points(rows)
        self.errors = {(potential, board, checkpoint): row["error"]
                       for (potential, arm, board, checkpoint, draw), row in rows.items()
                       if arm == "plugin" and draw == self.draws[0]}
        for (potential, arm, board, checkpoint, draw), row in rows.items():
            baseline = rows[potential, "plugin", board, checkpoint, draw]
            if baseline["draw_seed"] != row["draw_seed"]:
                raise ValueError(f"Unpaired draw seed for {potential}, {arm}, {board}, {checkpoint}, {draw}")
        self.indices = {}
        resamples = board_bootstrap(self.sides)
        for side, indices in resamples.items():
            ids = np.flatnonzero(self.sides == side)
            self.indices[side] = indices - ids[0]
        self.pooled_indices = board_bootstrap(self.sides, pool=True)

    def board_ids(self, side):
        return [entry["board"] for entry in self.boards if side is None or entry["side"] == side]

    def distinct(self, potential, arm, budget, side=None, checkpoint=None):
        checkpoints = self.checkpoints if checkpoint is None else [checkpoint]
        return np.asarray([
            np.mean([self.points[potential, arm, board, ckpt, draw, budget]["distinct"]
                     for ckpt in checkpoints for draw in self.draws])
            for board in self.board_ids(side)
        ])

    def has_potential(self, potential, side):
        return all((potential, board, checkpoint) in self.errors
                   for board in self.board_ids(side) for checkpoint in self.checkpoints)

    def gain(self, arm, potentials, budget, side=None, checkpoint=None):
        baseline = self.distinct("exact", "plugin", budget, side, checkpoint)
        difference = sum(self.distinct(potential, arm, budget, side, checkpoint)
                         - self.distinct(potential, "plugin", budget, side, checkpoint)
                         for potential in potentials)
        return difference, len(potentials) * baseline

    def interval(self, arm, potentials, budget, side=None):
        if not potentials or not all(self.has_potential(potential, side) for potential in potentials):
            return dict(estimate=None, lower95=None, upper95=None, p=None)
        numerator, denominator = self.gain(arm, potentials, budget, side)
        return ratio_interval(numerator, denominator, self.pooled_indices if side is None else self.indices[side])


def ratio_interval(numerator, denominator, indices):
    total = denominator.sum()
    if not total:
        return dict(estimate=None, lower95=None, upper95=None, p=None)
    num, den = numerator[indices].sum(axis=1), denominator[indices].sum(axis=1)
    valid = den > 0
    if not valid.all():
        return dict(estimate=float(numerator.sum() / total), lower95=None, upper95=None, p=None,
                    undefined_resamples=int((~valid).sum()))
    change = num / den
    low, high = np.quantile(change, [ALPHA, 1 - ALPHA])
    return dict(estimate=float(numerator.sum() / total), lower95=float(low), upper95=float(high),
                p=float((change <= 0).mean()))


def holm(p_values):
    corrected, previous = {}, 0.0
    ordered = sorted(p_values, key=lambda name: (1 if p_values[name] is None else p_values[name], name))
    for i, name in enumerate(ordered):
        p = p_values[name]
        if p is None:
            corrected[name] = None
        else:
            previous = max(previous, min(1.0, (len(ordered) - i) * p))
            corrected[name] = previous
    return corrected


def collision_ratio(rows):
    expected = sum(row.get("collision_expected", 0) for row in rows)
    return sum(row.get("collision_pairs", 0) for row in rows) / expected if expected else None


def within_collision_band(value):
    return value is not None and COLLISION_BAND[0] <= value <= COLLISION_BAND[1]


def gate_g0(board, rows, fidelity, primary):
    plugin = [row for (potential, arm, *_), row in fidelity.items() if potential == "exact" and arm == "plugin"]
    matched = bool(plugin) and all(row["matched"] for row in plugin)
    collision = collision_ratio(plugin) if matched else None
    chi2 = sum(row.get("prefix_chi2", 0) for row in plugin)
    df = sum(row.get("prefix_chi2_df", 0) for row in plugin)
    prefix_p = float(torch.special.gammaincc(torch.tensor(df / 2, dtype=torch.float64),
                                            torch.tensor(chi2 / 2, dtype=torch.float64))) if matched and df else None
    exact = [row for (potential, *_), row in rows.items() if potential == "exact"]
    live = [row for row in exact if not row["error"]["dead_root"] or row["arm"] in CONTROL_ARMS]
    reached = mean_present([row["stop"] == "budget" for row in live])
    points = [point for (potential, arm, *_, budget), point in board.points.items()
              if potential == "exact" and arm == "plugin" and budget == PRIMARY_BUDGET]
    failures = sum(point["failed"] - point["budget_failures"] for point in points)
    attempts = failures + sum(point["valid"] for point in points)
    fail_share = failures / attempts if attempts else None
    equivalence = {arm: board.interval(arm, ["exact"], PRIMARY_BUDGET) for arm in (primary, "vgb_momentum")}
    checks = dict(
        plugin_failure=fail_share is not None and fail_share < 0.005,
        collision=within_collision_band(collision),
        prefix=prefix_p is not None and prefix_p > 0.01,
        equivalence=all(result["lower95"] is not None
                        and -EXACT_MARGIN < result["lower95"] <= result["upper95"] < EXACT_MARGIN
                        for result in equivalence.values()),
        live_reveal_budget=reached is not None and reached >= 0.99,
    )
    return dict(supported=all(checks.values()), checks=checks, non_budget_failure_share=fail_share,
                collision_ratio=collision, prefix_chi2=chi2, prefix_df=df, prefix_p=prefix_p,
                equivalence_ci90=equivalence, live_streams=len(live), budget_reached_share=reached)


def hypothesis_h1(board, arms):
    results = {str(side): {
        str(budget): {arm: board.interval(arm, ["exact"], budget, side) for arm in arms}
        for budget in TEST_BUDGETS
    } for side in (10, 15)}
    passed = {side: all(stats["upper95"] is not None and stats["upper95"] < EXACT_MARGIN
                        for arms_at_budget in budgets.values() for stats in arms_at_budget.values())
              for side, budgets in results.items()}
    return dict(supported=passed["10"], by_side=results, side_pass=passed)


def hypothesis_h2(board, primary, potentials):
    main = board.interval(primary, potentials, PRIMARY_BUDGET, 10)
    replication = board.interval(primary, potentials, PRIMARY_BUDGET, 15)
    signs = {}
    for checkpoint in board.checkpoints:
        if potentials and all(board.has_potential(potential, 10) for potential in potentials):
            num, den = board.gain(primary, potentials, PRIMARY_BUDGET, 10, checkpoint)
            signs[str(checkpoint)] = int(np.sign(num.sum())) if den.sum() else None
        else:
            signs[str(checkpoint)] = None
    primary_pass = main["lower95"] is not None and main["lower95"] > 0 and main["estimate"] >= SESOI
    replicate_pass = replication["lower95"] is not None and replication["lower95"] > 0
    sign_pass = len(signs) == 3 and all(sign == 1 for sign in signs.values())
    return dict(supported=primary_pass and replicate_pass and sign_pass, arm=primary, potentials=potentials,
                primary=main, replication=replication, checkpoint_signs=signs, primary_pass=primary_pass,
                replication_pass=replicate_pass, signs_pass=sign_pass)


def hypothesis_h2s(board, primary, potentials):
    results = {arm: board.interval(arm, potentials, PRIMARY_BUDGET, 10) for arm in CORRECTION_ARMS if arm != primary}
    adjusted = holm({arm: result["p"] for arm, result in results.items()})
    return {arm: dict(**result, p_holm=adjusted[arm],
                      supported=adjusted[arm] is not None and adjusted[arm] < ALPHA)
            for arm, result in results.items()}


def hypothesis_h3(board, specs):
    lookahead = sorted((spec for spec in specs if spec["name"].startswith("lookahead-")),
                       key=lambda spec: -spec["depth"])
    noisy = sorted((spec for spec in specs if spec["name"].startswith("noisy-") and spec["q"] == 0),
                   key=lambda spec: spec["sigma"])
    output = {}
    for side in (10, 15):
        result = output[str(side)] = {}
        for family, sequence in (("lookahead", lookahead), ("noisy-q0", noisy)):
            potentials = ["exact", *(spec["name"] for spec in sequence if board.has_potential(spec["name"], side))]
            result[family] = {}
            for arm in CORRECTION_ARMS:
                delta = np.vstack([board.gain(arm, [name], PRIMARY_BUDGET, side)[0] for name in potentials]).T
                exact = board.distinct("exact", "plugin", PRIMARY_BUDGET, side)
                # The same positive exact denominator is used for every potential on a board.
                rhos = np.asarray([spearman(range(len(potentials)), values) if n else None
                                   for values, n in zip(delta, exact)], dtype=float)
                sampled = rhos[board.indices[side]]
                n = np.isfinite(sampled).sum(axis=1)
                means = np.divide(np.nansum(sampled, axis=1), n, out=np.full(len(n), np.nan), where=n > 0)
                valid = np.isfinite(means)
                bounds = np.quantile(means[valid], [ALPHA, 1 - ALPHA]).tolist() if valid.any() else [None, None]
                passed = bounds[0] is not None and bounds[0] > 0
                pooled_delta = delta.sum(axis=0)
                peak = int(pooled_delta.argmax()) if not passed or (np.diff(pooled_delta) < 0).any() else None
                result[family][arm] = dict(supported=passed, estimate=mean_present(rhos[np.isfinite(rhos)]),
                                           lower95=bounds[0], upper95=bounds[1], defined_boards=int(np.isfinite(rhos).sum()),
                                           potentials=potentials, peak=potentials[peak] if peak is not None else None,
                                           peak_delta_rel=float(delta[:, peak].sum() / exact.sum())
                                           if peak is not None and exact.sum() else None)
    return output


def collision_by_board(fidelity, boards, potentials, arms):
    groups = defaultdict(list)
    for (potential, arm, board, _, _), row in fidelity.items():
        if potential in potentials and arm in arms:
            groups[arm, board].append(row)
    counts, complete = {}, {}
    for arm in arms:
        cells = [groups[arm, board] for board in boards]
        complete[arm] = bool(potentials) and all(cell and all(row["matched"] for row in cell) for cell in cells)
        counts[arm] = np.asarray([[sum(row.get("collision_pairs", 0) for row in cell),
                                   sum(row.get("collision_expected", 0) for row in cell)] for cell in cells])
    return counts, complete


def collision_error(counts):
    observed, expected = counts.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.abs(np.log(observed / expected))


def hypothesis_fidelity(board, fidelity, potentials, outputs, primary):
    arms = ("plugin", *SMC_ARMS)
    exact = {arm: [row for (potential, name, *_), row in fidelity.items() if potential == "exact" and name == arm]
             for arm in arms}
    exact_ratios = {arm: collision_ratio(rows) if rows and all(row["matched"] for row in rows) else None
                    for arm, rows in exact.items()}
    results = {}
    for side in (10, 15):
        ids = board.board_ids(side)
        counts, complete = collision_by_board(fidelity, ids, potentials, arms)
        comparisons = {}
        pairs = list(zip(arms, arms[1:]))
        if primary != arms[1]:
            pairs.append(("plugin", primary))
        for previous, current in pairs:
            p, ratios, improves = None, {}, False
            if complete[previous] and complete[current]:
                observed = [collision_error(counts[arm].sum(axis=0, keepdims=True))[0]
                            for arm in (previous, current)]
                improves = bool(observed[1] < observed[0])
                sampled = [collision_error(counts[arm][board.indices[side]].sum(axis=1))
                           for arm in (previous, current)]
                p = float((sampled[1] >= sampled[0]).mean())
                for arm in (previous, current):
                    obs, exp = counts[arm].sum(axis=0)
                    ratios[arm] = float(obs / exp) if exp else None
            comparisons[f"{current}_vs_{previous}"] = dict(
                p=p, supported=p is not None and p < ALPHA and improves, collision_ratios=ratios)
        results[str(side)] = dict(comparisons=comparisons, complete=complete,
                                  supported=all(row["supported"] for row in comparisons.values()))
    throughput = {}
    for arm in (*arms, "vgb", "vgb_momentum", "cars_terminal"):
        selected = [row for (_, name, *_), row in fidelity.items() if name == arm and not row["reused_control"]]
        throughput[arm] = dict(streams=len(selected), matched=sum(row["matched"] for row in selected),
                               reveals_per_output=mean_present([row.get("reveals_per_output") for row in selected]),
                               batch_mean_collision_ratio=mean_present([row.get("batch_means", {}).get("collision_ratio")
                                                                         for row in selected]))
    exact_pass = all(map(within_collision_band, exact_ratios.values()))
    return dict(supported=exact_pass and results["10"]["supported"], exact_pass=exact_pass,
                exact_collision_ratios=exact_ratios, outputs_per_stream=outputs,
                potentials=potentials, by_side=results, throughput=throughput)


def descriptive(board, rows, specs, arms):
    h4 = {}
    for side in (10, 15):
        baseline = board.distinct("exact", "plugin", PRIMARY_BUDGET, side)
        h4[str(side)] = {}
        for arm in arms:
            change = board.distinct("const", arm, PRIMARY_BUDGET, side) - baseline
            result = ratio_interval(change, baseline, board.indices[side])
            h4[str(side)][arm] = dict(**result, below_margin=result["upper95"] is not None
                                      and result["upper95"] < EXACT_MARGIN)
    noisy = {spec["name"] for spec in specs if spec["q"] > 0}
    groups = defaultdict(list)
    excursions = defaultdict(list)
    for (potential, arm, ckpt_board, checkpoint, draw, budget), point in board.points.items():
        if budget != PRIMARY_BUDGET:
            continue
        row = rows[potential, arm, ckpt_board, checkpoint, draw]
        if potential in noisy:
            groups[row["side"], potential, arm].append((row, point))
        if arm.startswith("vgb"):
            excursions[row["side"], potential, arm].append(point)
    h5 = []
    for (side, potential, arm), group in sorted(groups.items()):
        live = [(row, point) for row, point in group if not row["error"]["dead_root"]]
        refs = {ref: mean_present([board.points[potential, ref, row["board"], row["checkpoint"], row["draw"],
                                                PRIMARY_BUDGET]["distinct"] for row, _ in live])
                for ref in CONTROL_ARMS}
        h5.append(dict(side=side, potential=potential, arm=arm, live_streams=len(live),
                       dead_root_share=1 - len(live) / len(group),
                       distinct=mean_present([point["distinct"] for _, point in live]),
                       support_ceiling=mean_present([row["support_ceiling"] for row, _ in live]),
                       ceiling_fraction=mean_present([point["distinct"] / row["support_ceiling"]
                                                      for row, point in live if row["support_ceiling"]]),
                       unguided_references=refs))
    e1 = []
    for (side, potential, arm), points in sorted(excursions.items()):
        totals = {key: sum(point[key] for point in points) for key in
                  ("reveals", "distinct", "leaf_reentries", "valid", "excursions", "excursion_depth")}
        e1.append(dict(side=side, potential=potential, arm=arm,
                       reveals_per_new_distinct_leaf=totals["reveals"] / totals["distinct"] if totals["distinct"] else None,
                       leaf_reentry_rate=totals["leaf_reentries"] / totals["excursions"] if totals["excursions"] else None,
                       mean_excursion_depth=totals["excursion_depth"] / totals["excursions"] if totals["excursions"] else None,
                       excursions=totals["excursions"]))
    return h4, h5, e1


def isotonic_crossing(x, y, threshold):
    order = np.argsort(x, kind="stable")
    xs, first, counts = np.unique(x[order], return_index=True, return_counts=True)
    starts, ends, totals, weights = [], [], [], []
    for i, (total, count) in enumerate(zip(np.add.reduceat(y[order], first), counts)):
        starts.append(i)
        ends.append(i)
        totals.append(total)
        weights.append(count)
        while len(totals) > 1 and totals[-2] / weights[-2] > totals[-1] / weights[-1]:
            end = ends.pop()
            ends[-1] = end
            total = totals.pop()
            totals[-1] += total
            weight = weights.pop()
            weights[-1] += weight
            starts.pop()
    fit = np.repeat(np.asarray(totals) / weights, np.asarray(ends) - starts + 1)
    candidates = np.flatnonzero(fit >= threshold)
    if not len(candidates):
        return None
    right = candidates[0]
    if right == 0:
        return float(xs[0])
    left = right - 1
    return float(xs[left] + (xs[right] - xs[left]) * (threshold - fit[left]) / (fit[right] - fit[left]))


def error_threshold(board, primary, specs, learned_accepted):
    side = 10
    names = [spec["name"] for spec in specs if not spec["q"] and (learned_accepted or not spec["samples"])
             and board.has_potential(spec["name"], side)]
    errors = np.array([[np.mean([board.errors[name, key, checkpoint]["e"] for checkpoint in board.checkpoints])
                        for name in names] for key in board.board_ids(side)])
    delta = np.array([board.gain(primary, [name], PRIMARY_BUDGET, side)[0] for name in names]).T
    base = board.distinct("exact", "plugin", PRIMARY_BUDGET, side)
    indices = board.indices[side]
    estimate = isotonic_crossing(errors.mean(axis=0), delta.sum(axis=0) / base.sum(), SESOI) if base.sum() else None
    x, n, d = errors[indices].mean(axis=1), delta[indices].sum(axis=1), base[indices].sum(axis=1)
    crossings = [isotonic_crossing(a, b / c, SESOI) if c else None for a, b, c in zip(x, n, d)]
    ordered = sorted(value if value is not None else float("inf") for value in crossings)
    low, high = [ordered[int(np.ceil(p * len(ordered))) - 1] for p in (0.025, 0.975)]
    return dict(estimate=estimate, ci95_low=low if np.isfinite(low) else None,
                ci95_high=high if np.isfinite(high) else None,
                crossing_share=sum(value is not None for value in crossings) / len(crossings),
                potentials=names)


def preregistered_results(manifest, rows, fidelity):
    tuning = manifest["tuning"]
    if tuning["prereg_sha256"] != prereg_hash():
        raise ValueError("prereg.py differs from the frozen tuning hash")
    board = BoardEstimates(manifest, rows)
    primary, potentials, arms = tuning["smc_primary"], tuning["M"], tuple(manifest["arms"])
    g0 = gate_g0(board, rows, fidelity, primary)
    h1 = hypothesis_h1(board, arms)
    h2 = hypothesis_h2(board, primary, potentials)
    h2s = hypothesis_h2s(board, primary, potentials)
    h3 = hypothesis_h3(board, manifest["potentials"])
    hf = hypothesis_fidelity(board, fidelity, tuning["fidelity_potentials"], manifest["fidelity_outputs"], primary)
    h4, h5, e1 = descriptive(board, rows, manifest["potentials"], arms)
    learned = tuning["learned_gate"]
    pilot = manifest["mode"] == "pilot"
    if pilot:
        reading = "pilot_dry_run"
    elif not g0["supported"]:
        reading = "validity_gate_failed"
    elif not h1["supported"]:
        reading = "exact_guide_upper_bound_failed"
    elif h2["supported"]:
        reading = "coverage_and_fidelity" if hf["supported"] else "coverage_only"
    elif h2["primary_pass"] and h2["signs_pass"] and not h2["replication_pass"]:
        reading = "side_10_only"
    else:
        reading = "fidelity_only" if hf["supported"] else "neither_supported"
    return {
        "protocol": manifest["protocol"], "prereg_sha256": tuning["prereg_sha256"], "dry_run": pilot,
        "bootstrap": dict(resamples=BOOTSTRAPS, seed=BOOTSTRAP_SEED), "primary_budget_h": PRIMARY_BUDGET,
        "claims_allowed": not pilot and g0["supported"] and h1["supported"],
        "decision": reading, "learned_claims_allowed": learned["supported"] and not pilot
        and g0["supported"] and h1["supported"],
        "G0": g0, "H1": h1, "H2": h2, "H2s": h2s, "H3": h3, "H-F": hf, "L": learned,
        "H4": h4, "H5": h5, "E1": e1,
        "e_star": error_threshold(board, primary, manifest["potentials"], learned["supported"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Directory with completed evaluation and fidelity units")
    parser.add_argument("--output-dir", type=Path, help="Defaults to the input directory")
    args = parser.parse_args()
    manifest, rows = load_grid([args.input])
    _, fidelity = load_grid([args.input], fidelity=True)
    output = args.output_dir or args.input
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "prereg-results.json", preregistered_results(manifest, rows, fidelity))


if __name__ == "__main__":
    main()
