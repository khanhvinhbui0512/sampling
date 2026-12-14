"""Set the experiment's configurations and hypothesis families using tuning boards only."""

from collections import defaultdict
from statistics import NormalDist

import numpy as np

from .artifacts import prereg_hash
from .samplers import SMC_ARMS


SESOI = 0.05
ERROR_FLOOR = 0.05
BOOTSTRAPS = 10_000
BOOTSTRAP_SEED = 722
PRIMARY_BUDGET = 128


def tuning_configs(manifest):
    configs = {arm: (arm, dict(particles=int(arm[3:]))) for arm in SMC_ARMS}
    configs.update({f"vgb-k{k}": ("vgb", dict(chains=k)) for k in (1, 4)})
    configs.update({f"vgb_momentum-chi{chi:g}-k{k}": ("vgb_momentum", dict(chi=chi, chains=k))
                    for chi in (0.5, 1.0) for k in (1, 4)})
    learned = sorted(spec["samples"] for spec in manifest["potentials"] if spec["samples"])
    sweep = ("exact", "lookahead-2", "noisy-s1-q0", "noisy-s1-q0.05", f"learned-{learned[1]}", "const")
    return configs, sweep


def mean_present(values):
    present = [value for value in values if value is not None]
    return float(np.mean(present)) if present else None


def board_bootstrap(sides, *, pool=False, replicates=BOOTSTRAPS, seed=BOOTSTRAP_SEED):
    """Sample board indices with replacement, preserving the size strata when pooled."""
    sides = np.asarray(sides)
    rng = np.random.default_rng(seed)
    indices = {}
    for side in sorted(set(sides.tolist())):
        ids = np.flatnonzero(sides == side)
        indices[side] = ids[rng.integers(len(ids), size=(replicates, len(ids)))]
    if pool:
        return np.concatenate(tuple(indices.values()), axis=1)
    return indices


def learned_gate(summary, intervals, specs):
    low, high = "lookahead-4", "const"
    learned = [spec["name"] for spec in specs if spec["samples"]]
    between = [name for name in learned
               if summary[low]["e"] < summary[name]["e"] < summary[high]["e"]
               and intervals[low][1] < intervals[name][0] and intervals[name][1] < intervals[high][0]]
    separated = [(left, right) for left in between for right in between
                 if left != right and intervals[left][1] < intervals[right][0]]
    return dict(supported=bool(separated), between=between, separated_pairs=separated,
                intervals={name: intervals[name] for name in (low, *learned, high)})


def freeze_tuning(manifest, configs, sweep, units, value_split):
    by_board = defaultdict(list)
    for unit in units:
        by_board[unit["board"]].append(unit)
    boards = [by_board[name] for name in sorted(by_board)]
    sides = [group[0]["side"] for group in boards]
    indices = board_bootstrap(sides, pool=True)
    pilot = manifest["mode"] == "pilot"
    specs = [spec for spec in manifest["potentials"] if not (pilot and spec["name"] == "lookahead-8")]
    metrics = ("e", "w", "d", "m", "epsilon", "epsilon_mis", "sibling_auc")
    summary, intervals = {}, {}
    for spec in specs:
        name = spec["name"]
        means = {metric: [mean_present([unit["diagnostics"][name][metric] for unit in group])
                          for group in boards] for metric in metrics}
        summary[name] = {metric: mean_present(values) for metric, values in means.items()}
        summary[name]["dead_root_share"] = float(np.mean([unit["diagnostics"][name]["dead_root"] for unit in units]))
        intervals[name] = np.quantile(np.asarray(means["e"])[indices].mean(axis=1), [0.025, 0.975]).tolist()
    gate = learned_gate(summary, intervals, specs)
    def eligible(spec):
        return gate["supported"] or not spec["samples"]

    selected = [spec["name"] for spec in specs if spec["q"] == 0 and spec["beta"] == 1 and eligible(spec)
                and summary[spec["name"]]["w"] <= 0.8 and summary[spec["name"]]["e"] >= ERROR_FLOOR]
    # Fix the fidelity set from tuning d, including positive-q cells with a defined conditional law.
    fidelity = [spec["name"] for spec in specs if eligible(spec) and summary[spec["name"]]["d"] is not None
                and summary[spec["name"]]["d"] >= 0.1]

    def distinct(config, potential):
        return np.asarray([np.mean([unit["distinct"][potential][config] for unit in group]) for group in boards])

    denominator = distinct("plugin", "exact")
    scores = {name: float(sum((distinct(name, potential) - distinct("plugin", potential)).sum()
                              for potential in sweep) / (len(sweep) * denominator.sum())) for name in configs}
    winners = {arm: max((name for name, (kind, _) in configs.items()
                         if kind == arm or arm == "smc" and kind in SMC_ARMS), key=scores.__getitem__)
               for arm in ("smc", "vgb", "vgb_momentum")}
    chosen = {arm: configs[arm][1] for arm in SMC_ARMS}
    chosen.update({arm: configs[name][1] for arm, name in winners.items()})
    primary = winners["smc"]
    mde = None
    if selected:
        side10 = np.asarray(sides) == 10
        numerator = np.mean([distinct(primary, name) - distinct("plugin", name) for name in selected], axis=0)[side10]
        base = denominator[side10]
        effect = numerator.sum() / base.sum()
        influence = (numerator - effect * base) / base.mean()
        normal = NormalDist()
        mde = float((normal.inv_cdf(0.95) + normal.inv_cdf(0.80)) * influence.std(ddof=1) / np.sqrt(64))
    board_count = 128 if mde is not None and mde > SESOI else 64
    return dict(protocol=manifest["protocol"], preparation_key=manifest["preparation_key"],
                prereg_sha256=prereg_hash(), sesoi=SESOI, board_count=1 if pilot else board_count,
                mde_at_64=mde, mde_power=0.8, M=selected, learned_gate=gate, fidelity_potentials=fidelity,
                sweep_potentials=sweep, sweep_delta_rel=scores, chosen_configs=chosen, smc_primary=primary,
                base_success_rate={str(seed): float(np.mean([unit["base_success_rate"] for unit in units
                                                            if unit["checkpoint"] == seed]))
                                   for seed in manifest["checkpoints"]},
                base_success_rate_by_side={str(seed): {
                    str(side): float(np.mean([unit["base_success_rate"] for unit in units
                                              if unit["checkpoint"] == seed and unit["side"] == side]))
                    for side in sorted(set(sides))
                } for seed in manifest["checkpoints"]},
                diagnostics=summary, diagnostics_e_ci95=intervals, value_split=value_split)
