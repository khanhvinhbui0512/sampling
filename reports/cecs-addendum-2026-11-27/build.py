"""Build the weekly addendum from completed CECS jobs in JSONL output order."""

import argparse
from bisect import bisect_right
from collections import Counter
import csv
from dataclasses import dataclass
from functools import lru_cache
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, StrMethodFormatter
except (ImportError, OSError):
    plt = None
import numpy as np
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


REPORT = Path(__file__).resolve().parent
OUTPUTS = 6_695
BUDGETS = (214_000, 1_000_000)
METHODS = ("Base", "BoN", "VGR", "VGB", "VGB-Momentum", "ReMDM",
           "Two-Temperatures", "Temperature", "VGR-SWR", "BoN-MMR", "SMC-one", "SMC-all")
N16_METHODS = ("ReMDM", "Two-Temperatures")
PENDING = r"\textit{pending}"


@lru_cache(maxsize=65_536)
def chemistry(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit cannot parse valid canonical SMILES {smiles!r}")
    return mol.GetNumHeavyAtoms(), MurckoScaffold.MurckoScaffoldSmiles(mol=mol)


def count(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or int(value) != value or value < 0:
        raise ValueError(f"expected a nonnegative integer evaluation count, found {value!r}")
    return int(value)


@dataclass
class Run:
    method: str
    section: str
    source: Path
    cumulative_nfe: list
    cumulative_u95: list
    pass_sizes: Counter
    valid: int
    mean_qed: float | None
    mean_size: float | None
    u95_le9: int
    scaffolds: int
    verifier_nfe: int | None
    verifier_logged: int

    @property
    def outputs(self):
        return len(self.cumulative_nfe) - 1

    @property
    def nfe(self):
        return self.cumulative_nfe[-1]

    @property
    def u95(self):
        return self.cumulative_u95[-1]

    @property
    def passes(self):
        return sum(self.pass_sizes.values())

    @property
    def duplicate_rate(self):
        return 1 - self.u95 / self.passes if self.passes else None

    def budget_u95(self, budget):
        if budget > self.nfe:
            return None
        # Include all zero-cost rows sharing the last affordable cumulative cost.
        end = bisect_right(self.cumulative_nfe, budget) - 1
        return self.cumulative_u95[end]

    def record(self, repo):
        source = self.source.relative_to(repo) if self.source.is_relative_to(repo) else self.source
        return dict(section=self.section, method=self.method, source=str(source), seed=0,
                    outputs=self.outputs, valid=self.valid, pass95_count=self.passes, u95=self.u95,
                    duplicate_rate=self.duplicate_rate,
                    pass95_pct=100 * self.passes / self.outputs, valid_pct=100 * self.valid / self.outputs,
                    mean_qed_valid=self.mean_qed, model_nfe=self.nfe, model_nfe_per_output=self.nfe / self.outputs,
                    verifier_logged_outputs=self.verifier_logged, verifier_nfe=self.verifier_nfe,
                    verifier_nfe_per_output=None if self.verifier_nfe is None else self.verifier_nfe / self.outputs,
                    mean_heavy_atoms_valid=self.mean_size, u95_le9=self.u95_le9, scaffolds=self.scaffolds,
                    **{f"u95_at_{b}": self.budget_u95(b) for b in BUDGETS})


def read_run(path, method, section):
    cost, coverage = [0], [0]
    distinct, scaffolds = set(), set()
    pass_sizes = Counter()
    valid = le9 = sum_sizes = verifier = logged = 0
    sum_qed = 0.0
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                slot = row.get("example", {}).get("id")
                if slot is not None and slot != f"qm9-val-{len(coverage) - 1}":
                    raise ValueError(f"unexpected validation slot {slot!r} in ordered prefix")
                stats = row["stats"]
                cost.append(cost[-1] + count(stats["nfe"]))
                if stats.get("verifier_nfe") is not None:
                    verifier += count(stats["verifier_nfe"])
                    logged += 1
                if type(row["valid"]) is not bool or type(row["pass95"]) is not bool:
                    raise ValueError("valid and pass95 must be booleans")
                if row["pass95"] and not row["valid"]:
                    raise ValueError("a passing output was marked invalid")
                if row["valid"]:
                    smiles = row["canonical_smiles"]
                    if not isinstance(smiles, str) or not smiles:
                        raise ValueError("missing valid canonical SMILES")
                    size, scaffold = chemistry(smiles)
                    qed = float(row["qed"])
                    if not math.isfinite(qed):
                        raise ValueError("nonfinite valid QED")
                    valid += 1
                    sum_qed += qed
                    sum_sizes += size
                    if row["pass95"]:
                        pass_sizes[size] += 1
                        if smiles not in distinct:
                            distinct.add(smiles)
                            le9 += size <= 9
                            if scaffold:
                                scaffolds.add(scaffold)
                coverage.append(len(distinct))
            except (ValueError, TypeError, KeyError, OverflowError) as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
    n = len(cost) - 1
    if n != OUTPUTS:
        raise ValueError(f"{path}: expected {OUTPUTS:,} outputs, found {n:,}")
    return Run(method, section, path, cost, coverage, pass_sizes, valid,
               sum_qed / valid if valid else None, sum_sizes / valid if valid else None,
               le9, len(scaffolds), verifier if logged == n else None, logged)


def number(value, places=0):
    return "--" if value is None else f"{value:,.{places}f}"


def percent(value, places=2):
    return "--" if value is None else number(100 * value, places)


def tex(value):
    escapes = {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "_": r"\_",
               "%": r"\%", "#": r"\#", "&": r"\&", "$": r"\$", "^": r"\^{}", "~": r"\~{}"}
    return "".join(escapes.get(c, c) for c in str(value))


def pending(label):
    print(f"{label}: pending")
    return PENDING


def available_run(path, method, section):
    if path.is_file():
        return read_run(path, method, section)
    pending(path)
    return None


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def json_lines(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def tex_row(cells):
    return " & ".join(cells) + r" \\"


def small_table(columns, headers, rows):
    return "\n".join([r"\begin{center}\small\begin{tabular}{@{}" + columns + r"@{}}\toprule",
                      tex_row(headers), r"\midrule", *rows, r"\bottomrule\end{tabular}\end{center}"])


def table_rows(runs, missing):
    rows = []
    for r in sorted(runs, key=lambda run: -run.u95):
        verifier = None if r.verifier_nfe is None else r.verifier_nfe / r.outputs
        rows.append(tex_row([r.method, number(r.u95), number(100 * r.passes / r.outputs, 2),
                             number(100 * r.valid / r.outputs, 2), number(r.mean_qed, 3),
                             number(r.nfe / r.outputs, 1), number(verifier, 1), number(r.u95_le9),
                             number(r.scaffolds), percent(r.duplicate_rate),
                             *(number(r.budget_u95(b)) for b in BUDGETS)]))
    rows.extend(tex_row([method, r"\multicolumn{11}{l}{" + PENDING + "}"]) for method in missing)
    return "\n".join([*rows, r"\bottomrule"])


def qm9_results(main):
    if not main:
        return PENDING
    best = max(r.u95 for r in main)
    leaders = " and ".join(r.method for r in main if r.u95 == best)
    sentences = [f"Among completed runs, {leaders} led with {best:,} distinct passes."]
    for budget in BUDGETS:
        scores = {r.method: r.budget_u95(budget) for r in main if r.nfe >= budget}
        if scores:
            best = max(scores.values())
            leaders = " and ".join(name for name in scores if scores[name] == best)
            sentences.append(f"At {budget:,} model NFE, {leaders} led with {best:,}.")
    return " ".join(sentences)


def tree_v1_results(full, forward, momentum):
    if full is None or forward is None:
        return pending("Tree v1 size comparison")
    result = (f"In job~\\treejob, the repair arm found {full.u95:,} distinct passes and "
              f"the forward-only arm found {forward.u95:,}, using {full.nfe:,} and "
              f"{forward.nfe:,} model NFE, respectively. Valid molecules averaged "
              f"{number(full.mean_size, 1)} and {number(forward.mean_size, 1)} heavy atoms. "
              f"Restricting coverage to at most nine heavy atoms leaves {full.u95_le9:,} "
              f"and {forward.u95_le9:,} distinct passes, respectively.")
    if momentum:
        result += (f" VGB-Momentum retained {momentum.u95_le9:,} of {momentum.u95:,} "
                   "under the same restriction.")
    return result


# Round 3 counts discoveries in a ledger (possibly several per slot).
PILOTS = (
    ("tree_backtrack/1631", ("full", "no_cache", "no_exclusion", "no_backtracking")),
    ("tree_backtrack/1675", ("terminal", "no_backtracking", "momentum")),
    ("tree_round3/1679", ("tree_b32", "tree_b128", "tree_b256", "momentum")),
    ("tree_round4/1681", ("full", "no_novelty", "no_exclusion", "momentum")),
)
ARM_LABELS = {"full": "Full", "no_backtracking": "Forward only", "terminal": "Terminal repair",
              "tree_b32": "$B=32$", "tree_b128": "$B=128$", "tree_b256": "$B=256$",
              "momentum": "VGB-Momentum", "no_novelty": "No novelty", "no_cache": "No cache",
              "no_exclusion": "No exclusion"}
ROUND4_ARMS = ("full", "no_novelty", "no_exclusion")


def verdict(directory):
    path = directory / "decision.txt"
    if path.is_file():
        return next((tex(line.strip()) for line in path.read_text(encoding="utf-8").splitlines()
                     if line.strip()), None)
    return None


def tree_pilots(root):
    rows, decisions = [], []
    for n, (folder, arms) in enumerate(PILOTS, 1):
        directory = root / folder
        path = directory / "comparison.csv"
        by_arm = {r["arm"]: r for r in csv_rows(path)} if path.is_file() else {}
        label = f"{n} ({directory.name})"
        if n > 1:
            rows.append(r"\addlinespace")
        if not by_arm:
            rows.append(tex_row([label, r"\multicolumn{4}{l}{" + pending(path) + "}"]))
        else:
            for i, arm in enumerate(arms):
                cells = [label if i == 0 else "", ARM_LABELS[arm]]
                r = by_arm.get(arm)
                if r is None:
                    rows.append(tex_row([*cells, r"\multicolumn{3}{l}{" + pending(f"{path} {arm}") + "}"]))
                    continue
                if int(r["seed"]) != 1:
                    raise ValueError(f"{path}: expected seed 1 for {arm}")
                u95 = r["unique_valid_pass95"] if n == 1 else r["u95"]
                model = r["total_model_nfe"] if n <= 2 else r["model_nfe"]
                le9 = "--" if n == 1 else number(int(r["u95_le9"]))
                rows.append(tex_row([*cells, number(int(u95)), le9, number(int(model))]))
        decision = verdict(directory)
        if n == 1 and not decision:
            # The original writer produced only comparison.csv, including these matched counts.
            if "full" in by_arm and "no_backtracking" in by_arm:
                repair, forward = by_arm["full"], by_arm["no_backtracking"]
                ceiling = number(float(repair["common_adjusted_budget"]), 4).rstrip("0").rstrip(".")
                decision = (f"At the common adjusted budget of {ceiling}, "
                            f"repair found {repair['u95_at_adjusted_budget']} distinct passes "
                            f"and forward-only search found {forward['u95_at_adjusted_budget']}.")
            else:
                decision = PENDING
        decisions.append(r"\par\noindent " + f"Round {n}. " + (decision or pending(directory / "decision.txt")))
    return "\n".join([small_table("llrrr", ["Round (job)", "Pilot arm", r"\U", r"\Unine", "Model NFE"], rows),
                      *decisions])


def round4_prefixes(path, selected):
    if not path.is_file():
        return pending(path), None
    endpoints = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for r in csv.DictReader(handle):
            if r["arm"] == selected:
                for flag in ("common_endpoint", "momentum_endpoint"):
                    if r[flag] == "True":
                        endpoints[r["axis"], flag] = r
    rows, passed = [], True
    for axis in ("model", "adjusted"):
        for flag, label in (("common_endpoint", "Common"), ("momentum_endpoint", "Momentum full")):
            r = endpoints.get((axis, flag))
            if r is None:
                return pending(f"{path} {selected} {axis} {flag}"), None
            candidate, momentum, margin = (int(r[k]) for k in ("candidate_u95_le9", "momentum_u95_le9", "margin"))
            if margin != candidate - momentum:
                raise ValueError(f"{path}: inconsistent {axis} margin for {selected}")
            if margin < 0 or (flag == "momentum_endpoint" and margin == 0):
                passed = False
            ceiling = number(float(r["ceiling"]), 4).rstrip("0").rstrip(".")
            rows.append(tex_row([axis.capitalize(), label, ceiling, number(candidate), number(momentum),
                                 f"{margin:+,d}"]))
    return small_table("llrrrr", ["Cost", "Endpoint", "Ceiling", r"Tree \Unine", r"Momentum \Unine",
                                  "Difference"], rows), passed


def tree_round4(directory, pilot):
    if directory is None:
        choice = pilot / "selected_arm.txt"
        if choice.is_file() and choice.read_text(encoding="utf-8").strip() == "none":
            return None, None, f"Pilot job~{tex(pilot.name)} selected no arm for seed~0."
        return None, None, pending("Round 4 seed 0")
    selection = directory / "selected_arm.txt"
    selected = selection.read_text(encoding="utf-8").strip() if selection.is_file() else None
    if selected == "none":
        return None, None, verdict(directory) or "The seed-1 rule skipped seed 0."
    comparison = directory / "comparison.csv"
    if not comparison.is_file():
        return None, None, pending(comparison)
    by_arm = {r["arm"]: r for r in csv_rows(comparison)}
    candidates = [a for a in by_arm if a in ROUND4_ARMS]
    if not candidates:
        return None, None, pending(f"{comparison} selected arm")
    if selected is None and len(candidates) == 1:
        selected = candidates[0]
    if candidates != [selected] or any(int(r["seed"]) != 0 for r in by_arm.values()):
        raise ValueError(f"{directory}: expected a round-4 seed-0 job with one selected Tree arm")
    runs = []
    for arm, method, section in ((selected, "VGB-Tree", "main"), ("momentum", "VGB-Momentum", "tree_round4")):
        run = available_run(directory / f"{arm}.jsonl", method, section)
        runs.append(run)
        if arm not in by_arm:
            pending(f"{comparison} {arm}")
        elif run:
            checks = dict(slots=run.outputs, u95=run.u95, u95_le9=run.u95_le9,
                          pass95_outputs=run.passes, valid_outputs=run.valid,
                          model_nfe=run.nfe, verifier_nfe=run.verifier_nfe)
            for key, expected in checks.items():
                if int(by_arm[arm][key]) != expected:
                    raise ValueError(f"{comparison}: {arm}.{key} disagrees with {run.source.name}")
    table, passed = round4_prefixes(directory / "matched_prefixes.csv", selected)
    decision = verdict(directory)
    if not decision and passed is not None:
        decision = f"The selected arm {'passed' if passed else 'failed'} the round-4 rule on seed 0."
    tree, momentum = runs
    if tree and momentum:
        endpoint = (f"Across {tree.outputs:,} slots, Tree found {tree.u95:,} distinct passes at "
                    f"{tree.nfe:,} model NFE. Momentum found {momentum.u95:,} at {momentum.nfe:,}.")
    else:
        endpoint = pending(f"{directory} full-run totals")
    return tree, momentum, (f"Job~{tex(directory.name)} compared VGB-Tree ({ARM_LABELS[selected].lower()}) "
                            f"with VGB-Momentum on seed~0. {endpoint}\n{table}\n"
                            f"{decision or pending(directory / 'decision.txt')}")


def maze_v1(directory):
    if directory is None:
        return pending("Maze v1")
    path = directory / "summary.jsonl"
    if not path.is_file():
        return pending(path)
    # Report the v1 endpoint for early corruption at both verifier weights.
    groups = {}
    for r in json_lines(path):
        if len(r["seeds"]) > 1 and r["case"] == "corrupt_early" and r["budget"] == 1024:
            key = r["side"], r["verifier_weight"]
            groups.setdefault(key, {})[r["policy"]] = r["goal_rate"]
    if not groups:
        return pending(f"{path} pooled early-corruption endpoints")
    rows = []
    for (side, weight), rates in sorted(groups.items()):
        cells = [rf"\({side}\times{side}\)", f"{weight:g}"]
        for policy in ("any_position", "left_to_right"):
            cells.append(number(rates[policy], 3) if policy in rates else pending(f"{path} {policy}"))
        rows.append(tex_row(cells))
    return ("Pooled first-goal rates after early corruption at the v1 ceiling of "
            r"$1{,}024$ (model NFE plus $w$ times verifier calls). The first successful path ends the run."
            "\n" + small_table("lrrr", ["Grid", "$w$", "Any-position VGB", "Left-to-right"], rows))


def maze_repairs(directory, version):
    if directory is None:
        return pending(f"Maze {version}")
    path = directory / "summary.json"
    if not path.is_file():
        return pending(path)
    s = json.loads(path.read_text(encoding="utf-8"))
    if s["protocol"] != f"maze-{version}":
        raise ValueError(f"{path}: expected maze-{version}, found {s['protocol']!r}")
    labels = {"l2r_regenerate": "L2R regenerate", "l2r_constrained": "L2R constrained", "vgb": "VGB",
              "vgb_tree": "VGB-Tree", "l2r_constrained_excl": "L2R constrained with exclusion"}

    def label(arm):
        return labels.get(arm, tex(arm))

    means = {(p["arm"], p["budget"]): p["distinct"] for p in s["means"]}
    if not means or not s["contrasts"]:
        return pending(f"{path} paired results")
    budgets = sorted(s["budgets"])
    arms = list(dict.fromkeys(p["arm"] for p in s["means"]))
    rows = [tex_row([label(a), *(number(means[a, b], 2) for b in budgets)]) for a in arms]
    table = small_table("l" + "r" * len(budgets), ["Arm / model NFE", *map(str, budgets)], rows)
    contrasts = []
    for p in s["contrasts"]:
        lo, hi = p["ci95"]
        contrasts.append(tex_row([number(p["budget"]), label(p["arm"]), label(p["control"]),
                                  f"{p['mean_difference']:+.3f}", f"$[{lo:+.3f}, {hi:+.3f}]$"]))
    ci_table = small_table("rllrr", ["NFE", "Arm", "Control", "Arm $-$ control", r"Paired 95\% CI"], contrasts)
    return (f"Mean distinct suffix-preserving paths per board and seed "
            f"({s['evaluated_boards']} boards, {len(s['seeds'])} seeds).\n{table}\n"
            f"The intervals resample whole boards with all seeds and arms paired "
            f"({s['bootstrap_draws']:,} bootstrap draws).\n{ci_table}\n"
            f"At {s['primary_budget']} model NFE, the pre-registered contrast "
            f"({label(s.get('primary_arm', 'vgb'))} minus {label(s['primary_control'])}) "
            f"gave the verdict \\emph{{{tex(s['decision'])}}}.")


def text_results(directory):
    if directory is None:
        return pending("Text scale-up")
    path = directory / "summary.jsonl"
    if not path.is_file():
        return pending(path)
    records = [r for r in json_lines(path) if r["view"] == "equal_draws_and_cap"]
    if not records:
        return pending(f"{path} equal-draw results")
    rows = []
    labels = {"base": "Base", "remdm": "ReMDM", "two_temperatures": "Two-Temperatures", "vgb": "VGB"}
    for r in sorted(records, key=lambda r: (r["dataset"], r["budget"], r["policy"])):
        rates = [f"{percent(r[k])} ({r[k + '_tasks']})" for k in ("pass@1", "pass@2")]
        rows.append(tex_row([tex(r["dataset"]), number(r["budget"]), labels.get(r["policy"], tex(r["policy"])),
                             *rates, f"{r['solved_tasks']}/{r['tasks']}", number(r["distinct_passing_ast"])]))
    return (r"At each per-draw cap, pass@$k$ is the mean over tasks with at least $k$ draws. "
            r"Parentheses give the eligible task count. Distinct passing ASTs are counted within task and summed."
            "\n" + small_table("lrlrrrr", ["Dataset", "NFE", "Decoder", r"pass@1 (\%)", r"pass@2 (\%)",
                                           "Tasks solved", "Distinct ASTs"], rows))


def plot_cost(path, main):
    fig, ax = plt.subplots(figsize=(8.6, 3.45), constrained_layout=True)
    colors = plt.get_cmap("tab10").colors
    for i, run in enumerate(main):
        first = bisect_right(run.cumulative_nfe, 0)
        ax.step(run.cumulative_nfe[first:], run.cumulative_u95[first:], where="post",
                label=run.method, color=colors[i % len(colors)],
                linestyle=("-", "--", "-.")[i // 5], linewidth=1.4)
    for budget in BUDGETS:
        ax.axvline(budget, color="0.55", linewidth=0.8, linestyle=":", zorder=0)
    ax.set(xscale="log", xlabel="Cumulative model NFE", ylabel="Distinct Pass95 molecules", ylim=(0, None))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="upper left", ncol=3, frameon=False, fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def plot_sizes(path, runs):
    fig, ax = plt.subplots(figsize=(7.5, 2.75), constrained_layout=True)
    sizes = {9}
    for run in runs:
        sizes.update(run.pass_sizes)
    centers = np.arange(min(sizes), max(sizes) + 1)
    edges = np.arange(centers[0] - 0.5, centers[-1] + 1.5)
    for run, style in zip(runs, ("-", "--", "-.", ":")):
        counts = np.array([run.pass_sizes[h] for h in centers])
        ax.stairs(100 * counts / max(1, run.passes), edges, label=run.method,
                  linestyle=style, linewidth=1.7, baseline=None)
    ax.axvline(9.5, color="0.4", linestyle="--", linewidth=0.8)
    ax.set(xlabel="Heavy atoms", ylabel="Passing outputs (%)", xlim=(edges[0], edges[-1]), ylim=(0, None))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def build(args):
    repo = args.repo.expanduser().resolve()
    cecs = repo / "outputs/cecs"
    raw = repo / "reports/cecs-full-table-2026-11-27/raw" / str(args.full_job)
    n16 = cecs / "n16_baselines" / str(args.n16_job)
    tree = cecs / "tree_full" / str(args.tree_v1_job)

    def job_dir(arg):
        return repo / arg.expanduser() if arg is not None else None

    main, appendix = {}, {}
    for method in METHODS:
        original = raw / f"{method}.jsonl"
        if method in N16_METHODS:
            appendix[method] = available_run(original, method, "appendix_n1")
            original = n16 / f"{method}-N16.jsonl"
        main[method] = available_run(original, method, "main")
    full = available_run(tree / "full.jsonl", "Tree v1 (repair)", "tree_v1")
    forward = available_run(tree / "no_backtracking.jsonl", "Tree v1 (forward only)", "tree_v1")
    selected, paired_momentum, round4 = tree_round4(job_dir(args.tree_round4_full), cecs / PILOTS[-1][0])
    if selected:
        main[selected.method] = selected
    completed = [r for r in main.values() if r]
    n1 = [r for r in appendix.values() if r]
    one, population = main["SMC-one"], main["SMC-all"]
    if one and population:
        smc = (f"SMC-one returned {one.u95:,} distinct passes at {one.nfe / one.outputs:,.1f} "
               f"model NFE per output. SMC-all returned {population.u95:,} at "
               f"{population.nfe / population.outputs:,.1f}.")
    else:
        smc = pending("SMC comparison")

    maze = [r"\paragraph{Maze v1.}", maze_v1(job_dir(args.maze_v1)),
            r"\paragraph{Maze v2.}", maze_repairs(job_dir(args.maze_v2), "v2"),
            r"\paragraph{Maze v2.1.}", maze_repairs(job_dir(args.maze_v21), "v2.1")]
    figure_note = ""
    if plt is None:
        figure_note = "Figures omitted because Matplotlib is unavailable."
        print(figure_note)
    fragments = {
        "jobs.tex": (rf"\newcommand{{\fulljob}}{{{args.full_job}}}" + "\n" +
                     rf"\newcommand{{\njob}}{{{args.n16_job}}}" + "\n" +
                     rf"\newcommand{{\treejob}}{{{args.tree_v1_job}}}"),
        "qm9-table.tex": table_rows(completed, [m for m in main if main[m] is None]),
        "n1-table.tex": table_rows(n1, [m for m in appendix if appendix[m] is None]),
        "qm9-results.tex": qm9_results(completed),
        "smc-results.tex": smc,
        "tree-v1.tex": tree_v1_results(full, forward, main["VGB-Momentum"]),
        "tree-pilots.tex": tree_pilots(cecs),
        "tree-round4.tex": round4,
        "maze.tex": "\n".join(maze),
        "text.tex": text_results(job_dir(args.text)),
        "figure-note.tex": figure_note,
    }
    with TemporaryDirectory(dir=REPORT) as work:
        stage = Path(work)
        for name, fragment in fragments.items():
            (stage / name).write_text(fragment + "\n", encoding="utf-8")
        if plt is not None:
            if completed:
                plot_cost(stage / "u95-cost.pdf", completed)
            sizes = [r for r in (main["VGB-Momentum"], one, full, selected) if r]
            if sizes:
                plot_sizes(stage / "heavy-atoms.pdf", sizes)
        records = [r.record(repo) for r in (*completed, *n1, full, forward, paired_momentum) if r]
        if records:
            with (stage / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)
        # A rebuild without plots or data must not reuse artifacts from a previous job.
        for name in ("u95-cost.pdf", "heavy-atoms.pdf", "summary.csv"):
            if not (stage / name).exists():
                (REPORT / name).unlink(missing_ok=True)
        for artifact in stage.iterdir():
            artifact.replace(REPORT / artifact.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=REPORT.parents[1], help="sampling checkout on CECS")
    parser.add_argument("--full-job", type=int, default=1627, help="QM9 full-table array job (default 1627)")
    parser.add_argument("--n16-job", type=int, default=1668, help="N=16 baseline job (default 1668)")
    parser.add_argument("--tree-v1-job", type=int, default=1660, help="original Tree job (default 1660)")
    parser.add_argument("--tree-round4-full", type=Path, help="seed-0 tree_round4 job directory")
    parser.add_argument("--maze-v1", type=Path, help="maze sweep job directory containing summary.jsonl")
    parser.add_argument("--maze-v2", type=Path, default=Path("outputs/cecs/maze_v2/1677"),
                        help="paired maze job directory (default outputs/cecs/maze_v2/1677)")
    parser.add_argument("--maze-v21", type=Path, help="optional maze v2.1 job with a paired summary.json")
    parser.add_argument("--text", type=Path, help="text_v2 job directory with merged summary.jsonl")
    try:
        build(parser.parse_args())
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"build.py: {error}\n")
