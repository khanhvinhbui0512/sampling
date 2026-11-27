"""Build the weekly addendum from completed CECS jobs in JSONL output order."""

import argparse
from bisect import bisect_right
from collections import Counter
import csv
from dataclasses import dataclass, field
from functools import lru_cache
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


REPORT = Path(__file__).resolve().parent
OUTPUTS = 6_695
BUDGETS = (214_000, 1_000_000)
METHODS = ("Base", "BoN", "VGR", "VGB", "VGB-Momentum", "ReMDM",
           "Two-Temperatures", "Temperature", "VGR-SWR", "BoN-MMR", "SMC-one", "SMC-all")
N16_METHODS = ("ReMDM", "Two-Temperatures")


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
    matched: dict = field(default_factory=dict)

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
                    pass95_pct=100 * self.passes / self.outputs, valid_pct=100 * self.valid / self.outputs,
                    mean_qed_valid=self.mean_qed, model_nfe=self.nfe, model_nfe_per_output=self.nfe / self.outputs,
                    verifier_logged_outputs=self.verifier_logged, verifier_nfe=self.verifier_nfe,
                    verifier_nfe_per_output=None if self.verifier_nfe is None else self.verifier_nfe / self.outputs,
                    mean_heavy_atoms_valid=self.mean_size, u95_le9=self.u95_le9, scaffolds=self.scaffolds,
                    **{f"u95_at_{b}": self.budget_u95(b) for b in BUDGETS}, **self.matched)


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


def tex_row(cells):
    return " & ".join(cells) + r" \\"


def table_rows(runs):
    rows = []
    for r in sorted(runs, key=lambda run: -run.u95):
        verifier = None if r.verifier_nfe is None else r.verifier_nfe / r.outputs
        rows.append(tex_row([r.method, number(r.u95), number(100 * r.passes / r.outputs, 2),
                             number(100 * r.valid / r.outputs, 2), number(r.mean_qed, 3),
                             number(r.nfe / r.outputs, 1), number(verifier, 1), number(r.u95_le9),
                             number(r.scaffolds), *(number(r.budget_u95(b)) for b in BUDGETS)]))
    return "\n".join([*rows, r"\bottomrule"])


def qm9_results(main):
    best = max(r.u95 for r in main)
    leaders = " and ".join(r.method for r in main if r.u95 == best)
    sentences = [f"{leaders} led the full-run comparison with {best:,} distinct passes."]
    for budget in BUDGETS:
        scores = {r.method: r.budget_u95(budget) for r in main if r.nfe >= budget}
        if scores:
            best = max(scores.values())
            leaders = " and ".join(name for name in scores if scores[name] == best)
            sentences.append(f"At {budget:,} model NFE, {leaders} led with {best:,}.")
    return " ".join(sentences)


def tree_v1_results(full, forward, momentum):
    return (f"In job~\\treejob, the repair arm found {full.u95:,} distinct passes and "
            f"the forward-only arm found {forward.u95:,}, using {full.nfe:,} and "
            f"{forward.nfe:,} model NFE, respectively. Valid molecules averaged "
            f"{number(full.mean_size, 1)} and {number(forward.mean_size, 1)} heavy atoms. "
            f"Restricting coverage to at most nine heavy atoms leaves {full.u95_le9:,} "
            f"and {forward.u95_le9:,} distinct passes, respectively. VGB-Momentum "
            f"retained {momentum.u95_le9:,} of {momentum.u95:,} under the same restriction.")


def tree_v2(directory):
    selected = (directory / "selected_arm.txt").read_text().strip()
    policies = {"terminal": "terminal repair", "no_backtracking": "forward-only search"}
    if selected not in policies:
        raise ValueError(f"{directory}: unknown selected Tree arm {selected!r}")
    arms = {selected: f"Tree v2 ({policies[selected]})", "momentum": "VGB-Momentum", "vgr": "VGR"}
    path = directory / "comparison.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        summaries = list(csv.DictReader(handle))
    by_arm = {row["arm"]: row for row in summaries}
    if len(summaries) != len(arms) or by_arm.keys() != arms.keys():
        raise ValueError(f"{path}: expected the selected Tree arm, momentum and vgr")

    runs, rows = [], []
    budgets = [float(by_arm[selected][f"common_{kind}_budget"]) for kind in ("model", "adjusted")]
    for arm, label in arms.items():
        run = read_run(directory / f"{arm}.jsonl", label, "tree_v2")
        row = by_arm[arm]
        checks = dict(seed=0, num_outputs=run.outputs, valid=run.valid, u95=run.u95,
                      pass95_count=run.passes, u95_le9=run.u95_le9, total_model_nfe=run.nfe,
                      verifier_evaluations=run.verifier_nfe, common_model_budget=budgets[0],
                      common_adjusted_budget=budgets[1])
        for key, expected in checks.items():
            if float(row[key]) != expected:
                raise ValueError(f"{path}: {arm}.{key} disagrees with the run or the common budget")
        run.matched = {key: row[key] for key in row if key.startswith("common_")}
        runs.append(run)
        rows.append(tex_row([label, number(run.mean_size, 1), number(run.u95), number(run.u95_le9),
                             number(int(row["common_model_u95_le9"])), number(int(row["common_adjusted_u95_le9"]))]))
    adjusted = f"{budgets[1]:,.4f}".rstrip("0").rstrip(".")
    fragment = "\n".join([
        f"The pilot selected {policies[selected]} for the full run. The last two columns "
        f"give size-restricted coverage at the three arms' common budgets of {budgets[0]:,.0f} "
        f"model NFE and {adjusted} adjusted evaluations. Adjusted cost adds "
        r"$0.1367$ evaluations per learned verifier call to model NFE.",
        r"\begin{center}\small\begin{tabular}{@{}lrrrrr@{}}\toprule",
        r"Method & Mean HA (valid) & \U & \Unine & \Unine{} (model) & \Unine{} (adjusted) \\",
        r"\midrule", *rows, r"\bottomrule\end{tabular}\end{center}"])
    return runs, fragment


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
    raw = repo / "reports/cecs-full-table-2026-11-27/raw" / str(args.full_job)
    n16 = repo / "outputs/cecs/n16_baselines" / str(args.n16_job)
    tree = repo / "outputs/cecs/tree_full" / str(args.tree_v1_job)
    main, appendix = {}, []
    for method in METHODS:
        original = raw / f"{method}.jsonl"
        if method in N16_METHODS:
            appendix.append(read_run(original, method, "appendix_n1"))
            main[method] = read_run(n16 / f"{method}-N16.jsonl", method, "main")
        else:
            main[method] = read_run(original, method, "main")
    full = read_run(tree / "full.jsonl", "Tree v1 (repair)", "tree_v1")
    forward = read_run(tree / "no_backtracking.jsonl", "Tree v1 (forward only)", "tree_v1")
    later, v2_text = [], r"The full-run comparison is \textit{pending}."
    if args.tree_v2 is not None:
        later, v2_text = tree_v2(repo / args.tree_v2.expanduser())

    one, population = main["SMC-one"], main["SMC-all"]
    fragments = {
        "jobs.tex": (rf"\newcommand{{\fulljob}}{{{args.full_job}}}" + "\n" +
                     rf"\newcommand{{\njob}}{{{args.n16_job}}}" + "\n" +
                     rf"\newcommand{{\treejob}}{{{args.tree_v1_job}}}"),
        "qm9-table.tex": table_rows(main.values()),
        "n1-table.tex": table_rows(appendix),
        "qm9-results.tex": qm9_results(main.values()),
        "smc-results.tex": (f"SMC-one returned {one.u95:,} distinct passes at "
                            f"{one.nfe / one.outputs:,.1f} model NFE per output. SMC-all "
                            f"returned {population.u95:,} at {population.nfe / population.outputs:,.1f}."),
        "tree-v1.tex": tree_v1_results(full, forward, main["VGB-Momentum"]),
        "tree-v2.tex": v2_text,
    }
    with TemporaryDirectory(dir=REPORT) as work:
        stage = Path(work)
        for name, fragment in fragments.items():
            (stage / name).write_text(fragment + "\n", encoding="utf-8")
        plot_cost(stage / "u95-cost.pdf", list(main.values()))
        plot_sizes(stage / "heavy-atoms.pdf", [main["VGB-Momentum"], one, full, *later[:1]])
        with (stage / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
            records = [r.record(repo) for r in (*main.values(), *appendix, full, forward, *later)]
            columns = dict.fromkeys(key for record in records for key in record)
            writer = csv.DictWriter(handle, fieldnames=list(columns))
            writer.writeheader()
            writer.writerows(records)
        for artifact in stage.iterdir():
            artifact.replace(REPORT / artifact.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=REPORT.parents[1], help="sampling checkout on CECS")
    parser.add_argument("--full-job", type=int, default=1627, help="QM9 full-table array job (default 1627)")
    parser.add_argument("--n16-job", type=int, default=1668, help="N=16 baseline job (default 1668)")
    parser.add_argument("--tree-v1-job", type=int, default=1660, help="original Tree job (default 1660)")
    parser.add_argument("--tree-v2", type=Path, help="completed tree_full job directory, absolute or relative to --repo")
    try:
        build(parser.parse_args())
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"build.py: {error}\n")
