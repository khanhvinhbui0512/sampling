"""Freeze each budget point before the next unaffordable operation."""

from collections import Counter


MODES = (("reveals", 0), ("reveals", 0.1), ("reveals", 1), ("decisions", 0))


class BudgetExhausted(Exception):
    pass


def fidelity_budget(horizon, outputs):
    # 4x the largest SMC population: SMC(64) at V* spends exactly 64*H reveals per output, so a 64x cap left it
    # permanently unmatched and dropped every fidelity board (pilot 5274).
    return 256 * outputs * horizon


class Accounting:
    def __init__(self, budgets=()):
        if budgets and (tuple(sorted(set(budgets))) != tuple(budgets) or budgets[0] <= 0):
            raise ValueError("Expected strictly increasing positive budgets.")
        self.budgets = tuple(budgets)
        self.interrupted_failures = 1
        self.counts = dict(reveals=0, decisions=0, model_nfe=0, value_calls=0, terminal_checks=0,
                           lookahead_rows=0)
        self.pending = {mode: iter(self.budgets) for mode in MODES}
        self.next_budget = {mode: next(iterator, None) for mode, iterator in self.pending.items()}
        self.snapshots = {}
        self.routes = Counter()
        self.fidelity_routes = Counter()
        self.valid = self.failed = self.leaf_reentries = self.excursions = self.excursion_depth = 0

    @staticmethod
    def cost(counts, mode):
        counter, weight = mode
        return counts[counter] + weight * counts["value_calls"]

    def freeze(self, mode, budget, *, failures=0):
        self.snapshots[mode, budget] = dict(
            **self.counts, valid=self.valid, failed=self.failed + failures, budget_failures=failures,
            distinct=len(self.routes), leaf_reentries=self.leaf_reentries, excursions=self.excursions,
            excursion_depth=self.excursion_depth,
        )
        self.next_budget[mode] = next(self.pending[mode], None)

    def charge(self, kind, rows=1):
        self._charge({kind: rows})

    def reveal(self, rows=1, *, decision=True):
        self._charge({"reveals": rows, "decisions": rows} if decision else {"reveals": rows})

    def _charge(self, increments):
        updated = {**self.counts, **{key: self.counts[key] + n for key, n in increments.items()}}
        for mode, budget in self.next_budget.items():
            while budget is not None and self.cost(updated, mode) > budget:
                self.freeze(mode, budget, failures=self.interrupted_failures)
                budget = self.next_budget[mode]
        if self.budgets and updated["reveals"] > self.budgets[-1]:
            raise BudgetExhausted
        self.counts = updated

    def record_completion(self, state):
        self.valid += 1
        self.routes[tuple(state)] += 1

    def record(self, state):
        if state is None:
            self.failed += 1
        else:
            self.record_completion(state)

    def record_excursion(self, reentered, depth):
        self.leaf_reentries += reentered
        if depth is not None:
            self.excursions += 1
            self.excursion_depth += depth

    def curves(self, board):
        points = []
        for mode in MODES:
            for budget in self.budgets:
                if (mode, budget) in self.snapshots:
                    point = self.snapshots[mode, budget]
                else:
                    self.freeze(mode, budget)
                    point = self.snapshots[mode, budget]
                nfe, reveals, valid, failed, distinct = (
                    point[field] for field in ("model_nfe", "reveals", "valid", "failed", "distinct")
                )
                points.append(dict(
                    cost_mode=mode[0], verifier_weight=mode[1], budget=budget, spent=self.cost(point, mode),
                    **point, coverage=distinct / board.n_valid,
                    valid_per_nfe=valid / nfe if nfe else None,
                    valid_per_reveal=valid / reveals if reveals else None,
                    duplicate_share=(valid - distinct) / valid if valid else None,
                    failure_share=failed / (valid + failed) if valid + failed else None,
                ))
        return points
