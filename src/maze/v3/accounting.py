"""Freeze each budget point just before the next unaffordable operation."""

from collections import Counter


WEIGHTS = (0.0, 0.1, 1.0)


class BudgetExhausted(Exception):
    pass


class Accounting:
    def __init__(self, budgets, *, interrupted_failures=1):
        if not budgets or tuple(sorted(set(budgets))) != tuple(budgets) or budgets[0] <= 0:
            raise ValueError("Expected strictly increasing positive budgets.")
        self.budgets = tuple(budgets)
        self.interrupted_failures = interrupted_failures
        self.counts = dict(model_nfe=0, value_calls=0, terminal_checks=0, lookahead_rows=0)
        self.pending = {weight: iter(self.budgets) for weight in WEIGHTS}
        self.next_budget = {weight: next(iterator) for weight, iterator in self.pending.items()}
        self.snapshots = {}
        self.routes = Counter()
        self.fidelity_routes = Counter()
        self.valid = 0
        self.failed = 0

    @staticmethod
    def cost(counts, weight):
        return counts["model_nfe"] + weight * counts["value_calls"]

    def freeze(self, weight, budget, *, failures=0):
        self.snapshots[weight, budget] = (
            self.counts.copy(), self.routes.copy(), self.fidelity_routes.copy(), self.valid,
            self.failed + failures,
        )
        self.next_budget[weight] = next(self.pending[weight], None)

    def charge(self, kind, rows=1):
        updated = self.counts.copy()
        updated[kind] += rows
        for weight in WEIGHTS:
            budget = self.next_budget[weight]
            while budget is not None and self.cost(updated, weight) > budget:
                self.freeze(weight, budget, failures=self.interrupted_failures)
                budget = self.next_budget[weight]
        if updated["model_nfe"] > self.budgets[-1]:
            raise BudgetExhausted
        self.counts = updated

    def record(self, state):
        if state is None:
            self.failed += 1
        else:
            self.valid += 1
            self.routes[tuple(state)] += 1
            self.fidelity_routes[tuple(state)] += 1

    def record_population(self, completed, failed, resampled):
        self.routes.update(completed)
        self.valid += sum(completed.values())
        self.failed += failed
        self.fidelity_routes.update(resampled)

    def curves(self, board, fidelity=None):
        points = []
        for weight in WEIGHTS:
            for budget in self.budgets:
                if (weight, budget) not in self.snapshots:
                    self.freeze(weight, budget)
                counts, routes, fidelity_routes, valid, failed = self.snapshots[weight, budget]
                nfe = counts["model_nfe"]
                fidelity_n = sum(fidelity_routes.values())
                points.append(dict(
                    cost_mode="model" if weight == 0 else "adjusted", verifier_weight=weight,
                    budget=budget, spent=self.cost(counts, weight), **counts, valid=valid, failed=failed,
                    distinct=len(routes), coverage=len(routes) / board.n_valid,
                    valid_per_nfe=valid / nfe if nfe else None,
                    duplicate_share=(valid - len(routes)) / valid if valid else None,
                    failure_share=failed / (valid + failed) if valid + failed else None,
                    **(dict(fidelity_n=fidelity_n, **fidelity.metrics(fidelity_routes, fidelity_n))
                       if fidelity is not None else {}),
                ))
        return points
