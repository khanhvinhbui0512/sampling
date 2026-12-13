"""Freeze each budget point just before the next unaffordable operation."""

from collections import Counter


WEIGHTS = (0.0, 0.1, 1.0)


class BudgetExhausted(Exception):
    pass


class Accounting:
    def __init__(self, budgets):
        if not budgets or tuple(sorted(set(budgets))) != tuple(budgets) or budgets[0] <= 0:
            raise ValueError("Expected strictly increasing positive budgets.")
        self.budgets = tuple(budgets)
        self.counts = dict(model_nfe=0, value_calls=0, terminal_checks=0)
        self.pending = {weight: iter(self.budgets) for weight in WEIGHTS}
        self.next_budget = {weight: next(iterator) for weight, iterator in self.pending.items()}
        self.snapshots = {}
        self.routes = Counter()
        self.valid = 0
        self.failed = 0

    @staticmethod
    def cost(counts, weight):
        return counts["model_nfe"] + weight * counts["value_calls"]

    def freeze(self, weight, budget):
        self.snapshots[weight, budget] = (self.counts.copy(), self.routes.copy(), self.valid, self.failed)
        self.next_budget[weight] = next(self.pending[weight], None)

    def charge(self, kind, rows=1):
        updated = self.counts.copy()
        updated[kind] += rows
        for weight in WEIGHTS:
            budget = self.next_budget[weight]
            while budget is not None and self.cost(updated, weight) > budget:
                self.freeze(weight, budget)
                budget = self.next_budget[weight]
        if updated["model_nfe"] > self.budgets[-1]:
            raise BudgetExhausted
        self.counts = updated

    def fail_at_model_limit(self):
        # A bounded CARS attempt can finish by asking for the next uncached row.
        # Include that failure wherever the final attempt was affordable.
        self.failed += 1
        for weight in WEIGHTS:
            key = (weight, self.budgets[-1])
            snapshot = self.snapshots.get(key)
            if snapshot is not None and snapshot[0] == self.counts:
                counts, routes, valid, failed = snapshot
                self.snapshots[key] = counts, routes, valid, failed + 1

    def record(self, state, count=1):
        if state is None:
            self.failed += count
        else:
            self.valid += count
            self.routes[tuple(state)] += count

    def curves(self, board, fidelity=None):
        points = []
        for weight in WEIGHTS:
            for budget in self.budgets:
                if (weight, budget) not in self.snapshots:
                    self.freeze(weight, budget)
                counts, routes, valid, failed = self.snapshots[weight, budget]
                points.append(dict(
                    cost_mode="model" if weight == 0 else "adjusted", verifier_weight=weight,
                    budget=budget, spent=self.cost(counts, weight), **counts, valid=valid, failed=failed,
                    distinct=len(routes), coverage=len(routes) / board.n_valid,
                    duplicate_share=(valid - len(routes)) / valid if valid else None,
                    failure_share=failed / (valid + failed) if valid + failed else None,
                    **(fidelity.metrics(routes, valid) if fidelity is not None else {}),
                ))
        return points
