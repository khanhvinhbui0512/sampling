"""Freeze each budget point just before the next unaffordable operation."""

from collections import Counter
from math import isfinite


class BudgetExhausted(Exception):
    pass


class Accounting:
    def __init__(self, budgets, verifier_weight, *, oracle_only=False):
        if not budgets or tuple(sorted(set(budgets))) != tuple(budgets) or budgets[0] <= 0:
            raise ValueError("Expected strictly increasing positive budgets.")
        if not isfinite(verifier_weight) or verifier_weight <= 0:
            raise ValueError("Expected a positive finite measured verifier weight.")
        self.budgets = tuple(budgets)
        self.weights = (verifier_weight,) if oracle_only else tuple(sorted({0.0, verifier_weight}))
        self.limit_weight = verifier_weight if oracle_only else 0.0
        self.counts = dict(model_nfe=0, value_calls=0, terminal_checks=0)
        self.pending = {weight: iter(self.budgets) for weight in self.weights}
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
        for weight in self.weights:
            budget = self.next_budget[weight]
            adjusted = self.cost(updated, weight)
            while budget is not None and adjusted > budget:
                self.freeze(weight, budget)
                budget = self.next_budget[weight]
        if self.cost(updated, self.limit_weight) > self.budgets[-1]:
            raise BudgetExhausted
        self.counts = updated

    def record(self, state):
        if state is None:
            self.failed += 1
        else:
            self.valid += 1
            self.routes[tuple(state)] += 1

    def curves(self, board, target):
        points = []
        for weight in self.weights:
            for budget in self.budgets:
                if (weight, budget) not in self.snapshots:
                    self.freeze(weight, budget)
                counts, routes, valid, failed = self.snapshots[weight, budget]
                tv_uniform, tv_l2r = None, None
                if valid and target is not None:
                    tv_uniform = 1 - sum(min(n / valid, 1 / board.n_valid) for n in routes.values())
                    tv_l2r = 1 - sum(min(n / valid, target.get(r, 0.0)) for r, n in routes.items())
                points.append(dict(
                    cost_mode="model" if weight == 0 else "adjusted", verifier_weight=weight,
                    budget=budget, spent=self.cost(counts, weight), **counts, valid=valid, failed=failed,
                    distinct=len(routes), coverage=len(routes) / board.n_valid,
                    duplicate_share=(valid - len(routes)) / valid if valid else None,
                    failure_share=failed / (valid + failed) if valid + failed else None,
                    tv_uniform=None if tv_uniform is None else max(0.0, tv_uniform),
                    tv_l2r=None if tv_l2r is None else max(0.0, tv_l2r),
                ))
        return points
