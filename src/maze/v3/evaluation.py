"""The shared L2R model, exact completion masses and fidelity against π."""

from collections import defaultdict
from math import comb

import torch

from ..task import ACTIONS, EOS, MASK, PAD
from .boards import MODEL_HORIZON


def fixed_ending(horizon, end):
    return (MASK,) * end + (EOS,) + (PAD,) * (horizon - end - 1)


def end_distribution(board, proposal):
    ends = tuple(range(board.shortest, board.horizon, 2))
    logits = proposal.logits_batch([""], [(MASK,) * board.horizon])[0]
    weights = logits.log_softmax(-1)[list(ends), EOS].double().softmax(0).tolist()
    return tuple(zip(ends, weights))


class Proposal:
    mask_id = MASK

    def __init__(self, model, board, calls=None, *, row_counter="model_nfe", cache=True):
        self.model = model
        self.calls = calls
        self.row_counter = row_counter
        self.action_cache = {} if cache else None
        self.device = next(model.parameters()).device
        self.grid = torch.tensor([board.features()], device=self.device)
        self.horizon = board.horizon

    def logits_batch(self, prompts, states):
        if self.calls is not None:
            self.calls.charge(self.row_counter, len(states))
        tokens = [tuple(state) + (PAD,) * (MODEL_HORIZON - self.horizon) for state in states]
        tokens = torch.tensor(tokens, device=self.device)
        logits = self.model(self.grid.expand(len(states), -1), tokens)
        return logits[:, :self.horizon].to(device="cpu", dtype=torch.float32)

    def action_probs(self, states):
        states = [tuple(state) for state in states]
        rows = {} if self.action_cache is None else self.action_cache
        missing = list(dict.fromkeys(state for state in states if state not in rows))
        start = 0
        while start < len(missing):
            batch = missing[start:start + 256]
            logits = self.logits_batch([""] * len(batch), batch)
            pos = [state.index(MASK) for state in batch]
            probabilities = logits[range(len(batch)), pos, :len(ACTIONS)].double().softmax(-1).tolist()
            rows.update(zip(batch, probabilities))
            start += len(batch)
        return [rows[state] for state in states]


class ExactGuide:
    def __init__(self, board, endings, masses):
        self.root = (MASK,) * board.horizon
        self.masses = masses
        self.root_value = sum(p * masses.get((end, ()), 0.0) for end, p in endings)

    def __call__(self, state):
        if state == self.root:
            return self.root_value
        end = state.index(EOS)
        pos = state.index(MASK) if MASK in state else end
        return self.masses.get((end, state[:pos]), 0.0)

    def values(self, states):
        return [self(state) for state in states]


@torch.inference_mode()
def l2r_target(model, board, routes):
    """Compute V* bottom-up on each fixed-ending trie, including the length root."""
    proposal = Proposal(model, board, cache=False)
    endings = end_distribution(board, proposal)
    by_end = defaultdict(list)
    for route in routes:
        by_end[route.index(EOS)].append(route)
    masses, likelihood = {}, {}
    for end, prior in endings:
        ending = fixed_ending(board.horizon, end)
        edges = [defaultdict(set) for _ in range(end)]
        group = by_end[end]
        for route in group:
            for pos in range(end):
                edges[pos][route[:pos]].add(route[pos])
            masses[end, route[:end]] = 1.0
        prefixes = {(): prior}
        levels = []
        for pos, level in enumerate(edges):
            parents = list(level)
            probabilities = proposal.action_probs([prefix + ending[pos:] for prefix in parents])
            next_prefixes, transitions = {}, {}
            for prefix, row in zip(parents, probabilities):
                children = [(prefix + (token,), row[token]) for token in sorted(level[prefix])]
                transitions[prefix] = children
                for child, probability in children:
                    next_prefixes[child] = prefixes[prefix] * probability
            levels.append(transitions)
            prefixes = next_prefixes
        for route in group:
            likelihood[route] = prefixes[route[:end]]
        for transitions in reversed(levels):
            for prefix, children in transitions.items():
                masses[end, prefix] = sum(p * masses[end, child] for child, p in children)
    guide = ExactGuide(board, endings, masses)
    if guide.root_value <= 0:
        raise ValueError("The base model assigned no mass to the enumerated valid routes.")
    target = {route: p / guide.root_value for route, p in likelihood.items()}
    return endings, guide, target


class Fidelity:
    def __init__(self, target):
        self.target = target
        self.probabilities = torch.tensor(list(target.values()), dtype=torch.float64)
        self.s2 = sum(p ** 2 for p in target.values())
        self.s3 = sum(p ** 3 for p in target.values())
        self.first_three = defaultdict(float)
        for route, p in target.items():
            self.first_three[route[:3]] += p
        self.tv_cache = {}

    def expected_tv(self, n):
        if n in self.tv_cache:
            return self.tv_cache[n]
        # E[TV] = Σ p(1-p) Pr[Binomial(n-1,p) = floor(n p)].
        p = self.probabilities
        p = p[(p > 0) & (p < 1)]
        k = (p * n).floor().clamp_max(n - 1)
        m = p.new_tensor(n - 1)
        log_mass = ((m + 1).lgamma() - (k + 1).lgamma() - (m - k + 1).lgamma()
                    + k * p.log() + (m - k) * (-p).log1p())
        expected = float((p * (1 - p) * log_mass.exp()).sum())
        self.tv_cache[n] = expected
        return expected

    def metrics(self, routes, n):
        if not n:
            return {}
        pairs = sum(comb(count, 2) for count in routes.values())
        expected_pairs = comb(n, 2) * self.s2
        variance = max(0.0, comb(n, 2) * (self.s2 - self.s2 ** 2)
                       + 6 * comb(n, 3) * (self.s3 - self.s2 ** 2))
        gap = pairs - expected_pairs
        # A conservative two-sided test under IID draws from π.
        collision_p = min(1.0, variance / gap ** 2) if abs(gap) > 1e-12 else 1.0
        first = defaultdict(int)
        for route, count in routes.items():
            first[route[:3]] += count
        cells, rare_observed, rare_expected = [], 0, 0.0
        for prefix, probability in self.first_three.items():
            mean = n * probability
            if 0 < mean < 5:
                rare_observed += first[prefix]
                rare_expected += mean
            elif mean >= 5:
                cells.append((mean, first[prefix]))
        if rare_expected:
            if rare_expected < 5 and cells:
                mean, observed = min(cells)
                cells.remove((mean, observed))
                rare_expected += mean
                rare_observed += observed
            cells.append((rare_expected, rare_observed))
        chi2 = sum((observed - mean) ** 2 / mean for mean, observed in cells)
        df = len(cells) - 1
        chi2_p = float(torch.special.gammaincc(
            torch.tensor(df / 2, dtype=torch.float64),
            torch.tensor(chi2 / 2, dtype=torch.float64),
        )) if df else None
        tv = max(0.0, 1 - sum(min(count / n, self.target.get(route, 0.0)) for route, count in routes.items()))
        expected_tv = self.expected_tv(n)
        return dict(collision_pairs=pairs, collision_expected=expected_pairs, collision_p=collision_p,
                    collision_ratio=pairs / expected_pairs if expected_pairs else None,
                    prefix_chi2=chi2, prefix_chi2_df=df, prefix_chi2_p=chi2_p,
                    prefix_min_expected=min(mean for mean, _ in cells), tv=tv, tv_expected=expected_tv,
                    tv_relative=tv / expected_tv if expected_tv > 0 else None)
