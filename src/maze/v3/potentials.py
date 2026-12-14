"""Deterministic L2R completion guides and sibling diagnostics."""

from dataclasses import dataclass
from hashlib import blake2b
from math import exp, log
from collections import defaultdict
from random import Random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..task import ACTIONS, DELTAS, EOS, MASK
from .boards import MODEL_HORIZON, MODEL_SIDE
from .evaluation import Proposal, fixed_ending
from .accounting import Accounting


class Lookahead:
    """Sum base-model mass to depth h, with a Manhattan boundary value of one."""

    def __init__(self, board, proposal, endings, depth):
        self.board = board
        self.proposal = proposal
        self.endings = endings
        self.depth = depth
        self.root = (MASK,) * board.horizon
        self.cache = {}

    def cell(self, state, pos):
        maze = self.board.maze
        cell = maze.start
        for token in state[:pos]:
            if cell == maze.goal:
                return None
            cell = maze.moves[cell][token]
            if cell is None:
                return None
        return cell

    def __call__(self, states):
        pending, edges = set(), {}
        requested = [(state, self.depth) for state in states]

        def add(key):
            if key not in self.cache:
                pending.add(key)

        for key in requested:
            add(key)
        while pending:
            batch, pending = sorted(pending), set()
            model_keys, model_states, next_states = [], [], []
            for key in batch:
                if key in self.cache or key in edges:
                    continue
                state, depth = key
                if state == self.root:
                    # Conditioning on the fixed ending precedes the h action steps.
                    edges[key] = [(p, (fixed_ending(self.board.horizon, end), depth))
                                  for end, p in self.endings]
                    for _, child in edges[key]:
                        add(child)
                    continue
                end = state.index(EOS)
                pos = state.index(MASK) if MASK in state else end
                cell = self.cell(state, pos)
                goal, left = self.board.maze.goal, end - pos
                if cell is None:
                    self.cache[key] = 0.0
                    continue
                distance = abs(cell[0] - goal[0]) + abs(cell[1] - goal[1])
                if left == 0 or cell == goal or distance > left or (left - distance) % 2:
                    self.cache[key] = float(left == 0 and cell == goal)
                    continue
                if depth == 0:
                    self.cache[key] = 1.0
                    continue
                children = [(token, (state[:pos] + (token,) + state[pos + 1:], depth - 1))
                            for token, dest in enumerate(self.board.maze.moves[cell]) if dest is not None]
                model_keys.append(key)
                model_states.append(state)
                next_states.append(children)
            rows = self.proposal.action_probs(model_states)
            for key, row, children in zip(model_keys, rows, next_states):
                edges[key] = [(row[token], child) for token, child in children]
                for _, child in edges[key]:
                    if child not in edges:
                        add(child)

        def mass(key):
            if key not in self.cache:
                self.cache[key] = sum(p * mass(child) for p, child in edges[key])
            return self.cache[key]

        values = [mass(key) for key in requested]
        if len(self.cache) > 150_000:
            self.cache.clear()
            self.proposal.action_cache.clear()
        return values


class Noisy:
    def __init__(self, board, exact, sigma, q):
        self.exact = exact
        self.board_key = board.key.encode()
        self.sigma = sigma
        self.q = q

    def __call__(self, states):
        values = []
        for state in states:
            digest = blake2b(self.board_key + bytes(state), digest_size=16).digest()
            rng = Random(int.from_bytes(digest, "big"))
            value = self.exact(state)
            revealed = state.index(MASK) if MASK in state else state.index(EOS)
            if rng.random() < self.q and revealed >= 1:
                value = 0.0 if value else len(ACTIONS) ** -state.count(MASK)
            values.append(value * exp(self.sigma * rng.gauss(0.0, 1.0)))
        return values


def support_ceiling(board, exact, routes, q):
    """Count reachable valid leaves in the prefix trie for a noisy guide."""
    predict = Noisy(board, exact, 0, q)
    reachable = {}
    count = 0
    for route in routes:
        end = route.index(EOS)
        for pos in range(end):
            state = route[:pos] + (MASK,) * (end - pos) + route[end:]
            if state not in reachable:
                reachable[state] = predict([state])[0] > 0
            if not reachable[state]:
                break
        else:
            count += 1
    return count


def spatial_planes(walls, states, start, goal):
    """Replay each fixed-ending prefix, retaining the visited cells before any invalid move."""
    batch = len(states)
    device = states.device
    walls = walls.reshape(batch, MODEL_SIDE ** 2).bool()
    directions = torch.tensor(DELTAS, device=device)
    action = states < len(ACTIONS)
    motion = directions[states.clamp_max(len(ACTIONS) - 1)] * action.unsqueeze(-1)
    positions = start[:, None] + motion.cumsum(dim=1)
    flat = (positions[..., 0] * MODEL_SIDE + positions[..., 1]).clamp(0, MODEL_SIDE ** 2 - 1)
    goal_flat = goal[:, 0] * MODEL_SIDE + goal[:, 1]
    on_board = ((positions >= 0) & (positions < MODEL_SIDE)).all(dim=-1)
    hit_goal = action & (positions == goal[:, None]).all(dim=-1)
    previous_goal = hit_goal.cumsum(dim=1) - hit_goal.long() > 0
    illegal = action & (~on_board | walls.gather(1, flat) | previous_goal)
    valid_step = action & (illegal.cumsum(dim=1) == 0)
    previous = valid_step.sum(dim=1, keepdim=True)
    start_flat = start[:, 0] * MODEL_SIDE + start[:, 1]
    current_flat = torch.where(previous[:, 0] > 0, flat.gather(1, (previous - 1).clamp_min(0))[:, 0], start_flat)
    current = torch.zeros_like(walls).scatter_(1, current_flat[:, None], True)
    visited = torch.zeros_like(walls)
    visited.scatter_(1, torch.where(valid_step, flat, start_flat[:, None]), True)
    goals = torch.zeros_like(walls).scatter_(1, goal_flat[:, None], True)
    left = (states == MASK).sum(dim=1)
    alive = ~illegal.any(dim=1) & ((current_flat == goal_flat) == (left == 0))
    return torch.stack((walls, current, visited, goals,
                        (left.float() / MODEL_HORIZON)[:, None].expand_as(walls),
                        alive[:, None].expand_as(walls)), dim=1).reshape(batch, 6, MODEL_SIDE, MODEL_SIDE)


class ResidualBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
                                    nn.Conv2d(32, 32, 3, padding=1))

    def forward(self, hidden):
        return F.relu(hidden + self.layers(hidden))


class ValueNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(6, 32, 3, padding=1)
        self.blocks = nn.Sequential(*(ResidualBlock() for _ in range(6)))
        self.head = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, planes):
        hidden = self.blocks(F.relu(self.stem(planes.contiguous(memory_format=torch.channels_last))))
        pooled = torch.cat((hidden.amax(dim=(2, 3)), hidden.mean(dim=(2, 3))), dim=1)
        return self.head(pooled).squeeze(1)


class Learned:
    def __init__(self, board, model):
        self.device = next(model.parameters()).device
        self.walls = torch.tensor([board.features()], device=self.device)
        self.start = torch.tensor([board.maze.start], device=self.device)
        self.goal = torch.tensor([board.maze.goal], device=self.device)
        self.model = model

    @torch.inference_mode()
    def __call__(self, states):
        tokens = torch.tensor(states, device=self.device)
        size = len(states)
        planes = spatial_planes(self.walls.expand(size, -1), tokens,
                                self.start.expand(size, -1), self.goal.expand(size, -1))
        logits = self.model(planes)
        return logits.double().sigmoid().clamp_min(torch.finfo(torch.float64).tiny).tolist()


@dataclass(frozen=True)
class PotentialSpec:
    name: str
    depth: int = 0
    sigma: float = 0.0
    q: float = 0.0
    samples: int = 0
    beta: float = 1.0

    def bind(self, board, proposal, endings, exact, learned):
        if self.samples:
            return Learned(board, learned[self.samples])
        if self.name == "exact":
            return exact.values
        if self.name == "const":
            return lambda states: [1.0] * len(states)
        if self.name.startswith("lookahead"):
            unbilled = Proposal(proposal.model, board, proposal.calls, row_counter="lookahead_rows")
            return Lookahead(board, unbilled, endings, self.depth)
        if self.beta != 1:
            return lambda states: [exact(state) ** self.beta for state in states]
        return Noisy(board, exact, self.sigma, self.q)


LEARNED_SIZES = (10_000, 100_000, 1_000_000)
PILOT_LEARNED_SIZES = (16, 32, 64)
EXACT = PotentialSpec("exact")
CONST = PotentialSpec("const")
PILOT_LOOKAHEAD_TIMING = PotentialSpec("lookahead-8", depth=8)
PILOT_POTENTIALS = (PILOT_LOOKAHEAD_TIMING, EXACT, CONST,
                    *(PotentialSpec(f"lookahead-{h}", depth=h) for h in (0, 2, 4)),
                    *(PotentialSpec(f"noisy-s{s:g}-q{q:g}", sigma=s, q=q)
                      for s, q in ((0.25, 0), (1, 0), (1, 0.05), (1, 0.2), (2, 0))),
                    *(PotentialSpec(f"learned-{n}", samples=n) for n in PILOT_LEARNED_SIZES),
                    PotentialSpec("miscal-beta2", beta=2))
FULL_POTENTIALS = (
    EXACT, CONST,
    *(PotentialSpec(f"lookahead-{h}", depth=h) for h in (0, 1, 2, 4, 8)),
    *(PotentialSpec(f"noisy-s{s:g}-q{q:g}", sigma=s, q=q)
      for s in (0.25, 0.5, 1, 2) for q in (0, 0.01, 0.05, 0.2)),
    *(PotentialSpec(f"learned-{n}", samples=n) for n in LEARNED_SIZES),
    *(PotentialSpec(f"miscal-beta{beta:g}", beta=beta) for beta in (0.5, 2)),
)


def ranks(values):
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[inverse]


def spearman(values, other):
    left, right = ranks(values), ranks(other)
    if len(left) < 2 or not np.ptp(left) or not np.ptp(right):
        return None
    return 1.0 if np.array_equal(left, right) else float(np.corrcoef(left, right)[0, 1])


def auc_score(values, positives):
    n_positive = int(positives.sum())
    n_negative = len(positives) - n_positive
    if not n_positive or not n_negative:
        return None
    return float((ranks(values)[positives].sum() - n_positive * (n_positive + 1) / 2)
                 / (n_positive * n_negative))


def potential_error(predict, families, *, w=None):
    """Estimate sibling discrepancies and the whole-law likelihood ratio on π draws."""
    epsilon, mismatch = [], []
    comparisons, auc_sum, false_zeros, positives = 0, 0.0, 0, 0
    all_exact, all_values, log_ratio = [], [], defaultdict(float)
    states = list(dict.fromkeys(state for _, children, _, terminal, _, _ in families
                                if not terminal for state in children))
    predictions = {}
    for start in range(0, len(states), 128):
        batch = states[start:start + 128]
        predictions.update(zip(batch, predict(batch)))
    dead_root = False
    seen_draws = set()
    for probs, children, exact, terminal, choice, draw in families:
        values = np.asarray(exact if terminal else [predictions[child] for child in children], dtype=float)
        exact = np.asarray(exact, dtype=float)
        true_weights, estimated = np.asarray(probs) * exact, np.asarray(probs) * values
        true_weights /= true_weights.sum()
        mass = estimated.sum()
        estimated = estimated / mass if mass else estimated
        if draw not in seen_draws:
            dead_root = mass == 0
            seen_draws.add(draw)
        log_ratio[draw] += log(estimated[choice]) - log(true_weights[choice]) if estimated[choice] else -np.inf
        epsilon.append(float(np.abs(true_weights - estimated).sum() / 2) if mass else 1.0)
        retained = (true_weights == 0) | (estimated > 0)
        remaining = true_weights[retained]
        if remaining.any():
            mismatch.append(float(np.abs(remaining / remaining.sum() - estimated[retained]).sum() / 2))
        if terminal:
            continue
        feasible = exact > 0
        n_positive = int(feasible.sum())
        n_pairs = n_positive * (len(feasible) - n_positive)
        if n_pairs:
            auc_sum += n_pairs * auc_score(values, feasible)
            comparisons += n_pairs
        positives += n_positive
        false_zeros += int((values[feasible] == 0).sum())
        all_exact.extend(exact)
        all_values.extend(values)

    ratios = np.asarray(list(log_ratio.values()))
    e = float(-np.expm1(np.minimum(ratios, 0)).mean())
    d = float(-np.expm1(np.minimum(ratios - np.log1p(-w), 0)).mean()) if w is not None and w < 1 else None
    return dict(e=e, w=w, d=d, m=float(np.isneginf(ratios).mean()), dead_root=dead_root,
                epsilon=float(np.mean(epsilon)), epsilon_mis=float(np.mean(mismatch)) if mismatch else None,
                epsilon_mis_parents=len(mismatch), sibling_auc=auc_sum / comparisons if comparisons else None,
                child_false_zero_rate=false_zeros / positives if positives else None,
                spearman=spearman(all_exact, all_values), parents=len(epsilon),
                sibling_pairs=comparisons, positive_children=positives, pi_draws=len(ratios))


def law_diagnostics(board, proposal, endings, exact, learned, spec, families, draws=256):
    from .samplers import Task, draw_plugin

    predict = spec.bind(board, proposal, endings, exact, learned)
    calls = Accounting((10 ** 12,))
    task = Task(board, calls, predict)
    rng = Random(f"maze-v3/plugin-diag/{board.key}")
    failures = sum(draw_plugin(task, proposal, endings, rng) is None for _ in range(draws))
    return dict(**potential_error(predict, families, w=failures / draws), plugin_draws=draws)
