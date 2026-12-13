"""Cost calibration and exact conditional L2R likelihood on enumerated supports."""

import math
from collections import defaultdict
from statistics import median
from time import perf_counter

import torch

from ..task import ACTIONS, EOS
from .samplers import Proposal, end_distribution, fixed_ending


@torch.inference_mode()
def l2r_target(model, board, routes):
    if routes is None:
        return None
    proposal = Proposal(model, board)
    ends, weights = end_distribution(board, proposal)
    prior = dict(zip(ends, weights))
    by_end = defaultdict(list)
    for route in routes:
        by_end[route.index(EOS)].append(route)
    log_likelihood = {}
    for end, group in by_end.items():
        ending = fixed_ending(board.horizon, end)
        previous = {(): math.log(prior[end])}
        for pos in range(end):
            edges = defaultdict(set)
            for route in group:
                edges[route[:pos]].add(route[pos])
            parents = list(edges)
            current = {}
            for start in range(0, len(parents), 256):
                batch = parents[start:start + 256]
                states = [prefix + ending[pos:] for prefix in batch]
                logits = proposal.logits_batch([""] * len(batch), states)
                log_probs = logits[:, pos, :len(ACTIONS)].double().log_softmax(-1).tolist()
                for prefix, row in zip(batch, log_probs):
                    for token in edges[prefix]:
                        current[(*prefix, token)] = previous[prefix] + row[token]
            previous = current
        log_likelihood.update((route, previous[route[:end]]) for route in group)
    peak = max(log_likelihood.values())
    likelihoods = {route: math.exp(value - peak) for route, value in log_likelihood.items()}
    normalizer = sum(likelihoods.values())
    return {route: value / normalizer for route, value in likelihoods.items()}


@torch.inference_mode()
def model_seconds_per_row(model, board, states):
    proposal = Proposal(model, board)
    proposal.logits_batch([""], [states[0]])
    timings = []
    for start in range(0, min(24, len(states)), 8):
        batch = states[start:start + 8]
        since = perf_counter()
        for state in batch:
            proposal.logits_batch([""], [state])
        timings.append((perf_counter() - since) / len(batch))
    return median(timings)


def value_seconds_per_row(predict, states):
    predict(states[:4])
    timings = []
    for start in range(4, len(states), 6):
        batch = states[start:start + 6]
        since = perf_counter()
        predict(batch)
        timings.append((perf_counter() - since) / len(batch))
    return median(timings)
