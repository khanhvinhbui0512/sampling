"""Maze adapters and streams evaluated under a single call ledger."""

import math
from collections import Counter
from random import Random
from time import perf_counter

import torch

from src.algorithms.cars import sample_cars
from src.algorithms.smc import resampling_indices
from src.algorithms.vgb import sample_vgb
from src.algorithms.vgb_momentum import sample_vgb_momentum

from ..task import ACTIONS, EOS, MASK, PAD, CompletionValue
from .accounting import Accounting, BudgetExhausted
from .boards import MODEL_HORIZON, encode


CONTROL_ARMS = ("base_exclusion", "l2r_exclusion", "cars_terminal")
GUIDED_ARMS = ("plugin", "plugin_exclusion", "bon", "vgb", "vgb_momentum", "smc", "cars_pruning")
EXACT_ARM = "exact_sampler"
POPULATION = 4
CACHE_ONLY_LIMIT = 64


class Proposal:
    mask_id = MASK
    eos_id = EOS
    decode_state = staticmethod(encode)

    def __init__(self, model, board, calls=None):
        self.model = model
        self.calls = calls
        self.device = next(model.parameters()).device
        self.grid = torch.tensor([board.features()], device=self.device)
        self.horizon = board.horizon

    def logits_batch(self, prompts, states):
        if self.calls is not None:
            self.calls.charge("model_nfe", len(states))
        tokens = [tuple(state) + (PAD,) * (MODEL_HORIZON - self.horizon) for state in states]
        tokens = torch.tensor(tokens, device=self.device)
        logits = self.model(self.grid.expand(len(states), -1), tokens)
        return logits[:, :self.horizon].to(device="cpu", dtype=torch.float32)


class CarsProposal(Proposal):
    def logits_batch(self, prompts, states):
        clean = super().logits_batch(prompts, states)
        return torch.nn.functional.pad(clean, (0, 1), value=-math.inf)


class Task:
    VERIFIER_VALUE_FLOOR = 0.0

    def __init__(self, board, calls, predict):
        self.board = board
        self.calls = calls
        self.predict = predict

    def default_length(self, example):
        return self.board.horizon

    def make_prompt(self, example):
        return ""

    def initial_state(self, example=None, harness=None):
        return [MASK] * self.board.horizon

    def cars_context_key(self, example, harness):
        return self.board.key

    def grade(self, state):
        if MASK in state:
            raise ValueError("Terminal grading requires a fully revealed route.")
        self.calls.charge("terminal_checks")
        return self.board.maze.score(state)[1]

    def reward_state(self, example, state, harness):
        return float(self.grade(state))

    def values(self, examples, states, harness):
        # Generic VGB obtains its leaf grades through reward_state. The other
        # maze arms also use this adapter for mixtures of partials and leaves.
        partial = [(index, state) for index, state in enumerate(states) if MASK in state]
        values = [0.0] * len(states)
        if partial:
            self.calls.charge("value_calls", len(partial))
            predictions = self.predict([state for _, state in partial])
            if len(predictions) != len(partial) or any(not math.isfinite(v) or v < 0 for v in predictions):
                raise ValueError("Expected one finite nonnegative potential per partial state.")
            for (index, _), value in zip(partial, predictions):
                values[index] = value
        for index, state in enumerate(states):
            if MASK not in state:
                values[index] = float(self.grade(state))
        return values


class PruningTask(Task):
    def cars_token_mask(self, example, state, harness, position):
        if state.count(MASK) == 1:
            return None
        children = extensions(state, position, range(MASK))
        return [*(value > 0 for value in self.values(None, children, harness)), False]


def extensions(state, position, tokens):
    return [(*state[:position], token, *state[position + 1:]) for token in tokens]


def categorical(weights, rng):
    return rng.choices(range(len(weights)), weights=weights, k=1)[0]


def positions(state):
    return [pos for pos, token in enumerate(state) if token == MASK]


def draw_base(task, proposal, rng, excluded):
    state = task.initial_state()
    order = positions(state)
    rng.shuffle(order)
    for pos in order:
        children = extensions(state, pos, range(MASK))
        weights = proposal.logits_batch([""], [state])[0, pos].softmax(-1).tolist()
        if pos == order[-1]:
            weights = [p if child not in excluded else 0.0 for p, child in zip(weights, children)]
        if not any(weights):
            return None
        state = children[categorical(weights, rng)]
    return state if task.grade(state) else None


def end_distribution(board, proposal):
    endings = list(range(board.shortest, board.horizon, 2))
    state = [MASK] * board.horizon
    logits = proposal.logits_batch([""], [state])[0]
    weights = logits.log_softmax(-1)[endings, EOS].double().softmax(0).tolist()
    return endings, weights


def fixed_ending(horizon, end):
    return (MASK,) * end + (EOS,) + (PAD,) * (horizon - end - 1)


def draw_l2r(task, proposal, rng, excluded):
    ends, weights = end_distribution(task.board, proposal)
    end = ends[categorical(weights, rng)]
    state = fixed_ending(task.board.horizon, end)
    for pos in range(end):
        children = extensions(state, pos, range(len(ACTIONS)))
        weights = proposal.logits_batch([""], [state])[0, pos, :len(ACTIONS)].double().softmax(0).tolist()
        if pos == end - 1:
            weights = [p if c not in excluded else 0.0 for p, c in zip(weights, children)]
        if not any(weights):
            return None
        state = children[categorical(weights, rng)]
    return state if task.grade(state) else None


def draw_plugin(task, proposal, rng, excluded):
    state = task.initial_state()
    order = positions(state)
    rng.shuffle(order)
    for pos in order:
        children = extensions(state, pos, range(MASK))
        logits = proposal.logits_batch([""], [state])[0, pos].double()
        values = task.values(None, children, proposal)
        scores = [float(logit) + math.log(value) if value > 0 and child not in excluded else -math.inf
                  for child, logit, value in zip(children, logits.tolist(), values)]
        peak = max(scores)
        if peak == -math.inf:
            return None
        state = children[categorical([math.exp(score - peak) for score in scores], rng)]
    # The selected last child already received its exact grade in Task.values.
    return state


class ExactSampler:
    def __init__(self, task):
        self.task = task
        self.exact = CompletionValue(task.board.maze)
        self.excluded_prefixes = Counter()

    def draw(self, rng):
        task = self.task
        root = task.board.maze.start
        horizon = task.board.horizon
        state = (MASK,) * horizon
        for pos in range(horizon):
            children = extensions(state, pos, range(MASK))
            if pos + 1 < horizon:
                task.calls.charge("value_calls", len(children))
                counts = [self.exact.count(root, child) for child in children]
            else:
                counts = [int(task.grade(child)) for child in children]
            weights = [count - self.excluded_prefixes[child[:pos + 1]]
                       for count, child in zip(counts, children)]
            if sum(weights) == 0:
                return None
            draw = rng.randrange(sum(weights))
            for child, weight in zip(children, weights):
                if draw < weight:
                    state = child
                    break
                draw -= weight
        for end in range(1, horizon + 1):
            self.excluded_prefixes[state[:end]] += 1
        return state


def reveal_batch(proposal, states, rng):
    logits = proposal.logits_batch([""] * len(states), states)
    next_states = []
    for row, state in enumerate(states):
        pos = rng.choice(positions(state))
        token = categorical(logits[row, pos].softmax(-1).tolist(), rng)
        next_states.append((*state[:pos], token, *state[pos + 1:]))
    return next_states


def draw_bon(task, proposal, rng):
    states = [task.initial_state() for _ in range(POPULATION)]
    for _ in range(task.board.horizon - 1):
        states = reveal_batch(proposal, states, rng)
    values = task.values(None, states, proposal)
    best = max(range(len(states)), key=values.__getitem__)
    state, = reveal_batch(proposal, [states[best]], rng)
    return state if task.grade(state) else None


def draw_smc(task, proposal, rng):
    """Use the base reveal proposal and SMC's systematic resampling kernel."""
    states = [task.initial_state() for _ in range(POPULATION)]
    floor = 1e-100
    previous = torch.tensor(task.values(None, states, proposal), dtype=torch.float64).clamp_min(floor).log()
    weights = torch.zeros_like(previous)
    for step in range(task.board.horizon):
        states = reveal_batch(proposal, states, rng)
        values = torch.tensor(task.values(None, states, proposal), dtype=torch.float64)
        terminal = step + 1 == task.board.horizon
        current = values.log() if terminal else values.clamp_min(floor).log()
        weights += current - previous
        if terminal:
            if not torch.isfinite(weights).any():
                return None
            return states[categorical(weights.softmax(0).tolist(), rng)]
        ess = float(weights.softmax(0).square().sum().reciprocal())
        if ess < 0.5 * len(states):
            selected = resampling_indices(weights, "systematic")
            states = [states[index] for index in selected.tolist()]
            current = current[selected]
            weights.zero_()
        previous = current


def draw_vgb(task, proposal, arm):
    sample = sample_vgb if arm == "vgb" else sample_vgb_momentum
    options = dict(terminal_keep_best=True, terminal_force_complete=False, stop_on_eos=False,
                   max_steps=2 * task.board.horizon, L_f=2, L_b=2, K="all", B=1,
                   gamma=1.0, up_prob=0.25, chi=1.0, value_eps=1e-100)
    options["lambda"] = 1.0
    result, = sample(proposal, task, [{}], verifier=task, config=options)
    return result["state"] if result["stats"]["accepted"] else None


@torch.inference_mode()
def run_stream(model, board, predict, arm, seed, budgets, verifier_weight, target=None):
    torch.manual_seed(seed)
    rng = Random(seed)
    oracle_only = arm == EXACT_ARM
    calls = Accounting(budgets, verifier_weight, oracle_only=oracle_only)
    is_cars = arm in {"cars_terminal", "cars_pruning"}
    task_type = PruningTask if arm == "cars_pruning" else Task
    task = task_type(board, calls, predict)
    harness_type = CarsProposal if is_cars else Proposal
    proposal = None if oracle_only else harness_type(model, board, calls)
    exact = ExactSampler(task) if oracle_only else None
    trie = {}
    cache_only = 0
    started = perf_counter()
    stop = "budget"
    try:
        while True:
            before = calls.counts["model_nfe"]
            exhausted = False
            if oracle_only:
                route = exact.draw(rng)
                exhausted = route is None
            elif arm == "plugin_exclusion":
                route = draw_plugin(task, proposal, rng, calls.routes)
            elif arm == "plugin":
                # Same plug-in sampler without exclusion: the like-for-like control for VGB/SMC/BoN.
                route = draw_plugin(task, proposal, rng, ())
            elif arm == "base_exclusion":
                route = draw_base(task, proposal, rng, calls.routes)
            elif arm == "l2r_exclusion":
                route = draw_l2r(task, proposal, rng, calls.routes)
            elif arm == "bon":
                route = draw_bon(task, proposal, rng)
            elif arm == "smc":
                route = draw_smc(task, proposal, rng)
            elif is_cars:
                result, = sample_cars(
                    proposal, task, [{}], trie_cache=trie,
                    config=dict(stop_on_eos=False, prune_terminal_tokens=False,
                                max_steps=4 * board.horizon,
                                max_nfe=budgets[-1] - before),
                )
                stats = result["stats"]
                if stats["nfe"] != calls.counts["model_nfe"] - before:
                    raise RuntimeError("CARS model NFE disagrees with the call ledger.")
                exhausted = stats["exhausted"]
                route = result["state"] if stats["accepted"] else None
                if stats["budget_exhausted"] and calls.counts["model_nfe"] == budgets[-1] and route is None:
                    break
            else:
                if arm not in {"vgb", "vgb_momentum"}:
                    raise ValueError(f"Unknown arm {arm}.")
                route = draw_vgb(task, proposal, arm)
            if exhausted and route is None:
                stop = "support_exhausted"
                break
            calls.record(route)
            if oracle_only and len(calls.routes) == board.n_valid:
                stop = "support_exhausted"
                break
            if is_cars:
                cache_only = cache_only + 1 if calls.counts["model_nfe"] == before else 0
                if cache_only >= CACHE_ONLY_LIMIT:
                    stop = "cache_only_limit"
                    break
    except BudgetExhausted:
        pass
    points = calls.curves(board, target)
    if oracle_only:
        # With a free exact oracle this arm exhausts the support at zero model NFE.
        points.extend(dict(cost_mode="model", verifier_weight=0.0, budget=budget, spent=0.0,
                           model_nfe=0, value_calls=None, terminal_checks=None, valid=None, failed=None,
                           distinct=board.n_valid, coverage=1.0, duplicate_share=None,
                           failure_share=None, tv_uniform=None, tv_l2r=None, analytic=True)
                      for budget in budgets)
    return dict(curve=points, counts=calls.counts, wall_seconds=perf_counter() - started, stop=stop)
