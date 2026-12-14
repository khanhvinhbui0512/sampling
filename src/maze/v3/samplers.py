"""L2R samplers with one length root and a common exact terminal rule."""

import math
from collections import Counter
from random import Random
from time import perf_counter

import torch

from src.algorithms.algorithm_utils import sample_grouped_choices
from src.algorithms.cars import _TrieNode, _initialize_node, _update_trie
from src.algorithms.smc import resampling_indices
from src.algorithms.vgb_terminal import directed_choices

from ..task import ACTIONS, MASK
from .accounting import Accounting, BudgetExhausted
from .evaluation import Proposal, fixed_ending


CONTROL_ARMS = ("l2r_exclusion", "cars_terminal")
REFERENCE_ARMS = ("plugin", "plugin_exclusion", *CONTROL_ARMS, "cars_pruning", "smc_clone")
SMC_ARMS = ("smc4", "smc16", "smc64")
CORRECTION_ARMS = (*SMC_ARMS, "vgb", "vgb_momentum")
GUIDED_ARMS = ("plugin", "plugin_exclusion", *CORRECTION_ARMS, "smc_clone", "cars_pruning")


class Task:
    def __init__(self, board, calls, predict):
        self.board = board
        self.calls = calls
        self.predict = predict
        self.root = (MASK,) * board.horizon
        self.value_cache = {}
        self.terminal_cache = {}

    def grade(self, state):
        state = tuple(state)
        if MASK in state:
            raise ValueError("Terminal grading requires a fully revealed route.")
        if state not in self.terminal_cache:
            self.calls.charge("terminal_checks")
            self.terminal_cache[state] = self.board.maze.score(state)[1]
        return self.terminal_cache[state]

    def reward_state(self, example, state, harness):
        return float(self.grade(state))

    def values(self, states):
        values = [None] * len(states)
        partials = {}
        for idx, state in enumerate(states):
            if MASK not in state:
                values[idx] = float(self.grade(state))
            elif state in self.value_cache:
                values[idx] = self.value_cache[state]
            else:
                partials.setdefault(state, []).append(idx)
        if partials:
            inputs = list(partials)
            self.calls.charge("value_calls", len(inputs))
            predictions = self.predict(inputs)
            if len(predictions) != len(inputs) or any(not math.isfinite(v) or v < 0 for v in predictions):
                raise ValueError("Expected one finite nonnegative potential per partial state.")
            for state, value in zip(inputs, predictions):
                self.value_cache[state] = value
                for idx in partials[state]:
                    values[idx] = value
        return values


def categorical(weights, rng):
    return rng.choices(range(len(weights)), weights=weights, k=1)[0]


def families(proposal, root, endings, states):
    """Yield (children, base probabilities) for each parent in batch order."""
    action_probs = iter(proposal.action_probs([state for state in states if state != root]))
    for state in states:
        if state == root:
            yield tuple(fixed_ending(len(root), end) for end, _ in endings), tuple(p for _, p in endings)
        else:
            pos = state.index(MASK)
            yield tuple(state[:pos] + (t,) + state[pos + 1:] for t in range(len(ACTIONS))), next(action_probs)


def weighted_family(task, proposal, endings, state, *, guided=True, excluded=()):
    (children, probabilities), = families(proposal, task.root, endings, [state])
    if guided or MASK not in children[0]:
        values = task.values(children)
    else:
        values = [1.0] * len(children)
    weights = [p * v if child not in excluded else 0.0
               for p, v, child in zip(probabilities, values, children)]
    return children, values, weights


def draw_plugin(task, proposal, endings, rng, *, guided=True, excluded=()):
    state = task.root
    while MASK in state:
        children, _, weights = weighted_family(task, proposal, endings, state, guided=guided, excluded=excluded)
        if not any(weights):
            return None
        task.calls.reveal()
        state = children[categorical(weights, rng)]
    return state


def diagnostic_families(board, proposal, endings, exact, draws=256):
    root = exact.root
    rng = Random(f"maze-v3/diagnostics/{board.key}")
    observed = {}
    for draw in range(draws):
        state = root
        while MASK in state:
            if state not in observed:
                (children, probabilities), = families(proposal, root, endings, [state])
                terminal = MASK not in children[0]
                observed[state] = (probabilities, children, exact.values(children), terminal)
            probabilities, children, values, terminal = observed[state]
            choice = categorical([p * v for p, v in zip(probabilities, values)], rng)
            yield probabilities, children, values, terminal, choice, draw
            state = children[choice]


def draw_smc(task, proposal, endings, rng, size, *, fidelity_rng=None, particle_rngs=None, clone=False):
    """Record coverage events as they occur and optionally emit one weighted leaf."""
    if particle_rngs is None:
        particle_rngs = [Random(rng.getrandbits(64)) for _ in range(size)]
    states = [task.root] * size
    values = [1.0] * size
    log_weights = torch.zeros(size, dtype=torch.float64)
    calls = task.calls
    while True:
        active = [i for i, state in enumerate(states) if state is not None and MASK in state]
        if not active:
            break
        calls.interrupted_failures = len(active)
        groups = list(families(proposal, task.root, endings, [states[i] for i in active]))
        scores = iter(task.values([state for children, _ in groups for state in children]))
        steps = []
        for children, probabilities in groups:
            child_values = [next(scores) for _ in children]
            weights = [p * v for p, v in zip(probabilities, child_values)]
            steps.append((child_values, weights, sum(weights)))
        reveals = sum(total > 0 for _, _, total in steps)
        if reveals:
            calls.reveal(reveals)
        for i, (children, _), (child_values, weights, total) in zip(active, groups, steps):
            if total == 0:
                states[i] = None
                log_weights[i] = -math.inf
                calls.failed += 1
                continue
            choice = categorical(weights, particle_rngs[i])
            child = children[choice]
            states[i] = child
            if not clone:
                log_weights[i] += math.log(total) - math.log(values[i])
            values[i] = child_values[choice]
            if MASK not in child:
                calls.record_completion(child)
        unfinished = [i for i, state in enumerate(states) if state is not None and MASK in state]
        if not unfinished:
            break
        if clone:
            for i, state in enumerate(states):
                if state is None:
                    donor = rng.choice(unfinished)
                    states[i], values[i], log_weights[i] = states[donor], values[donor], 0
        else:
            ess = float(log_weights.softmax(0).square().sum().reciprocal())
            if ess < size / 2:
                selected = resampling_indices(log_weights, "systematic").tolist()
                states = [states[i] for i in selected]
                values = [values[i] for i in selected]
                log_weights.zero_()
    live = [i for i, state in enumerate(states) if state is not None and MASK not in state]
    if fidelity_rng is not None and live:
        choice = categorical(log_weights[live].softmax(0).tolist(), fidelity_rng)
        return states[live[choice]]
    return None


class VGBChain:
    """λ=0 state-value VGB on the prefix tree, optionally lifted by momentum."""

    def __init__(self, task, proposal, endings, momentum):
        self.task = task
        self.proposal = proposal
        self.endings = endings
        self.momentum = momentum
        self.path = [(task.root, 1.0)]
        self.direction = "down"
        self.stuck = False
        self.previous_leaf = None
        self.previous_leaf_depth = None
        self.shallowest = None

    def step(self):
        calls = self.task.calls
        calls.charge("decisions")
        state, current = self.path[-1]
        fwd, bwd = [], []
        if MASK in state:
            children, values, weights = weighted_family(self.task, self.proposal, self.endings, state)
            fwd = [dict(kind="forward", state=child, weight=weight, state_value=value)
                   for child, value, weight in zip(children, values, weights) if weight > 0]
        if len(self.path) > 1:
            bwd = [dict(kind="backward", state=self.path[-2][0], weight=current)]
        choices = fwd + bwd
        if not choices:
            self.stuck = True
            return None
        if self.momentum:
            choices = directed_choices(self.direction, state, fwd, sum(x["weight"] for x in fwd),
                                       bwd, current if bwd else 0.0, self.momentum)
        if choices:
            peak = max(choice["weight"] for choice in choices)
            choices = [{**choice, "weight": choice["weight"] / peak} for choice in choices]
        choice, = sample_grouped_choices([choices])
        if choice is None:
            self.direction = "up" if self.direction == "down" else "down"
        elif choice["kind"] == "switch_up":
            self.direction = "up"
        elif choice["kind"] == "switch_down":
            self.direction = "down"
        elif choice["kind"] == "backward":
            self.path.pop()
            if self.shallowest is not None:
                self.shallowest = min(self.shallowest, len(self.path) - 1)
        else:
            calls.reveal(decision=False)
            child = choice["state"]
            self.path.append((child, choice["state_value"]))
            if MASK not in child:
                depth = self.previous_leaf_depth - self.shallowest if self.shallowest is not None else None
                calls.record_excursion(child == self.previous_leaf, depth)
                self.previous_leaf = child
                self.previous_leaf_depth = self.shallowest = len(self.path) - 1
                return child
        return None


class CarsStream:
    """CARS trie over length followed by actions, with exact terminal siblings."""

    def __init__(self, task, proposal, endings, prune):
        self.task = task
        self.proposal = proposal
        self.endings = endings
        self.prune = prune
        self.root = _TrieNode()

    def draw(self, rng, max_steps):
        if self.root.log_mass() == -math.inf:
            return None, "support_exhausted"
        path = []
        state, node = self.task.root, self.root
        for _ in range(max_steps):
            if node.log_probs is None:
                (children, probabilities), = families(self.proposal, self.task.root, self.endings, [state])
                terminal = MASK not in children[0]
                node.states = children
                node.terminal = terminal
                node.log_probs = torch.tensor(probabilities, dtype=torch.float64).log()
                node.log_theta = torch.zeros_like(node.log_probs)
                if terminal:
                    padded = torch.nn.functional.pad(
                        node.log_probs, (0, MASK + 1 - len(children)), value=-math.inf,
                    )
                    _initialize_node(node, padded, self.task, self.proposal, None, state,
                                     state.index(MASK), dict(temperature=1.0, stop_on_eos=False,
                                                            prune_terminal_tokens=True, reward_threshold=1.0))
                    node.log_probs = node.log_probs[:len(children)]
                    node.log_theta = node.log_theta[:len(children)]
                    node.allowed = node.allowed[:len(children)]
                elif self.prune:
                    node.allowed = torch.tensor(self.task.values(children), dtype=torch.float64) > 0
                else:
                    node.allowed = torch.ones_like(node.log_probs, dtype=torch.bool)
            weights = (node.log_probs + node.log_theta).exp().tolist()
            if not any(weights):
                return None, "support_exhausted"
            self.task.calls.reveal()
            if node.terminal:
                # Retaining the rejected mass on the first visit preserves π.
                valid = [p if ok else 0.0 for p, ok in zip(weights, node.allowed)]
                valid_mass, total = sum(valid), sum(weights)
                if valid_mass and categorical((valid_mass, total - valid_mass), rng) == 0:
                    token = categorical(valid, rng)
                    _update_trie([*path, (node, token)], rejected=False)
                    return node.states[token], None
                invalid = [p if not ok else 0.0 for p, ok in zip(weights, node.allowed)]
                _update_trie([*path, (node, categorical(invalid, rng))], rejected=True)
                return None, None
            token = categorical(weights, rng)
            path.append((node, token))
            if not node.allowed[token]:
                _update_trie(path, rejected=True)
                return None, None
            state = node.states[token]
            node = node.children.setdefault(token, _TrieNode())
        return None, None


@torch.inference_mode()
def run_stream(model, board, spec, arm, seed, budgets, endings, exact, learned,
               *, particles=0, chains=1, chi=1.0, vgb_steps=8, fidelity=None, outputs=None):
    torch.manual_seed(seed)
    rng = Random(seed)
    fidelity_rng = Random(f"maze-v3/weighted-output/{seed}") if outputs is not None else None
    population = particles or (int(arm[3:]) if arm in SMC_ARMS else 0)
    calls = Accounting(budgets)
    calls.interrupted_failures = population or 1
    proposal = Proposal(model, board, calls)
    predict = None if arm in CONTROL_ARMS else spec.bind(board, proposal, endings, exact, learned)
    task = Task(board, calls, predict)
    calls.charge("model_nfe")  # Shared all-mask row, counted once per standalone stream.
    started, stop, n = perf_counter(), None, 0
    batches, current_batch = [], []
    cars = CarsStream(task, proposal, endings, arm == "cars_pruning") if arm.startswith("cars_") else None
    walkers = [VGBChain(task, proposal, endings, chi if arm == "vgb_momentum" else 0)
               for _ in range(chains)] if arm.startswith("vgb") else []
    walker = 0
    try:
        if cars is None or arm == "cars_pruning":
            guided = arm not in CONTROL_ARMS
            _, _, root_weights = weighted_family(task, proposal, endings, task.root, guided=guided)
            if not any(root_weights):
                calls.failed += population or 1
                stop = "zero_mass"
        while stop is None and (outputs is None or n < outputs):
            if walkers:
                # Schedule fixed windows round-robin; a window ends at a leaf or 8H decisions.
                chain = walkers[walker]
                walker = (walker + 1) % len(walkers)
                for _ in range(vgb_steps * board.horizon):
                    route = chain.step()
                    if route is not None or chain.stuck:
                        break
                if chain.stuck:
                    stop = "zero_mass"
                calls.record(route)
            elif cars is not None:
                route, stop = cars.draw(rng, 4 * board.horizon)
                if stop is None:
                    calls.record(route)
            elif population:
                route = draw_smc(task, proposal, endings, rng, population, fidelity_rng=fidelity_rng,
                                 clone=arm == "smc_clone")
            elif arm in REFERENCE_ARMS:
                route = draw_plugin(task, proposal, endings, rng, guided=arm != "l2r_exclusion",
                                    excluded=calls.routes if arm.endswith("_exclusion") else ())
                calls.record(route)
            else:
                raise ValueError(f"Unknown arm {arm}.")
            if outputs is not None and route is not None:
                calls.fidelity_routes[route] += 1
                n += 1
                if walkers:
                    current_batch.append(route)
                    if len(current_batch) == min(32, outputs):
                        batches.append(fidelity.metrics(Counter(current_batch), len(current_batch)))
                        current_batch.clear()
    except BudgetExhausted:
        stop = "budget"
    if outputs is not None and budgets and calls.counts["reveals"] == budgets[-1]:
        stop = "budget"
    result = dict(counts=calls.counts, stop=stop or "outputs", valid=calls.valid, failed=calls.failed,
                  wall_seconds=perf_counter() - started)
    if outputs is None:
        result["curve"] = calls.curves(board)
    else:
        if current_batch:
            batches.append(fidelity.metrics(Counter(current_batch), len(current_batch)))
        metrics = {} if walkers else fidelity.metrics(calls.fidelity_routes, n)
        result.update(fidelity_n=n, matched=n == outputs and stop is None,
                      reveals_per_output=calls.counts["reveals"] / n if n else None,
                      decisions_per_output=calls.counts["decisions"] / n if n else None,
                      model_nfe_per_output=calls.counts["model_nfe"] / n if n else None,
                      value_calls_per_output=calls.counts["value_calls"] / n if n else None,
                      batch_means={key: sum(values) / len(values) for key in ("collision_ratio", "tv_relative")
                                   if (values := [batch[key] for batch in batches if batch.get(key) is not None])},
                      **metrics)
    return result
