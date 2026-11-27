"""Coverage-oriented search on a shared tree of masked QM9 states."""

from dataclasses import dataclass
import math

import torch

from .algorithm_utils import initial_states_and_prompts, logits, masked_positions
from .config import tree_backtrack_config


@dataclass(frozen=True)
class _Edge:
    parent: tuple
    value: float
    token: int
    support_size: int


class _Tree:
    def __init__(self, root, prompt, harness, task, verifier, config):
        self.root = root
        self.num_masks = root.count(harness.mask_id)
        self.prompt = prompt
        self.harness = harness
        self.task = task
        self.verifier = verifier
        self.cfg = config
        self.model_cache = {}
        self.value_cache = {}
        self.closed = {}  # state -> tokens whose entire subtree has been visited
        self.seen_molecules = set()
        self.exhausted = False

    def _proposal(self, state, stats):
        if state in self.model_cache:
            stats["model_cache_hits"] += 1
            return self.model_cache[state]
        mask = self.harness.mask_id
        positions = masked_positions(state, mask)
        scores = logits(self.harness, [self.prompt], [state])[0]
        stats["nfe"] += 1
        scores = scores[positions].detach().to(device="cpu", dtype=torch.float64)
        scores[:, mask] = -math.inf
        if scores.isnan().any() or scores.isposinf().any() or not scores.isfinite().any(dim=1).all():
            raise ValueError("Tree-Backtrack requires non-mask model mass at every masked position")
        # Center before scaling. Position ties go to the lowest masked index.
        scores -= scores.amax(dim=1, keepdim=True)
        log_probs = (scores / self.cfg["temperature"]).log_softmax(dim=1)
        index = int(log_probs.amax(dim=1).argmax())
        distribution = log_probs[index].tolist()
        support = [(token, log_p) for token, log_p in enumerate(distribution) if math.isfinite(log_p)]
        support.sort(key=lambda item: -item[1])  # Stable token-ID tie break.
        proposal = positions[index], support
        if self.cfg["cache"]:
            self.model_cache[state] = proposal
        return proposal

    def _values(self, example, states, stats):
        # A shortlist contains distinct children. Only missing rows enter the batch.
        values = [self.value_cache.get(state) for state in states]
        missing = [i for i, value in enumerate(values) if value is None]
        stats["verifier_cache_hits"] += len(states) - len(missing)
        if missing:
            predictions = self.verifier.values(
                [example] * len(missing), [states[i] for i in missing], self.harness
            )
            if len(predictions) != len(missing):
                raise ValueError("Tree-Backtrack verifier returned the wrong number of values")
            stats["verifier_batches"] += 1
            stats["verifier_nfe"] += len(missing)
            for i, prediction in zip(missing, predictions):
                value = float(prediction)
                if not math.isfinite(value) or value < 0:
                    raise ValueError("Tree-Backtrack verifier values must be finite and nonnegative")
                values[i] = value
                if self.cfg["cache"]:
                    self.value_cache[states[i]] = value
        return values

    def _reveal(self, example, state, value, avoid, stats):
        pos, support = self._proposal(state, stats)
        closed = self.closed.get(state, ())
        stats["excluded_tokens"] += len(closed)
        candidates = [(token, log_p) for token, log_p in support if token != avoid and token not in closed]
        candidates = candidates[:self.cfg["shortlist"]]
        children = [state[:pos] + (token,) + state[pos + 1:] for token, _ in candidates]
        values = self._values(example, children, stats)
        weights = torch.tensor([log_p + math.log(max(v, 1e-8))
                                for (_, log_p), v in zip(candidates, values)], dtype=torch.float64)
        i = int(torch.multinomial(weights.softmax(0), 1))
        edge = _Edge(state, value, candidates[i][0], len(support))
        return edge, children[i], values[i]

    def _close_leaf(self, path):
        # The path includes the full model support size before any shortlist or
        # temporary detour. A low value alone never closes an edge.
        for edge in reversed(path):
            closed = self.closed.setdefault(edge.parent, set())
            closed.add(edge.token)
            if len(closed) < edge.support_size:
                return
        self.exhausted = True

    def _anchor(self, path, value, failed_leaf, remaining_moves):
        best = None
        oldest = max(0, len(path) - self.cfg["backtrack_window"])
        for i in reversed(range(oldest, len(path))):
            edge = path[i]
            # Spend one move on the remask and leave enough to refill every mask.
            if 1 + self.num_masks - i > remaining_moves:
                continue
            if not failed_leaf and value >= self.cfg["drop_ratio"] * edge.value:
                continue
            closed = self.closed.get(edge.parent, ())
            if edge.support_size <= len(closed) + int(edge.token not in closed):
                continue
            if best is None or edge.value > path[best].value:
                best = i
        return best

    def sample(self, example):
        stats = dict(nfe=0, verifier_nfe=0, verifier_batches=0, model_cache_hits=0, verifier_cache_hits=0,
                     scorer_evaluations=0, canonical_duplicates=0, invalid_leaves=0, excluded_tokens=0,
                     forward=0, backward=0, remasked_tokens=0, partial_backtracks=0,
                     restarts=0, steps=0, budget_exhausted=False)
        state, value, avoid = self.root, None, None
        path = []
        limit = max(1, self.num_masks) * self.cfg["max_steps_multiplier"]
        chosen = None
        while not self.exhausted:
            leaf = self.harness.mask_id not in state
            if leaf:
                output = self.task.decode_state(state, self.harness)
                info = self.task.row_info(example, output)
                stats["scorer_evaluations"] += 1
                canonical = info["canonical_smiles"]
                valid = bool(info["valid"] and canonical)
                duplicate = valid and canonical in self.seen_molecules
                stats["canonical_duplicates"] += int(duplicate)
                stats["invalid_leaves"] += int(not valid)
                if valid:
                    self.seen_molecules.add(canonical)
                if self.cfg["exclusion"]:
                    self._close_leaf(path)
                if valid and not (self.cfg["exclusion"] and duplicate):
                    if info["pass95"] or chosen is None:
                        chosen = (output, state, info)
                    if info["pass95"]:
                        break
                if self.exhausted or not path:
                    break

            remaining = limit - stats["steps"]
            if remaining == 0:
                stats["budget_exhausted"] = True
                break
            if (self.cfg["backtracking"] and path and avoid is None
                    and stats["backward"] < self.cfg["max_backtracks"]):
                anchor = self._anchor(path, value, leaf, remaining)
                if anchor is not None:
                    edge = path[anchor]
                    state, value, avoid = edge.parent, edge.value, edge.token
                    stats["remasked_tokens"] += len(path) - anchor
                    del path[anchor:]
                    stats["backward"] += 1
                    stats["partial_backtracks"] += int(not leaf)
                    stats["steps"] += 1
                    continue
            if leaf:
                if remaining < self.num_masks:
                    stats["budget_exhausted"] = True
                    break
                path.clear()
                state, value, avoid = self.root, None, None
                stats["restarts"] += 1
                continue
            if value is None:
                value = self._values(example, [state], stats)[0] if self.cfg["backtracking"] else 0.0
            edge, state, value = self._reveal(example, state, value, avoid, stats)
            path.append(edge)
            avoid = None
            stats["forward"] += 1
            stats["steps"] += 1

        stats["exhausted"] = self.exhausted
        stats["cache_hits"] = stats["model_cache_hits"] + stats["verifier_cache_hits"]
        if chosen is None:
            return {"output": "", "state": None, "stats": stats}
        output, state, info = chosen
        return {"output": output, "state": list(state), "info": info, "stats": stats}


@torch.no_grad()
def sample_tree_backtrack(harness, task, examples, verifier=None, config=None):
    """Search in output order, sharing only explicitly equivalent reward contexts."""
    if not examples:
        return []
    if verifier is None:
        raise ValueError("Tree-Backtrack needs a verifier")
    cfg = tree_backtrack_config({"algorithms": {"Tree-Backtrack": config or {}}})
    states, prompts = initial_states_and_prompts(task, harness, examples)
    context_key = getattr(task, "smc_context_key", None)
    trees = {}
    outputs = []
    for i, (example, state, prompt) in enumerate(zip(examples, states, prompts)):
        root = tuple(int(token) for token in state)
        context = context_key(example, harness) if callable(context_key) else i
        key = (context, prompt, root)
        if key not in trees:
            trees[key] = _Tree(root, prompt, harness, task, verifier, cfg)
        outputs.append(trees[key].sample(example))
    return outputs
