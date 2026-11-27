"""Coverage-oriented search on a shared tree of masked QM9 states."""

from collections import Counter
from dataclasses import dataclass
import heapq
import math
import random

import torch

from .algorithm_utils import initial_states_and_prompts, logits, masked_positions
from .config import tree_backtrack_config


@dataclass(frozen=True)
class _Edge:
    parent: tuple
    value: float
    token: int
    support_size: int
    position: int


class _TreeContext:
    def __init__(self, root, prompt, harness, task, verifier, config):
        self.prompt = prompt
        self.harness = harness
        self.task = task
        self.verifier = verifier
        self.cfg = config
        tokenizer = getattr(harness, "tokenizer", None)
        self.eos_id = getattr(tokenizer, "eos_token_id", None)
        if self.eos_id is None and getattr(tokenizer, "sep_token", None) == "<eos>":
            self.eos_id = tokenizer.sep_token_id
        if tokenizer is None:
            self.eos_id = getattr(harness, "eos_id", None)
        self.pad_id = getattr(tokenizer, "pad_token_id", None)
        self.boundary_ids = {self.eos_id, self.pad_id} - {None, harness.mask_id}
        self.root = self._complete_suffix(root)
        self.num_masks = self.root.count(harness.mask_id)
        self.seen_molecules = set()

    def _complete_suffix(self, state):
        if self.cfg["reveal_policy"] != "prefix" or self.eos_id not in state:
            return state
        # clean_smiles ignores everything after the first EOS. Keep any fixed
        # input tokens there, and represent all masked suffix aliases by one leaf.
        end = state.index(self.eos_id) + 1
        fill = self.eos_id if self.pad_id is None else self.pad_id
        return state[:end] + tuple(fill if t == self.harness.mask_id else t for t in state[end:])

    def _log_probs(self, position_scores):
        scores = position_scores.detach().to(device="cpu", dtype=torch.float64)
        scores[:, self.harness.mask_id] = -math.inf
        if scores.isnan().any() or scores.isposinf().any() or not scores.isfinite().any(dim=1).all():
            raise ValueError("Tree-Backtrack requires non-mask model mass at every masked position")
        scores -= scores.amax(dim=1, keepdim=True)
        return (scores / self.cfg["temperature"]).log_softmax(dim=1)


class _Tree(_TreeContext):
    def __init__(self, *args):
        super().__init__(*args)
        self.model_cache = {}
        self.value_cache = {}
        self.closed = {}  # state -> tokens whose entire subtree has been visited
        self.exhausted = False

    def _proposal(self, state, stats):
        if state in self.model_cache:
            stats["model_cache_hits"] += 1
            return self.model_cache[state]
        mask = self.harness.mask_id
        positions = masked_positions(state, mask)
        if self.cfg["reveal_policy"] == "prefix":
            positions = positions[:1]
        scores = logits(self.harness, [self.prompt], [state])[0]
        stats["nfe"] += 1
        log_probs = self._log_probs(scores[positions])
        index = int(log_probs.amax(dim=1).argmax()) if len(positions) > 1 else 0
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
        available = [(token, log_p) for token, log_p in support if token != avoid and token not in closed]
        k = self.cfg["shortlist"]
        boundary = []
        if self.cfg["reveal_policy"] == "prefix":
            boundary = [item for item in available if item[0] in self.boundary_ids]
        content = [item for item in available if item[0] not in self.boundary_ids] if boundary else available
        shortlist = content[:k]
        candidates = shortlist + boundary
        children = [self._complete_suffix(state[:pos] + (token,) + state[pos + 1:]) for token, _ in candidates]
        values = self._values(example, children[:len(shortlist)], stats)
        weights = torch.tensor([log_p + math.log(max(v, 1e-8))
                                for (_, log_p), v in zip(shortlist, values)], dtype=torch.float64)
        if boundary:
            # Restore the full open content mass to its guided shortlist. Each
            # EOS/PAD option retains its own model mass even below the top K.
            if shortlist:
                content_mass = weights.new_tensor([log_p for _, log_p in content]).logsumexp(0)
                weights = weights.log_softmax(0) + content_mass
            weights = torch.cat((weights, weights.new_tensor([log_p for _, log_p in boundary])))
        i = int(torch.multinomial(weights.softmax(0), 1))
        edge = _Edge(state, value, candidates[i][0], len(support), pos)
        child = children[i]
        # A boundary token needs a value only if it becomes a candidate repair
        # ancestor. Exact terminal checks do not use a leaf verifier value.
        child_value = values[i] if i < len(values) else None
        if child_value is None and self.cfg["backtracking"] and self.harness.mask_id in child:
            child_value = self._values(example, [child], stats)[0]
        return edge, child, child_value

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
                     restarts=0, steps=0, budget_exhausted=False,
                     first_eos_position=None, eos_reveal_step=None, suffix_reveals=0)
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
                        eos = state.index(self.eos_id) if self.eos_id in state else None
                        stats["first_eos_position"] = eos
                        stats["eos_reveal_step"] = next((i for i, edge in enumerate(path, 1)
                                                         if edge.position == eos), None)
                        stats["suffix_reveals"] = sum(edge.position > eos for edge in path) if eos is not None else 0
                    if info["pass95"]:
                        break
                if self.exhausted or not path:
                    break

            remaining = limit - stats["steps"]
            if remaining == 0:
                stats["budget_exhausted"] = True
                break
            if (self.cfg["backtracking"] and path and avoid is None
                    and (leaf or self.cfg["backtrack_trigger"] == "drawdown")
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


class _AnytimeTree(_TreeContext):
    """Each prefix has one parent. Pop it once, keeping unexpanded siblings across slots."""

    def __init__(self, *args):
        super().__init__(*args)
        self.frontier = [(0.0, 0.0, self.root)] if self.num_masks else []
        self.complete_root = not self.num_masks
        self.expanded = 0

    def _expand(self, example, width):
        parents = [heapq.heappop(self.frontier) for _ in range(width)]
        states = [p[2] for p in parents]
        mask = self.harness.mask_id
        positions = [s.index(mask) for s in states]
        scores = logits(self.harness, [self.prompt] * width, states)
        log_probs = self._log_probs(scores[range(width), positions]).tolist()
        children, paths, depths, leaves = [], [], [], []
        for (_, parent_log_p, state), pos, distribution in zip(parents, positions, log_probs):
            ranked = sorted((t for t, p in enumerate(distribution) if math.isfinite(p)),
                            key=distribution.__getitem__, reverse=True)
            content = [t for t in ranked if t not in self.boundary_ids]
            candidates = content[:self.cfg["shortlist"]] + [t for t in ranked if t in self.boundary_ids]
            depth = self.num_masks - state.count(mask) + 1
            for token in candidates:
                child = self._complete_suffix(state[:pos] + (token,) + state[pos + 1:])
                if mask not in child:
                    leaves.append(child)
                else:
                    children.append(child)
                    paths.append(parent_log_p + distribution[token])
                    depths.append(depth)
        if children:
            values = self.verifier.values([example] * len(children), children, self.harness)
            if len(values) != len(children):
                raise ValueError("Budgeted Tree verifier returned the wrong number of values")
            for child, path, depth, value in zip(children, paths, depths, values):
                if not math.isfinite(value) or value < 0:
                    raise ValueError("Budgeted Tree verifier values must be finite and nonnegative")
                # One seeded Gumbel perturbation per entry, retained across batches and slots.
                noise = -math.log(max(random.expovariate(1), 1e-16))
                priority = path / depth + math.log(max(value, 1e-8)) + self.cfg["frontier_temperature"] * noise
                heapq.heappush(self.frontier, (-priority, path, child))
        self.expanded += width
        return leaves, len(children)

    def sample_slot(self, example, slot, score_leaf):
        remaining = self.cfg["budget"]
        start_expanded = self.expanded
        model = verifier = 0   # Work since the preceding ledger row.
        diagnostics = dict(model_batches=0, verifier_batches=0, scorer_evaluations=0,
                           invalid_leaves=0, canonical_duplicates=0)
        sizes = Counter()
        while self.complete_root or (remaining and self.frontier):
            if self.complete_root:
                leaves = [self.root]
                self.complete_root = False
            else:
                # Give the first path time to reach EOS at small prefix budgets.
                batch_size = 1 if self.expanded < self.num_masks else self.cfg["frontier_batch_size"]
                width = min(remaining, batch_size, len(self.frontier))
                leaves, value_rows = self._expand(example, width)
                model += width
                verifier += value_rows
                remaining -= width
                diagnostics["model_batches"] += 1
                diagnostics["verifier_batches"] += int(value_rows > 0)
            for state in leaves:
                output = self.task.decode_state(state, self.harness)
                info = score_leaf(example, output)
                diagnostics["scorer_evaluations"] += 1
                canonical = info["canonical_smiles"]
                if not (info["valid"] and canonical):
                    diagnostics["invalid_leaves"] += 1
                    continue
                if "heavy_atoms" in info:
                    sizes[info["heavy_atoms"]] += 1
                if canonical in self.seen_molecules:
                    diagnostics["canonical_duplicates"] += 1
                    continue
                self.seen_molecules.add(canonical)
                if info["pass95"]:
                    yield dict(output=output, state=state, info=info, slot=slot,
                               stats=dict(tree_event="pass", nfe=model, verifier_nfe=verifier))
                    model = verifier = 0
        # Charge a dry tail at its actual time, including slots with no discoveries.
        yield dict(output="", state=None, slot=slot,
                   stats=dict(tree_event="slot_end", nfe=model, verifier_nfe=verifier,
                              model_rows_expanded=self.expanded - start_expanded, exhausted=not self.frontier,
                              valid_leaf_heavy_atoms=dict(sizes), **diagnostics))


@torch.no_grad()
def iter_tree_samples(harness, task, examples, verifier=None, config=None, *, score_leaf=None):
    """Yield discoveries in execution order, sharing only equivalent reward contexts."""
    if not examples:
        return
    if verifier is None:
        raise ValueError("Tree-Backtrack needs a verifier")
    cfg = tree_backtrack_config({"algorithms": {"Tree-Backtrack": config or {}}})
    states, prompts = initial_states_and_prompts(task, harness, examples)
    context_key = getattr(task, "smc_context_key", None)
    trees = {}
    anytime = cfg["budget"] is not None
    tree_type = _AnytimeTree if anytime else _Tree
    for i, (example, state, prompt) in enumerate(zip(examples, states, prompts)):
        root = tuple(int(token) for token in state)
        context = context_key(example, harness) if callable(context_key) else i
        key = (context, prompt, root)
        if key not in trees:
            trees[key] = tree_type(root, prompt, harness, task, verifier, cfg)
        if anytime:
            yield from trees[key].sample_slot(example, i, score_leaf or task.row_info)
        else:
            yield trees[key].sample(example)


def sample_tree_backtrack(harness, task, examples, verifier=None, config=None):
    return list(iter_tree_samples(harness, task, examples, verifier, config))
