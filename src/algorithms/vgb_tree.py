"""VGB-Momentum with run-local neural caches and canonical terminal memory."""

from collections import Counter, OrderedDict, defaultdict

from tqdm.auto import tqdm

from .algorithm_utils import CountingVerifier, initial_states_and_prompts, logits, terminal_state
from .vgb_momentum import sample_vgb_momentum


TREE_COUNTERS = ("denoiser_evaluations", "model_cache_hits", "verifier_cache_hits", "cache_hits",
                 "duplicates_avoided", "invalid_leaves", "new_leaf_edges", "empty_slots")


class _RowCache(OrderedDict):
    def __init__(self, capacity):
        super().__init__()
        self.capacity = capacity

    def lookup(self, key):
        value = self.get(key)
        if value is not None:
            self.move_to_end(key)
        return value

    def store(self, key, value):
        self[key] = value
        if len(self) > self.capacity:
            self.popitem(last=False)


class _Model:
    """The walk still asks for fresh proposals on each lookup, including hits."""

    def __init__(self, harness, stats, cache):
        self.harness = harness
        self.stats = stats
        self.cache = cache
        self.rows = _RowCache(65536)
        self.output_device = None

    def __getattr__(self, name):
        return getattr(self.harness, name)

    def logits_batch(self, prompts, states):
        # Memory-enabled slots use Momentum's single-walk entry point.
        state, = states
        key = tuple(state)
        row = self.rows.lookup(key) if self.cache else None
        if row is not None:
            self.stats["model_cache_hits"] += 1
            return row.to(self.output_device)
        result = logits(self.harness, prompts, states)
        self.stats["denoiser_evaluations"] += 1
        if self.cache:
            self.output_device = result.device
            self.rows.store(key, result.detach().to(device="cpu", copy=True))
        return result


class _Memory:
    def __init__(self, harness, task, verifier, config, passed):
        self.harness = harness
        self.task = task
        self.verifier = verifier
        self.config = config
        self.passed = passed
        self.stats = Counter()
        self.model = _Model(harness, self.stats, config["memory"])
        self.value_rows = _RowCache(262144)
        self.children = defaultdict(set)
        self.VERIFIER_VALUE_FLOOR = getattr(verifier, "VERIFIER_VALUE_FLOOR", 1e-8)

    def _query_values(self, owners, states):
        if hasattr(self.verifier, "values"):
            scores = self.verifier.values(owners, states, self.harness)
        else:
            scores = [self.verifier.value(e, s, self.harness) for e, s in zip(owners, states)]
        if len(scores) != len(states):
            raise ValueError("VGB-Tree verifier returned the wrong number of values")
        self.stats["verifier_nfe"] += len(states)
        return scores

    def values(self, examples, states, harness):
        if not self.config["memory"]:
            return self._query_values(examples, states)

        keys = list(map(tuple, states))
        raw = [self.value_rows.lookup(key) for key in keys]
        missing = {}
        for i, value in enumerate(raw):
            if value is None:
                missing.setdefault(keys[i], i)
        self.stats["verifier_cache_hits"] += len(states) - len(missing)
        fresh = {}
        if missing:
            indices = missing.values()
            scores = self._query_values([examples[i] for i in indices], [states[i] for i in indices])
            fresh = dict(zip(missing, map(float, scores)))
        for key, value in fresh.items():
            self.value_rows.store(key, value)
        # Keep this batch's results even if a large batch triggers LRU eviction.
        values = [fresh[key] if value is None else value for key, value in zip(keys, raw)]
        if self.config["novelty"]:
            values = [v / (1 + len(self.children.get(key, ()))) for key, v in zip(keys, values)]
        return values

    def inspect_leaf(self, example, state, parent):
        key = tuple(state)
        info = self.task.row_info(example, self.harness.decode_state(state))
        valid = bool(info["valid"] and info["canonical_smiles"])
        duplicate = valid and info["canonical_smiles"] in self.passed
        self.stats["invalid_leaves"] += int(not valid)
        self.stats["duplicates_avoided"] += int(self.config["exclusion"] and duplicate)
        if parent is not None and not terminal_state(self.harness, parent, self.config):
            visited = self.children[tuple(parent)]
            self.stats["new_leaf_edges"] += int(key not in visited)
            visited.add(key)
        eligible = not self.config["exclusion"] or (valid and not duplicate)
        self.last_leaf = (key, info, eligible)
        return eligible

    def sample(self, example):
        self.stats.clear()
        self.last_leaf = None
        sample, = sample_vgb_momentum(self.model, self.task, [example], self if self.verifier is not None else None,
                                      self.config, inspect_leaf=self.inspect_leaf)
        state = sample["state"]
        complete = terminal_state(self.harness, state, self.config)
        eligible = False
        if complete:
            # A forced completion or restored best leaf can bypass the main walk.
            if self.last_leaf is None or tuple(state) != self.last_leaf[0]:
                self.inspect_leaf(example, state, None)
            _, info, eligible = self.last_leaf
            if eligible:
                sample["info"] = info
                if info["pass95"]:
                    self.passed.add(info["canonical_smiles"])
        if self.config["exclusion"] and not eligible:
            sample.update(output="", state=None)
            sample["stats"].update(accepted=False, eos_accepted=False)
            self.stats["empty_slots"] = 1
        stats = sample["stats"]
        # Leave the original budget counter intact until all walk decisions finish.
        lookups = self.stats["denoiser_evaluations"] + self.stats["model_cache_hits"]
        if stats["nfe"] != lookups + stats.get("leaf_backtrack", 0):
            raise RuntimeError("VGB-Tree model lookups disagree with Momentum's walk counter")
        stats["nfe"] -= self.stats["model_cache_hits"]
        self.stats["cache_hits"] = self.stats["model_cache_hits"] + self.stats["verifier_cache_hits"]
        stats.update({key: self.stats[key] for key in (*TREE_COUNTERS, "verifier_nfe")})
        return sample


def sample_vgb_tree(harness, task, examples, verifier=None, config=None):
    cfg = {"memory": True, "novelty": True, "exclusion": True, **(config or {})}
    if not cfg["memory"] and not cfg["exclusion"]:
        # Use Momentum's original batch shape, verifier calls and RNG ordering.
        if len(set(map(id, examples))) != len(examples):
            examples = [dict(e) for e in examples]
        counts = Counter()
        counted = CountingVerifier(verifier, counts) if verifier is not None else None
        samples = sample_vgb_momentum(harness, task, examples, counted, cfg)
        for e, sample in zip(examples, samples):
            stats = sample["stats"]
            stats.update(dict.fromkeys(TREE_COUNTERS, 0))
            stats["verifier_nfe"] = counts[id(e)]
            stats["denoiser_evaluations"] = stats["nfe"] - stats.get("leaf_backtrack", 0)
        return samples

    if cfg["exclusion"] and cfg.get("max_steps") is None and int(cfg.get("max_steps_multiplier", 8) or 0) <= 0:
        raise ValueError("VGB-Tree terminal exclusion needs a finite Momentum budget")
    contexts = {}
    passed = set()
    roots, prompts = initial_states_and_prompts(task, harness, examples, cfg)
    slots = zip(examples, roots, prompts)
    if cfg.get("progress"):
        slots = tqdm(slots, total=len(examples), desc=cfg.get("progress_desc", "VGB-Tree inference"))
    cfg["progress"] = False
    context_key = getattr(task, "smc_context_key", None)
    samples = []
    for i, (example, root, prompt) in enumerate(slots):
        context = context_key(example, harness) if context_key else i
        key = context, prompt, tuple(root)
        if key not in contexts:
            contexts[key] = _Memory(harness, task, verifier, cfg, passed)
        samples.append(contexts[key].sample(example))
    return samples
