"""Sampler study arms for SDAR's KV-cached physical blocks."""

from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
import hashlib
from pathlib import Path

import torch

from src.algorithms.diffusion_baselines import sample_two_temperatures
from src.algorithms.vgb import sample_vgb
from src.algorithms.vgb_momentum import sample_vgb_momentum
from src.algorithms.vgr import sample_vgr

from .aime_cars import CARS_REPAIR_TOKENS, cars_repair
from .aime_screen import Generation
from .sdar_value.features import block_features, generated_stats, live_features


ARMS = ("base", "tlc", "remdm", "vgb_prm", "vgb_mom_prm", "vgb_head", "vgb_const")
EXTENSION_ARMS = ("temperature", "vgr", "vgr_swr", "vgb_mom_const", "cars")
VGR_ARMS = ("vgr", "vgr_swr")
CONSTANT_ARMS = ("vgb_const", "vgb_mom_const")
MOMENTUM_ARMS = ("vgb_mom_prm", "vgb_mom_const")
SDAR_REVISION = "421b64ca04e1ca4d84faddb0fc7ab89e1dc25066"
PRM_ARMS = ("vgb_prm", "vgb_mom_prm", *VGR_ARMS)
PRM_EQUIVALENT = 0.93
TOKEN_TEMPERATURE = 0.6
TEMPERATURE_ONLY = 0.75
GUIDE = dict(B=1, K=2, L_f=1, L_b=1, temperature=TOKEN_TEMPERATURE,
             forward_selection="high_conf", backward_selection="low_conf", up_prob=0.2,
             gamma=1.0, chi=1.0, terminal_keep_best=True, terminal_force_complete=False,
             terminal_value="learned", terminal_candidate_value="learned",
             terminal_accept_without_exact=True, stop_on_eos=False, **{"lambda": 0.0})


def rollout_config(arm):
    return dict(K=GUIDE["K"], L_f=GUIDE["L_f"], temperature=TOKEN_TEMPERATURE,
                stop_on_eos=False, terminal_candidate_value="learned",
                candidate_sampling="gumbel_top_k" if arm == "vgr_swr" else "multinomial")


def sampler_config(arm, budget, *, head_path=None, prm_device="cuda:0", tlc_steps=64,
                   prm_rerank=False):
    config = {"arm": arm, "search_budget": budget}
    if arm in PRM_ARMS or prm_rerank:
        from .sdar_value.prm import MAX_CONTEXT, PRM_NAME, PRM_REVISION

        config["prm"] = dict(model=PRM_NAME, revision=PRM_REVISION, device=prm_device,
                             aggregate="last" if prm_rerank else "prod", max_context=MAX_CONTEXT,
                             truncation="left", forward_equivalent=PRM_EQUIVALENT)
    if arm == "vgb_head":
        path = Path(head_path)
        config["value_head"] = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    if arm.startswith("vgb_"):
        config["guide"] = GUIDE.copy()
        config["budget_unit"] = "proposal_steps_including_switches_and_stalls"
    if arm in CONSTANT_ARMS:
        config["constant_value"] = 0.5
    if arm in VGR_ARMS:
        config["rollout"] = rollout_config(arm)
        config["budget_unit"] = "forward_rollout_steps"
    if arm == "temperature":
        config["temperature"] = dict(token_temperature=TEMPERATURE_ONLY, schedule="sdar_dynamic_threshold")
    if arm == "cars":
        config["cars"] = dict(repair_tokens=CARS_REPAIR_TOKENS, temperature=TOKEN_TEMPERATURE,
                              acceptance="final_boxed_integer_0_to_999", fallback="original_draft")
        config["budget_unit"] = "additional_sdar_forwards_on_terminal_block"
    if arm == "tlc":
        config["tlc"] = dict(steps=tlc_steps, token_temperature=TOKEN_TEMPERATURE,
                             position_temperature=1.0)
    if arm == "remdm":
        config["remdm"] = dict(initial_reveal_fraction=28 / 32, remask_count=1,
                               token_temperature=TOKEN_TEMPERATURE)
    if arm.startswith("vgb_") or arm in (*VGR_ARMS, "remdm"):
        config["block_budget"] = "cumulative_floor_by_initial_masks_in_rounded_window"
    return config


def allocate_budget(mask_counts, budget):
    """Apportion proposal caps by initial masks over the full rounded decode window.

    Cumulative rounding keeps the total exact and spreads rounding error over
    the window. EOS can leave later block quotas unused.
    """
    masks = sum(mask_counts)
    if budget < 0 or any(count < 0 for count in mask_counts) or (budget and not masks):
        raise ValueError("A search budget needs nonnegative mask counts and steps")
    if not masks:
        return [0] * len(mask_counts)
    result = []
    cumulative = previous = 0
    for count in mask_counts:
        cumulative += count
        assigned = cumulative * budget // masks
        result.append(assigned - previous)
        previous = assigned
    return result


@dataclass
class Ledger:
    prefill_nfe: int = 0
    commit_nfe: int = 0
    completion_nfe: int = 0
    walk_nfe: int = 0
    head_feature_nfe: int = 0
    walk_forward_moves: int = 0
    walk_backward_moves: int = 0
    walk_switches: int = 0
    walk_stalls: int = 0
    remask_steps: int = 0
    cars_nfe: int = 0
    cars_checks: int = 0
    cars_accepted: bool = False
    verifier_call_log: list = field(default_factory=list)

    def finish(self, actual_nfe, arm, budget):
        if actual_nfe != sum((self.prefill_nfe, self.commit_nfe, self.completion_nfe,
                              self.walk_nfe, self.head_feature_nfe, self.cars_nfe)):
            raise RuntimeError("SDAR forward totals disagree with the sampler ledger")
        transitions = (self.walk_forward_moves + self.walk_backward_moves
                       + self.walk_switches + self.walk_stalls)
        if transitions != self.walk_nfe or self.walk_nfe + self.remask_steps + self.cars_nfe > budget:
            raise RuntimeError("Walk transitions disagree with the sampler budget")
        verifier_calls = len(self.verifier_call_log)
        if ((arm not in (*PRM_ARMS, "vgb_head") and verifier_calls)
                or (arm == "vgb_head" and self.head_feature_nfe > verifier_calls)):
            raise RuntimeError("Unexpected verifier calls in the sampler ledger")
        return dict(asdict(self), sdar_nfe=actual_nfe, verifier_calls=verifier_calls,
                    verifier_forward_equivalents=PRM_EQUIVALENT * verifier_calls if arm in PRM_ARMS else 0.0)


class BlockTask:
    """The prompt tail is fixed even when it shares the active physical block."""

    def __init__(self, initial, prompt_tokens):
        self.initial = initial
        self.prompt_tokens = prompt_tokens

    def initial_state(self, example, harness):
        return self.initial.copy()

    def default_length(self, example):
        return len(self.initial)

    def make_prompt(self, example):
        return ""

    def locked_positions(self, example, state, harness):
        return range(self.prompt_tokens)


class SDARBlockHarness:
    """Expose a single row's physical block over a frozen prefix cache."""

    def __init__(self, adapter, kv, positions, start, prompt_length, limit, prefix, ledger,
                 *, head=False, prefix_sum=None, prefix_count=None):
        self.adapter = adapter
        self.mask_id = adapter.mask_id
        self.device = positions.device
        self.start = start
        self.end = start + adapter.settings.block_length
        self.prefix = prefix
        self.prompt_tokens = max(0, prompt_length - start)
        self.ledger = ledger
        self.decoder = adapter.model.get_decoder() if head else None
        self.prefix_sum = prefix_sum
        self.prefix_count = prefix_count
        active_positions = positions[:, start:self.end]
        self.generated_mask = active_positions >= prompt_length
        if adapter.prompt_style != "rcd":
            self.generated_mask &= active_positions < limit
        self.kwargs = dict(
            attention_mask=torch.ones((1, self.end - start, self.end), device=self.device, dtype=torch.bool),
            position_ids=active_positions, past_key_values=kv, use_cache=True,
        )
        self.recent_state = self.recent_features = None

    def check_cache(self, expected):
        if self.kwargs["past_key_values"].get_seq_length() != expected:
            raise RuntimeError(f"Unexpected SDAR cache length at block offset {self.start}: expected {expected}")

    def forward(self, block, *, store_kv):
        self.check_cache(self.start)
        hidden = None

        def capture(_module, _args, output):
            nonlocal hidden
            hidden = output.last_hidden_state

        context = self.decoder.register_forward_hook(capture) if self.decoder is not None else nullcontext()
        with context:
            output = self.adapter._forward(block, store_kv=store_kv, **self.kwargs)
        self.check_cache(self.end if store_kv else self.start)
        if self.decoder is not None and hidden is None:
            raise RuntimeError("SDAR did not expose the decoder hidden state required by vgb_head")
        return output.logits, hidden

    def denoise_logits(self, block):
        logits, _ = self.forward(block, store_kv=False)
        logits[..., self.mask_id] = -torch.inf
        return logits

    def logits(self, prompt, state):
        block = self.block_tensor(state)
        logits, hidden = self.forward(block, store_kv=False)
        logits[..., self.mask_id] = -torch.inf
        if hidden is not None:
            self.recent_state = tuple(state)
            self.recent_features = self.pool_hidden(hidden, block)
        return logits[0]

    def block_tensor(self, state):
        return torch.tensor([state], device=self.device, dtype=torch.long)

    def decode_state(self, state):
        generated = []
        for token in state[self.prompt_tokens:]:
            if token == self.mask_id or token in self.adapter.stop_ids:
                break
            generated.append(token)
        return self.adapter.tokenizer.decode(self.prefix + generated, skip_special_tokens=True,
                                             clean_up_tokenization_spaces=False)

    def pool_hidden(self, hidden, block):
        return block_features(hidden, block, self.generated_mask, mask_id=self.mask_id,
                              prefix_sum=self.prefix_sum, prefix_count=self.prefix_count)

    def features(self, state):
        if tuple(state) == self.recent_state:
            return self.recent_features

        def counted_decoder(*args, **kwargs):
            self.adapter.nfe += 1
            self.ledger.head_feature_nfe += 1
            return self.decoder(*args, **kwargs)

        self.check_cache(self.start)
        features = live_features(counted_decoder, self.block_tensor(state), self.kwargs["past_key_values"],
                                 self.generated_mask, prefix_sum=self.prefix_sum,
                                 prefix_count=self.prefix_count, mask_id=self.mask_id)
        self.check_cache(self.start)
        return features

    def commit(self, block):
        _, hidden = self.forward(block, store_kv=True)
        self.ledger.commit_nfe += 1
        if hidden is not None:
            total, count = generated_stats(hidden, self.generated_mask)
            if self.prefix_sum is not None:
                total, count = total + self.prefix_sum, count + self.prefix_count
            return total, count
        return None, None


class ConstantValue:
    def values(self, examples, states, harness):
        return [0.5] * len(states)


class ModelValue:
    def __init__(self, scorer, *, prm):
        self.scorer = scorer
        self.prm = prm

    def value(self, example, state, harness):
        details = {"block_start": harness.start}
        if self.prm:
            from .sdar_value.prm import aggregate

            prefix = harness.decode_state(state)
            scores, _, _ = self.scorer.score(example["question"], prefix, truncate_left=True)
            score = aggregate(scores)["prod"]
            details["prefix_sha256"] = hashlib.sha256(prefix.encode()).hexdigest()
        else:
            score = self.scorer.score(harness.features(state)).item()
        harness.ledger.verifier_call_log.append({**details, "value": score})
        return score


def complete_threshold(harness, block, generator, *, temperature=None):
    """Complete a search draft with SDAR's Base rule (one-token minimum quota)."""
    settings = harness.adapter.settings
    if temperature is None:
        temperature = settings.temperature
    for _ in range(block.shape[1]):
        masked = block.eq(harness.mask_id)
        if not masked.any().item():
            break
        # Use Base confidence, including its original normalization over the vocabulary.
        logits, _ = harness.forward(block, store_kv=False)
        confidence_probs = logits.softmax(dim=-1) if harness.adapter.prompt_style == "rcd" else None
        sample_logits = logits / temperature
        sample_logits[..., harness.mask_id] = -torch.inf
        probs = sample_logits.softmax(dim=-1)
        candidates = torch.multinomial(probs[0], num_samples=1, generator=generator)[None]
        if confidence_probs is None:
            confidence_probs = (logits / temperature).softmax(dim=-1)
        confidence = confidence_probs.gather(-1, candidates).squeeze(-1).masked_fill(~masked, -torch.inf)
        high = confidence > settings.threshold
        fallback = torch.zeros_like(high).scatter_(-1, confidence.topk(1).indices, True)
        transfer = torch.where(high.any(dim=-1, keepdim=True), high, fallback) & masked
        block[transfer] = candidates.squeeze(-1)[transfer]
        harness.ledger.completion_nfe += 1
    return block


def remdm_block(harness, block, quota, generator):
    """Scale the Countdown 28/32 warm-up and one-position swap to the editable suffix."""
    masks = int(block.eq(harness.mask_id).sum().item())
    if masks == 1:
        position = block.eq(harness.mask_id)
        complete_threshold(harness, block, generator)
        for _ in range(quota):
            block[position] = harness.mask_id
            complete_threshold(harness, block, generator)
        harness.ledger.remask_steps += quota
        return block

    initial = min(masks - 1, max(1, masks * 28 // 32))
    editable = block.eq(harness.mask_id)
    for step in range(masks + quota):
        masked = block.eq(harness.mask_id)
        logits = harness.denoise_logits(block)
        probs = (logits / TOKEN_TEMPERATURE).softmax(dim=-1)
        candidates = torch.multinomial(probs[0], num_samples=1, generator=generator)[None]
        confidence = logits.softmax(dim=-1)
        reveal = confidence.gather(-1, candidates).squeeze(-1).masked_fill(~masked, -torch.inf).argmax(
            dim=-1, keepdim=True)
        if initial <= step < initial + quota:
            current = confidence.gather(-1, block[..., None]).squeeze(-1)
            remask = current.masked_fill(masked | ~editable, torch.inf).argmin(dim=-1, keepdim=True)
            block.scatter_(1, remask, harness.mask_id)
            harness.ledger.remask_steps += 1
        block.scatter_(1, reveal, candidates.squeeze(-1).gather(1, reveal))
        harness.ledger.completion_nfe += 1
    return block


def walk_block(harness, task, example, arm, verifier, quota):
    before = harness.adapter.nfe
    before_features = harness.ledger.head_feature_nfe
    sampler = sample_vgb_momentum if arm in MOMENTUM_ARMS else sample_vgb
    result, = sampler(harness, task, [example], verifier, dict(GUIDE, max_steps=quota))
    stats = result["stats"]
    walk_nfe = harness.adapter.nfe - before - (harness.ledger.head_feature_nfe - before_features)
    states = [*result["trajectory"], result["state"]]
    forward = backward = 0
    for old, new in zip(states, states[1:]):
        for a, b in zip(old, new, strict=True):
            forward += a == harness.mask_id and b != harness.mask_id
            backward += a != harness.mask_id and b == harness.mask_id
    switches = stats["switch_up"] + stats["switch_down"]
    stalls = walk_nfe - forward - backward - switches
    if (walk_nfe != stats["nfe"] or len(result["trajectory"]) != walk_nfe
            or forward != stats["forward"] or backward != stats["backward"]
            or walk_nfe > quota or stalls < 0):
        raise RuntimeError("SDAR walk trajectory and sampler ledgers disagree")
    harness.ledger.walk_nfe += walk_nfe
    harness.ledger.walk_forward_moves += forward
    harness.ledger.walk_backward_moves += backward
    harness.ledger.walk_switches += switches
    harness.ledger.walk_stalls += stalls
    return harness.block_tensor(result["state"])


def rollout_block(harness, task, example, arm, verifier, quota):
    before = harness.adapter.nfe
    result, = sample_vgr(harness, task, [example], verifier, dict(rollout_config(arm), max_steps=quota))
    nfe = harness.adapter.nfe - before
    stats = result["stats"]
    if nfe != stats["nfe"] or nfe != stats["forward"] or nfe > quota:
        raise RuntimeError("VGR rollout and SDAR forward ledgers disagree")
    harness.ledger.walk_nfe += nfe
    harness.ledger.walk_forward_moves += nfe
    return harness.block_tensor(result["state"])


class SearchSampler:
    def __init__(self, adapter, arm, budget, *, verifier=None, tlc_steps=64):
        if arm not in (*ARMS[1:], *EXTENSION_ARMS):
            raise ValueError(f"Unknown SDAR search sampler {arm}")
        if (arm.startswith("vgb_") or arm in VGR_ARMS) and verifier is None:
            raise ValueError(f"{arm} requires a verifier")
        self.adapter = adapter
        self.arm = arm
        self.budget = budget
        self.tlc_steps = tlc_steps
        self.verifier = verifier

    def __getattr__(self, name):
        return getattr(self.adapter, name)

    @torch.inference_mode()
    def generate(self, question, *, seed, max_new_tokens, batch_size=1):
        if batch_size != 1:
            raise ValueError("The SDAR search samplers use one cache and seed per sample")
        adapter = self.adapter
        input_ids = adapter.encode_prompt(question)
        device = input_ids.device
        adapter.nfe = 0
        # TLC and VGB use torch's global device RNG. Restore it for other callers.
        devices = []
        if device.type == "cuda":
            devices = [device.index if device.index is not None else torch.cuda.current_device()]
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(seed)
            if devices:
                torch.cuda.default_generators[devices[0]].manual_seed(seed)
            generator = torch.Generator(device=device).manual_seed(seed)
            result = self._generate(question, input_ids, max_new_tokens, generator)
            if devices:
                torch.cuda.synchronize(device)
            return [result]

    def _generate(self, question, input_ids, max_new_tokens, generator):
        adapter = self.adapter
        ledger = Ledger()
        size = adapter.settings.block_length
        prompt_length = input_ids.shape[1]
        prefill = prompt_length // size * size
        limit = prompt_length + max_new_tokens
        total = (limit + size - 1) // size * size
        rcd = adapter.prompt_style == "rcd"
        positions = torch.arange(total, device=input_ids.device).unsqueeze(0)
        tokens = input_ids.new_full((1, total), adapter.mask_id)
        tokens[:, :prompt_length] = input_ids
        kv = adapter.cache_factory()
        if prefill:
            blocks = positions[:, :prefill] // size
            adapter._forward(tokens[:, :prefill], attention_mask=blocks[:, :, None] >= blocks[:, None, :],
                             position_ids=positions[:, :prefill], past_key_values=kv, use_cache=True,
                             store_kv=True)
            ledger.prefill_nfe += 1

        starts = range(prefill, total, size)
        counts = [start + size - max(start, prompt_length) for start in starts]
        quotas = allocate_budget(counts, self.budget)
        example = {"question": question}
        stop_id = None
        prefix_sum = prefix_count = None
        continuation = []
        for start, count, quota in zip(starts, counts, quotas, strict=True):
            harness = SDARBlockHarness(adapter, kv, positions, start, prompt_length, limit, continuation,
                                       ledger, head=self.arm == "vgb_head", prefix_sum=prefix_sum,
                                       prefix_count=prefix_count)
            block = tokens[:, start:start + size]
            initial = block[0].tolist()
            task = BlockTask(initial, harness.prompt_tokens)
            if self.arm == "tlc":
                before = adapter.nfe
                row, = sample_two_temperatures(harness, task, [example], dict(
                    mode="tlc", steps=self.tlc_steps, token_temperature=TOKEN_TEMPERATURE,
                    position_temperature=1.0))
                nfe = adapter.nfe - before
                if nfe != row["stats"]["nfe"] or nfe != min(count, self.tlc_steps):
                    raise RuntimeError("TLC sampler and SDAR forward ledgers disagree")
                ledger.completion_nfe += nfe
                block = harness.block_tensor(row["state"])
            elif self.arm == "remdm":
                before_remasks, before_nfe = ledger.remask_steps, adapter.nfe
                block = remdm_block(harness, block, quota, generator)
                if ledger.remask_steps - before_remasks != quota or adapter.nfe - before_nfe != count + quota:
                    raise RuntimeError("ReMDM remasks or SDAR forwards disagree with the block budget")
            elif self.arm in ("temperature", "cars"):
                temperature = TEMPERATURE_ONLY if self.arm == "temperature" else None
                block = complete_threshold(harness, block, generator, temperature=temperature)
                if self.arm == "cars":
                    block = cars_repair(harness, block, self.budget, last_block=harness.end == total,
                                        temperature=TOKEN_TEMPERATURE)
            else:
                if quota:
                    navigate = rollout_block if self.arm in VGR_ARMS else walk_block
                    block = navigate(harness, task, example, self.arm, self.verifier, quota)
                block = complete_threshold(harness, block, generator)
            finished = block[0].tolist()
            locked = harness.prompt_tokens
            if adapter.mask_id in finished or finished[:locked] != initial[:locked]:
                raise RuntimeError(f"Sampler left a mask or changed the prompt at block offset {start}")
            prefix_sum, prefix_count = harness.commit(block)
            output_end = harness.end if rcd else min(harness.end, limit)
            for token in finished[locked:output_end - start]:
                if token in adapter.stop_ids:
                    stop_id = token
                    if rcd:
                        continuation.append(token)
                    break
                continuation.append(token)
            if stop_id is not None:
                break
        text = adapter.tokenizer.decode(continuation, skip_special_tokens=True,
                                        clean_up_tokenization_spaces=False)
        if rcd:
            text = text.replace(adapter.tokenizer.mask_token, "")
        costs = ledger.finish(adapter.nfe, self.arm, self.budget)
        return Generation(text, tuple(continuation), adapter.nfe, adapter.nfe,
                          stop_id is None and len(continuation) >= max_new_tokens, stop_id, ledger=costs)


def make_sampler(adapter, arm, budget, *, head_path=None, prm_device="cuda:0", tlc_steps=64):
    if arm == "base":
        return adapter
    verifier = None
    if arm == "vgb_head":
        from .sdar_value.train import ValueHead

        verifier = ModelValue(ValueHead.load(head_path, device=adapter.model.device), prm=False)
    elif arm in PRM_ARMS:
        from .sdar_value.prm import PRMScorer

        verifier = ModelValue(PRMScorer(device=prm_device), prm=True)
    elif arm in CONSTANT_ARMS:
        verifier = ConstantValue()
    return SearchSampler(adapter, arm, budget, verifier=verifier, tlc_steps=tlc_steps)
