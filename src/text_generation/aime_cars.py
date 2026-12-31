"""CARS repair of an invalidly formatted SDAR terminal block."""

from src.algorithms.cars import sample_cars

from .math_base_benchmark import numeric_answer
from .sdar_value.data import boxed_answer


CARS_REPAIR_TOKENS = 16


def has_aime_answer(text):
    answer = boxed_answer(text.split("\nProblem:", 1)[0])
    if answer is None:
        return False
    value = numeric_answer(answer)
    return value is not None and 0 <= value <= 999 and value == value.to_integral_value()


class RepairSuffix:
    """Show CARS the editable suffix, with prompt and earlier tokens frozen."""

    def __init__(self, harness, fixed, length, last_block):
        self.harness = harness
        self.fixed = fixed
        self.length = length
        self.last_block = last_block
        self.mask_id = harness.mask_id
        self.stop_ids = frozenset(harness.adapter.stop_ids)
        self._vgb_eos_token_ids = self.stop_ids

    def initial_state(self, example, harness):
        return [self.mask_id] * self.length

    def default_length(self, example):
        return self.length

    def make_prompt(self, example):
        return ""

    def logits(self, prompt, state):
        return self.harness.logits(prompt, self.fixed + state)[len(self.fixed):]

    def decode_state(self, state):
        return self.harness.decode_state(self.fixed + state)

    def reward_state(self, example, state, harness):
        self.harness.ledger.cars_checks += 1
        terminal = self.last_block or not self.stop_ids.isdisjoint(state)
        return float(terminal and has_aime_answer(self.decode_state(state)))


def cars_repair(harness, block, budget, *, last_block, temperature):
    draft = block[0].tolist()
    stop_ids = harness.adapter.stop_ids
    end = next((i for i in range(harness.prompt_tokens, len(draft)) if draft[i] in stop_ids), len(draft))
    if end == len(draft) and not last_block:
        return block

    ledger = harness.ledger
    ledger.cars_checks += 1
    if has_aime_answer(harness.decode_state(draft)):
        return block
    start = max(harness.prompt_tokens, end - CARS_REPAIR_TOKENS)
    suffix = RepairSuffix(harness, draft[:start], len(draft) - start, last_block)
    before = harness.adapter.nfe
    row, = sample_cars(suffix, suffix, [{}], config=dict(
        temperature=temperature, stop_on_eos=True, prune_terminal_tokens=False,
        max_nfe=budget, max_steps=4 * budget,
    ))
    ledger.cars_nfe = harness.adapter.nfe - before
    if ledger.cars_nfe != row["stats"]["nfe"] or ledger.cars_nfe > budget:
        raise RuntimeError("CARS and SDAR forward ledgers disagree")
    ledger.cars_accepted = row["stats"]["accepted"]
    if not ledger.cars_accepted:
        return block

    state = row["state"]
    stop = next((i for i, token in enumerate(state) if token in stop_ids), len(state))
    if stop < len(state):
        # No token after EOS is emitted or used for a later block.
        state[stop + 1:] = [state[stop]] * (len(state) - stop - 1)
    return harness.block_tensor(suffix.fixed + state)
