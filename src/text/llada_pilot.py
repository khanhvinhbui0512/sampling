"""Paired LLaDA code-generation pilot on HumanEval/0 through HumanEval/3."""

import argparse
from collections import defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import time

import torch

from src.algorithms.diffusion_baselines import sample_remdm, sample_two_temperatures
from src.algorithms.vgb import sample_vgb
from .grading import extract, load_cases, public_inputs, run_suite, structure


POLICIES = ("base", "remdm", "two_temperatures", "vgb")


class LLaDA:
    def __init__(self, model, tokenizer, prompt, mask_id, budget):
        self.model = model
        self.tokenizer = tokenizer
        self.prompt = prompt
        self.device = prompt.device
        self.mask_id = mask_id
        self.budget = budget
        self.nfe = 0

    def denoise_logits(self, states, time=None):
        # LLaDA infers noise from mask tokens. ReMDM uses time in its posterior.
        if self.nfe + len(states) > self.budget:
            raise RuntimeError("Denoiser NFE budget exceeded.")
        self.nfe += len(states)
        context = self.prompt.expand(len(states), -1)
        logits = self.model(torch.cat((context, states), dim=1)).logits[:, context.shape[1]:]
        logits[..., self.mask_id] = -torch.inf
        logits[..., len(self.tokenizer):] = -torch.inf
        return logits

    def logits_batch(self, prompts, states):
        return self.denoise_logits(torch.tensor(states, device=self.device))

    def decode_state(self, state):
        eos = self.tokenizer.eos_token_id
        if eos in state:
            state = state[:state.index(eos)]
        return self.tokenizer.decode(state, skip_special_tokens=True, clean_up_tokenization_spaces=False)


class AnswerTask:
    def __init__(self, initial):
        self.initial = initial

    def initial_state(self, example, harness):
        return self.initial.copy()

    def default_length(self, example):
        return len(self.initial)

    def make_prompt(self, example):
        return ""  # The harness holds the immutable tokenized chat prompt.


class CodeRepair(AnswerTask):
    def __init__(self, initial, draft, public):
        super().__init__(initial)
        self.draft = draft
        self.public = public
        self.cache = {}
        self.value_calls = 0
        self.reward_calls = 0
        self.suite_runs = 0

    def score(self, state, harness):
        # Frozen draft imputation makes the guide a function of the partial state.
        filled = [self.draft[i] if t == harness.mask_id else t for i, t in enumerate(state)]
        code = extract(harness.decode_state(filled))
        if code not in self.cache:
            score = 0.02
            if structure(code, self.public["entry_point"]) is not None:
                score = 0.2
                if self.public["public_test"]:
                    self.suite_runs += 1
                    if run_suite(self.public, code, self.public["public_test"]) == "pass":
                        score = 1.0
            self.cache[code] = score
        return self.cache[code]

    def state_value(self, example, state, harness):
        self.value_calls += 1
        return self.score(state, harness)

    def reward_state(self, example, state, harness):
        self.reward_calls += 1
        return float(self.score(state, harness) == 1.0)


class BlockHarness:
    """Expose one editable block to the kernel, with the entire suffix visible to LLaDA."""

    def __init__(self, harness, answer, start):
        self.harness = harness
        self.device = harness.device
        self.mask_id = harness.mask_id
        self.decode_state = harness.decode_state
        self.answer = torch.tensor(answer, device=self.device)
        self.start = start

    def denoise_logits(self, states, time=None):
        window = slice(self.start, self.start + states.shape[1])
        full = self.answer.expand(len(states), -1).clone()
        full[:, window] = states
        return self.harness.denoise_logits(full, time=time)[:, window]


def generate_blocks(harness, length, block_length, steps, policy):
    if (not 0 < block_length <= length or length % block_length
            or steps % (length // block_length) or not 0 < steps <= length):
        raise ValueError("Length and steps must divide evenly over the answer blocks.")
    per_block = steps // (length // block_length)
    answer = [harness.mask_id] * length
    task = AnswerTask(answer[:block_length])
    for start in range(0, length, block_length):
        block = BlockHarness(harness, answer, start)
        if policy == "remdm":
            row, = sample_remdm(block, task, [{}], dict(
                steps=per_block, temperature=0.8, eta=0.1, schedule="rescale",
                switch_time=1.0, confidence=False))
        else:
            row, = sample_two_temperatures(block, task, [{}], dict(
                steps=per_block, mode="tlc", token_temperature=0.8,
                position_temperature=0.0 if policy == "base" else 1.0))
        answer[start:start + block_length] = row["state"]
    return answer


@torch.inference_mode()
def sample(harness, public, policy, length, seed, block_length=None):
    random.seed(seed)
    torch.manual_seed(seed)
    budget = harness.budget
    block_length = block_length or length
    stats = dict(guide_values=0, guide_rewards=0, public_suite_runs=0, draft_nfe=0, repair_nfe=0, returned_draft=False)
    if policy in ("base", "two_temperatures", "remdm"):
        state = generate_blocks(harness, length, block_length, budget, policy)
    elif policy == "vgb":
        draft = generate_blocks(harness, length, block_length, budget // 2, "base")
        stats["draft_nfe"] = harness.nfe
        eos = harness.tokenizer.eos_token_id
        live = draft.index(eos) + 1 if eos in draft else length
        initial = draft.copy()
        for pos in random.sample(range(live), min(8, live)):
            initial[pos] = harness.mask_id
        repair = CodeRepair(initial, draft, public)
        state = draft
        draft_reward = repair.reward_state(None, draft, harness)
        if not draft_reward:
            row, = sample_vgb(harness, repair, [{}], config=dict(
                max_steps=budget - harness.nfe, terminal_keep_best=True, terminal_force_complete=False,
                stop_on_eos=False, B=2, K=2, L_f=2, L_b=2, temperature=0.8, up_prob=0.2,
                forward_selection="high_conf", backward_selection="low_conf", **{"lambda": 1.0}))
            candidate = row["state"]
            if harness.mask_id not in candidate:
                # Break public-score ties in favor of the completed edit.
                if repair.state_value(None, candidate, harness) >= repair.state_value(None, draft, harness):
                    state = candidate
        stats.update(guide_values=repair.value_calls, guide_rewards=repair.reward_calls,
                     repair_nfe=harness.nfe - stats["draft_nfe"],
                     public_suite_runs=repair.suite_runs, returned_draft=(state == draft))
    else:
        raise ValueError(policy)
    return state, stats


def summarize(rows):
    passed = [r for r in rows if r["passed"]]
    distinct = len({(r["task_id"], r["ast_hash"]) for r in passed})
    public = [r["public_passed"] for r in rows if r["public_passed"] is not None]
    return dict(draws=len(rows), passed=len(passed), pass_rate=len(passed) / len(rows) if rows else None,
                public_scored_draws=len(public), mean_public_reward=sum(public) / len(public) if public else None,
                distinct_passing_ast=distinct, distinct_per_pass=distinct / len(passed) if passed else None,
                solved_tasks=len({r["task_id"] for r in passed}),
                draft_nfe=sum(r.get("draft_nfe", 0) for r in rows),
                repair_nfe=sum(r.get("repair_nfe", 0) for r in rows),
                returned_drafts=sum(r.get("returned_draft", False) for r in rows),
                **{key: sum(r[key] for r in rows) for key in
                   ("model_nfe", "guide_values", "guide_rewards", "public_suite_runs", "public_grading_runs",
                    "official_suite_runs", "sampling_seconds", "grading_seconds")})


def reports(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["task_id"], row["policy"]].append(row)
    for (task, policy), group in groups.items():
        yield dict(view="per_task", task_id=task, policy=policy, **summarize(group))
    tasks = sorted({r["task_id"] for r in rows})
    policies = sorted({r["policy"] for r in rows})
    for policy in policies:
        group = [r for r in rows if r["policy"] == policy]
        yield dict(view="equal_draws_and_cap", policy=policy, tasks=len(tasks), **summarize(group))
    for view, cost in (("common_cumulative_nfe", lambda r: r["model_nfe"]),
                       ("common_wall_seconds", lambda r: r["sampling_seconds"] + r["grading_seconds"])):
        caps = {t: min(sum(cost(r) for r in groups[t, p]) for p in policies) for t in tasks}
        for policy in policies:
            prefix = []
            for task in tasks:
                spent = 0
                for row in groups[task, policy]:
                    spent += cost(row)
                    if spent > caps[task]:
                        break
                    prefix.append(row)
            yield dict(view=view, policy=policy, caps_by_task=caps, tasks=len(tasks), **summarize(prefix))


def encode_prompt(tokenizer, case):
    user = ("Write a complete Python solution defining the requested function. Return only code. "
            "You may use the imports in the specification.\n\n" + case["prompt"])
    chat = tokenizer.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                         add_generation_prompt=True)
    return tokenizer(chat, add_special_tokens=False, return_tensors="pt").input_ids.to("cuda")


def load_model(checkpoint):
    from transformers import AutoModel, AutoTokenizer, __version__ as transformers_version

    load = dict(trust_remote_code=True, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, **load)
    placement = {"device_map": {"": 0}} if importlib.util.find_spec("accelerate") else {}
    model = AutoModel.from_pretrained(checkpoint, torch_dtype=torch.bfloat16, **placement, **load)
    if not placement:
        model.to("cuda")
    model.eval()
    mask_id = 126336
    declared = [getattr(model.config, "mask_token_id", None), tokenizer.mask_token_id]
    if mask_id >= len(tokenizer) or any(t != mask_id for t in declared if t is not None):
        raise ValueError(f"Incompatible LLaDA mask ID: expected {mask_id}, declared {declared}.")
    if tokenizer.eos_token_id is None:
        raise ValueError("Expected a tokenizer with an EOS token.")
    return model, tokenizer, mask_id, dict(checkpoint=str(checkpoint), torch_version=str(torch.__version__),
                                           transformers_version=transformers_version, gpu=torch.cuda.get_device_name())


def draw_row(harness, case, public, policy, length, seed, block_length):
    torch.cuda.synchronize()
    start = time.perf_counter()
    state, stats = sample(harness, public, policy, length, seed, block_length)
    torch.cuda.synchronize()
    sample_time = time.perf_counter() - start
    start = time.perf_counter()
    completion = harness.decode_state(state)
    code = extract(completion)
    fingerprint = structure(code, case["entry_point"])
    complete = harness.mask_id not in state
    ran = complete and fingerprint is not None
    public_passed = None
    if public["public_test"]:
        public_passed = ran and run_suite(public, code, public["public_test"]) == "pass"
    status = run_suite(case, code, case["test"]) if ran else ("syntax_or_entry" if complete else "incomplete")
    return dict(task_id=case["task_id"], seed=seed, policy=policy, completion=completion, code=code,
                ast_hash=fingerprint, passed=status == "pass", status=status, model_nfe=harness.nfe,
                public_passed=public_passed, public_grading_runs=int(ran and public_passed is not None),
                official_suite_runs=int(ran), sampling_seconds=sample_time,
                grading_seconds=time.perf_counter() - start, **stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--policies", nargs="+", choices=POLICIES, default=POLICIES)
    parser.add_argument("--draws", type=int, default=2)
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--budget", type=int, default=32)
    args = parser.parse_args()
    if not 2 <= args.budget <= args.length or args.draws < 1 or len(set(args.policies)) != len(args.policies):
        parser.error("Use distinct policies, positive draws and 2 <= budget <= length.")
    assets = json.loads(args.assets.read_text())
    checkpoint, data = Path(assets["checkpoint"]), Path(assets["data"])
    cases = load_cases(data)
    for case in cases:
        reference = case["prompt"] + case["canonical_solution"]
        for suite in ("public_test", "test"):
            if run_suite(case, reference, case[suite]) != "pass":
                raise RuntimeError(f"Reference failed {suite} for {case['task_id']}.")
    sha = hashlib.sha256(data.read_bytes()).hexdigest()
    model, tokenizer, mask_id, metadata = load_model(checkpoint)
    metadata.update(data_sha256=sha, length=args.length, budget=args.budget)
    rows = []
    with args.output.open("x") as stream:
        for i, case in enumerate(cases):
            prompt = encode_prompt(tokenizer, case)
            prompt_sha = hashlib.sha256(json.dumps(prompt.tolist()).encode()).hexdigest()
            public = public_inputs(case)
            for draw in range(args.draws):
                seed = 100003 * i + draw
                offset = (i + draw) % len(args.policies)
                for policy in args.policies[offset:] + args.policies[:offset]:
                    harness = LLaDA(model, tokenizer, prompt, mask_id, args.budget)
                    row = draw_row(harness, case, public, policy, args.length, seed, args.length)
                    row.update(draw=draw, prompt_ids_sha256=prompt_sha, **metadata)
                    stream.write(json.dumps(row) + "\n")
                    stream.flush()
                    rows.append(row)
    for summary in reports(rows):
        print(json.dumps(summary))


if __name__ == "__main__":
    main()
