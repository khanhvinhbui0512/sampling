"""CPU-only checks for the SDAR sampler study and compute accounting."""

from dataclasses import asdict, replace
import json
import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from src.text_generation.aime_analysis import holm_adjust, match_rerank_size, reranked_accuracy
from src.text_generation.aime_cars import has_aime_answer
from src.text_generation.aime_extension_analysis import mmr_selection
from src.text_generation.aime_samplers import (
    Ledger, ModelValue, SDARBlockHarness, SearchSampler, allocate_budget, make_sampler,
)
from src.text_generation.aime_screen import (
    MODELS, SDARAdapter, grade_strict_aime, load_pilot_pool, main, question_path, read_rows, run_shard,
    validate_study_ledger,
)
from src.text_generation.sdar_value.data import Problem


MASK, EOS, OTHER_STOP, VOCAB = 0, 14, 15, 16
PROMPT = [1, 2, 3, 4, 5]


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


class TinyTokenizer:
    eos_token_id = EOS
    mask_token = "<MASK>"

    def apply_chat_template(self, messages, **kwargs):
        return messages[0]["content"]

    def __call__(self, text, **kwargs):
        return {"input_ids": torch.tensor([PROMPT])}

    def decode(self, tokens, **kwargs):
        assert kwargs["skip_special_tokens"]
        return r"\boxed{42}"


class TinyCache:
    def __init__(self):
        self.tokens = ()

    def get_seq_length(self):
        return len(self.tokens)


class TinyDecoder(torch.nn.Module):
    def __init__(self, *, stop_at=None, mutate_cache=False):
        super().__init__()
        self.calls = []
        self.stop_at = stop_at
        self.mutate_cache = mutate_cache

    def forward(self, block, *, attention_mask, position_ids, past_key_values, use_cache, store_kv):
        prefix = past_key_values.tokens
        start, size = len(prefix), block.shape[1]
        assert use_cache
        assert position_ids.tolist() == [list(range(start, start + size))]
        assert attention_mask.shape == (1, size, start + size)
        assert attention_mask.all()
        state = tuple(block[0].tolist())
        self.calls.append((store_kv, prefix, state))
        if store_kv or self.mutate_cache:
            past_key_values.tokens = prefix + state
        generator = torch.Generator().manual_seed(sum((i + 1) * tok for i, tok in enumerate(prefix + state)))
        logits = torch.randn((*block.shape, VOCAB), generator=generator) * 0.15
        logits[..., [MASK, EOS, OTHER_STOP]] = -torch.inf
        if self.stop_at is not None and start <= self.stop_at < start + size:
            logits[:, self.stop_at - start, EOS] = 30.0
            logits[:, self.stop_at - start - 1, OTHER_STOP] = 30.0
        hidden = torch.stack((block.float(), position_ids.float()), dim=-1)
        return SimpleNamespace(logits=logits, last_hidden_state=hidden)


class TinySDAR(torch.nn.Module):
    device = torch.device("cpu")

    def __init__(self, **decoder_options):
        super().__init__()
        self.decoder = TinyDecoder(**decoder_options)

    def get_decoder(self):
        return self.decoder

    def forward(self, block, **kwargs):
        return self.decoder(block, **kwargs)


def tiny_adapter(**decoder_options):
    settings = replace(MODELS["sdar8b"], block_length=4, steps=4)
    adapter = SDARAdapter(TinySDAR(**decoder_options), TinyTokenizer(), settings, MASK, [EOS],
                          cache_factory=TinyCache)
    adapter.prompt_style = "rcd"
    return adapter


def test_base_is_the_existing_adapter_and_path():
    native = tiny_adapter(stop_at=7)
    assert make_sampler(native, "base", 128) is native
    study_base = make_sampler(tiny_adapter(stop_at=7), "base", 128)
    assert type(study_base) is SDARAdapter
    direct, = native.generate("q", seed=21, max_new_tokens=10)
    wrapped, = study_base.generate("q", seed=21, max_new_tokens=10)
    assert wrapped == direct
    assert study_base.model.decoder.calls == native.model.decoder.calls
    assert wrapped.stop_token_id == EOS


def test_temperature_changes_only_native_token_temperature():
    base = tiny_adapter(stop_at=7)
    sampler = make_sampler(base, "temperature", 64)
    expected = tiny_adapter(stop_at=7)
    expected.settings = replace(expected.settings, temperature=0.75)
    assert type(sampler) is type(base) and sampler.settings == expected.settings
    assert base.settings.temperature == 0.6
    assert sampler.generate("q", seed=21, max_new_tokens=10) == expected.generate("q", seed=21, max_new_tokens=10)


def test_reranking_weights_all_subsets_and_breaks_ties_by_sample_order():
    rows = [
        {"sample_index": 0, "prm_last": 0.8, "correct": True},
        {"sample_index": 1, "prm_last": 0.8, "correct": False},
        {"sample_index": 2, "prm_last": 0.6, "correct": True},
    ]
    assert reranked_accuracy(rows[::-1], 1) == pytest.approx(2 / 3)
    assert reranked_accuracy(rows[::-1], 2) == pytest.approx(2 / 3)
    assert reranked_accuracy(rows[::-1], 3) == 1.0
    assert match_rerank_size(250, 100) == 2
    assert match_rerank_size(2000, 100) == 16
    assert holm_adjust({"H1": 0.04, "H2": 0.01, "H3": 0.025}) == {"H2": 0.03, "H3": 0.05, "H1": 0.05}


@pytest.mark.parametrize("budget", [64, 128])
def test_budget_is_proportional_over_rounded_blocks(budget):
    counts = [1] + [64] * 16
    schedule = allocate_budget(counts, budget)
    assert sum(schedule) == budget
    for i in range(len(counts)):
        assert sum(schedule[:i + 1]) == budget * sum(counts[:i + 1]) // sum(counts)
    assert allocate_budget([0, 3, 0, 5], budget) == [0, 3 * budget // 8, 0, 5 * budget // 8]


@pytest.mark.parametrize("arm", ["tlc", "remdm", "vgb_const", "vgb_mom_const", "cars"])
def test_sampler_ledger_determinism_and_finished_blocks(arm):
    adapter = tiny_adapter()
    sampler = make_sampler(adapter, arm, 64, tlc_steps=4)
    state = torch.random.get_rng_state()
    result, = sampler.generate("q", seed=5, max_new_tokens=18)
    assert torch.random.get_rng_state().equal(state)
    calls = adapter.model.decoder.calls.copy()
    adapter.model.decoder.calls.clear()
    repeat, = sampler.generate("q", seed=5, max_new_tokens=18)
    assert repeat == result
    assert adapter.model.decoder.calls == calls
    assert result.hit_max_length and len(result.token_ids) == 19  # RCD keeps the rounded block.
    assert MASK not in result.token_ids
    ledger = result.ledger
    assert ledger["sdar_nfe"] == result.nfe == result.batch_forwards == len(calls)
    assert ledger["prefill_nfe"] == 1
    assert ledger["commit_nfe"] == 5
    assert sum(write for write, _, _ in calls) == 6
    assert all(MASK not in state for write, _, state in calls if write)
    assert all(prefix[:4] == tuple(PROMPT[:4]) for _, prefix, _ in calls[1:])
    assert ledger["verifier_calls"] == ledger["verifier_forward_equivalents"] == 0
    if arm == "tlc":
        assert ledger["completion_nfe"] == 19
    if arm == "remdm":
        assert ledger["remask_steps"] == 64
        assert ledger["completion_nfe"] == 19 + 64
    if arm in ("vgb_const", "vgb_mom_const"):
        assert 0 < ledger["walk_forward_moves"] <= ledger["walk_nfe"] <= 64
    if arm == "cars":
        assert ledger["cars_checks"] == 1 and ledger["cars_nfe"] == 0


def test_eos_stops_after_commit_while_other_special_token_does_not():
    adapter = tiny_adapter(stop_at=7)
    sample, = make_sampler(adapter, "tlc", 64, tlc_steps=4).generate("q", seed=4, max_new_tokens=20)
    assert sample.stop_token_id == EOS
    assert sample.token_ids[-2:] == (OTHER_STOP, EOS)
    assert not sample.hit_max_length
    assert len(sample.token_ids) == 3
    assert adapter.model.decoder.calls[-1] == (True, tuple(PROMPT[:4]), (5, sample.token_ids[0], OTHER_STOP, EOS))


def test_backtracking_leaves_committed_cache_untouched():
    adapter = tiny_adapter()
    kv = TinyCache()
    kv.tokens = tuple(PROMPT[:4])
    harness = SDARBlockHarness(adapter, kv, torch.arange(8)[None], 4, len(PROMPT), 8, [8, 9], Ledger())
    adapter.tokenizer.decode = lambda tokens, **kwargs: str(tokens)
    assert harness.decode_state([5, 6, MASK, 7]) == "[8, 9, 6]"
    assert harness.decode_state([5, 6, EOS, 7]) == "[8, 9, 6]"
    a = [5, MASK, 7, MASK]
    b = [5, 10, MASK, MASK]
    first = harness.logits("", a)
    harness.logits("", b)
    torch.testing.assert_close(harness.logits("", a), first, rtol=0, atol=0)
    assert kv.tokens == tuple(PROMPT[:4])
    adapter.model.decoder.mutate_cache = True
    with pytest.raises(RuntimeError, match="cache length"):
        harness.logits("", b)


def test_head_uses_counted_candidate_features_and_sums_committed_prefix():
    adapter = tiny_adapter()
    received = []

    def score(features):
        received.append(features.clone())
        return torch.tensor([0.5])

    sampler = SearchSampler(adapter, "vgb_head", 64, verifier=ModelValue(SimpleNamespace(score=score), prm=False))
    sample, = sampler.generate("q", seed=72, max_new_tokens=6)
    ledger = sample.ledger
    assert ledger["sdar_nfe"] == len(adapter.model.decoder.calls)
    assert 0 < ledger["head_feature_nfe"] < ledger["verifier_calls"] == len(received)
    assert ledger["verifier_forward_equivalents"] == 0
    first_answer = sample.token_ids[:3]
    expected_current_mean = torch.tensor([[sum(first_answer) / 3, 6.0]])
    second_block_first_score = next(i for i, entry in enumerate(ledger["verifier_call_log"])
                                    if entry["block_start"] == 8)
    torch.testing.assert_close(received[second_block_first_score][:, :2], expected_current_mean)


@pytest.mark.parametrize("arm", ["vgb_prm", "vgb_mom_prm", "vgr", "vgr_swr"])
def test_prm_weights_and_calls(arm):
    adapter = tiny_adapter()
    calls = []

    def score(question, text, *, truncate_left):
        calls.append((question, text, truncate_left))
        return [0.5, 0.8], 2, 2

    verifier = ModelValue(SimpleNamespace(score=score), prm=True)
    sample, = SearchSampler(adapter, arm, 64, verifier=verifier).generate("q", seed=53, max_new_tokens=5)
    ledger = sample.ledger
    assert ledger["sdar_nfe"] == len(adapter.model.decoder.calls)
    assert ledger["verifier_calls"] == len(calls) > 0
    assert ledger["verifier_forward_equivalents"] == pytest.approx(0.93 * len(calls))
    assert all(question == "q" and truncate_left for question, _, truncate_left in calls)
    assert all(entry["value"] == pytest.approx(0.4) for entry in ledger["verifier_call_log"])
    assert MASK not in sample.token_ids
    if arm in ("vgr", "vgr_swr"):
        assert ledger["verifier_calls"] == 2 * ledger["walk_forward_moves"]
        assert ledger["walk_backward_moves"] == 0


def test_cars_checks_only_answer_format_and_keeps_draft_when_repair_fails():
    assert has_aime_answer(r"therefore \boxed{007}")
    assert not has_aime_answer(r"therefore \boxed{1000}")
    assert not has_aime_answer(r"therefore \boxed{1.25}")
    adapter = tiny_adapter(stop_at=7)
    adapter.tokenizer.decode = lambda tokens, **kwargs: "no boxed answer"
    original, = adapter.generate("q", seed=82, max_new_tokens=9)
    sample, = make_sampler(adapter, "cars", 64).generate("q", seed=82, max_new_tokens=9)
    assert sample.stop_token_id == EOS and sample.token_ids == original.token_ids
    assert 0 < sample.ledger["cars_nfe"] <= 64
    assert sample.ledger["cars_checks"] > 1
    assert not sample.ledger["cars_accepted"]


def test_bon_mmr_one_pool_matches_bon_without_an_archive():
    rows = [
        {"sample_index": 0, "token_ids": [1, 2, 3], "prm_last": 0.4, "correct": False},
        {"sample_index": 1, "token_ids": [2, 3, 4], "prm_last": 0.8, "correct": True},
        {"sample_index": 2, "token_ids": [5, 6, 7], "prm_last": 0.8, "correct": False},
    ]
    assert mmr_selection(rows[::-1], 3) == (1.0, 1.0)
    assert mmr_selection(rows, 2) == mmr_selection(rows[::-1], 2)


def test_left_truncation_keeps_the_latest_prm_steps(monkeypatch):
    from src.text_generation.sdar_value import prm

    scorer = prm.PRMScorer.__new__(prm.PRMScorer)
    scorer.device = "cpu"
    scorer.separator_id = 0
    scorer.encode = lambda question, steps: [99, *[part for i in range(len(steps)) for part in (i + 1, 0)], 99]

    def model(*, input_ids, use_cache):
        assert not use_cache
        assert input_ids.tolist() == [[2, 0, 3, 0, 99]]
        return (torch.zeros((*input_ids.shape, 2)),)

    scorer.model = model
    monkeypatch.setattr(prm, "MAX_CONTEXT", 5)
    assert scorer.score("q", "one\n\ntwo\n\nthree", truncate_left=True) == ([0.5, 0.5], 2, 3)


def test_pilot_split_and_problem_grader(tmp_path, monkeypatch):
    ids = [f"test-{i}" for i in range(128)]
    answer = r"\frac{1}{2}"
    choices = ([Problem(id_, "q", answer, "math") for id_ in ids]
               + [Problem(id_ + "-aime", "q", "17", "aime_pool", 2009) for id_ in ids])
    path = tmp_path / "problems.json"
    path.write_text(json.dumps({"problems": [asdict(problem) for problem in reversed(choices)]}))
    selected, digest = load_pilot_pool(path, "val", 2)
    assert selected == [asdict(problem) for problem in reversed(choices)
                        if problem.split == "val" and problem.year is None][:2]
    assert len(digest) == 64
    # Exact boxed matches enter the MATH grader without calling the symbolic verifier.
    monkeypatch.setitem(sys.modules, "math_verify", SimpleNamespace(verify=None))
    adapter = tiny_adapter()
    adapter.tokenizer.decode = lambda *args, **kwargs: r"\boxed{" + answer + "}"
    sampler = make_sampler(adapter, "vgb_const", 64)
    shard = run_shard(tmp_path, "pilot-val", selected, 0, 2, samples=2, batch=1, seed=0,
                      max_new_tokens=6, get_adapter=lambda: sampler, study_arm="vgb_const")
    summary = json.loads(shard.read_text())
    assert summary["questions"] == 2 and summary["avg_at_n"] == summary["maj_at_n"] == 1
    rows = read_rows(question_path(tmp_path, 0))
    assert rows[0]["correct"] and "correct_math_verify" not in rows[0]
    rows[0]["sdar_nfe"] += 1
    with pytest.raises(RuntimeError, match="Inconsistent sampler ledger"):
        validate_study_ledger(rows[0], "vgb_const")


def test_study_aime_secondary_grader_requires_last_box():
    assert grade_strict_aime("Final answer: 42", "42") == (None, False, False)
    assert grade_strict_aime(r"\boxed{41} then \boxed{042}", "42") == ("042", True, True)


def test_cli_pins_study_and_names_each_arm_budget(tmp_path, monkeypatch):
    from src.text_generation import aime_screen
    from src.text_generation.aime_samplers import SDAR_REVISION

    monkeypatch.delenv("AIME_MODEL_REVISION", raising=False)
    monkeypatch.setitem(sys.modules, "math_verify", SimpleNamespace(verify=None))
    monkeypatch.setattr(aime_screen, "load_adapter", lambda *args, **kwargs: tiny_adapter())
    problems = [Problem(f"demo-{i}", "q", "42", "math") for i in range(64)]
    path = tmp_path / "problems.json"
    path.write_text(json.dumps({"problems": [asdict(problem) for problem in problems]}))
    args = ["--model", "sdar8b", "--output-dir", str(tmp_path), "--pilot-pool", str(path),
            "--pilot-count", "1", "--max-new-tokens", "8"]
    for arm, budget in [("base", 64), ("base", 128), ("vgb_const", 64)]:
        main([*args, "--arm", arm, "--search-budget", str(budget)])
        run, = (tmp_path / "sdar8b").glob(f"*-{arm}-s{budget}-*/run.json")
        config = json.loads(run.read_text())
        assert config["model_revision"] == SDAR_REVISION
        assert config["sampler"]["arm"] == arm
        assert config["sampler"]["search_budget"] == budget
        assert config["prompt_style"] == "rcd" and config["batch_size"] == 1 and config["samples"] == 4
        assert (run.parent / "pilot-val" / "summary.json").is_file()
