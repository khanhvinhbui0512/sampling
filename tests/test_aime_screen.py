"""CPU-only tests of the AIME screen with fake tokenizers and tiny models."""

from dataclasses import replace
import json
from types import SimpleNamespace

import pytest
import torch

from src.text_generation.aime_screen import (
    Generation, LLaDA2Adapter, MODELS, SDARAdapter, TraDoAdapter, audit_run, chunk_seed,
    question_path, read_rows, run_shard, sdar_token_ids, summarize,
)
from src.text_generation.flash_attn_shim.flash_attn import flash_attn_func
from src.text_generation.flash_attn_shim.flash_attn.ops.triton.layer_norm import rms_norm_fn


SDAR_USER = "A problem\nPlease reason step by step, and put your final answer within \\boxed{}.\n"
TRADO_PROMPT = (
    "<|im_start|>user\nA problem\nPlease reason step by step, and put your final answer within "
    "\\boxed{}.<|im_end|>\n<|im_start|>assistant\n"
)


class FakeTokenizer:
    def __init__(self):
        self.templates = []

    def apply_chat_template(self, messages, **kwargs):
        self.templates.append((messages, kwargs))
        return "<user>" + messages[0]["content"] + "</user><assistant>"

    def __call__(self, prompt, *, add_special_tokens, return_tensors):
        assert prompt.endswith(("<assistant>", "<|im_start|>assistant\n"))
        assert not add_special_tokens and return_tensors == "pt"
        return {"input_ids": torch.tensor([[1, 1, 1]])}

    def decode(self, tokens, *, skip_special_tokens, clean_up_tokenization_spaces):
        assert skip_special_tokens and not clean_up_tokenization_spaces
        assert set(tokens).issubset({2, 4})
        return "x" * len(tokens)


def test_exact_prompts_and_audit(tmp_path):
    tokenizer = FakeTokenizer()
    sdar = SDARAdapter(None, tokenizer, MODELS["sdar8b"], 0, [3], cache_factory=dict, backend="shim")
    trado = TraDoAdapter(None, tokenizer, MODELS["trado8b"], 0, [3], cache_factory=dict)
    assert trado.render_prompt("A problem") == TRADO_PROMPT
    assert tokenizer.templates == []
    assert sdar.render_prompt("A problem") == "<user>" + SDAR_USER + "</user><assistant>"
    assert tokenizer.templates == [
        ([{"role": "user", "content": SDAR_USER}], {"add_generation_prompt": True, "tokenize": False})
    ]

    path = tmp_path / "run.json"
    path.write_text('{"model_revision": "example"}')
    audit_run(tmp_path, "aime24", {"id": "aime24-12", "question": "A problem"}, sdar)
    audit = json.loads(path.read_text())
    assert audit["backend"] == "shim"
    assert audit["question_0_prompts"]["aime24"] == {
        "prompt_id": "aime24-12", "rendered_prompt": "<user>" + SDAR_USER + "</user><assistant>",
    }


@pytest.mark.parametrize(("model", "eos"), [("sdar8b", [151645, 151643]), ("trado8b", None)])
def test_exact_special_token_ids(model, eos):
    def tokens_to_ids(token):
        if isinstance(token, list):
            assert token == ["<|im_end|>", "<|endoftext|>"]
            return [151645, 151643]
        assert token == "<|MASK|>"
        return 151669

    tokenizer = SimpleNamespace(convert_tokens_to_ids=tokens_to_ids, pad_token_id=151643)
    assert sdar_token_ids(model, tokenizer, eos) == (151669, (151645, 151643))
    tokenizer.convert_tokens_to_ids = lambda token: 151643
    with pytest.raises(ValueError, match="<\\|MASK\\|>"):
        sdar_token_ids(model, tokenizer, eos)


class FakeSDAR(torch.nn.Module):
    device = torch.device("cpu")

    def __init__(self):
        super().__init__()
        self.calls = []
        self.eos_offset = 0

    def forward(self, input_ids, *, attention_mask, position_ids, past_key_values,
                use_cache, store_kv):
        seen = past_key_values.get("length", 0)
        assert use_cache
        assert attention_mask.shape == (1, input_ids.shape[1], seen + input_ids.shape[1])
        assert position_ids.tolist() == [list(range(seen, seen + input_ids.shape[1]))]
        self.calls.append((store_kv, input_ids.tolist()))
        if store_kv:
            past_key_values["length"] = seen + input_ids.shape[1]
        logits = torch.full((*input_ids.shape, 5), -torch.inf)
        logits[..., 2] = 0.0
        if seen == 4:
            logits[0, self.eos_offset, 2] = -torch.inf
            logits[0, self.eos_offset, 3] = 0.0
            if input_ids.shape[0] == 2:
                logits[1, :, 4] = 0.0  # Each of two masked positions has 0.5 confidence.
        return SimpleNamespace(logits=logits)


@pytest.mark.parametrize(("adapter_class", "model_name"), [
    (SDARAdapter, "sdar8b"), (TraDoAdapter, "trado8b"),
])
def test_batch_counts_per_row_and_freezes_finished_rows(adapter_class, model_name):
    model = FakeSDAR()
    settings = replace(MODELS[model_name], block_length=2, steps=2)
    adapter = adapter_class(model, FakeTokenizer(), settings, 0, [3], cache_factory=dict)
    observed = []

    def observe(logits):
        observed.append(logits.shape)
        return logits

    first, second = adapter.generate(
        "A problem", seed=1, max_new_tokens=5, batch_size=2, transform_logits=observe,
    )
    assert first == Generation("x", (2,), 5, 8, False, 3)
    assert second.text == "xxxxx" and second.tokens_generated == 5 and second.hit_max_length
    assert second.nfe == second.batch_forwards == len(model.calls) == 8
    assert observed == [(2, 2, 5)] * 4
    assert model.calls[4][1][0] == model.calls[5][1][0] == [3, 2]
    assert model.calls[6][1][0] == model.calls[7][1][0] == [3, 3]

    early, = adapter.generate("A problem", seed=1, max_new_tokens=5)
    assert early == Generation("x", (2,), 5, 5, False, 3)

    # EOS lands at the first position outside this shorter generation budget.
    model.eos_offset = 1
    solo, = adapter.generate("A problem", seed=1, max_new_tokens=2)
    assert solo == Generation("xx", (2, 2), 5, 5, True)


class FakeLLaDA2(torch.nn.Module):
    device = torch.device("cpu")

    def __init__(self):
        super().__init__()
        self.head = torch.nn.Identity()
        self.forward_calls = 0
        self.sample_calls = 0

    def get_output_embeddings(self):
        return self.head

    def forward(self, input_ids, *, use_cache=False):
        assert not use_cache
        self.forward_calls += 1
        hidden = torch.zeros((*input_ids.shape, 4))
        hidden[..., 2] = 2.0
        return SimpleNamespace(logits=self.head(hidden))

    def _sample_with_temperature_topk_topp(self, logits, *, temperature, top_k, top_p):
        self.sample_calls += 1
        assert temperature == 0.7 and top_k is None and top_p is None
        confidence, tokens = logits.softmax(dim=-1).max(dim=-1)
        return tokens, confidence

    def generate(self, *, inputs, gen_length, block_length, steps, temperature,
                 top_k, top_p, threshold, minimal_topk, eos_early_stop, eos_id, mask_id):
        assert (gen_length, block_length, steps) == (6, 2, 2)
        assert threshold == 0.95 and minimal_topk == 1 and eos_early_stop
        for _ in range(2):
            logits = self.forward(inputs).logits
            assert logits.shape == (1, 2, 4)
            tokens, confidence = self._sample_with_temperature_topk_topp(
                logits, temperature=temperature, top_k=top_k, top_p=top_p,
            )
            assert tokens.tolist() == [[2, 2]]
            assert (confidence < 1).all()
        if not temperature:
            return torch.cat((inputs, torch.tensor([[2, eos_id]])), dim=1)
        return torch.tensor([[2, 2, eos_id]])


@pytest.mark.parametrize(("temperature", "expected", "sample_calls"), [
    (0.0, Generation("x", (2,), 2, 2, False, 3), 0),
    (0.7, Generation("xx", (2, 2), 2, 2, False, 3), 2),
])
def test_llada2_counts_native_forwards(temperature, expected, sample_calls):
    model = FakeLLaDA2()
    settings = replace(MODELS["llada2mini"], block_length=2, steps=2, temperature=temperature)
    adapter = LLaDA2Adapter(model, FakeTokenizer(), settings, 0, [3])
    result, = adapter.generate("A problem", seed=1, max_new_tokens=6)
    assert result == expected
    assert model.forward_calls == result.nfe
    assert model.sample_calls == sample_calls
    assert adapter.denoise_step(torch.ones((1, 3), dtype=torch.long)).shape == (1, 2, 4)
    assert adapter.nfe == model.forward_calls == 3


@pytest.mark.parametrize("causal", [False, True])
def test_attention_shim_matches_eager_cpu(causal):
    rng = torch.Generator().manual_seed(3)
    q = torch.randn(2, 3, 4, 8, generator=rng)
    k = torch.randn(2, 5, 2, 8, generator=rng)
    v = torch.randn(2, 5, 2, 8, generator=rng)
    scale = 0.4
    scores = torch.einsum("bqhd,bkhd->bhqk", q, k.repeat_interleave(2, dim=2)) * scale
    if causal:
        scores = scores.masked_fill(~torch.ones(3, 5, dtype=torch.bool).tril(2), -torch.inf)
    expected = torch.einsum("bhqk,bkhd->bqhd", scores.softmax(dim=-1), v.repeat_interleave(2, dim=2))
    torch.testing.assert_close(flash_attn_func(q, k, v, softmax_scale=scale, causal=causal),
                               expected, atol=1e-6, rtol=1e-5)


def test_rms_shim_accumulates_in_fp32_on_cpu():
    x = torch.tensor([[0.25, -1.0, 2.0, -4.0]], dtype=torch.bfloat16)
    w = torch.tensor([0.5, 0.25, 2.0, 1.0], dtype=x.dtype)
    bias = torch.tensor([0.125, 0.0, 0.0, 0.0], dtype=x.dtype)
    expected = ((x.float() / (x.float().square().mean() + 1e-6).sqrt()) * w + bias).to(x.dtype)
    torch.testing.assert_close(rms_norm_fn(x, w, bias=bias), expected, atol=0, rtol=0)


def test_resume_preserves_questions_and_replays_incomplete_question(tmp_path):
    examples = [
        {"id": "aime24-12", "question": "First problem", "answer": "42"},
        {"id": "aime24-3", "question": "Second problem", "answer": "42"},
    ]
    calls = []

    class FakeAdapter:
        interrupt = True

        def generate(self, question, *, seed, max_new_tokens, batch_size):
            calls.append((question, seed, batch_size))
            if self.interrupt and len(calls) == 4:
                raise RuntimeError("interrupted")
            return [Generation(r"\boxed{42}", (2,), 3, 4, False)] * batch_size

    adapter = FakeAdapter()
    kwargs = dict(samples=3, batch=2, seed=7, max_new_tokens=32, get_adapter=lambda: adapter)
    with pytest.raises(RuntimeError, match="interrupted"):
        run_shard(tmp_path, "aime24", examples, 0, 2, **kwargs)
    first_question = read_rows(question_path(tmp_path, 0))
    assert len(first_question) == 3 and first_question[0]["correct"]
    assert first_question[0]["seed"] == first_question[1]["seed"]
    assert not question_path(tmp_path, 1).exists()

    adapter.interrupt = False
    calls.clear()
    shard = run_shard(tmp_path, "aime24", examples, 0, 2, **kwargs)
    assert read_rows(question_path(tmp_path, 0)) == first_question
    assert calls == [
        ("Second problem", chunk_seed(7, "aime24-3", 0), 2),
        ("Second problem", chunk_seed(7, "aime24-3", 1), 1),
    ]
    summary = json.loads(shard.read_text())
    assert summary["pass_at_k"] == {"1": 1.0, "2": 1.0}
    assert summary["batch_forwards"] == 16

    def unexpected_load():
        pytest.fail("A completed shard must skip adapter loading")

    kwargs["get_adapter"] = unexpected_load
    assert run_shard(tmp_path, "aime24", [], 0, 2, **kwargs) == shard


def test_metrics_count_shared_batch_costs_once():
    rows = [
        {
            "prompt_id": f"aime24-{question}", "correct": sample <= question,
            "parsed": sample != 3 or question == 0,
            "hit_max_length": sample == 3 and question == 1,
            "tokens_generated": 2 * sample, "nfe": sample + 1,
            "seconds": 0.25, "batch_chunk": sample // 2, "batch_forwards": 4,
        }
        for question in range(2) for sample in range(4)
    ]
    summary = summarize(rows)
    assert summary["questions"] == 2 and summary["samples_per_question"] == 4
    assert summary["pass_at_k"] == pytest.approx({"1": 0.375, "2": 2 / 3, "4": 1.0})
    assert summary["parse_rate"] == 0.875
    assert summary["truncation_rate"] == 0.125
    assert summary["mean_tokens"] == 3
    assert summary["mean_nfe"] == 2.5
    assert summary["batch_forwards"] == 16
    assert summary["wall_time_seconds"] == 1


RCD_USER = (
    "Solve the following math problem efficiently and clearly.  The last line of your response "
    "should be of the following format: 'Therefore, the final answer is: $\\boxed{ANSWER}$. I hope "
    "it is correct' (without quotes) where ANSWER is just the final number or expression that "
    "solves the problem. Think step by step before answering.\n\nA problem"
)


def test_rcd_prompt_matches_lighteval_aime_prompt():
    tokenizer = FakeTokenizer()
    sdar = SDARAdapter(None, tokenizer, MODELS["sdar8b"], 0, [3], cache_factory=dict, backend="shim")
    sdar.prompt_style = "rcd"
    assert sdar.render_prompt("A problem") == "<user>" + RCD_USER + "</user><assistant>"
    assert tokenizer.templates == [
        ([{"role": "user", "content": RCD_USER}], {"add_generation_prompt": True, "tokenize": False})
    ]


def test_rcd_style_rejected_for_other_models(tmp_path):
    from src.text_generation.aime_screen import main

    with pytest.raises(SystemExit):
        main(["--model", "trado8b", "--dataset", "aime24", "--output-dir", str(tmp_path),
              "--prompt-style", "rcd"])


def test_math_verify_grading_and_summary():
    pytest.importorskip("math_verify")
    from src.text_generation.aime_screen import grade_math_verify

    assert grade_math_verify("so Therefore, the final answer is: $\\boxed{33}$. I hope it is correct", "33")
    assert not grade_math_verify("Therefore, the final answer is: $\\boxed{34}$.", "33")
    assert not grade_math_verify("no answer here", "33")
    assert grade_math_verify(r"<think>Therefore, the final answer is: $\boxed{33}$. I hope it is correct</think>",
                             "033")
    rows = [{"prompt_id": "q", "sample_index": i, "batch_chunk": 0, "correct": i == 0,
             "correct_math_verify": i < 2, "parsed": True, "hit_max_length": False,
             "tokens_generated": 1, "nfe": 1, "batch_forwards": 1, "seconds": 1.0} for i in range(4)]
    summary = summarize(rows)
    assert summary["pass_at_k"]["1"] == 0.25
    assert summary["pass_at_k_math_verify"]["1"] == 0.5
    assert "pass_at_k_math_verify" not in summarize([{k: v for k, v in r.items()
                                                       if k != "correct_math_verify"} for r in rows])
