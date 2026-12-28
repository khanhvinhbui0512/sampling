"""CPU tests against a tiny decoder with SDAR-style block attention and cache writes."""

from dataclasses import replace
from types import SimpleNamespace
import random

import numpy as np
import pytest
import torch
from torch import nn

from src.text_generation.aime_screen import MODELS, SDARAdapter, read_rows
from src.text_generation.sdar_value.collect import question_path, run_shard
from src.text_generation.sdar_value.data import Problem, boxed_answer, deduplicate, problem_split
from src.text_generation.sdar_value.features import (
    block_causal_mask, block_features, generated_stats, live_features, rollout_snapshots,
)
from src.text_generation.sdar_value.train import ValueHead, auroc, best_of_n, ece, fit_head, metrics


class ToyCache:
    def __init__(self):
        self.layers = {}

    def get_seq_length(self):
        return self.layers[0].shape[1] if self.layers else 0

    def crop(self, length):
        self.layers = {index: states[:, :length] for index, states in self.layers.items()}


class ToyDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, tokens, *, attention_mask, position_ids, past_key_values, use_cache, store_kv):
        hidden = torch.stack((tokens.float(), position_ids.expand_as(tokens).float()), dim=-1)
        weights = attention_mask.float() / attention_mask.sum(dim=-1, keepdim=True)
        self.calls.append((tokens.shape[1], use_cache, store_kv))
        for index in range(2):
            prefix = past_key_values.layers.get(index) if past_key_values is not None else None
            keys = torch.cat((prefix, hidden), dim=1) if prefix is not None else hidden
            if store_kv:
                past_key_values.layers[index] = keys
            hidden = (hidden + weights @ keys).tanh()
        return SimpleNamespace(last_hidden_state=hidden, past_key_values=past_key_values)


class ToyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = ToyDecoder()

    def get_decoder(self):
        return self.decoder

    def forward(self, tokens, **kwargs):
        self.decoder(tokens, **kwargs)
        # Row 0 stops at the last position of a block and row 1 at the first position of the next.
        choices = torch.tensor([[1, 1, 1, 2, 4, 8, 3, 3], [1, 1, 1, 5, 6, 7, 8, 3]])
        batch = tokens.shape[0]
        sampled = choices[:batch, kwargs["position_ids"][0]]
        logits = torch.full((*tokens.shape, 10), -100.0)
        return SimpleNamespace(logits=logits.scatter_(-1, sampled.unsqueeze(-1), 100.0))


class ToyAdapter(SDARAdapter):
    def encode_prompt(self, question):
        return torch.tensor([[1, 1, 1]])


def _full_hidden(model, tokens, block_size):
    pos = torch.arange(tokens.shape[1]).unsqueeze(0)
    mask = block_causal_mask(pos, block_size)
    return model(tokens, attention_mask=mask, position_ids=pos, past_key_values=None,
                 use_cache=False, store_kv=False).last_hidden_state


def test_block_mask_equivalence_and_live_features():
    model = ToyDecoder()
    tokens = torch.tensor([[1, 2, 2, 1, 3, 5, 2, 6, 3, 1, 5, 1]])
    size, prompt, answer_length = 4, 2, 9
    full_hidden = _full_hidden(model, tokens, size)
    cache = ToyCache()
    blocks = []
    for start in range(0, tokens.shape[1], size):
        end = start + size
        block_hidden = model(tokens[:, start:end], attention_mask=torch.ones((1, size, end), dtype=torch.bool),
                             position_ids=torch.arange(start, end).unsqueeze(0), past_key_values=cache,
                             use_cache=True, store_kv=True).last_hidden_state
        blocks.append(block_hidden)
    torch.testing.assert_close(full_hidden, torch.cat(blocks, dim=1))

    model.calls.clear()
    snapshots = rollout_snapshots(model, tokens, prompt_length=prompt, answer_length=answer_length,
                                  block_size=size, mask_id=9, masked_snapshots=2,
                                  cache_factory=ToyCache, rng=random.Random(1))
    assert model.calls == [(12, True, True), (4, True, False), (4, True, False)]
    for snapshot in snapshots[:3]:
        end = (snapshot.block_index + 1) * size
        prefix_hidden = _full_hidden(model, tokens[:, :end], size)
        expected = torch.cat((prefix_hidden[0, prompt:min(end, prompt + answer_length)].mean(dim=0),
                              prefix_hidden[0, -1]))
        torch.testing.assert_close(snapshot.features, expected)
    assert [s.prefix_tokens for s in snapshots[:3]] == [2, 6, 9]
    assert snapshots[2].prefix_frac == 1

    cache.crop(4)
    partial = tokens[:, 4:8].clone()
    partial[:, [1, 3]] = 9
    full_masked = _full_hidden(model, torch.cat((tokens[:, :4], partial), dim=1), size)
    generated = torch.ones_like(partial, dtype=torch.bool)
    prefix_sum, count = generated_stats(full_hidden[:, :4], torch.tensor([[False, False, True, True]]))
    visible = full_masked[:, [2, 3, 4, 6]].mean(dim=1)
    expected = torch.cat((visible, full_masked[:, -4:].mean(dim=1)), dim=-1)
    result = live_features(model, partial, cache, generated, prefix_sum=prefix_sum, prefix_count=count, mask_id=9)
    torch.testing.assert_close(result, expected)
    assert cache.get_seq_length() == 4
    torch.testing.assert_close(result, block_features(full_masked[:, -4:], partial, generated,
                                                       prefix_sum=prefix_sum, prefix_count=count, mask_id=9))


def test_rollout_label_propagation_and_resume(tmp_path):
    tokenizer = SimpleNamespace(decode=lambda ids, **_: r"\boxed{42}" if tuple(ids) == (2, 4) else r"\boxed{24}")
    adapter = ToyAdapter(ToyLM(), tokenizer, replace(MODELS["sdar8b"], block_length=2, steps=2),
                         9, [8], cache_factory=ToyCache)
    problem = Problem("aime-example", "Question", "042", "aime_pool", 2000)
    settings = {"samples": 2, "batch": 2, "seed": 30, "max_new_tokens": 4, "masked_snapshots": 2}
    run_shard(tmp_path, [problem], 0, 1, lambda: adapter, **settings)
    path = question_path(tmp_path, 0)
    rows = read_rows(path.with_suffix(".jsonl"))
    assert [row["label"] for row in rows] == [1, 0]
    assert [row["token_ids"] for row in rows] == [[2, 4], [5, 6, 7]]
    assert all(row["nfe"] > 0 for row in rows)
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as data:
        assert data["features"].dtype == np.float16
        for sample, label, terminal_block in [(0, 1, 2), (1, 0, 3)]:
            belongs = data["sample_index"] == sample
            clean = belongs & ~data["is_masked"]
            assert np.all(data["labels"][belongs] == label)
            assert (belongs & data["is_masked"]).sum() == 2
            assert data["block_index"][clean].max() == terminal_block
            assert data["prefix_frac"][clean][-1] == 1.0

    def unexpected_model_load():
        pytest.fail("Resume attempted to load a model for a completed question")

    run_shard(tmp_path, [problem], 0, 1, unexpected_model_load, **settings)


def test_dedupe_and_deterministic_split():
    old = Problem("aime-2005-1", "Unique sample", "042", "aime_pool", 2005)
    holdouts = [Problem("aime24-0", "Compute $X+Y$.", "004", "aime24", 2024),
                Problem("aime25-a", "Find the value", "100", "aime25", 2025),
                Problem("aime25-b", "Find the alternate value", "100", "aime25", 2025)]
    candidates = [old, Problem("math-0", r"Compute $x\quad+\, y$.", "4", "math"),
                  Problem("math-1", "  Find the VALUE", "100", "math"),
                  Problem("math-2", "find the alternate value", "100", "math"),
                  Problem("math-3", "Variant wording", "0004", "math", 2024),
                  Problem("math-4", "Unique $ sample", "42", "math"),
                  Problem("math-5", "Unique AIME 2025 entry", "17", "math"),
                  Problem("math-6", "Same gold in another year", "004", "math", 2023)]
    assert deduplicate(candidates, holdouts) == [old, candidates[-1]]
    assert deduplicate(reversed(candidates), holdouts) == [old, candidates[-1]]
    assert boxed_answer(r"\boxed{2}, then \boxed{\frac{4}{3}}") == r"\frac{4}{3}"
    assert boxed_answer("Final answer is 3") is None
    ids = [f"problem-{n}" for n in range(1000)]
    splits = {identifier: problem_split(identifier) for identifier in ids}
    assert splits == {identifier: problem_split(identifier) for identifier in reversed(ids)}
    assert 760 <= list(splits.values()).count("train") <= 840
    assert {"train", "val", "test"} == set(splits.values())


def test_value_head_trains_and_reloads(tmp_path):
    rng = np.random.default_rng(22)
    labels = np.tile([0, 0, 0, 1], 32).astype(np.uint8)
    base = np.array([2, -2, 1, -1, 1, -1], dtype=np.float32)
    features = (rng.normal(scale=0.2, size=(len(labels), len(base)))
                + (2 * labels.astype(float) - 1)[:, None] * base).astype(np.float16)
    torch.manual_seed(123)
    head = ValueHead(input_size=6)
    report = fit_head(head, features[:64], labels[:64], features[64:96], labels[64:96],
                      epochs=12, patience=4, batch_size=16, learning_rate=0.005)
    scores = head.score(features[96:]).numpy()
    assert report["pos_weight"] == 3
    assert auroc(labels[96:], scores) == 1.0
    path = tmp_path / "head.pt"
    head.save(path)
    reloaded = ValueHead.load(path)
    assert not reloaded.training
    torch.testing.assert_close(reloaded.score(features[96:]), torch.from_numpy(scores))


def test_metrics_and_end_state_reranking():
    assert auroc([0, 1, 0, 1], [0.2, 0.2, 0.4, 0.9]) == 0.625
    assert auroc([0, 0], [0.2, 0.6]) is None
    assert ece([0, 1, 1, 0], [0.1, 0.8, 1.0, 0.0]) == pytest.approx(0.075)
    assert metrics(np.array([0, 1]), np.array([0.25, 0.75]))["brier"] == 0.0625
    test = {"is_masked": np.array([False, False, True, False, False]),
            "problem_id": np.array(["p"] * 5), "sample_index": np.array([0, 0, 0, 1, 2]),
            "block_index": np.array([1, 2, 2, 2, 2]), "labels": np.array([1, 1, 1, 0, 0])}
    rows = {"p": [{"sample_index": i, "parsed": True, "grader": "aime_pool", "extracted_answer": answer}
                  for i, answer in enumerate(["1", "002", "2"])]}
    result = best_of_n(test, {"value": np.array([0.1, 0.9, 0.2, 0.7, 0.6])}, rows)
    assert result == {"questions": 1, "n": 3, "value": 1.0, "mean_accuracy": 1 / 3, "majority_vote": 0.0}
