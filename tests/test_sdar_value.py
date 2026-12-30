"""CPU tests against a tiny decoder with SDAR-style block attention and cache writes."""

from dataclasses import asdict, replace
from types import SimpleNamespace
import random

import numpy as np
import pytest
import torch
from torch import nn

from src.text_generation.aime_screen import MODELS, SDARAdapter, read_rows, write_json
from src.text_generation.sdar_value.collect import (
    LEGACY_PROTOCOL, PROTOCOL, generate_committed, pool_digest, question_path, run_shard, save_question,
)
from src.text_generation.sdar_value.data import Problem, boxed_answer, deduplicate, problem_split, source_revisions
from src.text_generation.sdar_value.features import (
    block_causal_mask, block_features, generated_stats, live_features, rollout_snapshots,
    select_trajectory_states, snapshot_indices,
)
from src.text_generation.sdar_value.partial_eval import (
    load_prm_cache, score_prm, select_masked_snapshot, select_snapshot, verifier_gate, within_problem_auroc,
)
from src.text_generation.sdar_value.train import ValueHead, auroc, best_of_n, ece, fit_head, metrics, read_collection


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


@pytest.mark.parametrize(("num_states", "count", "expected"), [
    (9, 4, [0, 3, 5, 8]),
    (6, 3, [0, 2, 5]),  # MDM-VGB's Python round uses half-to-even.
    (3, 8, [0, 1, 2]),  # MDM-VGB emits repeats here, which we deduplicate.
    (6, 1, [5]),
    (1, 8, [0]),
    (0, 8, []),
    (6, 0, []),
])
def test_mdm_vgb_snapshot_indices(num_states, count, expected):
    assert snapshot_indices(num_states, count) == expected


def test_capture_uses_sdar_block_offsets_and_preserves_generation():
    class RecordingAdapter(ToyAdapter):
        def _generate_tokens(self, input_ids, max_new_tokens, transform_logits, generator):
            outputs = super()._generate_tokens(input_ids, max_new_tokens, transform_logits, generator)
            self.generator_state = generator.get_state()
            return outputs

    tokenizer = SimpleNamespace(decode=lambda ids, **_: str(ids))
    settings = replace(MODELS["sdar8b"], block_length=2, steps=2, threshold=1.0)
    adapter = RecordingAdapter(ToyLM(), tokenizer, settings, 9, [8], cache_factory=ToyCache)
    options = {"seed": 30, "max_new_tokens": 4, "batch_size": 2}
    expected = adapter.generate("Question", **options)
    generator_state = adapter.generator_state
    draws, committed, trace = generate_committed(adapter, "Question", **options)

    assert draws == expected
    torch.testing.assert_close(adapter.generator_state, generator_state)
    assert trace.block_starts == [2, 4, 4, 6, 6]
    assert trace.blocks.dtype == torch.int32 and trace.blocks.device.type == "cpu"
    assert trace.blocks[0].tolist() == [[1, 9], [1, 9]]  # Prompt tail plus masked answer position.
    assert trace.blocks[1, 0].tolist() == [9, 9]
    assert (trace.blocks[2, 0] == 9).sum().item() == 1
    assert trace.blocks[3:, 0].tolist() == [[8, 8], [8, 8]]  # Row 0 is already inactive.
    assert committed.tolist() == [[1, 1, 1, 2, 4, 8, 8, 8], [1, 1, 1, 5, 6, 7, 8, 3]]

    row0_states = select_trajectory_states(trace, 0, prompt_length=3, answer_end=5, mask_id=9, count=8)
    expected_steps = [0, 1] + ([2] if trace.blocks[2, 0, 0] == 9 else [])
    assert [step for _, _, step in row0_states] == expected_steps
    states = select_trajectory_states(trace, 1, prompt_length=3, answer_end=6, mask_id=9, count=8)
    model = adapter.model.get_decoder()
    snapshots = rollout_snapshots(model, committed[1:2], prompt_length=3, answer_length=3,
                                  block_size=2, mask_id=9, masked_snapshots=8,
                                  cache_factory=ToyCache, trajectory_states=states)
    masked = [snap for snap in snapshots if snap.is_masked]
    assert [snap.trajectory_step for snap in masked] == [1, 2, 0]
    assert [snap.prefix_tokens for snap in masked] == [1, 2, 0]
    assert [snap.mask_frac for snap in masked] == [1.0, 0.5, 0.5]
    for start, block, step in states:
        snapshot = next(snap for snap in masked if snap.trajectory_step == step)
        ids = torch.cat((committed[1:2, :start], block), dim=1)
        hidden = _full_hidden(model, ids, 2)[0]
        visible = (torch.arange(ids.shape[1]) >= 3) & (ids[0] != 9)
        mean = hidden[visible].sum(dim=0) / max(1, visible.sum().item())
        torch.testing.assert_close(snapshot.features, torch.cat((mean, hidden[-2:].mean(dim=0))))


@pytest.mark.parametrize("masked_source", ["trajectory", "random"])
def test_rollout_label_propagation_and_resume(tmp_path, masked_source):
    tokenizer = SimpleNamespace(decode=lambda ids, **_: r"\boxed{42}" if tuple(ids) == (2, 4) else r"\boxed{24}")
    adapter = ToyAdapter(ToyLM(), tokenizer, replace(MODELS["sdar8b"], block_length=2, steps=2),
                         9, [8], cache_factory=ToyCache)
    problem = Problem("aime-example", "Question", "042", "aime_pool", 2000)
    settings = {"samples": 2, "batch": 2, "seed": 30, "max_new_tokens": 4, "masked_snapshots": 2,
                "masked_source": masked_source}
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
            masked = belongs & data["is_masked"]
            assert np.all(data["labels"][belongs] == label)
            assert masked.sum() == 2
            assert data["trajectory_step"][masked].tolist() == ([1, 0] if masked_source == "trajectory" else [-1, -1])
            assert np.all(data["trajectory_step"][clean] == -1)
            assert data["block_index"][clean].max() == terminal_block
            assert data["prefix_frac"][clean][-1] == 1.0

    def unexpected_model_load():
        pytest.fail("Resume attempted to load a model for a completed question")

    run_shard(tmp_path, [problem], 0, 1, unexpected_model_load, **settings)


@pytest.mark.parametrize("protocol", [LEGACY_PROTOCOL, PROTOCOL])
def test_read_collection_validates_snapshot_protocol(tmp_path, protocol):
    ids = [f"problem-{i}" for i in range(100)]
    problems = [Problem(next(i for i in ids if problem_split(i) == split), "Question", "042", "aime_pool")
                for split in ("train", "val", "test")]
    manifest = {"protocol": protocol, "samples": 1, "problem_pool_sha256": pool_digest(problems)}
    if protocol == PROTOCOL:
        manifest["masked_source"] = "trajectory"
    write_json(tmp_path / "run.json", manifest)
    write_json(tmp_path / "problems.json", {"protocol": protocol, "revisions": source_revisions(),
                                            "problems": [asdict(problem) for problem in problems]})
    question_path(tmp_path, 0).parent.mkdir()
    for index, problem in enumerate(problems):
        path = question_path(tmp_path, index)
        rows = [{"problem_id": problem.id, "sample_index": 0, "split": problem.split, "label": 1}]
        arrays = {"features": np.zeros((2, 4)), "labels": np.ones(2), "prefix_tokens": np.array([2, 1]),
                  "problem_id": np.array([problem.id] * 2), "sample_index": np.zeros(2, dtype=int),
                  "is_masked": np.array([False, True]), "prefix_frac": np.array([1.0, 0.5]),
                  "block_index": np.zeros(2, dtype=int)}
        if protocol == PROTOCOL:
            arrays["trajectory_step"] = np.array([-1, 0])
        save_question(path, rows, arrays)
    assert read_collection(tmp_path)[2] == manifest

    if protocol == PROTOCOL:
        arrays.pop("trajectory_step")
    else:
        arrays["trajectory_step"] = np.array([-1, 0])
    save_question(path, rows, arrays)
    with pytest.raises(ValueError, match="Snapshot schema"):
        read_collection(tmp_path)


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
    assert report["loss"] == "mse"
    assert "pos_weight" not in report and "log_pos_weight" not in head.state_dict()
    torch.testing.assert_close(torch.from_numpy(scores), head(torch.from_numpy(features[96:]).float()).sigmoid())
    assert auroc(labels[96:], scores) == 1.0
    path = tmp_path / "head.pt"
    head.save(path)
    reloaded = ValueHead.load(path)
    assert not reloaded.training
    torch.testing.assert_close(reloaded.score(features[96:]), torch.from_numpy(scores))


def test_legacy_checkpoint_folds_score_offset_into_bias(tmp_path):
    head = ValueHead(input_size=2, hidden_size=4).eval()
    features = torch.tensor([[1.0, 2.0], [2.0, 1.0]])
    offset = torch.tensor(1.1)
    path = tmp_path / "legacy.pt"
    torch.save({"input_size": 2, "hidden_size": 4,
                "state_dict": {**head.state_dict(), "log_pos_weight": offset}}, path)
    reloaded = ValueHead.load(path)
    torch.testing.assert_close(reloaded.score(features), (head(features) - offset).sigmoid())
    assert "log_pos_weight" not in reloaded.state_dict()


@pytest.mark.parametrize(("loss", "gradient"), [("mse", 0.125), ("bce", 0.25)])
def test_fit_head_uses_unweighted_loss_and_selects_lowest_validation_loss(monkeypatch, loss, gradient):
    class ScriptedHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.train_logit = nn.Parameter(torch.zeros(()))
            self.register_buffer("val_logits", torch.zeros(2))

        def forward(self, features):
            return self.train_logit.expand(len(features)) if self.training else self.val_logits

    head = ScriptedHead()
    probabilities = torch.tensor([[0.80, 0.85], [0.54, 0.48], [0.90, 0.99]])
    schedule = iter(probabilities)

    def step():
        assert head.train_logit.grad.item() == pytest.approx(gradient)
        head.val_logits.copy_(next(schedule).logit())
        head.train_logit.grad = None

    monkeypatch.setattr(torch.optim, "AdamW", lambda *args, **kwargs: SimpleNamespace(
        step=step, zero_grad=lambda **_: None,
    ))
    labels = torch.tensor([0.0, 1.0])
    report = fit_head(head, np.zeros((4, 1)), [0, 0, 0, 1], np.zeros((2, 1)), labels.numpy(),
                      loss=loss, epochs=5, batch_size=4, patience=1)
    expected = metrics(labels.numpy(), probabilities[1].numpy())
    losses = {"mse": expected["brier"], "bce": nn.functional.binary_cross_entropy(probabilities[1], labels).item()}
    assert report["best_epoch"] == 2 and report["epochs_run"] == 3
    assert report["recipe"] == "mdm-vgb" and report["selection_rule"] == "min_val_loss"
    assert report["val_loss"] == pytest.approx(losses[loss])
    assert report["val_auroc"] == expected["auroc"] == 0
    assert report["val_brier"] == pytest.approx(expected["brier"])
    assert report["val_ece"] == pytest.approx(expected["ece"])
    torch.testing.assert_close(head.val_logits.sigmoid(), probabilities[1])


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


def test_partial_within_problem_auroc_pools_pairs_and_bootstraps_mixed_problems():
    mixed = [([1, 0, 0, 0], [0.8, 0.6, 0.8, 0.9]), ([0, 1], [0.1, 0.2])]
    unmixed = [([1, 1], [0.0, 0.1]), ([0, 0], [0.9, 1.0])]
    assert within_problem_auroc(mixed + unmixed) == {
        "auroc": 0.625, "pairs": 4, "mixed_problems": 2, "ci95": [0.5, 1.0],
    }
    assert within_problem_auroc(unmixed) == {"auroc": None, "pairs": 0, "mixed_problems": 0, "ci95": None}


def test_partial_snapshot_selection_uses_clean_boundaries_and_last_block():
    fractions = np.array([1.0, 0.50, 0.65, 0.20, 1.0, 0.80])
    blocks = np.array([6, 3, 4, 2, 5, 4])
    masked = np.array([False, False, True, False, False, False])
    assert select_snapshot(fractions, blocks, masked, 0.25) == 1
    assert select_snapshot(fractions, blocks, masked, 0.50) == 1
    assert select_snapshot(fractions, blocks, masked, 0.60) == 5
    assert select_snapshot(fractions, blocks, masked, 0.90) == 4
    assert select_snapshot(fractions, blocks, masked, 1.0) == 0
    assert select_snapshot(fractions[1:4], blocks[1:4], masked[1:4], 0.60) is None
    assert select_snapshot(fractions, blocks, np.ones_like(masked), 1.0) is None


def test_gate_uses_real_masked_states_and_reports_incomplete_coverage():
    fractions = np.array([1.0, 0.51, 0.45, 0.8])
    masked = np.array([False, False, True, True])
    assert select_masked_snapshot(fractions, masked, 0.5) == 2
    assert select_masked_snapshot(fractions, masked, 0.25) is None
    summary = {"rollouts": 4, "missing_snapshots": 0, "scorers": {
        "masked_value": {"rollouts": 3, "within_problem": {"auroc": 0.9}},
        "prm_search": {"rollouts": 4, "within_problem": {"auroc": 0.55}},
    }}
    assert verifier_gate(summary, True)["verifiers"] == {
        "masked_value": {"auroc": 0.9, "passed": None, "scored_rollouts": 3},
        "prm_search": {"auroc": 0.55, "passed": True, "scored_rollouts": 4},
    }


@pytest.mark.parametrize("tail", [b'{"problem_id": "\xe2', b""])
def test_partial_prm_cache_resumes_after_unterminated_line(tmp_path, tail):
    path = tmp_path / "cache.jsonl"
    first = b'{"problem_id":"p","sample_index":0,"prefix_tokens":20}'
    second = b'{"problem_id":"p","sample_index":1,"prefix_tokens":30}\n'
    path.write_bytes(first + (b"\n" + tail if tail else b""))
    with path.open("a+b") as handle:
        handle.seek(0)
        assert list(load_prm_cache(handle)) == [("p", 0, 20)]
        handle.write(second)
    assert path.read_bytes() == first + b"\n" + second


@pytest.mark.parametrize("truncate_left", [False, True])
def test_partial_prm_blank_prefix_and_missing_step_scores(monkeypatch, truncate_left):
    monkeypatch.setattr("src.text_generation.sdar_value.partial_eval.PRM_TRUNCATE_LEFT", truncate_left)

    def score(question, text, **options):
        assert (question, text) == ("Question", "")
        assert options == ({"truncate_left": True} if truncate_left else {})
        return [0.75], 1, 1

    result = score_prm(SimpleNamespace(score=score), "Question", "")
    assert result["empty_prefix"]
    assert result["step_scores"] == [0.75]
    assert result["prm"] == pytest.approx(dict.fromkeys(("last", "min", "mean", "prod"), 0.75))

    def no_separator(question, text, **options):
        raise ValueError("No step separator survived encoding")

    for missing in (no_separator, lambda *_, **__: ([], 0, 1)):
        result = score_prm(SimpleNamespace(score=missing), "Question", "")
        assert result == {"empty_prefix": True, "step_scores": [], "steps": 1, "steps_scored": 0, "prm": None}
