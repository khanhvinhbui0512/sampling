"""Train a small correctness head on cached frozen LLaDA features."""

import argparse
from collections import Counter, defaultdict
from importlib import import_module
from itertools import groupby
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .backbone import pool_answer
from .compute import clock
from .data import SEED, digest, write_rows
from .features import cached_features, problem_split, save_tensor
from .run import code_digest, read_json, write_json
from .grading import answer_text


class ValueHead(nn.Sequential):
    def __init__(self, input_size, width=128):
        super().__init__(nn.LayerNorm(input_size), nn.Linear(input_size, width), nn.GELU(), nn.Linear(width, 1))

    def forward(self, features):
        return super().forward(features.float()).squeeze(-1)


class MathValue:
    def __init__(self, head):
        self.head = head

    @torch.inference_mode()
    def predict(self, features):
        return self.head(features).sigmoid().tolist()

    @torch.inference_mode()
    def values(self, examples, states, harness):
        start = clock(harness.device)
        missing, cached = [], {}
        for index, state in enumerate(states):
            hidden = harness.recent.get(tuple(state))
            if hidden is None:
                missing.append(index)
            else:
                cached[index] = hidden
        if missing:
            extracted = harness.extract([states[i] for i in missing])
        if cached:
            inputs = torch.tensor([states[i] for i in cached], device=harness.device)
            shared = pool_answer(torch.stack(list(cached.values())), inputs, harness.mask_id,
                                 harness.tokenizer.eos_token_id)
        pooled = torch.empty((len(states), self.head[0].normalized_shape[0]), device=harness.device,
                             dtype=torch.float16)
        if missing:
            pooled[missing] = extracted
        if cached:
            pooled[list(cached)] = shared
        scores = self.predict(pooled)
        harness.record_values(states, scores, len(missing), len(cached), clock(harness.device) - start)
        return scores


def load_prm(spec, device):
    """Adapter factory(device=...) returns a callable accepting (problem, revealed_text)."""
    module, separator, factory = spec.partition(":")
    if not module or not separator or not factory:
        raise ValueError("Specify the PRM as module:factory or hf-seqcls:/snapshot[#positive_index].")
    if module == "hf-seqcls":
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        path, _, label = factory.partition("#")
        positive_index = int(label) if label else 1
        if positive_index not in (0, 1) or not Path(path).is_dir():
            raise ValueError("The PRM needs a local snapshot and a positive class index of 0 or 1.")
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        classifier = AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True, torch_dtype=torch.bfloat16).to(device).eval().requires_grad_(False)
        if classifier.config.num_labels != 2:
            raise ValueError("hf-seqcls expects a two-label process reward model.")

        def model(problem, text):
            inputs = tokenizer(problem + "\n\n" + text, return_tensors="pt", truncation=True).to(device)
            return classifier(**inputs).logits[0].float().softmax(-1)[positive_index].item()
    else:
        model = getattr(import_module(module), factory)(device=device)

    def score(example, states, harness):
        values = []
        for state in states:
            eos = harness.tokenizer.eos_token_id
            if eos in state:
                state = state[:state.index(eos)]
            text = "".join(" [MASK] " if masked else harness.decode_state(list(tokens))
                           for masked, tokens in groupby(state, key=lambda token: token == harness.mask_id))
            value = float(model(example["problem"], answer_text(text)))
            if not 0 <= value <= 1:
                raise ValueError("PRM probabilities must lie in [0, 1].")
            values.append(value)
        return values

    return score


def value_metadata(path, checkpoint, length):
    protocol = read_json(path.parent / "training.json")
    if (protocol["checkpoint"] != str(checkpoint) or protocol["length"] != length
            or protocol["weights_sha256"] != digest(path)):
        raise ValueError("The value head differs from the checkpoint or generation horizon.")
    return {key: protocol[key] for key in ("checkpoint", "length", "train_states", "width", "hidden_size",
                                            "weights_sha256", "training_cost", "feature_gpu", "rollout_gpu",
                                            "assets_sha256", "grader", "math_verify_version", "rollout_nfe",
                                            "code_sha256")}


def load_value(path, metadata, device):
    head = ValueHead(metadata["hidden_size"], metadata["width"]).to(device)
    head.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return MathValue(head.eval())


def fit_head(x, y, val_x, val_y, device, *, epochs, batch_size, lr, seed, width):
    """Use the best validation BCE epoch and keep test labels outside model selection."""
    torch.manual_seed(seed)
    model = ValueHead(x.shape[1], width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    history, best, best_loss = [], None, float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for ids in torch.randperm(len(x)).split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(x[ids].to(device)), y[ids].to(device))
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(ids)
        model.eval()
        with torch.no_grad():
            val_loss = sum(float(F.binary_cross_entropy_with_logits(model(vx.to(device)), vy.to(device),
                                                                    reduction="sum"))
                           for vx, vy in zip(val_x.split(batch_size), val_y.split(batch_size))) / len(val_x)
        history.append(dict(epoch=epoch, train_bce=total / len(x), val_bce=val_loss))
        if val_loss < best_loss:
            best_loss = val_loss
            best = {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}
    if best is None:
        raise ValueError("Head training did not produce a finite validation loss.")
    model.load_state_dict(best)
    return model, history


def feature_data(root):
    metadata, vectors = defaultdict(list), defaultdict(list)
    for protocol, rows, features in cached_features(root):
        for row, vector in zip(rows, features):
            if row["split"] != problem_split(row["id"], protocol["seed"]):
                raise ValueError(f"Problem split mismatch for {row['id']}")
            metadata[row["split"]].append(row)
            vectors[row["split"]].append(vector)
    result = {}
    for split in ("train", "val", "test"):
        rows = metadata[split]
        order = sorted(range(len(rows)), key=lambda i: rows[i]["rank"])
        size = max(protocol["scales"]) if split == "train" else protocol["heldout_states"]
        if [rows[i]["rank"] for i in order] != list(range(size)):
            raise ValueError(f"Incomplete or duplicated {split} ranks.")
        result[split] = ([rows[i] for i in order], torch.stack([vectors[split][i] for i in order]))
    return protocol, result


def acquisition_cost(rows):
    trajectories = {}
    for row in rows:
        trajectories[row["id"], row["draw"]] = (row["rollout_nfe"], row["rollout_seconds"])
    return dict(rollouts=len(trajectories), rollout_nfe=sum(nfe for nfe, _ in trajectories.values()),
                rollout_seconds=sum(seconds for _, seconds in trajectories.values()),
                feature_forward_rows=len(rows), feature_seconds=sum(row["feature_seconds"] for row in rows))


def train(args):
    from .diagnostics import calibration

    protocol, data = feature_data(args.features)
    rollout = protocol["rollout_protocol"]
    if protocol["code_sha256"] != code_digest():
        raise ValueError("Training requires features from the pinned MATH code.")
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    scales = args.scales or protocol["scales"]
    if any(scale not in protocol["scales"] for scale in scales):
        raise ValueError("Requested scale has no matching cache plan.")
    val_rows, val_x = data["val"]
    val_y = torch.tensor([row["correct"] for row in val_rows], dtype=torch.float32)
    for scale in scales:
        out = args.out / str(scale)
        out.mkdir(parents=True, exist_ok=True)
        weights, report_path = out / "value.pt", out / "training.json"
        spec = dict(checkpoint=rollout["checkpoint"], length=rollout["length"], train_states=scale,
                    assets_sha256=rollout["asset_sha256"], grader=rollout["grader"],
                    math_verify_version=rollout["math_verify_version"], rollout_nfe=rollout["budget"],
                    width=args.width, hidden_size=protocol["hidden_size"], feature_gpu=protocol["gpu"],
                    rollout_gpu=protocol["rollout_gpu"], features=str(args.features.resolve()), feature_protocol=protocol,
                    seed=args.seed, device=str(device), epochs=args.epochs, batch_size=args.batch_size,
                    lr=args.lr, code_sha256=code_digest())
        if report_path.exists():
            previous = read_json(report_path)
            if any(previous[key] != value for key, value in spec.items()) or digest(weights) != previous["weights_sha256"]:
                raise ValueError(f"Training protocol changed in {out}; use a fresh run ID.")
            print(f"Completed {out}; nothing to resume.", flush=True)
            continue
        train_rows, x = data["train"]
        train_rows = train_rows[:scale]
        y = torch.tensor([row["correct"] for row in train_rows], dtype=torch.float32)
        start = clock(device)
        head, history = fit_head(x[:scale], y, val_x, val_y, device, epochs=args.epochs,
                                 batch_size=args.batch_size, lr=args.lr, seed=args.seed, width=args.width)
        head_seconds = clock(device) - start
        predictions = []
        value = MathValue(head)
        for split in ("val", "test"):
            rows, features = data[split]
            scores = [score for chunk in features.split(args.batch_size) for score in value.predict(chunk.to(device))]
            predictions.extend(dict(row, v_hat=score) for row, score in zip(rows, scores))
        measurements = {split: calibration([row for row in predictions if row["split"] == split], ("correct",))
                        for split in ("val", "test")}
        cost = acquisition_cost(train_rows + val_rows + data["test"][0])
        cost.update(head_seconds=head_seconds, head_device=str(device))
        cost["total_seconds"] = cost["rollout_seconds"] + cost["feature_seconds"] + head_seconds
        cost["collection_rollout"] = protocol["collection"]
        cost["collection_feature_seconds"] = sum(row["feature_seconds"] for rows, _ in data.values() for row in rows)
        cost["full_collection_seconds"] = (protocol["collection"]["rollout_seconds"]
                                           + cost["collection_feature_seconds"] + head_seconds)
        report = dict(spec, training_cost=cost, history=history,
                      best_epoch=min(history, key=lambda row: row["val_bce"])["epoch"], metrics=measurements,
                      split_problems={name: len({row["id"] for row in rows})
                                      for name, rows in (("train", train_rows), ("val", val_rows),
                                                         ("test", data["test"][0]))},
                      train_labels=dict(Counter(int(row["correct"]) for row in train_rows)))
        save_tensor(weights, {key: tensor.cpu() for key, tensor in head.state_dict().items()})
        write_rows(out / "heldout.jsonl", predictions)
        write_json(report_path, dict(report, weights_sha256=digest(weights)))
        print(f"Trained {scale} states in {head_seconds:.2f}s; report {report_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scales", nargs="+", type=int)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.width) < 1 or not 0 < args.lr < float("inf"):
        parser.error("Epochs, batch size, width and learning rate must be positive.")
    train(args)


if __name__ == "__main__":
    main()
