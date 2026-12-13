"""Train and evaluate the repository's masked-token value regressor on MATH."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch.nn import functional as F

from src.qm9.verifier import QM9Verifier, save_verifier
from ..experiment import atomic_text
from .data import digest, seed_for, write_rows

QUESTION_TOKENS = 128


def inputs(question, state, sentinel):
    question = list(question[:QUESTION_TOKENS])
    return [sentinel] * (QUESTION_TOKENS - len(question)) + question + list(state)


class MathValue:
    def __init__(self, network, tokenizer_size):
        self.network = network
        self.tokenizer_size = tokenizer_size
        self.questions = {}

    @property
    def num_state_evaluations(self):
        return self.network.num_state_evaluations

    def values(self, examples, states, harness):
        rows = []
        for example, state in zip(examples, states):
            key = example["id"]
            if key not in self.questions:
                self.questions[key] = harness.tokenizer(example["problem"], add_special_tokens=False).input_ids
            rows.append(inputs(self.questions[key], state, self.tokenizer_size))
        return self.network.values(examples, rows, harness)


def load_value(path, checkpoint, tokenizer_size, length, device):
    protocol = json.loads((path.parent / "training.json").read_text())
    if (protocol["checkpoint"] != str(checkpoint) or protocol["length"] != length
            or protocol["vocab_size"] != tokenizer_size or protocol["weights_sha256"] != digest(path)):
        raise ValueError("Verifier and generation checkpoint, tokenizer, or horizon differ.")
    network = QM9Verifier.from_checkpoint(path, device=device, batch_size=32)
    return MathValue(network, tokenizer_size)


def train(args):
    from .decoder import RATIOS
    from .diagnostics import auc
    from .run import completed_shards

    args.out.mkdir(parents=True, exist_ok=True)
    records = []
    for protocol, rows in completed_shards(args.rollouts):
        if protocol["mode"] != "rollout":
            raise ValueError("Training requires a completed rollout run.")
        records.extend(rows)
    records.sort(key=lambda row: (row["id"], row["draw"]))
    vocab_sizes = {row["vocab_size"] for row in records}
    vocab_size, = vocab_sizes
    weights = args.out / "verifier.pt"
    report_path = args.out / "training.json"
    training = dict(checkpoint=protocol["checkpoint"], vocab_size=vocab_size, length=protocol["length"],
                    rollouts=str(args.rollouts.resolve()), rollout_protocol=protocol, seed=args.seed,
                    epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
    if report_path.exists():
        previous = json.loads(report_path.read_text())
        if (any(previous[key] != value for key, value in training.items())
                or previous["weights_sha256"] != digest(weights)):
            raise ValueError("Existing training output has a different protocol.")
        print(json.dumps(previous), flush=True)
        return

    state_ids, labels, heldout, row_ids = [], [], [], []
    for row in records:
        for ratio, state in zip(RATIOS, row["states"]):
            state_ids.append(inputs(row["question_ids"], state, vocab_size))
            labels.append(float(row["correct"]))
            heldout.append(seed_for(args.seed, "validation", row["id"]) % 10 == 0)
            row_ids.append((row["id"], row["draw"], ratio))
    x = torch.tensor(state_ids, dtype=torch.long)
    y = torch.tensor(labels, dtype=torch.float32)
    val = torch.tensor(heldout, dtype=torch.bool)
    train_ids = (~val).nonzero(as_tuple=True)[0]
    val_ids = val.nonzero(as_tuple=True)[0]
    if not train_ids.numel() or not val_ids.numel():
        raise ValueError("The problem-level verifier split needs train and validation snapshots.")

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    # Match QM9's architecture, sigmoid value, MSE, AdamW and norm clipping.
    model = QM9Verifier(vocab_size + 1, x.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for ids in train_ids[torch.randperm(len(train_ids))].split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(x[ids].to(device)), y[ids].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.detach()) * len(ids)
        history.append(dict(epoch=epoch, mse=total / len(train_ids)))
        print(json.dumps(history[-1]), flush=True)
    model.eval()
    predictions = []
    with torch.inference_mode():
        for ids in val_ids.split(args.batch_size):
            predictions.extend(model(x[ids].to(device)).cpu().tolist())
    validation = []
    for index, prediction in zip(val_ids.tolist(), predictions):
        problem_id, draw, ratio = row_ids[index]
        validation.append(dict(id=problem_id, draw=draw, mask_ratio=ratio, correct=labels[index], v_hat=prediction))
    report = dict(training, num_train_snapshots=len(train_ids), num_validation_snapshots=len(val_ids),
                  train_problems=len({row_ids[index][0] for index in train_ids.tolist()}),
                  validation_problems=len({row["id"] for row in validation}),
                  validation_positive=sum(row["correct"] for row in validation),
                  auc=auc(predictions, [row["correct"] for row in validation]), history=history)
    report["auc_by_mask_ratio"] = {}
    for ratio in RATIOS:
        group = [row for row in validation if row["mask_ratio"] == ratio]
        report["auc_by_mask_ratio"][str(ratio)] = auc(
            [row["v_hat"] for row in group], [row["correct"] for row in group])
    write_rows(args.out / "validation.jsonl", validation)
    with NamedTemporaryFile(dir=args.out, suffix=".pt", delete=False) as temp:
        pending = Path(temp.name)
    try:
        save_verifier(model, pending)
        pending.replace(weights)
    finally:
        pending.unlink(missing_ok=True)
    report["weights_sha256"] = digest(weights)
    atomic_text(report_path, json.dumps(report, allow_nan=False, indent=2) + "\n")
    print(json.dumps(report, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or not 0 < args.lr < float("inf"):
        parser.error("epochs, batch size and learning rate must be positive.")
    train(args)


if __name__ == "__main__":
    main()
