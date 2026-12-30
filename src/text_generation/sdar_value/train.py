"""Fit and evaluate the SDAR value head on problem-disjoint rollouts."""

import argparse
from collections import Counter, defaultdict
import copy
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from ..aime_screen import read_rows, write_json
from ..math_base_benchmark import numeric_answer
from .collect import LEGACY_PROTOCOL, MASKED_SOURCES, PROTOCOL, pool_digest, question_path
from .data import Problem, normalize_question, source_revisions


class ValueHead(nn.Module):
    """Train on logits; use score() for estimated correctness probabilities."""

    def __init__(self, input_size, hidden_size=512):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.network = nn.Sequential(
            nn.LayerNorm(input_size), nn.Linear(input_size, hidden_size), nn.GELU(),
            nn.Dropout(0.1), nn.Linear(hidden_size, 1),
        )

    def forward(self, features):
        return self.network(features).squeeze(-1)

    @torch.inference_mode()
    def score(self, features):
        weight = self.network[0].weight
        features = torch.as_tensor(features, device=weight.device, dtype=weight.dtype)
        return self(features).sigmoid()

    @classmethod
    def load(cls, path, *, device="cpu"):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        head = cls(saved["input_size"], saved["hidden_size"])
        state = saved["state_dict"]
        legacy_offset = state.pop("log_pos_weight", None)
        if legacy_offset is not None:
            # Fold the correction into the output bias when loading a v1 head.
            state["network.4.bias"] = state["network.4.bias"] - legacy_offset
        head.load_state_dict(state)
        return head.to(device).eval()

    def save(self, path):
        with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            try:
                torch.save({"input_size": self.input_size, "hidden_size": self.hidden_size,
                            "state_dict": {key: value.cpu() for key, value in self.state_dict().items()}}, handle)
                handle.close()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)


def auroc(labels, scores):
    labels = np.asarray(labels, dtype=np.int64)
    positives = labels.sum()
    negatives = len(labels) - positives
    if not positives or not negatives:
        return None
    # Pairwise ranking with half credit for ties, grouped by ascending score.
    _, groups, counts = np.unique(scores, return_inverse=True, return_counts=True)
    positive_counts = np.bincount(groups, weights=labels, minlength=len(counts))
    negative_counts = counts - positive_counts
    pairs = positive_counts @ (np.cumsum(negative_counts) - 0.5 * negative_counts)
    return float(pairs / (positives * negatives))


def ece(labels, scores, bins=15):
    if not len(labels):
        return None
    indices = np.minimum((np.asarray(scores) * bins).astype(int), bins - 1)
    error = np.bincount(indices, weights=np.asarray(scores) - np.asarray(labels), minlength=bins)
    return float(np.abs(error).sum() / len(labels))


def metrics(labels, scores):
    return {"auroc": auroc(labels, scores), "ece": ece(labels, scores),
            "brier": float(np.mean((labels - scores) ** 2)) if len(labels) else None}


def predict(head, features, batch_size):
    return torch.cat([head.score(batch).cpu() for batch in torch.as_tensor(features).split(batch_size)]).numpy()


def fit_head(head, train_features, train_labels, val_features, val_labels, *, device="cpu",
             epochs=40, patience=5, batch_size=256, learning_rate=1e-3, seed=0, loss="mse"):
    if loss not in ("mse", "bce"):
        raise ValueError(f"Unknown loss: {loss}")
    if not len(train_labels) or not len(val_labels):
        raise ValueError("Training and validation each require snapshots")
    head.to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=learning_rate)
    train = TensorDataset(torch.as_tensor(train_features), torch.as_tensor(train_labels))
    batches = DataLoader(train, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed))
    val_batches = torch.as_tensor(val_features).split(batch_size)
    val_targets = torch.as_tensor(val_labels, dtype=torch.float32)
    best_val, best_epoch, best_state = None, 0, None
    for epoch in range(1, epochs + 1):
        head.train()
        for features, labels in batches:
            optimizer.zero_grad(set_to_none=True)
            logits = head(features.to(device, dtype=torch.float32))
            targets = labels.to(device, dtype=torch.float32)
            batch_loss = (F.mse_loss(logits.sigmoid(), targets) if loss == "mse"
                          else F.binary_cross_entropy_with_logits(logits, targets))
            batch_loss.backward()
            optimizer.step()
        head.eval()
        with torch.inference_mode():
            logits = torch.cat([head(batch.to(device, dtype=torch.float32)).cpu() for batch in val_batches])
            val = metrics(val_labels, logits.sigmoid().numpy())
            val["loss"] = (val["brier"] if loss == "mse"
                           else F.binary_cross_entropy_with_logits(logits, val_targets).item())
        auc = "n/a" if val["auroc"] is None else f"{val['auroc']:.6f}"
        print(f"Epoch {epoch} | val {loss.upper()} {val['loss']:.6f} | val AUROC {auc}"
              f" | val ECE {val['ece']:.6f} | val Brier {val['brier']:.6f}", flush=True)
        if best_val is None or val["loss"] < best_val["loss"]:
            best_val, best_epoch, best_state = val, epoch, copy.deepcopy(head.state_dict())
        if epoch - best_epoch >= patience:
            break
    head.load_state_dict(best_state)
    return {"recipe": "mdm-vgb", "loss": loss, "selection_rule": "min_val_loss", "best_epoch": best_epoch,
            **{f"val_{name}": value for name, value in best_val.items()},
            "epochs_run": epoch, "train_snapshots": len(train_labels), "val_snapshots": len(val_labels)}


def length_scores(train_lengths, train_labels, test_lengths):
    """Fit an unweighted one-feature logistic regression to the visible token count."""
    center = float(train_lengths.mean())
    scale = max(float(train_lengths.std()), 1.0)
    x = torch.as_tensor((train_lengths - center) / scale, dtype=torch.float64)
    y = torch.as_tensor(train_labels, dtype=torch.float64)
    coefficients = nn.Parameter(torch.zeros(2, dtype=torch.float64))
    optimizer = torch.optim.LBFGS([coefficients], max_iter=50, line_search_fn="strong_wolfe")

    def loss():
        optimizer.zero_grad(set_to_none=True)
        logits = coefficients[0] + coefficients[1] * x
        value = F.binary_cross_entropy_with_logits(logits, y)
        value.backward()
        return value

    optimizer.step(loss)
    with torch.inference_mode():
        new_x = torch.as_tensor((test_lengths - center) / scale, dtype=torch.float64)
        return (coefficients[0] + coefficients[1] * new_x).sigmoid().numpy()


def snapshot_table(test, scores):
    fractions = test["prefix_frac"]
    masked = test["is_masked"]
    masks = [("all", "all", np.ones(len(fractions), dtype=bool))]
    for name, state in (("clean", ~masked), ("masked", masked)):
        masks.append((name, "all", state))
        for i in range(4):
            lower, upper = i * 0.25, (i + 1) * 0.25
            below = fractions <= upper if i == 3 else fractions < upper
            masks.append((name, f"{25 * i}-{25 * (i + 1)}%", state & (fractions >= lower) & below))
    return [{"state": state, "prefix_bin": prefix_bin, "snapshots": int(mask.sum()),
             "positives": int(test["labels"][mask].sum()),
             **{name: metrics(test["labels"][mask], values[mask]) for name, values in scores.items()}}
            for state, prefix_bin, mask in masks]


def _vote_key(row):
    if not row["parsed"]:
        return None
    answer = row["extracted_answer"]
    if row["grader"].startswith("aime"):
        return numeric_answer(answer)
    return normalize_question(answer)


def best_of_n(test, scores, rollout_groups):
    """At each sample's last clean block, pick the highest-scoring rollout per problem."""
    terminal = {}
    for index in np.flatnonzero(~test["is_masked"]):
        key = (test["problem_id"][index], test["sample_index"][index])
        previous = terminal.get(key)
        if previous is None or test["block_index"][index] > test["block_index"][previous]:
            terminal[key] = index

    correct = Counter()
    for problem_id, rows in rollout_groups.items():
        indices = [terminal[problem_id, row["sample_index"]] for row in rows]
        labels = test["labels"][indices]
        correct["mean_accuracy"] += float(labels.mean())
        for name, values in scores.items():
            correct[name] += int(labels[np.argmax(values[indices])])
        keys = [_vote_key(row) for row in rows]
        votes = Counter(key for key in keys if key is not None)
        if votes:
            correct["majority_vote"] += int(labels[keys.index(votes.most_common(1)[0][0])])
    count = len(rollout_groups)
    return {"questions": count, "n": len(next(iter(rollout_groups.values()))),
            **{name: correct[name] / count for name in (*scores, "mean_accuracy", "majority_vote")}}


def read_collection(root):
    manifest = json.loads((root / "run.json").read_text(encoding="utf-8"))
    pool = json.loads((root / "problems.json").read_text(encoding="utf-8"))
    problems = [Problem(**row) for row in pool["problems"]]
    protocol = manifest["protocol"]
    if (protocol not in (LEGACY_PROTOCOL, PROTOCOL) or pool["protocol"] != protocol
            or pool["revisions"] != source_revisions() or pool_digest(problems) != manifest["problem_pool_sha256"]):
        raise ValueError("Problem pool and rollout configuration do not match the pinned collection")
    if protocol == PROTOCOL and manifest.get("masked_source") not in MASKED_SOURCES:
        raise ValueError("Unexpected masked snapshot source in the collection manifest")
    missing = [index for index in range(len(problems)) if not question_path(root, index).with_suffix(".npz").exists()]
    if missing:
        raise ValueError(f"Collection is missing {len(missing)} questions, starting with index {missing[0]}")

    chunks = {split: defaultdict(list) for split in ("train", "val", "test")}
    rollout_groups = {}
    for index, problem in enumerate(problems):
        path = question_path(root, index)
        rows = read_rows(path.with_suffix(".jsonl"))
        keys = [(row["problem_id"], row["sample_index"], row["split"]) for row in rows]
        if keys != [(problem.id, i, problem.split) for i in range(manifest["samples"])]:
            raise ValueError(f"Unexpected rollout log at {path}")
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as data:
            indices = data["sample_index"]
            labels = np.asarray([row["label"] for row in rows])
            masked = data["is_masked"]
            clean_samples = np.unique(indices[~masked])
            if (not np.all(data["problem_id"] == problem.id) or not np.array_equal(clean_samples, np.arange(len(rows)))
                    or (indices < 0).any() or (indices >= len(rows)).any()
                    or not np.array_equal(data["labels"], labels[indices])):
                raise ValueError(f"Snapshot labels or rollout indices do not match {path}")
            if ("trajectory_step" in data) != (protocol == PROTOCOL):
                raise ValueError(f"Snapshot schema does not match the collection protocol at {path}")
            if protocol == PROTOCOL:
                steps = data["trajectory_step"]
                on_trajectory = masked & (manifest["masked_source"] == "trajectory")
                if (steps.shape != indices.shape or not np.issubdtype(steps.dtype, np.signedinteger)
                        or (steps[on_trajectory] < 0).any() or (steps[~on_trajectory] != -1).any()):
                    raise ValueError(f"Unexpected denoising steps at {path}")
            names = ("features", "labels", "prefix_tokens")
            if problem.split == "test":
                names += ("problem_id", "block_index", "sample_index", "is_masked", "prefix_frac")
                if "mean_token_confidence" in data:
                    names += ("mean_token_confidence",)
            for name in names:
                chunks[problem.split][name].append(data[name])
        if problem.split == "test":
            rollout_groups[problem.id] = rows

    if any(not data for data in chunks.values()):
        raise ValueError("The collection must have nonempty train, val, and test problem splits")
    splits = {split: {name: np.concatenate(parts) for name, parts in data.items()}
              for split, data in chunks.items()}
    return splits, rollout_groups, manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-4)  # MDM-VGB lr; 1e-3 saturates sigmoid+MSE
    parser.add_argument("--loss", choices=("mse", "bce"), default="mse")
    args = parser.parse_args(argv)
    if min(args.epochs, args.patience, args.batch_size, args.learning_rate) <= 0:
        parser.error("epochs, patience, batch size, and learning rate must be positive")

    splits, rollout_groups, manifest = read_collection(args.input_dir)
    train, val, test = (splits[name] for name in ("train", "val", "test"))
    torch.manual_seed(args.seed)
    head = ValueHead(train["features"].shape[1])
    training = fit_head(head, train["features"], train["labels"], val["features"], val["labels"],
                        device=args.device, epochs=args.epochs, patience=args.patience,
                        batch_size=args.batch_size, learning_rate=args.learning_rate, seed=args.seed, loss=args.loss)
    scores = {"value": predict(head, test["features"], args.batch_size),
              "prefix_length": length_scores(train["prefix_tokens"], train["labels"], test["prefix_tokens"])}
    confidence = test.get("mean_token_confidence")
    if confidence is not None and confidence.shape == test["labels"].shape and np.isfinite(confidence).all():
        scores["mean_token_confidence"] = confidence
    report = {"collection": manifest, "training": training,
              "training_args": {"seed": args.seed, "epochs": args.epochs, "patience": args.patience,
                                "batch_size": args.batch_size, "learning_rate": args.learning_rate},
              "snapshot_metrics": snapshot_table(test, scores),
              "best_of_n": best_of_n(test, scores, rollout_groups)}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    head.save(args.output_dir / "value_head.pt")
    write_json(args.output_dir / "report.json", report)
    print(json.dumps(report["best_of_n"], indent=2), flush=True)


if __name__ == "__main__":
    main()
