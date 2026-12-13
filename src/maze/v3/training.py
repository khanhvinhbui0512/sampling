"""Train joint-size maze checkpoints and rollout-labelled value networks."""

from random import Random

import torch
from torch.nn import functional as F

from ..model import MazeMDM
from ..task import MASK, PAD, CompletionValue
from .boards import MODEL_HORIZON, MODEL_SIDE, SIDES, draw_uniform, make_boards
from .potentials import LEARNED_SIZES, ValueNet


SEEDS = (461, 462, 463)
BATCH_SIZE = 64


def padded(route):
    return tuple(route) + (PAD,) * (MODEL_HORIZON - len(route))


def training_examples(boards, rng, device):
    paths, horizons, owners = [], [], []
    for index, board in enumerate(boards):
        exact = CompletionValue(board.maze)
        for _ in range(16):
            paths.append(padded(draw_uniform(board, exact, rng)))
            horizons.append(board.horizon)
            owners.append(index)
        exact.count.cache_clear()
    grids = torch.tensor([board.features() for board in boards], device=device)
    states = torch.tensor(paths, device=device)
    owners = torch.tensor(owners, device=device)
    editable = torch.arange(MODEL_HORIZON, device=device) < torch.tensor(horizons, device=device)[:, None]
    return grids, states, owners, editable


def train_base(boards, seed, steps, device):
    torch.manual_seed(seed)
    grids, paths, owners, editable = training_examples(boards, Random(seed), device)
    model = MazeMDM(MODEL_SIDE, MODEL_HORIZON).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    for step in range(1, steps + 1):
        indices = torch.randint(len(paths), (BATCH_SIZE,), device=device)
        examples = paths[indices]
        noise = torch.rand(len(examples), 1, device=device)
        mask = (torch.rand_like(examples, dtype=torch.float32) < noise) | (noise > 0.9)
        mask &= editable[indices]
        mask[:, 0] |= ~mask.any(dim=1)
        logits = model(grids[owners[indices]], examples.masked_fill(mask, MASK))
        loss = F.cross_entropy(logits[mask], examples[mask])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == steps:
            print(f"checkpoint={seed} step={step}/{steps} masked_loss={loss.item():.5f}", flush=True)
    return model.eval()


@torch.inference_mode()
def rollout_labels(model, boards, total, seed, device):
    """Save one random intermediate state and the exact outcome per base rollout."""
    torch.manual_seed(seed)
    grids = torch.tensor([board.features() for board in boards], device=device, dtype=torch.uint8)
    horizons = torch.tensor([board.horizon for board in boards], device=device)
    data = []
    rollout_batch = 256
    for start in range(0, total, rollout_batch):
        size = min(rollout_batch, total - start)
        owner = torch.randint(len(boards), (size,), device=device)
        features = grids[owner]
        length = horizons[owner]
        slot = torch.arange(MODEL_HORIZON, device=device).expand(size, -1)
        active = slot < length[:, None]
        state = torch.full_like(slot, PAD).masked_fill(active, MASK)
        order = torch.rand(size, MODEL_HORIZON, device=device).masked_fill(~active, torch.inf).argsort(1)
        snapshot = torch.floor(torch.rand(size, device=device) * (length - 1)).long() + 1
        partial = state.clone()
        row = torch.arange(size, device=device)
        for step in range(MODEL_HORIZON):
            pos = order[:, step]
            logits = model(features, state)[row, pos]
            token = torch.multinomial(logits.softmax(-1), 1).squeeze(1)
            state[row, pos] = torch.where(step < length, token, PAD)
            partial = torch.where((snapshot == step + 1)[:, None], state, partial)
        labels = [
            boards[index].maze.score(tokens[:boards[index].horizon])[1]
            for index, tokens in zip(owner.tolist(), state.tolist())
        ]
        data.append((features.cpu(), partial.to(device="cpu", dtype=torch.uint8),
                     torch.tensor(labels, dtype=torch.float32)))
    return tuple(torch.cat(rows) for rows in zip(*data))


def fit_value_nets(data, seed, device):
    grids, partial, labels = (tensor.to(device, copy=True) for tensor in data)
    weights, diagnostics = {}, {}
    for size in LEARNED_SIZES:
        torch.manual_seed(seed + size)
        net = ValueNet().to(device).train()
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.001)
        for _ in range(5):
            for indices in torch.randperm(size, device=device).split(256):
                score = net(grids[indices], partial[indices])
                loss = F.binary_cross_entropy_with_logits(score, labels[indices])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        weights[size] = {key: value.cpu() for key, value in net.state_dict().items()}
        diagnostics[size] = dict(positives=int(labels[:size].sum().item()), rows=size)
        print(f"value_checkpoint={seed} size={size} positives={diagnostics[size]['positives']}", flush=True)
    return weights, diagnostics


def prepare_checkpoints(out, *, steps, learned, device, stage):
    board_count = 384
    split_seed = 20261214
    train_boards = [board for side in SIDES for board in make_boards(side, board_count, "train", split_seed)]
    value_boards = ([board for side in SIDES for board in make_boards(side, 192, "value", split_seed)]
                    if learned else [])
    for seed in SEEDS:
        path = out / f"checkpoint-{seed}.pt"
        if path.exists():
            existing = torch.load(path, map_location="cpu", weights_only=True)
            if existing["seed"] != seed or existing["steps"] != steps or bool(existing["value_weights"]) != learned:
                raise ValueError(f"Incompatible checkpoint {path}; use a fresh preparation directory.")
            continue
        with stage("train_base", checkpoint=seed):
            model = train_base(train_boards, seed, steps, device)
        value_weights, diagnostics = {}, {}
        if learned:
            with stage("value_rollouts", checkpoint=seed):
                data = rollout_labels(model, value_boards, LEARNED_SIZES[-1], seed + 100, device)
            with stage("train_values", checkpoint=seed):
                value_weights, diagnostics = fit_value_nets(data, seed, device)
            del data
        with stage("save_checkpoint", checkpoint=seed):
            temporary = path.with_suffix(".pt.tmp")
            torch.save(dict(seed=seed, steps=steps, side=MODEL_SIDE, horizon=MODEL_HORIZON,
                            weights={k: v.cpu() for k, v in model.state_dict().items()},
                            value_weights=value_weights, value_labels=diagnostics), temporary)
            temporary.replace(path)


def load_checkpoint(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = MazeMDM(checkpoint["side"], checkpoint["horizon"]).to(device)
    model.load_state_dict(checkpoint["weights"])
    learned = {}
    for size, weights in checkpoint["value_weights"].items():
        net = ValueNet()
        net.load_state_dict(weights)
        learned[size] = net.eval()
    return model.eval(), learned
