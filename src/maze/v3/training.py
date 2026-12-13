"""Train joint-size maze checkpoints and rollout-labelled value networks."""

from random import Random

import torch
from torch.nn import functional as F

from ..model import MazeMDM
from ..task import ACTIONS, EOS, MASK, PAD, CompletionValue
from .boards import MODEL_HORIZON, MODEL_SIDE, SIDES, draw_uniform, make_boards
from .potentials import ValueNet, auc_score


SEEDS = (461, 462, 463)
BATCH_SIZE = 64
VALUE_STEPS = 400
VALIDATE_EVERY = 20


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
    """Draw one intermediate state and an exact success label per base L2R rollout."""
    torch.manual_seed(seed)
    grids = torch.tensor([board.features() for board in boards], device=device, dtype=torch.uint8)
    horizons = torch.tensor([board.horizon for board in boards], device=device)
    shortest = torch.tensor([board.shortest for board in boards], device=device)
    slot = torch.arange(MODEL_HORIZON, device=device)
    data = []
    for start in range(0, total, 256):
        size = min(256, total - start)
        owner = torch.randint(len(boards), (size,), device=device)
        features = grids[owner]
        h, low = horizons[owner, None], shortest[owner, None]
        all_mask = torch.where(slot < h, MASK, PAD)
        end_logits = model(features, all_mask).log_softmax(-1)[:, :, EOS].double()
        candidate = (slot >= low) & (slot < h) & ((slot - low) % 2 == 0)
        end = torch.multinomial(end_logits.masked_fill(~candidate, -torch.inf).softmax(-1), 1)
        state = torch.where(slot < end, MASK, torch.where(slot == end, EOS, PAD))
        snapshot = (torch.rand(size, 1, device=device) * (end + 1)).long()
        partial = torch.where(snapshot == 0, all_mask, state)
        for pos in range(int(end.max())):
            active = (end[:, 0] > pos).nonzero(as_tuple=True)[0]
            logits = model(features[active], state[active])[:, pos, :len(ACTIONS)].double()
            state[active, pos] = torch.multinomial(logits.softmax(-1), 1).squeeze(1)
            partial = torch.where(snapshot == pos + 2, state, partial)
        labels = [boards[index].maze.score(tokens[:boards[index].horizon])[1]
                  for index, tokens in zip(owner.tolist(), state.tolist())]
        data.append((features.cpu(), partial.to(device="cpu", dtype=torch.uint8),
                     torch.tensor(labels, dtype=torch.float32)))
    return tuple(torch.cat(rows) for rows in zip(*data))


def fit_value_nets(data, validation, sizes, seed, device):
    grids, partial, labels = (tensor.to(device, copy=True) for tensor in data)
    val_grids, val_partial, val_labels = (tensor.to(device, copy=True) for tensor in validation)
    positives = val_labels.cpu().numpy().astype(bool)
    nets, optimizers, best, diagnostics = {}, {}, {}, {}
    for size in sizes:
        torch.manual_seed(seed + size)
        nets[size] = ValueNet().to(device)
        optimizers[size] = torch.optim.AdamW(nets[size].parameters(), lr=0.001)
        diagnostics[size] = dict(positives=int(labels[:size].sum()), rows=size,
                                 validation_rows=len(val_labels), validation_positives=int(positives.sum()),
                                 validation_loss=float("inf"))
    stale_checks = 0
    for step in range(1, VALUE_STEPS + 1):
        for size, net in nets.items():
            net.train()
            indices = torch.randint(size, (256,), device=device)
            score = net(grids[indices], partial[indices])
            loss = F.binary_cross_entropy_with_logits(score, labels[indices])
            optimizers[size].zero_grad(set_to_none=True)
            loss.backward()
            optimizers[size].step()
        if step % VALIDATE_EVERY:
            continue
        improved = False
        for size, net in nets.items():
            with torch.inference_mode():
                score = net.eval()(val_grids, val_partial)
                loss = float(F.binary_cross_entropy_with_logits(score, val_labels))
            row = diagnostics[size]
            if loss < row["validation_loss"] - 1e-5:
                improved = True
                best[size] = {key: value.detach().cpu().clone() for key, value in net.state_dict().items()}
                row.update(validation_loss=loss, validation_auc=auc_score(score.cpu().numpy(), positives),
                           selected_step=step)
        # Stop the sweep together so every data size gets the same optimizer steps.
        stale_checks = 0 if improved else stale_checks + 1
        if stale_checks == 5:
            break
    for size, row in diagnostics.items():
        row["optimizer_steps"] = step
        print(f"value_checkpoint={seed} size={size} validation_auc={row['validation_auc']} steps={step}",
              flush=True)
    return best, diagnostics


def prepare_checkpoints(out, *, steps, sizes, device, stage):
    pending = [seed for seed in SEEDS if not (out / f"checkpoint-{seed}.pt").exists()]
    if not pending:
        return
    split_seed = 20261214
    train_boards = [board for side in SIDES for board in make_boards(side, 384, "train", split_seed)]
    value_train, value_val = [], []
    if sizes:
        for side in SIDES:
            boards = make_boards(side, 192, "value", split_seed)
            value_val.extend(boards[::5])
            value_train.extend(board for index, board in enumerate(boards) if index % 5)
    for seed in pending:
        path = out / f"checkpoint-{seed}.pt"
        with stage("train_base", checkpoint=seed):
            model = train_base(train_boards, seed, steps, device)
        value_weights, diagnostics = {}, {}
        if sizes:
            with stage("value_rollouts", checkpoint=seed):
                data = rollout_labels(model, value_train, max(sizes), seed + 100, device)
                validation = rollout_labels(model, value_val, 4096, seed + 200, device)
            with stage("train_values", checkpoint=seed):
                value_weights, diagnostics = fit_value_nets(data, validation, sizes, seed, device)
            del data, validation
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
    return model.eval(), learned, checkpoint["value_labels"]
