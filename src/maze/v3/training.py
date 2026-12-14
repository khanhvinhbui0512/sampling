"""Train joint-size maze checkpoints and rollout-labelled value networks."""

from math import isfinite
from random import Random

import torch
from torch.nn import functional as F

from ..model import MazeMDM
from ..task import ACTIONS, EOS, MASK, PAD, CompletionValue
from .boards import MODEL_HORIZON, MODEL_SIDE, SIDES, draw_uniform, enumerate_routes, make_boards
from .evaluation import Proposal, l2r_target
from .potentials import PotentialSpec, ValueNet, auc_score, law_diagnostics, spatial_planes
from .samplers import diagnostic_families


SEEDS = (461, 462, 463)
BATCH_SIZE = 64
VALUE_EPOCHS = 12
VALUE_BATCH = 256


def value_epochs(size, pilot, fitted_value_iteration):
    epochs = (2 if pilot else VALUE_EPOCHS) + int(fitted_value_iteration)
    return min(epochs, 6) if size == 1_000_000 else epochs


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
    """Store each rollout compactly; the trainer expands every prefix on demand."""
    torch.manual_seed(seed)
    grids = torch.tensor([board.features() for board in boards], device=device, dtype=torch.uint8)
    horizons = torch.tensor([board.horizon for board in boards], device=device)
    shortest = torch.tensor([board.shortest for board in boards], device=device)
    slot = torch.arange(MODEL_HORIZON, device=device)
    end_candidates = (slot >= shortest[:, None]) & (slot < horizons[:, None]) & ((slot - shortest[:, None]) % 2 == 0)
    all_mask = torch.where(slot < horizons[:, None], MASK, PAD)
    logits = model(grids, all_mask).log_softmax(-1)[:, :, EOS].double()
    end_prob = logits.masked_fill(~end_candidates, -torch.inf).softmax(-1)
    owners = torch.empty(total, dtype=torch.int32)
    routes = torch.empty((total, MODEL_HORIZON), dtype=torch.uint8)
    labels = torch.empty(total, dtype=torch.bool)
    for start in range(0, total, 256):
        size = min(256, total - start)
        owner = torch.randint(len(boards), (size,), device=device)
        features = grids[owner]
        end = torch.multinomial(end_prob[owner], 1)
        state = torch.where(slot < end, MASK, torch.where(slot == end, EOS, PAD))
        for pos in range(int(end.max())):
            active = (end[:, 0] > pos).nonzero(as_tuple=True)[0]
            logits = model(features[active], state[active])[:, pos, :len(ACTIONS)].double()
            state[active, pos] = torch.multinomial(logits.softmax(-1), 1).squeeze(1)
        owner, state = owner.cpu(), state.cpu()
        selection = slice(start, start + size)
        owners[selection], routes[selection] = owner, state
        labels[selection] = torch.tensor([boards[i].maze.score(tokens[:boards[i].horizon])[1]
                                         for i, tokens in zip(owner.tolist(), state.tolist())])
    return owners, routes, labels


def prefix_batch(boards, data, indices, device):
    owners, routes, labels = data
    grid, horizon, shortest, start, goal = boards
    owner = owners[indices].to(device=device, dtype=torch.long)
    route = routes[indices].to(device=device, dtype=torch.long)
    labels = labels[indices].to(device=device, dtype=torch.float32)
    end = (route == EOS).long().argmax(dim=1)
    # Root (length hidden), fixed ending, then every action-prefix through the terminal route.
    rollout, prefix = (torch.arange(MODEL_HORIZON + 1, device=device) <= end[:, None] + 1).nonzero(as_tuple=True)
    slot = torch.arange(MODEL_HORIZON, device=device)
    state = route[rollout]
    partial = (slot >= prefix[:, None] - 1) & (slot < end[rollout, None])
    state = torch.where(partial, MASK, state)
    board = owner[rollout]
    state = torch.where(prefix[:, None] == 0, torch.where(slot < horizon[board, None], MASK, PAD), state)
    return (grid[board], state, start[board], goal[board], shortest[board], horizon[board],
            labels[rollout], (end[rollout].float() + 2).reciprocal())


def board_tensors(boards, device):
    return tuple(torch.tensor(values, device=device) for values in (
        [board.features() for board in boards], [board.horizon for board in boards],
        [board.shortest for board in boards], [board.maze.start for board in boards],
        [board.maze.goal for board in boards],
    ))


@torch.no_grad()
def fitted_targets(model, teacher, grid, states, start, goal, shortest, horizon):
    slot = torch.arange(MODEL_HORIZON, device=states.device)
    root = ~(states == EOS).any(dim=1)
    terminal = ~(states == MASK).any(dim=1)
    targets = spatial_planes(grid, states, start, goal)[:, 5, 0, 0].clone()
    action_rows = (~root & ~terminal).nonzero(as_tuple=True)[0]
    if len(action_rows):
        parents = states[action_rows]
        pos = (parents == MASK).long().argmax(dim=1)
        logits = model(grid[action_rows], parents)[torch.arange(len(pos), device=states.device), pos, :len(ACTIONS)]
        children = parents[:, None].expand(-1, len(ACTIONS), -1).clone()
        children.scatter_(2, pos[:, None, None].expand(-1, len(ACTIONS), 1),
                          torch.arange(len(ACTIONS), device=states.device)[None, :, None].expand(len(pos), -1, 1))
        children = children.flatten(0, 1)
        owners = action_rows.repeat_interleave(len(ACTIONS))
        planes = spatial_planes(grid[owners], children, start[owners], goal[owners])
        values = torch.where((children == MASK).any(dim=1), teacher(planes).sigmoid(), planes[:, 5, 0, 0])
        targets[action_rows] = (logits.float().softmax(dim=1) * values.reshape_as(logits)).sum(dim=1)
    root_rows = root.nonzero(as_tuple=True)[0]
    if len(root_rows):
        logits = model(grid[root_rows], states[root_rows]).log_softmax(dim=-1)[:, :, EOS]
        low, high = shortest[root_rows, None], horizon[root_rows, None]
        candidates = (slot >= low) & (slot < high) & ((slot - low) % 2 == 0)
        owner, end = candidates.nonzero(as_tuple=True)
        end_prob = logits.masked_fill(~candidates, -torch.inf).softmax(dim=1)
        children = torch.where(slot < end[:, None], MASK, torch.where(slot == end[:, None], EOS, PAD))
        rows = root_rows[owner]
        values = teacher(spatial_planes(grid[rows], children, start[rows], goal[rows])).sigmoid()
        targets[root_rows] = torch.zeros_like(targets[root_rows]).scatter_add_(0, owner, end_prob[owner, end] * values)
    return targets


def fit_value_nets(model, boards, data, validation_boards, validation, sizes, seed, device,
                   *, pilot, fitted_value_iteration):
    boards = board_tensors(boards, device)
    validation_boards = board_tensors(validation_boards, device)
    best, diagnostics = {}, {}
    for size in sizes:
        torch.manual_seed(seed + size)
        net = ValueNet().to(device=device, memory_format=torch.channels_last)
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.001)
        row = dict(rollouts=size, positives=int(data[2][:size].sum()),
                   validation_rollouts=len(validation[2]), validation_positives=int(validation[2].sum()))
        best_loss, stale = float("inf"), 0
        teacher = None
        supervised_epochs = value_epochs(size, pilot, fitted_value_iteration) - int(fitted_value_iteration)
        phases = (False, True) if fitted_value_iteration else (False,)
        for fitted in phases:
            if fitted:
                teacher = ValueNet().to(device=device, memory_format=torch.channels_last).eval()
                teacher.load_state_dict(best[size])
                optimizer = torch.optim.AdamW(net.parameters(), lr=0.0001)
                stale = 0
            for epoch in range(1, (1 if fitted else supervised_epochs) + 1):
                net.train()
                for indices in torch.randperm(size).split(VALUE_BATCH):
                    grid, state, start, goal, low, high, label, weight = prefix_batch(boards, data, indices, device)
                    planes = spatial_planes(grid, state, start, goal)
                    if teacher is not None:
                        label = fitted_targets(model, teacher, grid, state, start, goal, low, high)
                    with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16,
                                        enabled=torch.device(device).type == "cuda"):
                        score = net(planes)
                    loss = (F.binary_cross_entropy_with_logits(score.float(), label, reduction="none")
                            * weight).sum() / len(indices)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                losses, scores, positives = [], [], []
                with torch.inference_mode():
                    net.eval()
                    for indices in torch.arange(len(validation[2])).split(VALUE_BATCH):
                        grid, state, start, goal, _, _, label, weight = prefix_batch(
                            validation_boards, validation, indices, device)
                        score = net(spatial_planes(grid, state, start, goal))
                        losses.append(float((F.binary_cross_entropy_with_logits(score, label, reduction="none")
                                             * weight).sum()))
                        scores.append(score.cpu())
                        positives.append(label.bool().cpu())
                loss = sum(losses) / len(validation[2])
                if not isfinite(loss) and size not in best:
                    raise ValueError(f"Non-finite validation loss for checkpoint {seed}, {size} rollouts, "
                                     f"epoch {epoch}, fitted={fitted}: {loss}")
                if isfinite(loss) and loss < best_loss - 1e-5:
                    best_loss, stale = loss, 0
                    best[size] = {key: value.detach().cpu().clone() for key, value in net.state_dict().items()}
                    row.update(validation_loss=loss, validation_auc=auc_score(torch.cat(scores).numpy(),
                                                                             torch.cat(positives).numpy()),
                               selected_epoch=epoch, selected_fitted_iteration=fitted)
                else:
                    stale += 1
                print(f"value_checkpoint={seed} rollouts={size} epoch={epoch} fitted={fitted} "
                      f"validation_loss={loss:.6g}", flush=True)
                if stale == 3:
                    break
        diagnostics[size] = row
    return best, diagnostics


def prepare_checkpoints(out, *, checkpoints, board_seed, steps, sizes, device, stage, pilot, fitted_value_iteration):
    pending = [seed for seed in checkpoints if not (out / f"checkpoint-{seed}.pt").exists()]
    if not pending:
        return
    train_boards = [board for side in SIDES for board in make_boards(side, 4 if pilot else 384, "train", board_seed)]
    value_train, value_val = [], []
    for side in SIDES:
        boards = make_boards(side, 4 if pilot else 192, "value", board_seed)
        holdout = 1 if pilot else 8
        value_val.extend(boards[:holdout])
        value_train.extend(boards[holdout:])
    for seed in pending:
        path = out / f"checkpoint-{seed}.pt"
        with stage("train_base", checkpoint=seed):
            model = train_base(train_boards, seed, steps, device)
        with stage("value_rollouts", checkpoint=seed):
            data = tuple(tensor.clone() for tensor in rollout_labels(model, value_train, max(sizes), seed + 100, device))
            validation = tuple(tensor.clone() for tensor in
                               rollout_labels(model, value_val, 64 if pilot else 4096, seed + 200, device))
        with stage("train_values", checkpoint=seed):
            weights, diagnostics = fit_value_nets(model, value_train, data, value_val, validation, sizes, seed, device,
                                                  pilot=pilot, fitted_value_iteration=fitted_value_iteration)
        del data, validation
        with stage("value_split_diagnostics", checkpoint=seed), torch.inference_mode():
            nets = load_value_nets(weights, device)
            for size in sizes:
                diagnostics[size]["value_split"] = []
            for board in value_val:
                endings, exact, _ = l2r_target(model, board, enumerate_routes(board))
                proposal = Proposal(model, board)
                families = list(diagnostic_families(board, proposal, endings, exact, draws=16 if pilot else 256))
                for size in sizes:
                    spec = PotentialSpec(f"learned-{size}", samples=size)
                    error = law_diagnostics(board, proposal, endings, exact, nets, spec, families,
                                            draws=16 if pilot else 256)
                    diagnostics[size]["value_split"].append(dict(board=board.key, side=board.side, **error))
            del nets
        with stage("save_checkpoint", checkpoint=seed):
            temporary = path.with_suffix(".pt.tmp")
            torch.save(dict(seed=seed, steps=steps, side=MODEL_SIDE, horizon=MODEL_HORIZON,
                            weights={k: v.cpu() for k, v in model.state_dict().items()},
                            value_weights=weights, value_labels=diagnostics), temporary)
            temporary.replace(path)


def load_value_nets(weights, device):
    learned = {}
    for size, state in weights.items():
        net = ValueNet().to(device=device, memory_format=torch.channels_last)
        net.load_state_dict(state)
        learned[size] = net.eval()
    return learned


def load_checkpoint(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = MazeMDM(checkpoint["side"], checkpoint["horizon"]).to(device)
    model.load_state_dict(checkpoint["weights"])
    return model.eval(), load_value_nets(checkpoint["value_weights"], device), checkpoint["value_labels"]
