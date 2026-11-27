"""Train a small board-conditioned bidirectional masked denoiser on successful traces."""

import argparse
import json
from pathlib import Path
from random import Random

import torch
from torch import nn
from torch.nn import functional as F

from .task import MASK, make_boards


class MazeMDM(nn.Module):
    def __init__(self, side, horizon):
        super().__init__()
        width = 64
        self.board = nn.Linear(side * side, width)
        self.token = nn.Embedding(MASK + 1, width)
        self.position = nn.Parameter(torch.empty(horizon, width))
        nn.init.normal_(self.position, std=0.02)
        layer = nn.TransformerEncoderLayer(width, 4, 2 * width, dropout=0.0, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.head = nn.Linear(width, MASK)

    def forward(self, boards, states):
        hidden = self.token(states) + self.position + self.board(boards.float()).unsqueeze(1)
        return self.head(self.encoder(hidden))


def masked_loss(model, boards, paths):
    # A uniformly sampled noise level per example, including fully masked examples.
    t = torch.rand(len(paths), 1, device=paths.device)
    masked = torch.rand_like(paths, dtype=torch.float) < t
    masked[t[:, 0] > 0.9] = True
    if not masked.any():
        masked[0, 0] = True
    logits = model(boards, paths.masked_fill(masked, MASK))
    return F.cross_entropy(logits[masked], paths[masked])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--side", type=int, default=4)
    parser.add_argument("--density", type=float, default=0.22)
    parser.add_argument("--seed", type=int, default=461)
    parser.add_argument("--boards", type=int, default=256)
    parser.add_argument("--steps", type=int, default=400)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    rng = Random(args.seed)
    torch.manual_seed(args.seed)
    boards = make_boards(args.boards, args.side, args.density, args.seed, "train")
    horizon = 2 * (args.side - 1) + 4
    device = torch.device("cuda")
    grid = torch.tensor([maze.features() for maze in boards], device=device)
    model = MazeMDM(args.side, horizon).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    for step in range(1, args.steps + 1):
        indices = rng.choices(range(len(boards)), k=64)
        paths = [boards[i].demonstration(horizon, rng) for i in indices]
        loss = masked_loss(model, grid[indices], torch.tensor(paths, device=device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 1 or step % 50 == 0 or step == args.steps:
            print(json.dumps({"step": step, "masked_cross_entropy": loss.item()}), flush=True)
    torch.save(dict(weights=model.state_dict(), side=args.side, horizon=horizon, density=args.density,
                    seed=args.seed, boards=args.boards, steps=args.steps), args.checkpoint)


if __name__ == "__main__":
    main()
