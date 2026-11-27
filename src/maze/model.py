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


def train(side, density, max_len, seed, board_count, steps, checkpoint):
    if steps < 1:
        raise ValueError("Training steps must be positive.")
    rng = Random(seed)
    torch.manual_seed(seed)
    boards = make_boards(board_count, side, density, seed, "train", max_len)
    device = torch.device("cuda")
    grid = torch.tensor([maze.features() for maze in boards], device=device)
    model = MazeMDM(side, max_len).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    for step in range(1, steps + 1):
        indices = rng.choices(range(len(boards)), k=64)
        paths = [boards[i].demonstration(max_len, rng) for i in indices]
        loss = masked_loss(model, grid[indices], torch.tensor(paths, device=device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 1 or step % 50 == 0 or step == steps:
            print(json.dumps(dict(side=side, seed=seed, step=step, masked_cross_entropy=loss.item())), flush=True)
    torch.save(dict(weights=model.state_dict(), side=side, max_len=max_len, density=density,
                    seed=seed, boards=board_count, steps=steps), checkpoint)
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--side", type=int, default=6)
    parser.add_argument("--density", type=float, default=0.30)
    parser.add_argument("--max-len", type=int, help="token slots including EOS and PAD (default 3*side-1)")
    parser.add_argument("--seed", type=int, default=461)
    parser.add_argument("--boards", type=int, default=3000)
    parser.add_argument("--steps", type=int, default=1200)
    args = parser.parse_args()
    max_len = 3 * args.side - 1 if args.max_len is None else args.max_len
    train(args.side, args.density, max_len, args.seed, args.boards, args.steps, args.checkpoint)


if __name__ == "__main__":
    main()
