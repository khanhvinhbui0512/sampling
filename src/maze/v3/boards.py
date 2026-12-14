"""Generate disjoint open mazes and preserve the complete evaluation support."""

from dataclasses import dataclass
from hashlib import sha256
from random import Random

from ..task import EOS, MASK, PAD, SYMBOLS, CompletionValue, Maze


SIDES = (10, 15)
BOARD_SEED = 20261214
PILOT_BOARD_SEED = 20261215
DENSITY = {10: 0.16, 15: 0.26}
SLACKS = (0, 2, 4)
ENUM_LIMIT = 50_000
MIN_ROUTES = 200
MODEL_SIDE = max(SIDES)
MODEL_HORIZON = 2 * (MODEL_SIDE - 1) + max(SLACKS) + 1


def encode(state):
    return "".join(SYMBOLS[token] for token in state)


@dataclass(frozen=True)
class Board:
    maze: Maze
    horizon: int  # Token slots, including EOS and any PAD.
    n_valid: int

    @classmethod
    def build(cls, maze, horizon):
        value = CompletionValue(maze)
        count = value.count(maze.start, (MASK,) * horizon)
        return cls(maze, horizon, count)

    @property
    def side(self):
        return len(self.maze.rows)

    @property
    def shortest(self):
        return self.maze.distance[self.maze.start]

    @property
    def key(self):
        return f"{sha256(''.join(self.maze.rows).encode()).hexdigest()[:24]}-{self.horizon}"

    def features(self):
        return [
            int(row >= self.side or col >= self.side or self.maze.rows[row][col] == "#")
            for row in range(MODEL_SIDE) for col in range(MODEL_SIDE)
        ]


def make_boards(side, count, split, seed):
    """Hold out layouts by hash before choosing their horizon."""
    if side not in SIDES or count < 1 or split not in {"train", "value", "tune", "eval"}:
        raise ValueError("Expected a supported side, positive count and known split.")
    rng = Random(f"maze-v3/boards/{side}/{split}/{seed}")
    size = side * side
    shortest = 2 * (side - 1)
    boards, seen = [], set()
    for _ in range(max(10_000, count * 500)):
        grid = ["."] * size
        for pos in rng.sample(range(1, size - 1), round(DENSITY[side] * size)):
            grid[pos] = "#"
        grid[0], grid[-1] = "S", "G"
        layout = "".join(grid)
        bucket = sha256(layout.encode()).digest()[0] % 5
        layout_split = {0: "eval", 1: "value", 2: "tune"}.get(bucket, "train")
        if layout_split != split or layout in seen:
            continue
        seen.add(layout)
        try:
            maze = Maze([layout[pos:pos + side] for pos in range(0, size, side)])
        except ValueError:
            continue
        if maze.distance[maze.start] != shortest:
            continue
        slacks = SLACKS[len(boards) % len(SLACKS):] + SLACKS[:len(boards) % len(SLACKS)]
        for slack in slacks:
            board = Board.build(maze, shortest + slack + 1)
            if MIN_ROUTES <= board.n_valid <= ENUM_LIMIT:
                break
        else:
            continue
        boards.append(board)
        if len(boards) == count:
            return boards
    raise RuntimeError(f"Could not generate {count} distinct {side}x{side} {split} boards.")


def route_extensions(board, exact, cell, slots):
    for token, dest in enumerate(board.maze.moves[cell]):
        if dest is not None:
            count = exact.count(dest, (MASK,) * (slots - 1))
            if count:
                yield token, dest, count


def draw_uniform(board, exact, rng):
    """Use integer counts throughout the draw, including for large supports."""
    path, cell = [], board.maze.start
    while cell != board.maze.goal:
        options = list(route_extensions(board, exact, cell, board.horizon - len(path)))
        draw = rng.randrange(sum(count for _, _, count in options))
        for token, dest, count in options:
            if draw < count:
                path.append(token)
                cell = dest
                break
            draw -= count
    return (*path, EOS, *((PAD,) * (board.horizon - len(path) - 1)))


def enumerate_routes(board):
    if board.n_valid > ENUM_LIMIT:
        return None
    exact = CompletionValue(board.maze)

    def visit(cell, prefix):
        slots = board.horizon - len(prefix)
        if cell == board.maze.goal:
            yield (*prefix, EOS, *((PAD,) * (slots - 1)))
            return
        for token, dest, _ in route_extensions(board, exact, cell, slots):
            yield from visit(dest, (*prefix, token))

    routes = list(visit(board.maze.start, ()))
    if len(routes) != board.n_valid:
        raise RuntimeError(f"Enumeration disagrees with the exact count on {board.key}.")
    return routes


def board_record(board):
    routes = enumerate_routes(board)
    return dict(board=board.key, rows=board.maze.rows, side=board.side, shortest=board.shortest,
                slack=board.horizon - board.shortest - 1, horizon=board.horizon,
                n_valid=board.n_valid, routes=None if routes is None else [encode(r) for r in routes])


def unpack_board(record):
    board = Board(Maze(record["rows"]), record["horizon"], record["n_valid"])
    routes = record["routes"]
    return board, None if routes is None else [tuple(map(SYMBOLS.index, route)) for route in routes]
