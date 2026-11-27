"""Four-action grids with an absorbing goal and a fixed output horizon."""

from collections import deque
from hashlib import sha256
from random import Random


ACTIONS = "UDLR"
DELTAS = ((-1, 0), (1, 0), (0, -1), (0, 1))
MASK = len(ACTIONS)


class Maze:
    def __init__(self, rows):
        self.rows = tuple(rows)
        if not self.rows or not self.rows[0] or any(len(r) != len(self.rows[0]) for r in self.rows):
            raise ValueError("Expected a rectangular grid.")
        cells = {(i, j): char for i, row in enumerate(self.rows) for j, char in enumerate(row)}
        if set(cells.values()) - set("SG.#"):
            raise ValueError("Expected S, G, . or #.")
        self.start, = [p for p, char in cells.items() if char == "S"]
        self.goal, = [p for p, char in cells.items() if char == "G"]
        self.moves = {}
        for (i, j), char in cells.items():
            if char != "#":
                neighbors = [(i + di, j + dj) for di, dj in DELTAS]
                self.moves[i, j] = tuple(p if cells.get(p, "#") != "#" else None for p in neighbors)

        self.distance = {self.goal: 0}
        queue = deque([self.goal])
        while queue:
            cell = queue.popleft()
            for dest in self.moves[cell]:
                if dest is not None and dest not in self.distance:
                    self.distance[dest] = self.distance[cell] + 1
                    queue.append(dest)
        if self.start not in self.distance:
            raise ValueError("Goal is unreachable.")

    def score(self, tokens):
        if any(token not in range(4) for token in tokens):
            return False, False, None
        cell = self.start
        for length, token in enumerate(tokens, 1):
            cell = self.moves[cell][token]
            if cell is None:
                return False, False, None
            if cell == self.goal:
                return True, True, length - self.distance[self.start]
        return True, False, None

    def value(self, tokens):
        """Probability of legal success under independent uniform fills of the masks."""
        mass = {self.start: 1.0}
        for token in tokens:
            next_mass = {}
            choices = range(4) if token == MASK else (token,)
            for cell, weight in mass.items():
                if cell == self.goal:
                    next_mass[cell] = next_mass.get(cell, 0.0) + weight
                    continue
                for choice in choices:
                    dest = self.moves[cell][choice]
                    if dest is not None:
                        next_mass[dest] = next_mass.get(dest, 0.0) + weight / len(choices)
            mass = next_mass
        return mass.get(self.goal, 0.0)

    def demonstration(self, horizon, rng):
        """Draw a successful trace, allowing detours whenever the horizon permits."""
        cell = self.start
        trace = []
        for remaining in range(horizon - 1, -1, -1):
            if cell == self.goal:
                trace.append(rng.randrange(4))
                continue
            choices = [i for i, dest in enumerate(self.moves[cell])
                       if dest in self.distance and self.distance[dest] <= remaining]
            action = rng.choice(choices)
            trace.append(action)
            cell = self.moves[cell][action]
        return trace

    def features(self):
        return [int(c == "#") for row in self.rows for c in row]


def make_boards(count, side, density, seed, split):
    if side < 2 or count < 1 or not 0 <= density < 1 or split not in {"train", "eval"}:
        raise ValueError("Invalid grid or split parameters.")
    rng = Random(seed)
    boards = []
    seen = set()
    horizon = 2 * (side - 1) + 4
    for _ in range(max(10000, count * 500)):
        grid = [["#" if rng.random() < density else "." for _ in range(side)] for _ in range(side)]
        grid[0][0], grid[-1][-1] = "S", "G"
        rows = tuple("".join(row) for row in grid)
        held_out = sha256("".join(rows).encode()).digest()[0] % 5 == 0
        if rows in seen or held_out != (split == "eval"):
            continue
        seen.add(rows)
        try:
            maze = Maze(rows)
        except ValueError:
            continue
        if maze.distance[maze.start] <= horizon:
            boards.append(maze)
            if len(boards) == count:
                return boards
    raise ValueError(f"Could not obtain {count} distinct eligible {split} boards.")
