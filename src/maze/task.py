"""Four-direction grids with a first-goal path, mandatory EOS and trailing PAD."""

from collections import deque
from functools import lru_cache
from hashlib import sha256
from random import Random


ACTIONS = "UDLR"
EOS, PAD, MASK = range(len(ACTIONS), len(ACTIONS) + 3)
SYMBOLS = ACTIONS + "E_?"
DELTAS = ((-1, 0), (1, 0), (0, -1), (0, 1))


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
        self.shortest_routes = {self.goal: 1}
        queue = deque([self.goal])
        while queue:
            cell = queue.popleft()
            for dest in self.moves[cell]:
                if dest is None:
                    continue
                if dest not in self.distance:
                    self.distance[dest] = self.distance[cell] + 1
                    self.shortest_routes[dest] = 0
                    queue.append(dest)
                if self.distance[dest] == self.distance[cell] + 1:
                    self.shortest_routes[dest] += self.shortest_routes[cell]
        if self.start not in self.distance:
            raise ValueError("Goal is unreachable.")

    def dead_ends(self):
        """Count cul-de-sacs accessible from the start before first arrival at G."""
        visited = {self.start, self.goal}
        queue = deque([self.start])
        count = 0
        while queue:
            cell = queue.popleft()
            exits = [dest for dest in self.moves[cell] if dest is not None]
            count += len(exits) == 1 and cell != self.start
            for dest in exits:
                if dest not in visited:
                    visited.add(dest)
                    queue.append(dest)
        return count

    def score(self, tokens):
        cell = self.start
        for length, token in enumerate(tokens):
            if token == EOS:
                if any(t != PAD for t in tokens[length + 1:]):
                    break
                success = cell == self.goal
                return True, success, length - self.distance[self.start] if success else None
            if token not in range(len(ACTIONS)) or cell == self.goal:
                break
            cell = self.moves[cell][token]
            if cell is None:
                break
        return False, False, None

    def demonstration(self, max_len, rng):
        """Uniformly draw a shortest route, including its terminator in max_len."""
        if self.distance[self.start] >= max_len:
            raise ValueError("Shortest path and EOS do not fit.")
        cell = self.start
        trace = []
        while cell != self.goal:
            choices = [i for i, dest in enumerate(self.moves[cell])
                       if self.distance.get(dest) == self.distance[cell] - 1]
            weights = [self.shortest_routes[self.moves[cell][i]] for i in choices]
            action, = rng.choices(choices, weights=weights)
            trace.append(action)
            cell = self.moves[cell][action]
        trace.append(EOS)
        return trace + [PAD] * (max_len - len(trace))

    def features(self):
        return [int(c == "#") for row in self.rows for c in row]


class CompletionValue:
    """Exact success probability under iid uniform fills with U,D,L,R,EOS,PAD."""

    def __init__(self, maze):
        @lru_cache(maxsize=8192)
        def count(cell, suffix):
            # At G there is exactly one possible successful tail, EOS PAD*.
            if len(suffix) <= maze.distance[cell]:
                return 0
            token, rest = suffix[0], suffix[1:]
            if cell == maze.goal:
                return int(token in (EOS, MASK) and all(t in (PAD, MASK) for t in rest))
            moves = maze.moves[cell]
            if token == MASK:
                return sum(count(dest, rest) for dest in moves if dest is not None)
            if token in range(len(ACTIONS)) and moves[token] is not None:
                return count(moves[token], rest)
            return 0

        self.count = count
        self.start = maze.start

    def __call__(self, tokens):
        return self.count(self.start, tuple(tokens)) / MASK ** tokens.count(MASK)


def make_boards(count, side, density, seed, split, max_len):
    if side < 2 or count < 1 or not 0 <= density < 1 or split not in {"train", "eval"}:
        raise ValueError("Invalid grid or split parameters.")
    walls = round(density * side * side)
    if max_len < 2 * (side - 1) + 1 or walls > side * side - 2:
        raise ValueError("Cannot fit the requested walls or shortest path plus EOS.")
    rng = Random(seed)
    boards = []
    seen = set()
    for _ in range(max(10000, count * 500)):
        grid = ["."] * (side * side)
        for pos in rng.sample(range(1, len(grid) - 1), walls):
            grid[pos] = "#"
        grid[0], grid[-1] = "S", "G"
        layout = "".join(grid)
        held_out = sha256(layout.encode()).digest()[0] % 5 == 0
        if held_out != (split == "eval") or layout in seen:
            continue
        rows = [layout[i:i + side] for i in range(0, len(grid), side)]
        try:
            maze = Maze(rows)
        except ValueError:
            continue
        if maze.distance[maze.start] < max_len and maze.shortest_routes[maze.start] >= 3 and maze.dead_ends() >= 2:
            seen.add(layout)
            boards.append(maze)
            if len(boards) == count:
                return boards
    raise ValueError(f"Could not obtain {count} distinct eligible {split} boards.")
