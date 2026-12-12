"""Program database: a few islands, each holding a small MAP-Elites grid (paper section 2.5).

- Island: an independent sub-population. Islands only exchange programs at migration.
- MAP-Elites grid: programs are sorted into cells by two descriptors, and each cell
  keeps only its best program. That keeps different *kinds* of solutions alive
  instead of many copies of the current winner.

Descriptors used here:
  1. size of the evolved code (characters)        -> short vs long programs
  2. standard deviation of the radii it produced  -> equal circles vs mixed sizes
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass, field

SIZE_EDGES = (600, 1500, 3000, 6000)
STD_EDGES = (0.005, 0.015, 0.03, 0.05)


@dataclass
class Program:
    id: int
    code: str
    parent_id: int | None
    island: int
    iteration: int
    valid: bool
    score: float
    block_size: int = 0
    radius_std: float = 0.0
    error: str = ''
    meta: dict = field(default_factory=dict)

    @property
    def cell(self):
        return (bisect.bisect_right(SIZE_EDGES, self.block_size), bisect.bisect_right(STD_EDGES, self.radius_std))


class ProgramDatabase:
    def __init__(self, islands=3, exploit_probability=0.7, inspirations=2):
        self.programs = {}
        self.grids = [dict() for _ in range(islands)]
        self.exploit_probability = exploit_probability
        self.inspirations = inspirations

    def _offer(self, island, program):
        """Put a program into its cell if the cell is empty or the program is better."""
        grid = self.grids[island]
        incumbent = grid.get(program.cell)
        if incumbent is None or program.score > self.programs[incumbent].score:
            grid[program.cell] = program.id
            return True
        return False

    def add(self, program, all_islands=False):
        """Record a program. Invalid programs are kept for the log but never become parents."""
        self.programs[program.id] = program
        if not program.valid:
            return False
        targets = range(len(self.grids)) if all_islands else [program.island]
        return any([self._offer(island, program) for island in targets])

    def elites(self, island):
        return sorted((self.programs[i] for i in self.grids[island].values()),
                      key=lambda p: (-p.score, p.id))

    def sample(self, island, rng):
        """Pick a parent and a few other elites of the same island to show in the prompt."""
        elites = self.elites(island)
        if rng.random() < self.exploit_probability or len(elites) == 1:
            parent = elites[0]
        else:
            parent = elites[int(rng.integers(len(elites)))]
        others = [p for p in elites if p.id != parent.id]
        chosen = others[:self.inspirations]
        rest = others[self.inspirations:]
        if rest:
            chosen.append(rest[int(rng.integers(len(rest)))])
        return parent, chosen

    def migrate(self):
        """Ring migration: the best program of island i is offered to island i + 1."""
        best = [self.elites(island)[0] for island in range(len(self.grids))]
        moved = 0
        for island, program in enumerate(best):
            moved += self._offer((island + 1) % len(self.grids), program)
        return moved

    def best(self):
        valid = [p for p in self.programs.values() if p.valid]
        return max(valid, key=lambda p: (p.score, -p.id))
