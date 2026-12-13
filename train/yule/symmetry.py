"""The tree's 8 symmetries (rotations and reflections of the square).

Each symmetry is a permutation of squares, and from it a permutation of move
codes: placements, hangs and gathers follow their square, and a build follows
its row. The rules don't change under them (tests/test_symmetry.py checks it),
so every training position counts 8 times.
"""
from __future__ import annotations

import numpy as np

from .game import CHOOSE, HANG, Core, Pos


def _transforms(size: int):
    k = size - 1
    return [
        lambda r, c: (r, c),
        lambda r, c: (c, k - r),
        lambda r, c: (k - r, k - c),
        lambda r, c: (k - c, r),
        lambda r, c: (r, k - c),
        lambda r, c: (k - r, c),
        lambda r, c: (c, r),
        lambda r, c: (k - c, k - r),
    ]


class Symmetries:
    """For each of the 8 symmetries: `squares[i][s]` and `moves[i][m]` give where s or m goes."""

    def __init__(self, core: Core):
        size, n = core.size, core.n
        on_tree = set(core.squares)
        row_index = {tuple(sorted(w)): i for i, w in enumerate(core.windows)}
        self.squares: list[np.ndarray] = []
        self.moves: list[np.ndarray] = []
        for t in _transforms(size):
            sq = np.empty(n, dtype=np.int64)
            for s in range(n):
                r, c = t(s // size, s % size)
                sq[s] = r * size + c
            if {int(sq[s]) for s in core.squares} != on_tree:
                raise ValueError("the tree is not symmetric under this transform")
            mv = np.empty(core.move_count, dtype=np.int64)
            for kind in range(4):
                mv[kind * n : (kind + 1) * n] = kind * n + sq
            for w, window in enumerate(core.windows):
                image = tuple(sorted(int(sq[s]) for s in window))
                if image not in row_index:
                    raise ValueError("a row has no image under this transform")
                mv[4 * n + w] = 4 * n + row_index[image]
            self.squares.append(sq)
            self.moves.append(mv)
        self.n = n

    def __len__(self) -> int:
        return len(self.squares)

    def apply(self, i: int, pos: Pos) -> Pos:
        """The position with symmetry i applied. Option lists keep their meaning but not their order."""
        sq, mv, n = self.squares[i], self.moves[i], self.n
        out = pos.copy()
        for s in range(n):
            out.cells[sq[s]] = pos.cells[s]
        if pos.phase == HANG:
            out.options = [int(sq[s]) for s in pos.options]
        elif pos.phase == CHOOSE:
            out.options = [int(mv[m]) for m in pos.options]
        return out

    def planes(self, i: int, x: np.ndarray) -> np.ndarray:
        """Input planes [C, size, size] (or a batch [B, C, size, size]) with symmetry i applied."""
        flat = x.reshape(*x.shape[:-2], -1)
        out = np.empty_like(flat)
        out[..., self.squares[i]] = flat
        return out.reshape(x.shape)

    def policy(self, i: int, p: np.ndarray) -> np.ndarray:
        """A policy vector over move codes (or a batch of them) with symmetry i applied."""
        out = np.empty_like(p)
        out[..., self.moves[i]] = p
        return out
