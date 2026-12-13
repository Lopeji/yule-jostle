"""What the network sees: a position as planes over the size x size grid, from the mover's side.

Planes are stored as small integers (uint8) to keep the replay buffer compact;
`PLANE_SCALE` turns them into the 0-1 values the network uses.
"""
from __future__ import annotations

import numpy as np

from .game import CAPTURED, CHOOSE, HANG, IN_HAND, PLACE, SUPPLY, Core, Pos

# 0-5   my snowballs, snowmen, bell; the opponent's
# 6     on the tree
# 7-10  level 1 (the top) to level 4 (the foot), one plane each
# 11-13 phase: hang, place, choose
# 14    squares offered: where a bell may hang, or pieces that may be gathered
# 15    squares of rows offered for building
# 16-23 constants: my snowballs and snowmen in supply, the opponent's, bells in hand (mine, theirs),
#       bells captured (mine, theirs)
# 24    how far into the game we are (turns / 2, capped)
LEVEL_PLANES = 4
PLANES = 25


def plane_scale(core: Core) -> np.ndarray:
    scale = np.ones(PLANES, dtype=np.float32)
    scale[16:20] = 1 / max(core.pieces, 1)
    scale[20:24] = 1 / max(core.bells, 1)
    scale[24] = 1 / 100
    return scale


class Encoder:
    def __init__(self, core: Core):
        if core.max_level > LEVEL_PLANES:
            raise ValueError(f"at most {LEVEL_PLANES} levels")
        self.core = core
        n = core.n
        self.static = np.zeros((PLANES, n), dtype=np.uint8)
        for s in core.squares:
            self.static[6, s] = 1
            self.static[6 + core.levels[s], s] = 1
        # Piece code (0 empty, 1-6) to plane, for each mover: my pieces first.
        self.piece_plane = np.array([[-1, 0, 1, 2, 3, 4, 5], [-1, 3, 4, 5, 0, 1, 2]], dtype=np.int64)
        self.window_squares = [np.array(w, dtype=np.int64) for w in core.windows]
        self.scale = plane_scale(core)

    def encode(self, pos: Pos, out: np.ndarray | None = None) -> np.ndarray:
        """uint8 planes [PLANES, size, size]."""
        core = self.core
        n = core.n
        x = self.static.copy() if out is None else out.reshape(PLANES, n)
        if out is not None:
            x[...] = self.static
        cells = np.frombuffer(bytes(pos.cells), dtype=np.uint8)
        board = cells[:n]
        occupied = np.nonzero(board)[0]
        x[self.piece_plane[pos.turn][board[occupied]], occupied] = 1
        if pos.phase == HANG:
            x[11] = 1
            x[14, pos.options] = 1
        elif pos.phase == PLACE:
            x[12] = 1
        elif pos.phase == CHOOSE:
            x[13] = 1
            for m in pos.options:
                if m >= 4 * n:
                    x[15, self.window_squares[m - 4 * n]] = 1
                else:
                    x[14, m - 3 * n] = 1
        me, opp = pos.turn, 1 - pos.turn
        counters = cells[n:].astype(np.int64)
        x[16] = counters[SUPPLY + me * 2]
        x[17] = counters[SUPPLY + me * 2 + 1]
        x[18] = counters[SUPPLY + opp * 2]
        x[19] = counters[SUPPLY + opp * 2 + 1]
        x[20] = counters[IN_HAND + me]
        x[21] = counters[IN_HAND + opp]
        x[22] = counters[CAPTURED + me]
        x[23] = counters[CAPTURED + opp]
        x[24] = min(pos.turn_number // 2, 255)
        return x.reshape(PLANES, core.size, core.size)

    def legal_mask(self, legal: list[int]) -> np.ndarray:
        mask = np.zeros(self.core.move_count, dtype=bool)
        mask[legal] = True
        return mask
