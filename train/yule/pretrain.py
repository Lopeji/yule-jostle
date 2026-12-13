"""Turn teacher games (scripts/teacher-games.ts) into training samples.

The policy target is the search's move (one-hot); value, outcome and turns
left come from how the game ended. Random opening moves are replayed but not
learned from.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

from .encode import Encoder
from .game import Core, legal_codes, new_game, play
from .selfplay import Samples, outcome_index


def teacher_samples(core: Core, path: str | Path) -> Samples:
    enc = Encoder(core)
    planes, moves, movers, turns, game_of, ends = [], [], [], [], [], []
    with gzip.open(path, "rt") as f:
        for g, line in enumerate(f):
            r = json.loads(line)
            pos = new_game(core, r["first"])
            for k, m in enumerate(r["moves"]):
                if k >= r["random"] and len(legal_codes(core, pos)) > 1:
                    planes.append(enc.encode(pos).copy())
                    moves.append(m)
                    movers.append(pos.turn)
                    turns.append(pos.turn_number)
                    game_of.append(g)
                pos = play(core, pos, m)
            ends.append(pos)
    k = len(moves)
    policy = np.zeros((k, core.move_count), dtype=np.float32)
    policy[np.arange(k), moves] = 1
    value = np.empty(k, dtype=np.float32)
    outcome = np.empty(k, dtype=np.int64)
    left = np.empty(k, dtype=np.float32)
    for j in range(k):
        end = ends[game_of[j]]
        value[j] = 0.0 if end.winner < 0 else (1.0 if end.winner == movers[j] else -1.0)
        outcome[j] = outcome_index(end)
        left[j] = (end.turn_number - turns[j]) / 100
    return Samples(np.stack(planes), policy, value, outcome, left)
