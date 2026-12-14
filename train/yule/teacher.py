"""Training samples from games the alpha-beta engine played (scripts/teacher-games.ts).

The policy target puts most of its weight on the engine's move and spreads
the rest over the other legal moves, since the engine's choice is one good
move, not the only one. The value target is the game's result.
"""
from __future__ import annotations

import glob
import gzip
import json
from pathlib import Path

import numpy as np

from .encode import Encoder
from .game import OVER, Core, Pos, legal_codes, play
from .selfplay import OUTCOME_OF_REASON, Samples, empty_samples

TEACHER_WEIGHT = 0.8


def load_teacher_samples(core: Core, pattern: str) -> Samples:
    files = sorted(glob.glob(pattern)) or ([pattern] if Path(pattern).exists() else [])
    if not files:
        raise FileNotFoundError(f"no teacher games match {pattern}")
    enc = Encoder(core)
    parts: list[Samples] = [empty_samples(core)]
    for path in files:
        with gzip.open(path, "rt") as f:
            for line in f:
                parts.append(_game_samples(core, enc, json.loads(line)))
    return Samples.concat(parts)


def _game_samples(core: Core, enc: Encoder, game: dict) -> Samples:
    pos = Pos.from_json(game["start"])
    searched = set(game["searched"])
    rows = []
    for i, m in enumerate(game["moves"]):
        if i in searched:
            legal = legal_codes(core, pos)
            policy = np.zeros(core.move_count, np.float32)
            policy[legal] = (1 - TEACHER_WEIGHT) / len(legal)
            policy[m] += TEACHER_WEIGHT
            rows.append((enc.encode(pos), enc.legal_mask(legal), policy, pos.turn, pos.turn_number))
        pos = play(core, pos, m)
    assert pos.phase == OVER
    if not rows:
        return empty_samples(core)
    z = np.array([0.0 if pos.winner < 0 else (1.0 if pos.winner == mover else -1.0) for *_, mover, _ in rows], np.float32)
    k = len(rows)
    return Samples(
        np.stack([r[0] for r in rows]), np.stack([r[1] for r in rows]), np.stack([r[2] for r in rows]).astype(np.float16),
        z, z.copy(), np.full(k, OUTCOME_OF_REASON.get(pos.reason, 3), np.int8),
        np.array([(pos.turn_number - r[4]) / 100 for r in rows], np.float32),
    )
