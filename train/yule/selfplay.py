"""Self-play: many games in lockstep, one network batch per simulation step.

Each decision records a training sample:
    planes   uint8 [PLANES, size, size], from the mover's side
    policy   float32 [moves], the search's improved policy (zero off the legal moves)
    value    the game's result for the mover, averaged with the search's own estimate
    outcome  how the game ended: parade, family, jingle or draw (OUTCOMES in net.py)
    left     turns left until the game ended, in hundreds

Decisions with one legal move are played but not recorded: there is nothing to learn.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import torch

from .encode import PLANES, Encoder
from .game import FAMILY, JINGLE, OVER, PARADE, Core, Pos, legal_codes, new_game, play
from .mcts import SearchConfig, search
from .net import Net

OUTCOME_INDEX = {PARADE: 0, FAMILY: 1, JINGLE: 2}
DRAW_OUTCOME = 3


def outcome_index(pos: Pos) -> int:
    return OUTCOME_INDEX.get(pos.reason, DRAW_OUTCOME) if pos.winner >= 0 else DRAW_OUTCOME


class NetEvaluator:
    """Turns positions into (logits, values) with one forward pass."""

    def __init__(self, core: Core, net: Net, device: str = "cpu"):
        self.core = core
        self.net = net.eval()
        self.device = device
        self.encoder = Encoder(core)
        self.calls = 0
        self.positions = 0

    @torch.no_grad()
    def __call__(self, positions: Sequence[Pos]) -> tuple[np.ndarray, np.ndarray]:
        x = np.empty((len(positions), PLANES, self.core.size, self.core.size), dtype=np.uint8)
        for i, p in enumerate(positions):
            self.encoder.encode(p, x[i])
        logits, value, _, _ = self.net(torch.from_numpy(x).to(self.device))
        self.calls += 1
        self.positions += len(positions)
        return logits.float().cpu().numpy(), value.float().cpu().numpy()


@dataclass
class SelfPlayConfig:
    search: SearchConfig = field(default_factory=SearchConfig)
    sample_turns: int = 6  # sample moves from the improved policy for this many turns, then play the best
    random_opening: float = 0.1  # share of games whose first turn (both players) is random
    value_mix: float = 0.5  # weight of the search's value in the value target
    turn_limit: int = 200


@dataclass
class Samples:
    planes: np.ndarray
    policy: np.ndarray
    value: np.ndarray
    outcome: np.ndarray
    left: np.ndarray

    def __len__(self) -> int:
        return len(self.value)

    @staticmethod
    def concat(parts: Sequence["Samples"]) -> "Samples":
        return Samples(*(np.concatenate([getattr(p, f) for p in parts]) for f in ("planes", "policy", "value", "outcome", "left")))


@dataclass
class GameRecord:
    winner: int
    reason: int
    turns: int
    first: int
    moves: list[int]


def play_games(core: Core, evaluate, games: int, cfg: SelfPlayConfig, rng: np.random.Generator) -> tuple[Samples, list[GameRecord]]:
    enc = Encoder(core)
    positions = [new_game(core, int(rng.integers(2))) for _ in range(games)]
    firsts = [p.turn for p in positions]
    random_open = rng.random(games) < cfg.random_opening
    moves: list[list[int]] = [[] for _ in range(games)]
    # Per game: (planes, legal, improved policy, mover, search value, turn number)
    history: list[list[tuple]] = [[] for _ in range(games)]

    live = list(range(games))
    while live:
        searched = []
        for i in live:
            pos = positions[i]
            if random_open[i] and pos.turn_number < 2:
                legal = legal_codes(core, pos)
                _advance(core, positions, moves, i, int(legal[rng.integers(len(legal))]))
            else:
                searched.append(i)
        if searched:
            results = search(core, [positions[i] for i in searched], evaluate, cfg.search, rng)
            for i, r in zip(searched, results):
                pos = positions[i]
                if r.searched:
                    history[i].append((enc.encode(pos).copy(), r.legal, r.policy.astype(np.float32), pos.turn, r.root_value, pos.turn_number))
                    if pos.turn_number < 2 * cfg.sample_turns:
                        m = int(r.legal[rng.choice(len(r.legal), p=r.policy)])
                    else:
                        m = r.move
                else:
                    m = r.move
                _advance(core, positions, moves, i, m)
        live = [i for i in live if positions[i].phase != OVER]

    parts, records = [], []
    for i in range(games):
        end = positions[i]
        records.append(GameRecord(end.winner, end.reason, end.turn_number, firsts[i], moves[i]))
        h = history[i]
        if not h:
            continue
        k = len(h)
        planes = np.stack([s[0] for s in h])
        policy = np.zeros((k, core.move_count), dtype=np.float32)
        value = np.empty(k, dtype=np.float32)
        for j, (_, legal, pol, mover, v_search, _) in enumerate(h):
            policy[j, legal] = pol
            z = 0.0 if end.winner < 0 else (1.0 if end.winner == mover else -1.0)
            value[j] = (1 - cfg.value_mix) * z + cfg.value_mix * v_search
        outcome = np.full(k, outcome_index(end), dtype=np.int64)
        left = np.array([(end.turn_number - s[5]) / 100 for s in h], dtype=np.float32)
        parts.append(Samples(planes, policy, value, outcome, left))
    empty = Samples(np.zeros((0, PLANES, core.size, core.size), np.uint8), np.zeros((0, core.move_count), np.float32),
                    np.zeros(0, np.float32), np.zeros(0, np.int64), np.zeros(0, np.float32))
    return (Samples.concat(parts) if parts else empty), records


def _advance(core: Core, positions: list[Pos], moves: list[list[int]], i: int, m: int) -> None:
    positions[i] = play(core, positions[i], m)
    moves[i].append(m)


def selfplay_core(turn_limit: int) -> Core:
    return Core.load(turnLimit=turn_limit)
