"""Self-play: many games at once, every decision searched, every searched position kept as a training sample."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .encode import PLANES, Encoder
from .game import FAMILY, JINGLE, OVER, PARADE, Core, Pos, legal_codes, new_game, play
from .mcts import Evaluator, SearchConfig, search

OUTCOME_OF_REASON = {PARADE: 0, FAMILY: 1, JINGLE: 2}  # anything else is a draw (3)


@dataclass
class SelfPlayConfig:
    games: int = 64
    concurrent: int = 64
    # Share of games that open with random moves for the first `random_turns` turns, so the
    # network sees openings it would never choose.
    random_opening_share: float = 0.1
    random_turns: int = 1
    search: SearchConfig = field(default_factory=SearchConfig)


@dataclass
class Samples:
    """Training samples as arrays, one row per searched position."""
    planes: np.ndarray  # uint8 [B, C, size, size]
    mask: np.ndarray  # bool [B, moves]
    policy: np.ndarray  # float16 [B, moves]
    z: np.ndarray  # float32 [B]: the result for the player to move
    search_value: np.ndarray  # float32 [B]: the search's value for the player to move
    outcome: np.ndarray  # int8 [B]: parade, family, jingle, draw
    turns_left: np.ndarray  # float32 [B], in hundreds of turns

    def __len__(self) -> int:
        return len(self.z)

    @staticmethod
    def concat(parts: list["Samples"]) -> "Samples":
        return Samples(*(np.concatenate([getattr(p, f) for p in parts]) for f in Samples.__dataclass_fields__))


@dataclass
class GameStats:
    games: int = 0
    first_player_wins: int = 0
    draws: int = 0
    reasons: dict[str, int] = field(default_factory=dict)
    turns: int = 0
    decisions: int = 0
    searched: int = 0
    seconds: float = 0.0

    def add(self, other: "GameStats") -> None:
        for k in ("games", "first_player_wins", "draws", "turns", "decisions", "searched"):
            setattr(self, k, getattr(self, k) + getattr(other, k))
        self.seconds = max(self.seconds, other.seconds)
        for r, c in other.reasons.items():
            self.reasons[r] = self.reasons.get(r, 0) + c


REASON_NAMES = ("parade", "family", "jingle", "turnLimit", "snowedIn")


class _Game:
    __slots__ = ("pos", "first", "random_until", "history")

    def __init__(self, pos: Pos, random_until: int):
        self.pos = pos
        self.first = pos.turn
        self.random_until = random_until
        # (planes, mask, policy over all moves, mover, turn number, search value)
        self.history: list[tuple] = []


def play_games(core: Core, evaluate: Evaluator, cfg: SelfPlayConfig, rng: np.random.Generator) -> tuple[Samples, GameStats]:
    enc = Encoder(core)
    start = time.perf_counter()
    stats = GameStats()
    started = 0
    active: list[_Game] = []
    parts: list[Samples] = []

    def start_game() -> _Game:
        nonlocal started
        started += 1
        random_until = cfg.random_turns * 2 if rng.random() < cfg.random_opening_share else 0
        return _Game(new_game(core, int(rng.integers(2))), random_until)

    while len(active) < cfg.concurrent and started < cfg.games:
        active.append(start_game())

    while active:
        # Random opening moves first, then one batched search over every game that needs a decision.
        for g in active:
            while g.pos.phase != OVER and g.pos.turn_number < g.random_until:
                legal = legal_codes(core, g.pos)
                g.pos = play(core, g.pos, legal[int(rng.integers(len(legal)))])
        waiting = [g for g in active if g.pos.phase != OVER]
        if waiting:
            results = search(core, [g.pos for g in waiting], evaluate, cfg.search, rng)
            for g, r in zip(waiting, results):
                stats.decisions += 1
                if r.searched:
                    stats.searched += 1
                    policy = np.zeros(core.move_count, dtype=np.float32)
                    policy[r.legal] = r.policy
                    mask = np.zeros(core.move_count, dtype=bool)
                    mask[r.legal] = True
                    g.history.append((enc.encode(g.pos), mask, policy, g.pos.turn, g.pos.turn_number, r.root_value))
                g.pos = play(core, g.pos, r.move)
        still: list[_Game] = []
        for g in active:
            if g.pos.phase != OVER:
                still.append(g)
                continue
            done = _finish(g, stats)
            if done is not None:
                parts.append(done)
            if started < cfg.games:
                still.append(start_game())
        active = still

    stats.seconds = time.perf_counter() - start
    return Samples.concat([empty_samples(core), *parts]), stats


def empty_samples(core: Core) -> Samples:
    return Samples(np.zeros((0, PLANES, core.size, core.size), np.uint8), np.zeros((0, core.move_count), bool),
                   np.zeros((0, core.move_count), np.float16), np.zeros(0, np.float32), np.zeros(0, np.float32),
                   np.zeros(0, np.int8), np.zeros(0, np.float32))


def _finish(g: _Game, stats: GameStats) -> Samples | None:
    pos = g.pos
    stats.games += 1
    stats.turns += pos.turn_number
    name = REASON_NAMES[pos.reason]
    stats.reasons[name] = stats.reasons.get(name, 0) + 1
    if pos.winner < 0:
        stats.draws += 1
    elif pos.winner == g.first:
        stats.first_player_wins += 1
    outcome = OUTCOME_OF_REASON.get(pos.reason, 3)
    h = g.history
    k = len(h)
    if k == 0:
        return None
    z = np.array([0.0 if pos.winner < 0 else (1.0 if pos.winner == mover else -1.0) for _, _, _, mover, _, _ in h], np.float32)
    return Samples(
        np.stack([x[0] for x in h]),
        np.stack([x[1] for x in h]),
        np.stack([x[2] for x in h]).astype(np.float16),
        z,
        np.array([x[5] for x in h], np.float32),
        np.full(k, outcome, np.int8),
        np.array([(pos.turn_number - x[4]) / 100 for x in h], np.float32),
    )

