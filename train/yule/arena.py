"""Matches between players: networks with search, and the TypeScript computer players.

Like scripts/arena.ts, each pair of games starts from the same random opening
(both sides play `random_turns` random turns), once with each player on each
side. All games run in lockstep so a network's searches share batches.
"""
from __future__ import annotations

import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .game import OVER, Core, Pos, legal_codes, new_game, play
from .mcts import SearchConfig, search

ROOT = Path(__file__).resolve().parents[2]


class Player:
    name = "player"

    def moves(self, core: Core, positions: Sequence[Pos], rng: np.random.Generator) -> list[int]:
        raise NotImplementedError


class NetPlayer(Player):
    def __init__(self, evaluate, simulations: int = 64, name: str = "net"):
        self.evaluate = evaluate
        # No Gumbel noise and no sampling: play the search's best move.
        self.cfg = SearchConfig(simulations=simulations, gumbel=False)
        self.name = f"{name}@{simulations}"

    def moves(self, core, positions, rng):
        return [r.move for r in search(core, positions, self.evaluate, self.cfg, rng)]


class PolicyPlayer(Player):
    """The network's raw policy, no search."""

    def __init__(self, evaluate, name: str = "policy"):
        self.evaluate = evaluate
        self.name = name

    def moves(self, core, positions, rng):
        logits, _ = self.evaluate(positions)
        out = []
        for p, lg in zip(positions, logits):
            legal = legal_codes(core, p)
            out.append(legal[int(np.argmax(lg[legal]))])
        return out


class RandomPlayer(Player):
    name = "random"

    def moves(self, core, positions, rng):
        out = []
        for p in positions:
            legal = legal_codes(core, p)
            out.append(legal[int(rng.integers(len(legal)))])
        return out


class BotPlayer(Player):
    """A TypeScript computer player (random, greedy, minimax:N, timed:MS), via scripts/bot-server.ts."""

    def __init__(self, spec: str):
        self.spec = spec
        self.name = spec
        self.proc = subprocess.Popen(
            ["node", str(ROOT / "scripts" / "bot-server.ts")], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, bufsize=1, cwd=ROOT,
        )
        self.seed = 1

    def moves(self, core, positions, rng):
        out = []
        for p in positions:
            self.seed += 1
            req = {"spec": self.spec, "seed": self.seed, "turnLimit": core.turn_limit, "pos": p.to_json()}
            self.proc.stdin.write(json.dumps(req) + "\n")
            reply = json.loads(self.proc.stdout.readline())
            if "error" in reply:
                raise RuntimeError(f"{self.spec}: {reply['error']}")
            out.append(int(reply["move"]))
        return out

    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.close()
            self.proc.wait(timeout=10)


@dataclass
class MatchResult:
    a: str
    b: str
    games: int
    wins: int
    draws: int
    losses: int
    average_turns: float
    reasons: dict

    @property
    def score(self) -> float:
        return (self.wins + self.draws / 2) / self.games

    def elo(self) -> tuple[float, float]:
        g = self.games
        clamp = lambda p: min(max(p, 0.5 / g), 1 - 0.5 / g)
        elo = lambda p: -400 * math.log10(1 / clamp(p) - 1)
        s = self.score
        se = math.sqrt(clamp(s) * (1 - clamp(s)) / g)
        return elo(s), (elo(s + 1.96 * se) - elo(s - 1.96 * se)) / 2

    def line(self) -> str:
        e, m = self.elo()
        return (f"{self.a} vs {self.b}: {self.wins}-{self.draws}-{self.losses} (W-D-L), "
                f"score {self.score:.3f}, Elo {e:+.0f} ± {m:.0f}, {self.average_turns:.1f} turns")

    def to_json(self) -> dict:
        e, m = self.elo()
        return {"a": self.a, "b": self.b, "games": self.games, "wins": self.wins, "draws": self.draws,
                "losses": self.losses, "score": self.score, "elo": e, "margin": m,
                "averageTurns": self.average_turns, "reasons": self.reasons}


def match(core: Core, a: Player, b: Player, games: int, random_turns: int = 2, seed: int = 0) -> MatchResult:
    from .game import REASONS

    rng = np.random.default_rng(seed)
    positions: list[Pos] = []
    a_side: list[int] = []
    for g in range(games):
        opening = np.random.default_rng(seed * 100_003 + g // 2)
        pos = new_game(core, 0)
        while pos.phase != OVER and pos.turn_number < 2 * random_turns:
            legal = legal_codes(core, pos)
            pos = play(core, pos, legal[int(opening.integers(len(legal)))])
        positions.append(pos)
        a_side.append(g % 2)
    live = [i for i in range(games) if positions[i].phase != OVER]
    while live:
        for player, is_a in ((a, True), (b, False)):
            # A game can end on the other player's move in this same pass (a turn-limit draw hands the turn over).
            mine = [i for i in live if positions[i].phase != OVER and (positions[i].turn == a_side[i]) == is_a]
            if not mine:
                continue
            for i, m in zip(mine, player.moves(core, [positions[i] for i in mine], rng)):
                positions[i] = play(core, positions[i], m)
        live = [i for i in live if positions[i].phase != OVER]
    wins = draws = 0
    reasons: dict[str, int] = {}
    for i, p in enumerate(positions):
        reasons[REASONS[p.reason]] = reasons.get(REASONS[p.reason], 0) + 1
        if p.winner < 0:
            draws += 1
        elif p.winner == a_side[i]:
            wins += 1
    turns = sum(p.turn_number for p in positions) / games
    return MatchResult(a.name, b.name, games, wins, draws, games - wins - draws, turns, reasons)
