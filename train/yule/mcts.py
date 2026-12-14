"""Gumbel AlphaZero search (Danihelka et al., "Policy improvement by planning with Gumbel", 2022).

At the root: sample Gumbel noise, consider the top-m moves by noise + prior,
and share the simulations among them by sequential halving. Below the root:
pick the move whose improved-policy share is furthest ahead of its visit
share. The training target is the improved policy, softmax(logits + sigma(q)),
which stays useful with only a few dozen simulations.

Several searches (one per game) run in lockstep so that each simulation step
sends one batch of leaves to the network.

Values are stored from Frost's side; a turn can be several decisions by the
same player (hang, place, choose), so a node's perspective is its own mover.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from .game import OVER, Core, Pos, legal_codes, play

# evaluate(positions) -> (logits [B, moves], values [B] for the player to move)
Evaluator = Callable[[Sequence[Pos]], tuple[np.ndarray, np.ndarray]]


@dataclass
class SearchConfig:
    simulations: int = 32
    max_considered: int = 16
    c_visit: float = 50.0
    c_scale: float = 0.1
    gumbel: bool = True


def considered_visits(m: int, sims: int) -> tuple[int, ...]:
    """Sequential halving: how many visits the root move chosen at each simulation should already have."""
    if m <= 1:
        return tuple(range(sims))
    log2m = math.ceil(math.log2(m))
    seq: list[int] = []
    visits = [0] * m
    k = m
    while len(seq) < sims:
        extra = max(1, int(sims / (log2m * k)))
        for _ in range(extra):
            seq.extend(visits[:k])
            for i in range(k):
                visits[i] += 1
        k = max(2, k // 2)
    return tuple(seq[:sims])


def terminal_value(pos: Pos) -> float:
    """From Frost's side."""
    return 0.0 if pos.winner < 0 else (1.0 if pos.winner == 0 else -1.0)


class Node:
    __slots__ = ("pos", "sign", "legal", "logits", "prior", "N", "W", "total", "max_n", "children", "value", "terminal")

    def __init__(self, pos: Pos):
        self.pos = pos
        self.sign = 1.0 if pos.turn == 0 else -1.0
        self.terminal = pos.phase == OVER
        self.value = terminal_value(pos) if self.terminal else 0.0
        self.legal: np.ndarray | None = None
        self.logits: np.ndarray | None = None
        self.prior: np.ndarray | None = None
        self.N: np.ndarray | None = None
        self.W: np.ndarray | None = None
        self.total = 0  # visits through this node's moves
        self.max_n = 0  # most visits to any one move
        self.children: list[Node | None] = []

    @property
    def expanded(self) -> bool:
        return self.legal is not None

    def expand(self, core: Core, logits_all: np.ndarray, value_mover: float, legal: list[int] | None = None) -> None:
        legal = legal_codes(core, self.pos) if legal is None else legal
        self.legal = np.asarray(legal, dtype=np.int64)
        lg = logits_all[self.legal].astype(np.float64)
        self.logits = lg - lg.max()
        e = np.exp(self.logits)
        self.prior = e / e.sum()
        self.N = np.zeros(len(legal))
        self.W = np.zeros(len(legal))
        self.children = [None] * len(legal)
        self.value = self.sign * float(value_mover)

    def raw_completed_q(self) -> np.ndarray:
        """q from this node's mover's side: visited moves use their mean value, the rest a mixed estimate."""
        N = self.N
        v_hat = self.sign * self.value
        if self.total == 0:
            return np.full(N.shape, v_hat)
        visited = N > 0
        q = (self.sign * self.W) / np.maximum(N, 1)
        pv = self.prior * visited
        mixed = (v_hat + self.total * float(pv @ q) / float(pv.sum())) / (self.total + 1)
        return np.where(visited, q, mixed)

    def completed_q(self, cfg: SearchConfig) -> np.ndarray:
        """sigma(completed q): rescaled to 0-1 across the moves, then weighted by how much the search has seen."""
        q = self.raw_completed_q()
        lo = q.min()
        span = q.max() - lo
        if span < 1e-8:
            return np.zeros_like(q)
        return (q - lo) * ((cfg.c_visit + self.max_n) * cfg.c_scale / span)

    def interior_action(self, cfg: SearchConfig) -> int:
        z = self.logits + self.completed_q(cfg)
        z = np.exp(z - z.max())
        return int(np.argmax(z * (1 / z.sum()) - self.N * (1 / (1 + self.total))))


@dataclass
class SearchResult:
    move: int
    legal: np.ndarray
    policy: np.ndarray  # improved policy over `legal`
    root_value: float  # from the mover's side, after search
    searched: bool


class _Tree:
    def __init__(self, root: Node, cfg: SearchConfig, rng: np.random.Generator):
        self.root = root
        self.cfg = cfg
        k = len(root.legal)
        self.gumbel = rng.gumbel(size=k) if cfg.gumbel else np.zeros(k)
        self.m = min(cfg.max_considered, k)
        self.table = considered_visits(self.m, cfg.simulations)
        self.noisy_logits = self.gumbel + root.logits

    def root_action(self, sim: int) -> int:
        r = self.root
        score = self.noisy_logits + r.completed_q(self.cfg)
        allowed = r.N == self.table[sim]
        if allowed.any():
            score = np.where(allowed, score, -np.inf)
        return int(np.argmax(score))

    def result(self) -> SearchResult:
        r = self.root
        sq = r.completed_q(self.cfg)
        score = np.where(r.N == r.max_n, self.noisy_logits + sq, -np.inf)
        a = int(np.argmax(score))
        z = r.logits + sq
        z = np.exp(z - z.max())
        improved = z / z.sum()
        # The position's value after search: the improved policy's expected q.
        value = float((improved * r.raw_completed_q()).sum())
        return SearchResult(int(r.legal[a]), r.legal, improved, value, True)


def search(core: Core, roots: Sequence[Pos], evaluate: Evaluator, cfg: SearchConfig,
           rng: np.random.Generator) -> list[SearchResult]:
    """Search each root position (none may be over). Positions with one legal move aren't searched."""
    results: list[SearchResult | None] = [None] * len(roots)
    nodes = [Node(p) for p in roots]
    legal = [legal_codes(core, p) for p in roots]
    todo = [i for i in range(len(roots)) if len(legal[i]) > 1]
    for i in range(len(roots)):
        if len(legal[i]) == 1:
            results[i] = SearchResult(legal[i][0], np.asarray(legal[i]), np.ones(1), 0.0, False)
    if not todo:
        return results  # type: ignore[return-value]
    logits, values = evaluate([roots[i] for i in todo])
    for j, i in enumerate(todo):
        nodes[i].expand(core, logits[j], values[j], legal[i])
    trees = {i: _Tree(nodes[i], cfg, rng) for i in todo}

    for sim in range(cfg.simulations):
        pending: list[tuple[list[tuple[Node, int]], Node]] = []
        for i, tree in trees.items():
            node = tree.root
            path: list[tuple[Node, int]] = []
            while True:
                a = tree.root_action(sim) if node is tree.root else node.interior_action(cfg)
                path.append((node, a))
                child = node.children[a]
                if child is None:
                    child = Node(play(core, node.pos, int(node.legal[a])))
                    node.children[a] = child
                    if child.terminal:
                        _backup(path, child.value)
                    else:
                        pending.append((path, child))
                    break
                if child.terminal:
                    _backup(path, child.value)
                    break
                node = child
        if pending:
            logits, values = evaluate([leaf.pos for _, leaf in pending])
            for (path, leaf), lg, v in zip(pending, logits, values):
                leaf.expand(core, lg, v)
                _backup(path, leaf.value)

    for i, tree in trees.items():
        results[i] = tree.result()
    return results  # type: ignore[return-value]


def _backup(path: list[tuple[Node, int]], value_frost: float) -> None:
    for node, a in path:
        n = node.N[a] + 1
        node.N[a] = n
        node.W[a] += value_frost
        node.total += 1
        if n > node.max_n:
            node.max_n = n
