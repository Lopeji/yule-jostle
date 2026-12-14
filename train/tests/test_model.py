"""The encoder, the network and the search."""
import random

import numpy as np
import pytest

from yule.encode import PLANES, Encoder
from yule.game import OVER, Core, legal_codes, new_game, play
from yule.mcts import SearchConfig, considered_visits, search
from yule.symmetry import Symmetries


def positions(core, seed=1):
    """Positions from random games, endlessly."""
    rng = random.Random(seed)
    while True:
        pos = new_game(core, rng.randrange(2))
        while pos.phase != OVER:
            yield pos
            pos = play(core, pos, rng.choice(legal_codes(core, pos)))


def random_positions(core, count, seed=1):
    gen = positions(core, seed)
    return [next(gen) for _ in range(count)]


def test_encoding_follows_the_symmetries():
    core = Core.load()
    enc, sym = Encoder(core), Symmetries(core)
    for i, pos in enumerate(random_positions(core, 400)):
        k = i % 8
        x = enc.encode(pos)
        assert x.shape == (PLANES, core.size, core.size)
        assert np.array_equal(enc.encode(sym.apply(k, pos)), sym.planes(k, x))


def test_encoding_is_from_the_movers_side():
    core = Core.load()
    enc = Encoder(core)
    pos = random_positions(core, 30)[-1]
    flipped = pos.copy()
    flipped.turn = 1 - pos.turn
    a, b = enc.encode(pos), enc.encode(flipped)
    assert np.array_equal(a[0:3], b[3:6]) and np.array_equal(a[3:6], b[0:3])


def test_sequential_halving_schedule():
    assert considered_visits(4, 8) == (0, 0, 0, 0, 1, 1, 2, 2)
    assert considered_visits(1, 3) == (0, 1, 2)


def uniform(core):
    def evaluate(positions):
        return np.zeros((len(positions), core.move_count), dtype=np.float32), np.zeros(len(positions), dtype=np.float32)
    return evaluate


def winning_position(core):
    """A position where the mover has a move that wins at once, and moves that don't."""
    for pos in positions(core, seed=3):
        legal = legal_codes(core, pos)
        wins = [m for m in legal if (a := play(core, pos, m)).phase == OVER and a.winner == pos.turn]
        if wins and len(wins) < len(legal):
            return pos, wins


def test_search_finds_a_win_in_one():
    core = Core.load()
    pos, wins = winning_position(core)
    cfg = SearchConfig(simulations=200, max_considered=200, gumbel=False)
    [result] = search(core, [pos], uniform(core), cfg, np.random.default_rng(0))
    assert result.move in wins
    assert result.policy[list(result.legal).index(result.move)] == result.policy.max()
    assert result.root_value > 0.5


def test_search_returns_a_legal_move_and_a_policy_for_each_root():
    core = Core.load()
    roots = random_positions(core, 12, seed=5)
    results = search(core, roots, uniform(core), SearchConfig(simulations=16), np.random.default_rng(1))
    for pos, r in zip(roots, results):
        assert r.move in legal_codes(core, pos)
        assert abs(r.policy.sum() - 1) < 1e-6


def test_network_shapes():
    torch = pytest.importorskip("torch")
    from yule.net import OUTCOMES, Net, NetConfig

    core = Core.load()
    enc = Encoder(core)
    net = Net(core, NetConfig(channels=16, blocks=2)).eval()
    x = torch.from_numpy(np.stack([enc.encode(p) for p in random_positions(core, 5)]))
    logits, value, outcome, turns = net(x)
    assert logits.shape == (5, core.move_count)
    assert value.shape == (5,) and outcome.shape == (5, len(OUTCOMES)) and turns.shape == (5,)
    assert (value.abs() <= 1).all()
