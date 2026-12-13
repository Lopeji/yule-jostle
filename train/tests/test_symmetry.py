"""The rules don't change under the tree's symmetries."""
import random

from yule.game import OVER, Core, legal_codes, new_game, play
from yule.symmetry import Symmetries


def same(core, a, b):
    """Positions equal, with option lists compared as sets (a symmetry reorders them)."""
    return (a.cells, a.turn, a.turn_number, a.phase, a.winner, a.reason, sorted(a.options)) == (
        b.cells, b.turn, b.turn_number, b.phase, b.winner, b.reason, sorted(b.options))


def test_moves_commute_with_every_symmetry():
    core = Core.load()
    sym = Symmetries(core)
    assert len(sym) == 8
    rng = random.Random(7)
    checked = 0
    for _ in range(60):
        pos = new_game(core, rng.randrange(2))
        while pos.phase != OVER:
            legal = legal_codes(core, pos)
            i = rng.randrange(8)
            image = sym.apply(i, pos)
            assert sorted(legal_codes(core, image)) == sorted(int(sym.moves[i][m]) for m in legal)
            m = rng.choice(legal)
            after = play(core, pos, m)
            assert same(core, play(core, image, int(sym.moves[i][m])), sym.apply(i, after))
            pos = after
            checked += 1
    assert checked > 1000


def test_symmetries_are_permutations_and_identity_comes_first():
    core = Core.load()
    sym = Symmetries(core)
    for sq, mv in zip(sym.squares, sym.moves):
        assert sorted(sq) == list(range(core.n))
        assert sorted(mv) == list(range(core.move_count))
    assert list(sym.moves[0]) == list(range(core.move_count))
