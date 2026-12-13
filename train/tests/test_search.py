"""The search, self-play, learning and arena, on small budgets."""
import numpy as np
import torch

from yule.arena import NetPlayer, RandomPlayer, match
from yule.encode import PLANES
from yule.game import OVER, PLACE, Core, legal_codes, new_game, play
from yule.learn import Replay, train_step
from yule.mcts import SearchConfig, considered_visits, search
from yule.net import Net, NetConfig
from yule.selfplay import NetEvaluator, SelfPlayConfig, play_games
from yule.symmetry import Symmetries


def uniform(core):
    def evaluate(positions):
        return np.zeros((len(positions), core.move_count), np.float32), np.zeros(len(positions), np.float32)
    return evaluate


def positions_with_a_winning_move(core, count, seed=3):
    """Random-play positions where the mover has a move that wins at once."""
    rng = np.random.default_rng(seed)
    found = []
    while len(found) < count:
        pos = new_game(core, int(rng.integers(2)))
        while pos.phase != OVER and len(found) < count:
            legal = legal_codes(core, pos)
            wins = [m for m in legal if (a := play(core, pos, m)).phase == OVER and a.winner == pos.turn]
            if wins and len(wins) < len(legal):
                found.append((pos, set(wins)))
            pos = play(core, pos, legal[int(rng.integers(len(legal)))])
    return found


def test_sequential_halving_schedule():
    t = considered_visits(4, 16)
    assert len(t) == 16 and t[:4] == (0, 0, 0, 0)
    assert considered_visits(1, 5) == (0, 1, 2, 3, 4)


def test_search_finds_a_win_in_one_with_no_knowledge():
    core = Core.load(turnLimit=200)
    cases = positions_with_a_winning_move(core, 20)
    cfg = SearchConfig(simulations=200, max_considered=300)
    results = search(core, [p for p, _ in cases], uniform(core), cfg, np.random.default_rng(0))
    for (pos, wins), r in zip(cases, results):
        assert r.move in wins
        assert abs(r.policy.sum() - 1) < 1e-6


def test_selfplay_learning_and_arena_run():
    core = Core.load(turnLimit=60)
    torch.manual_seed(0)
    net = Net(core, NetConfig(channels=16, blocks=1))
    cfg = SelfPlayConfig(search=SearchConfig(simulations=8, max_considered=4), turn_limit=60)
    samples, records = play_games(core, NetEvaluator(core, net), 4, cfg, np.random.default_rng(1))
    assert len(records) == 4 and len(samples) > 20
    assert samples.planes.shape[1:] == (PLANES, core.size, core.size)
    np.testing.assert_allclose(samples.policy.sum(1), 1, atol=1e-5)
    assert np.all(np.abs(samples.value) <= 1)

    replay = Replay(1000, samples.planes.shape[1:], core.move_count)
    replay.add(samples)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    batch = replay.sample(32, np.random.default_rng(2), Symmetries(core))
    np.testing.assert_allclose(batch.policy.sum(1), 1, atol=1e-3)
    first = train_step(net, opt, batch, "cpu")["total"]
    for _ in range(30):
        last = train_step(net, opt, batch, "cpu")["total"]
    assert last < first

    result = match(core, NetPlayer(NetEvaluator(core, net), 8), RandomPlayer(), 4)
    assert result.wins + result.draws + result.losses == 4


def test_symmetric_policy_targets_stay_on_legal_moves():
    core = Core.load(turnLimit=60)
    sym = Symmetries(core)
    pos = new_game(core, 0)
    while pos.phase != PLACE:
        pos = play(core, pos, legal_codes(core, pos)[0])
    legal = legal_codes(core, pos)
    p = np.zeros(core.move_count, np.float32)
    p[legal] = 1 / len(legal)
    for i in range(len(sym)):
        image = sym.apply(i, pos)
        q = sym.policy(i, p)
        assert set(np.nonzero(q)[0]) == set(legal_codes(core, image))


def test_arena_handles_games_ending_at_the_turn_limit():
    core = Core.load(turnLimit=6)
    result = match(core, RandomPlayer(), RandomPlayer(), 20, random_turns=0)
    assert result.draws > 0 and result.wins + result.draws + result.losses == 20
