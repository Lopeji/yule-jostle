import assert from 'node:assert/strict';
import { describe, test } from 'node:test';
import { agentFromSpec, formatMove, legalMoves, mulberry32, playMatch, winnerOf } from '../src/index.ts';
import type { Agent, Player } from '../src/index.ts';
import { assertInvariants } from './helpers.ts';

function agents(frost: string, holly: string, seed: number): Record<Player, Agent> {
  const rng = mulberry32(seed);
  return { frost: agentFromSpec(frost, rng), holly: agentFromSpec(holly, rng) };
}

describe('whole games', () => {
  test('random games keep every invariant and always finish within the turn limit', () => {
    for (let seed = 1; seed <= 30; seed++) {
      const { state } = playMatch(agents('random', 'random', seed), {
        onMove: (move, result, before) => {
          assert.ok(
            legalMoves(before).some((m) => formatMove(m, 7) === formatMove(move, 7)),
            'agent made an illegal move',
          );
          assertInvariants(result.state);
        },
      });
      assert.equal(state.phase.kind, 'over');
      assert.ok(state.turnNumber <= state.config.turnLimit);
    }
  });

  test('small custom boards finish too', () => {
    for (let seed = 1; seed <= 10; seed++) {
      const { state } = playMatch(agents('random', 'greedy', seed), {
        config: { size: 4, snowballs: 6, turnLimit: 60 },
        onMove: (_move, result) => assertInvariants(result.state),
      });
      assert.equal(state.phase.kind, 'over');
    }
  });

  test('the same seed replays the same game', () => {
    const first = playMatch(agents('greedy', 'random', 42)).moves;
    const second = playMatch(agents('greedy', 'random', 42)).moves;
    assert.deepEqual(first, second);
  });

  test('the greedy player beats a random one', () => {
    let greedyWins = 0;
    for (let seed = 1; seed <= 6; seed++) {
      if (winnerOf(playMatch(agents('greedy', 'random', seed)).state) === 'frost') greedyWins++;
      if (winnerOf(playMatch(agents('random', 'greedy', seed)).state) === 'holly') greedyWins++;
    }
    assert.ok(greedyWins >= 10, `greedy won only ${greedyWins} of 12`);
  });
});
