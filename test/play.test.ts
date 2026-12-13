import assert from 'node:assert/strict';
import { describe, test } from 'node:test';
import { agentFromSpec, formatMove, legalMoves, mulberry32, playMatch, winnerOf } from '../src/index.ts';
import type { Agent, Player } from '../src/index.ts';
import { assertInvariants } from './helpers.ts';

function agents(frost: string, holly: string, seed: number): Record<Player, Agent> {
  const rng = mulberry32(seed);
  return { frost: agentFromSpec(frost, rng), holly: agentFromSpec(holly, rng) };
}

const config = { turnLimit: 300 };

describe('whole games', () => {
  test('random games keep every invariant and always finish', () => {
    const reasons = new Set<string>();
    for (let seed = 1; seed <= 40; seed++) {
      const { state } = playMatch(agents('random', 'random', seed), {
        config,
        onMove: (move, result, before) => {
          assert.ok(
            legalMoves(before).some((m) => formatMove(m, 7) === formatMove(move, 7)),
            'agent made an illegal move',
          );
          assertInvariants(result.state);
        },
      });
      assert.equal(state.phase.kind, 'over');
      if (state.phase.kind === 'over') reasons.add(state.phase.reason);
    }
    // Random play should reach each way of winning at least once.
    for (const reason of ['parade', 'family', 'jingle']) assert.ok(reasons.has(reason), `no game ended by ${reason}`);
  });

  test('the same seed replays the same game', () => {
    const first = playMatch(agents('greedy', 'random', 42), { config }).moves;
    const second = playMatch(agents('greedy', 'random', 42), { config }).moves;
    assert.deepEqual(first, second);
  });

  test('the greedy player beats a random one', () => {
    let greedyWins = 0;
    for (let seed = 1; seed <= 6; seed++) {
      if (winnerOf(playMatch(agents('greedy', 'random', seed), { config }).state) === 'frost') greedyWins++;
      if (winnerOf(playMatch(agents('random', 'greedy', seed), { config }).state) === 'holly') greedyWins++;
    }
    assert.ok(greedyWins >= 10, `greedy won only ${greedyWins} of 12`);
  });
});
