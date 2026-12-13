import assert from 'node:assert/strict';
import { describe, test } from 'node:test';
import {
  applyMove,
  coreFor,
  createGame,
  decodeMove,
  encodeMove,
  evaluate,
  evaluatePos,
  fromState,
  legalCodes,
  legalMoves,
  mulberry32,
  pick,
  play,
  searchPosition,
  toState,
} from '../src/index.ts';
import type { Config, GameState } from '../src/index.ts';
import { referenceScore } from './reference-search.ts';

/** Play random games through both engines at once and compare them at every step. */
function crossCheck(config: Partial<Config>, games: number, seed: number): { positions: number } {
  const rng = mulberry32(seed);
  let positions = 0;
  for (let g = 0; g < games; g++) {
    let state = createGame({ turnLimit: 200, ...config }, rng() < 0.5 ? 'frost' : 'holly');
    const core = coreFor(state.config);
    let pos = fromState(core, state);
    for (;;) {
      positions++;
      assert.deepEqual(toState(core, pos), state);
      for (const [player, side] of [['frost', 0], ['holly', 1]] as const) {
        assert.equal(evaluatePos(core, pos, side), evaluate(state, player), 'evaluations differ');
      }
      const moves = legalMoves(state);
      assert.deepEqual(legalCodes(core, pos), moves.map((m) => encodeMove(core, m)), 'legal moves differ');
      if (moves.length === 0) break;
      const move = pick(moves, rng);
      const code = encodeMove(core, move);
      assert.deepEqual(decodeMove(core, code), move);
      state = applyMove(state, move).state;
      pos = play(core, pos, code);
    }
  }
  return { positions };
}

describe('the fast core plays the same game as the reference engine', () => {
  test('on the standard tree', () => {
    const { positions } = crossCheck({}, 150, 1);
    assert.ok(positions > 5000);
  });

  test('without bells, with longer rows, and with a turn limit that cuts games short', () => {
    crossCheck({ bells: 0 }, 40, 2);
    crossCheck({ lineLength: 4 }, 40, 3);
    crossCheck({ turnLimit: 12 }, 40, 4);
  });

  test('on a different tree with fewer pieces', () => {
    crossCheck({ layout: ['- 3 3 3 -', '3 2 2 2 3', '3 2 1 2 3', '3 2 2 2 3', '- 3 3 3 -'], pieces: 5 }, 60, 5);
  });

  test('positions round-trip through the fast form', () => {
    const state = applyMove(createGame(), { type: 'hang', at: 16 }).state;
    const core = coreFor(state.config);
    assert.deepEqual(toState(core, fromState(core, state)), state);
  });
});

describe('the fast search', () => {
  /** Mid-game positions from random play, a few turns in. */
  function samples(count: number, seed: number): GameState[] {
    const rng = mulberry32(seed);
    const out: GameState[] = [];
    while (out.length < count) {
      let state = createGame();
      const stop = 2 + Math.floor(rng() * 14);
      while (state.turnNumber < stop && state.phase.kind !== 'over') state = applyMove(state, pick(legalMoves(state), rng)).state;
      if (state.phase.kind !== 'over') out.push(state);
    }
    return out;
  }

  test('finds exactly the minimax score at each depth, with and without the table', () => {
    for (const state of samples(12, 7)) {
      const core = coreFor(state.config);
      const pos = fromState(core, state);
      for (const depth of [1, 2]) {
        const expected = referenceScore(state, depth);
        assert.equal(searchPosition(core, pos, { maxDepth: depth, table: false }).score, expected, `depth ${depth}, no table`);
        assert.equal(searchPosition(core, pos, { maxDepth: depth }).score, expected, `depth ${depth}, table`);
      }
    }
  });

  test('is much faster than the reference search', () => {
    const state = samples(1, 9)[0];
    const core = coreFor(state.config);
    const pos = fromState(core, state);
    let t = performance.now();
    const fast = searchPosition(core, pos, { maxDepth: 2 });
    const fastMs = performance.now() - t;
    t = performance.now();
    referenceScore(state, 2);
    const slowMs = performance.now() - t;
    assert.ok(fastMs * 3 < slowMs, `fast ${fastMs.toFixed(1)} ms vs reference ${slowMs.toFixed(1)} ms`);
    assert.equal(fast.depth, 2);
  });
});
