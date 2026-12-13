import assert from 'node:assert/strict';
import { describe, test } from 'node:test';
import { IllegalMoveError, applyMove, createGame, makeConfig } from '../src/index.ts';
import { assertInvariants, place, play } from './helpers.ts';

describe('turn limit', () => {
  test('there is no turn limit unless you set one', () => {
    assert.equal(createGame().config.turnLimit, 0);
  });

  test('with a limit, the game is drawn when it is reached', () => {
    let state = createGame({ turnLimit: 2 });
    state = place(play(state, 'bell c4').state, 'a4').state;
    assert.equal(state.phase.kind, 'hang');
    state = place(play(state, 'bell e4').state, 'g4').state;
    assert.deepEqual(state.phase, { kind: 'over', winner: null, reason: 'turnLimit' });
  });
});

describe('illegal moves', () => {
  const start = createGame();
  const placing = play(start, 'bell c4').state;
  const cases: [string, () => unknown][] = [
    ['placing before hanging a bell', () => place(start, 'a4')],
    ['placing off the tree', () => place(placing, 'a1')],
    ['placing on an occupied square', () => place(placing, 'c4')],
    ['placing a snowman you have not got', () => place(placing, 'a4', 'snowman')],
    ['hanging a second bell', () => play(placing, 'bell e4')],
    ['a build move while placing', () => play(placing, 'build a3-c3')],
    ['a gather move while placing', () => play(placing, 'gather c4')],
    ['a square off the board', () => applyMove(placing, { type: 'place', kind: 'snowball', at: 49 })],
    ['a fractional square', () => applyMove(placing, { type: 'place', kind: 'snowball', at: 1.5 })],
  ];
  for (const [name, attempt] of cases) {
    test(`rejects ${name}`, () => assert.throws(attempt, IllegalMoveError));
  }
  test('the start position is consistent', () => {
    assertInvariants(start);
    assertInvariants(placing);
  });
});

describe('config', () => {
  test('playing without bells skips hanging and the bell win', () => {
    const state = createGame({ bells: 0 });
    assert.equal(state.phase.kind, 'place');
  });

  test('rejects impossible settings', () => {
    assert.throws(() => makeConfig({ layout: ['1 1', '1 1'] }), RangeError);
    assert.throws(() => makeConfig({ layout: ['1 1 1', '1 1', '1 1 1'] }), RangeError);
    assert.throws(() => makeConfig({ layout: ['1 1 1', '1 x 1', '1 1 1'] }), RangeError);
    assert.throws(() => makeConfig({ pieces: 2 }), RangeError);
    assert.throws(() => makeConfig({ bellLevel: 5 }), RangeError);
    assert.throws(() => makeConfig({ lineLength: 8 }), RangeError);
    assert.throws(() => makeConfig({ turnLimit: -1 }), RangeError);
    assert.throws(() => makeConfig({ pieces: 30 }), RangeError);
  });
});
