import assert from 'node:assert/strict';
import { describe, test } from 'node:test';
import {
  IllegalMoveError,
  applyMove,
  createGame,
  fromDiagram,
  legalMoves,
  makeConfig,
  toDiagram,
} from '../src/index.ts';
import { assertInvariants, place, play } from './helpers.ts';

describe('gathering', () => {
  test('with an empty supply at the end of the turn, the mover takes a piece back', () => {
    const before = fromDiagram(
      [
        'o . . . . . o',
        '. . . . . . .',
        '. . . . . . .',
        '. . . ^ . . .',
        '. . . . . . .',
        '. . . . . . .',
        '. . . . . . .',
      ],
      { supply: { frost: { snowball: 1 } } },
    );
    const afterPlace = place(before, 'd1').state;
    assert.equal(afterPlace.phase.kind, 'gather');
    assert.equal(afterPlace.turn, 'frost');
    assert.equal(legalMoves(afterPlace).length, 3);
    assert.throws(() => play(afterPlace, 'gather g1'), IllegalMoveError);

    const { state } = play(afterPlace, 'gather a7');
    assert.equal(toDiagram(state)[0], '. . . . . . o');
    assert.deepEqual(state.supply.frost, { snowball: 1, snowman: 0 });
    assert.equal(state.turn, 'holly');
  });

  test('a lone piece is gathered automatically', () => {
    const before = fromDiagram(
      [
        '. . . . . . .',
        '. . . . . . .',
        '. . . . . . .',
        '. . . ^ . . .',
        '. . . . . . .',
        '. . . . . . .',
        '. . . . . . .',
      ],
      { supply: { frost: { snowball: 1 } }, config: { snowballs: 3 } },
    );
    const { state, events } = place(before, 'g1');
    assert.ok(events.some((e) => e.type === 'gathered'));
    assert.equal(toDiagram(state)[6], '. . . . . . .');
    assert.deepEqual(state.supply.frost, { snowball: 1, snowman: 0 });
    assert.equal(state.turn, 'holly');
  });
});

describe('draws', () => {
  test('a player with no empty square is snowed in', () => {
    const before = fromDiagram(['x o x', 'o x o', '. x o']);
    const { state } = place(before, 'a1');
    assert.deepEqual(toDiagram(state), ['x o x', 'o x o', 'o x o']);
    assert.deepEqual(state.phase, { kind: 'over', winner: null, reason: 'snowedIn' });
  });

  test('the game is drawn at the turn limit', () => {
    let state = createGame({ turnLimit: 2 });
    state = place(state, 'a1').state;
    assert.equal(state.phase.kind, 'place');
    state = place(state, 'g7').state;
    assert.deepEqual(state.phase, { kind: 'over', winner: null, reason: 'turnLimit' });
  });
});

describe('illegal moves', () => {
  const start = createGame();
  const cases: [string, () => unknown][] = [
    ['placing on the tree', () => place(start, 'd4')],
    ['placing on an occupied square', () => place(place(start, 'a1').state, 'a1')],
    ['placing a snowman you have not built', () => place(start, 'a1', 'snowman')],
    ['a build move while placing', () => play(start, 'build a1-c1')],
    ['a gather move while placing', () => play(start, 'gather a1')],
    ['a square off the board', () => applyMove(start, { type: 'place', kind: 'snowball', at: 49 })],
    ['a fractional square', () => applyMove(start, { type: 'place', kind: 'snowball', at: 1.5 })],
  ];
  for (const [name, attempt] of cases) {
    test(`rejects ${name}`, () => assert.throws(attempt, IllegalMoveError));
  }
  test('the start position is consistent', () => assertInvariants(start));
});

describe('config', () => {
  test('odd boards get a centre tree by default, even boards none', () => {
    assert.deepEqual(makeConfig({ size: 9 }).trees, ['e5']);
    assert.deepEqual(makeConfig({ size: 8 }).trees, []);
    assert.deepEqual(makeConfig({ size: 7, trees: ['a1', 'g7'] }).trees, ['a1', 'g7']);
  });

  test('rejects impossible settings', () => {
    assert.throws(() => makeConfig({ size: 2 }), RangeError);
    assert.throws(() => makeConfig({ size: 27 }), RangeError);
    assert.throws(() => makeConfig({ size: 5, lineLength: 6 }), RangeError);
    assert.throws(() => makeConfig({ snowballs: 2 }), RangeError);
    assert.throws(() => makeConfig({ trees: ['d4', 'd4'] }), RangeError);
    assert.throws(() => makeConfig({ trees: ['h1'] }), RangeError);
    assert.throws(() => makeConfig({ turnLimit: -1 }), RangeError);
  });
});
