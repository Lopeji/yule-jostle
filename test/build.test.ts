import assert from 'node:assert/strict';
import { describe, test } from 'node:test';
import { IllegalMoveError, fromDiagram, legalMoves, toDiagram } from '../src/index.ts';
import { assertInvariants, place, play, sq } from './helpers.ts';

const EMPTY_ROW = '. . . . . . .';
/** A 7×7 diagram whose bottom ranks are given; the rest is empty. */
function yard(...bottomRanks: string[]): string[] {
  return [...Array(7 - bottomRanks.length).fill(EMPTY_ROW), ...bottomRanks];
}

describe('building snowmen', () => {
  test('three snowballs in a row roll up into one snowman in the supply', () => {
    const before = fromDiagram(yard('o o . . . . .'));
    const { state, events } = place(before, 'c1');
    assert.equal(toDiagram(state)[6], EMPTY_ROW);
    assert.deepEqual(state.supply.frost, { snowball: 9, snowman: 1 });
    assert.equal(state.built.frost, 1);
    assert.equal(state.turn, 'holly');
    assert.ok(events.some((e) => e.type === 'built'));
    assertInvariants(state);
  });

  test('a row with a snowman in it builds nothing', () => {
    const before = fromDiagram(yard('o O . . . . .'));
    const { state } = place(before, 'c1');
    assert.equal(toDiagram(state)[6], 'o O o . . . .');
    assert.equal(state.built.frost, 1);
    assert.equal(state.turn, 'holly');
  });

  test('with several rows, the mover chooses one and the others stay', () => {
    const before = fromDiagram(yard('. . o . . . .', '. . o . . . .', 'o o . . . . .'));
    const afterPlace = place(before, 'c1').state;
    assert.equal(afterPlace.phase.kind, 'build');
    assert.equal(afterPlace.turn, 'frost');
    assert.equal(legalMoves(afterPlace).length, 2);

    assert.throws(() => place(afterPlace, 'g7'), IllegalMoveError);
    assert.throws(() => play(afterPlace, 'build a1-a3'), IllegalMoveError);

    const { state } = play(afterPlace, 'build c1-c3');
    assert.deepEqual(toDiagram(state).slice(4), [EMPTY_ROW, EMPTY_ROW, 'o o . . . . .']);
    assert.equal(state.built.frost, 1);
    assert.equal(state.turn, 'holly');
    assertInvariants(state);
  });

  test('four in a row offers both overlapping rows', () => {
    const before = fromDiagram(yard('o o . o x . .'));
    const afterPlace = place(before, 'c1').state;
    assert.equal(afterPlace.phase.kind, 'build');
    const options = legalMoves(afterPlace).map((m) => (m.type === 'build' ? m.line : []));
    assert.deepEqual(options, [
      [sq(before, 'a1'), sq(before, 'b1'), sq(before, 'c1')],
      [sq(before, 'b1'), sq(before, 'c1'), sq(before, 'd1')],
    ]);
    const { state } = play(afterPlace, 'build d1-b1'); // either end first
    assert.equal(toDiagram(state)[6], 'o . . . x . .');
  });

  test('rows are only checked for the player who just moved', () => {
    // Frost's snowball on c1 jostles d2 to e3, completing Holly's row c3-e3.
    const before = fromDiagram(yard('. . x x . . .', '. . . x . . .', EMPTY_ROW));
    const afterFrost = place(before, 'c1').state;
    assert.equal(toDiagram(afterFrost)[4], '. . x x x . .');
    assert.equal(afterFrost.built.holly, 0);

    // It builds at the end of Holly's own turn, if it is still there.
    const afterHolly = place(afterFrost, 'g7').state;
    assert.equal(afterHolly.built.holly, 1);
    assert.equal(toDiagram(afterHolly)[4], EMPTY_ROW);
  });
});

describe('winning', () => {
  test('three snowmen in a row win (a snowman parade)', () => {
    const before = fromDiagram(yard('O O . . . . .'), { built: { frost: 3 } });
    const { state, events } = place(before, 'c1', 'snowman');
    assert.deepEqual(state.phase, { kind: 'over', winner: 'frost', reason: 'parade' });
    assert.ok(events.some((e) => e.type === 'gameOver'));
    assert.deepEqual(legalMoves(state), []);
    assert.throws(() => place(state, 'g7'), IllegalMoveError);
  });

  test('if one placement completes parades for both players, the mover wins', () => {
    // Frost's snowman on c1 jostles Holly's d2 snowman to e3: both now have a parade.
    const before = fromDiagram(yard('. . X X . . .', '. . . X . . .', 'O O . . . . .'), {
      built: { frost: 3 },
    });
    const { state } = place(before, 'c1', 'snowman');
    assert.equal(toDiagram(state)[4], '. . X X X . .');
    assert.deepEqual(state.phase, { kind: 'over', winner: 'frost', reason: 'parade' });
  });

  test('building your 4th snowman wins (a snowman family)', () => {
    const before = fromDiagram(yard('o o . . . . .'), { built: { frost: 3 } });
    assert.equal(before.supply.frost.snowball, 1); // 12 - 2 on board - 9 used
    const { state } = place(before, 'c1');
    assert.equal(state.built.frost, 4);
    assert.deepEqual(state.phase, { kind: 'over', winner: 'frost', reason: 'family' });
    assertInvariants(state);
  });
});
