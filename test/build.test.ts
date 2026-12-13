import assert from 'node:assert/strict';
import { describe, test } from 'node:test';
import { IllegalMoveError, fromDiagram, legalMoves, toDiagram } from '../src/index.ts';
import { assertInvariants, place, play, sq } from './helpers.ts';

const EMPTY = [
  '- - . . . - -',
  '- . . . . . -',
  '. . . . . . .',
  '. . . . . . .',
  '. . . . . . .',
  '- . . . . . -',
  '- - . . . - -',
];

/** The empty tree with some rows replaced, top rank = index 0. */
function tree(rows: Record<number, string>): string[] {
  return EMPTY.map((row, i) => rows[i] ?? row);
}

describe('building snowmen', () => {
  test('three snowballs in a row leave the tree and come back as three snowmen', () => {
    const before = fromDiagram(tree({ 3: '. . . . . . f', 6: '- - o o . - -' }));
    const { state, events } = place(before, 'e1');
    assert.equal(toDiagram(state)[6], '- - . . . - -');
    assert.deepEqual(state.players.frost.supply, { snowball: 5, snowman: 3 });
    assert.equal(state.turn, 'holly');
    assert.ok(events.some((e) => e.type === 'built'));
    assertInvariants(state);
  });

  test('a row of snowballs and snowmen builds too: every piece returns as a snowman', () => {
    const before = fromDiagram(tree({ 3: '. . . . . . f', 6: '- - o O . - -' }));
    const { state } = place(before, 'e1');
    assert.equal(toDiagram(state)[6], '- - . . . - -');
    assert.deepEqual(state.players.frost.supply, { snowball: 5, snowman: 3 });
    assertInvariants(state);
  });

  test('with several rows the mover picks one, and the others stay', () => {
    const before = fromDiagram(tree({ 3: 'f . . . . . .', 4: '. . . . o . .', 5: '- . . . o . -', 6: '- - o o . - -' }));
    const afterPlace = place(before, 'e1').state;
    assert.equal(afterPlace.phase.kind, 'choose');
    assert.equal(afterPlace.turn, 'frost');
    assert.equal(legalMoves(afterPlace).length, 2);
    assert.throws(() => place(afterPlace, 'g4'), IllegalMoveError);
    assert.throws(() => play(afterPlace, 'build c1-c3'), IllegalMoveError);

    const { state } = play(afterPlace, 'build e1-e3');
    assert.deepEqual(toDiagram(state).slice(4), ['. . . . . . .', '- . . . . . -', '- - o o . - -']);
    assert.equal(state.players.frost.supply.snowman, 3);
    assertInvariants(state);
  });

  test('four in a row offers both overlapping rows', () => {
    const before = fromDiagram(tree({ 0: '- - f . . - -', 4: 'o o . o x . .' }));
    const afterPlace = place(before, 'c3').state;
    const rows = legalMoves(afterPlace).map((m) => (m.type === 'build' ? m.line : []));
    assert.deepEqual(rows, [
      [sq(before, 'a3'), sq(before, 'b3'), sq(before, 'c3')],
      [sq(before, 'b3'), sq(before, 'c3'), sq(before, 'd3')],
    ]);
    const { state } = play(afterPlace, 'build d3-b3');
    assert.equal(toDiagram(state)[4], 'o . . . x . .');
  });

  test("rows count only for the player who just moved; the opponent's builds at the end of their turn", () => {
    // Frost's snowball on c1 jostles Holly's d2 to e3, completing Holly's row c3-e3.
    const before = fromDiagram(tree({ 3: 'h . . . . . f', 4: '. . x x . . .', 5: '- . . x . . -' }));
    const afterFrost = place(before, 'c1').state;
    assert.equal(toDiagram(afterFrost)[4], '. . x x x . .');
    assert.equal(afterFrost.players.holly.supply.snowman, 0);

    const afterHolly = place(afterFrost, 'd7').state;
    assert.equal(toDiagram(afterHolly)[4], '. . . . . . .');
    assert.equal(afterHolly.players.holly.supply.snowman, 3);
    assertInvariants(afterHolly);
  });
});

describe('all pieces on the tree', () => {
  const spread = (piece: string) =>
    tree({ 0: `- - ${piece} . ${piece} - -`, 2: `${piece} . . . . . ${piece}`, 3: '. . f . . . .', 4: `${piece} . . . . . ${piece}`, 6: `- - ${piece} . . - -` });

  test('placing your last piece means you must gather one back as a snowman', () => {
    const before = fromDiagram(spread('o'), { supply: { frost: { snowball: 1 } } });
    const afterPlace = place(before, 'e4').state;
    assert.equal(afterPlace.phase.kind, 'choose');
    assert.equal(legalMoves(afterPlace).length, 8);
    assert.ok(legalMoves(afterPlace).every((m) => m.type === 'gather'));

    const { state } = play(afterPlace, 'gather a5');
    assert.deepEqual(state.players.frost.supply, { snowball: 0, snowman: 1 });
    assert.equal(state.board[sq(state, 'a5')], null);
    assert.equal(state.turn, 'holly');
    assertInvariants(state);
  });

  test('a snowman can be gathered instead; it simply returns', () => {
    const before = fromDiagram(spread('O'), { supply: { frost: { snowball: 1, snowman: 0 } } });
    const afterPlace = place(before, 'e4').state;
    const { state } = play(afterPlace, 'gather c7');
    assert.deepEqual(state.players.frost.supply, { snowball: 0, snowman: 1 });
  });

  test('with a row as well, the mover may build the row or gather any one piece', () => {
    const before = fromDiagram(
      tree({ 0: '- - o . o - -', 2: 'o . . . . . o', 3: '. . f . . . .', 4: 'o . . . . . .', 5: '- . . . . . -', 6: '- - o o . - -' }),
      { supply: { frost: { snowball: 1 } } },
    );
    const afterPlace = place(before, 'e1').state;
    assert.equal(afterPlace.phase.kind, 'choose');
    const moves = legalMoves(afterPlace);
    assert.equal(moves.filter((m) => m.type === 'build').length, 1);
    assert.equal(moves.filter((m) => m.type === 'gather').length, 8);
  });
});

describe('winning', () => {
  test('three snowmen in a row win', () => {
    const before = fromDiagram(tree({ 3: '. . . . . . f', 6: '- - O O . - -' }), {
      supply: { frost: { snowball: 5, snowman: 1 } },
    });
    const { state } = place(before, 'e1', 'snowman');
    assert.deepEqual(state.phase, { kind: 'over', winner: 'frost', reason: 'parade' });
    assert.deepEqual(legalMoves(state), []);
    assert.throws(() => place(state, 'g4'), IllegalMoveError);
  });

  test('three snowmen in a row still win with a snowball on the end of the row', () => {
    const before = fromDiagram(tree({ 0: '- - f . . - -', 4: 'o O O . . . .' }), {
      supply: { frost: { snowball: 4, snowman: 1 } },
    });
    const { state } = place(before, 'd3', 'snowman');
    assert.deepEqual(state.phase, { kind: 'over', winner: 'frost', reason: 'parade' });
  });

  test("if the mover's push completes both players' rows of snowmen, the mover wins", () => {
    // Frost's snowman on e1 jostles Holly's d2 snowman to c3: Holly's a3-c3 and Frost's c1-e1 both form.
    const before = fromDiagram(tree({ 3: 'h . . . . . f', 4: 'X X . . . . .', 5: '- . . X . . -', 6: '- - O O . - -' }), {
      supply: { frost: { snowball: 5, snowman: 1 } },
    });
    const { state } = place(before, 'e1', 'snowman');
    assert.equal(toDiagram(state)[4], 'X X X . . . .');
    assert.deepEqual(state.phase, { kind: 'over', winner: 'frost', reason: 'parade' });
  });

  test('all 8 snowmen on the tree win, before any piece would have to be gathered', () => {
    const before = fromDiagram(
      tree({ 0: '- - O . O - -', 2: 'O . . . . . O', 3: '. . f . . . .', 4: 'O . . . . . O', 6: '- - O . . - -' }),
      { supply: { frost: { snowball: 0, snowman: 1 } } },
    );
    const { state } = place(before, 'e4', 'snowman');
    assert.deepEqual(state.phase, { kind: 'over', winner: 'frost', reason: 'family' });
  });

  test('capturing the third opposing bell wins', () => {
    const before = fromDiagram(tree({ 2: '. . f . . . .', 3: 'h . . . . . .' }), { captured: { frost: 2 } });
    const { state } = place(before, 'b4');
    assert.deepEqual(state.phase, { kind: 'over', winner: 'frost', reason: 'jingle' });
    assertInvariants(state);
  });

  test("the opponent can win on the mover's turn by scooping the mover's last bell", () => {
    const before = fromDiagram(tree({ 2: '. X f . . . .', 4: '. . . . h . .' }), {
      supply: { frost: { snowball: 7, snowman: 1 } },
      captured: { holly: 2 },
    });
    const { state } = place(before, 'a5', 'snowman');
    assert.deepEqual(state.phase, { kind: 'over', winner: 'holly', reason: 'jingle' });
  });
});
