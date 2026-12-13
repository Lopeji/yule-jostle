import assert from 'node:assert/strict';
import { describe, test } from 'node:test';
import { createGame, fromDiagram, geometryFor, legalMoves, renderLevels, toDiagram } from '../src/index.ts';
import { assertInvariants, place, play, sq } from './helpers.ts';

describe('setup', () => {
  test('the tree is a stepped 7×7 grid of 37 squares on four levels', () => {
    const state = createGame();
    const { squares, levels } = geometryFor(state.config);
    assert.equal(squares.length, 37);
    const perLevel = [1, 2, 3, 4].map((level) => squares.filter((i) => levels[i] === level).length);
    assert.deepEqual(perLevel, [1, 8, 16, 12]);
    assert.equal(
      renderLevels(state),
      [
        '   a b c d e f g',
        '7      4 4 4      7',
        '6    3 3 3 3 3    6',
        '5  4 3 2 2 2 3 4  5',
        '4  4 3 2 1 2 3 4  4',
        '3  4 3 2 2 2 3 4  3',
        '2    3 3 3 3 3    2',
        '1      4 4 4      1',
        '   a b c d e f g',
      ].join('\n'),
    );
  });

  test('each player starts with 8 snowballs and 3 bells, and Frost first hangs a bell', () => {
    const state = createGame();
    for (const player of ['frost', 'holly'] as const) {
      assert.deepEqual(state.players[player], { supply: { snowball: 8, snowman: 0 }, bells: 3, captured: 0 });
    }
    assert.equal(state.turn, 'frost');
    assert.equal(state.phase.kind, 'hang');
    assert.equal(legalMoves(state).length, 8); // the 8 squares of level 2
    assertInvariants(state);
  });

  test('either player can go first', () => {
    const state = createGame({}, 'holly');
    assert.equal(state.turn, 'holly');
    assert.equal(state.phase.kind, 'hang');
  });
});

describe('jostling', () => {
  test('a placed piece pushes all eight neighbours one square straight away from it', () => {
    const before = fromDiagram([
      '- - . . . - -',
      '- . . . . . -',
      'f . x x x . .',
      '. . x . x . .',
      '. . x x x . .',
      '- . . . . . -',
      '- - . . . - -',
    ]);
    const { state, events } = place(before, 'd4');
    assert.deepEqual(toDiagram(state), [
      '- - . . . - -',
      '- x . x . x -',
      'f . . . . . .',
      '. x . o . x .',
      '. . . . . . .',
      '- x . x . x -',
      '- - . . . - -',
    ]);
    assert.equal(events.filter((e) => e.type === 'pushed').length, 8);
    assertInvariants(state);
  });

  test('a piece whose way is blocked stays put: pushes never chain', () => {
    const before = fromDiagram([
      '- - . f . - -',
      '- . . . . . -',
      '. . . . . . .',
      '. . x x . . .',
      '. . . . . . .',
      '- . . . . . -',
      '- - . . . - -',
    ]);
    const { state, events } = place(before, 'b4');
    assert.equal(toDiagram(state)[3], '. o x x . . .');
    assert.equal(events.some((e) => e.type === 'pushed'), false);
  });

  test('a snowball cannot push a snowman, but still pushes snowballs', () => {
    const before = fromDiagram([
      '- - . f . - -',
      '- . . . . . -',
      '. . . . . . .',
      '. . X . . . .',
      '. . x . . . .',
      '- . . . . . -',
      '- - . . . - -',
    ]);
    const { state } = place(before, 'b4');
    assert.deepEqual(toDiagram(state).slice(3, 6), ['. o X . . . .', '. . . . . . .', '- . . x . . -']);
  });

  test('a snowman pushes snowmen and snowballs alike, onto any level', () => {
    const before = fromDiagram(
      [
        '- - . f . - -',
        '- . . . . . -',
        '. . . . . . .',
        '. . X . . . .',
        '. . x . . . .',
        '- . . . . . -',
        '- - . . . - -',
      ],
      { supply: { frost: { snowball: 7, snowman: 1 } } },
    );
    const { state } = place(before, 'b4', 'snowman');
    assert.deepEqual(toDiagram(state).slice(3, 6), ['. O . X . . .', '. . . . . . .', '- . . x . . -']);
    assert.ok(state.board[sq(state, 'd4')]); // the top square
  });

  test("pieces knocked off the tree, over the edge or into a cut corner, go back to their owner's supply", () => {
    const before = fromDiagram([
      '- - . f . - -',
      '- . . . . . -',
      '. . . . . . .',
      'o . . . . . .',
      'x . . . . . .',
      '- . . . . . -',
      '- - . . . - -',
    ]);
    const { state, events } = place(before, 'b4');
    assert.deepEqual(toDiagram(state).slice(3, 5), ['. o . . . . .', '. . . . . . .']);
    assert.equal(state.players.frost.supply.snowball, 7); // placed one, got one back
    assert.equal(state.players.holly.supply.snowball, 8);
    assert.equal(events.filter((e) => e.type === 'fellOff').length, 2);

    const corner = fromDiagram([
      '- - . f . - -',
      '- . . . . . -',
      '. . . . . . .',
      '. . . . . . .',
      '. . . . . . .',
      '- x . . . . -',
      '- - . . . - -',
    ]);
    const after = place(corner, 'c3').state; // b2 is pushed towards a1, which isn't on the tree
    assert.equal(after.board[sq(after, 'b2')], null);
    assert.equal(after.players.holly.supply.snowball, 8);
    assertInvariants(after);
  });

  test('the input state is never modified', () => {
    const before = play(createGame(), 'bell c4').state;
    const snapshot = JSON.stringify(before);
    place(before, 'a4');
    assert.equal(JSON.stringify(before), snapshot);
  });
});
