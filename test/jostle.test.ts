import assert from 'node:assert/strict';
import { describe, test } from 'node:test';
import { createGame, fromDiagram, legalMoves, toDiagram } from '../src/index.ts';
import { place, sq } from './helpers.ts';

describe('setup', () => {
  test('the default game is a 7×7 yard with a tree on d4 and 12 snowballs each', () => {
    const state = createGame();
    assert.equal(state.config.size, 7);
    assert.deepEqual(state.config.trees, ['d4']);
    assert.equal(state.board[sq(state, 'd4')], 'tree');
    assert.deepEqual(state.supply.frost, { snowball: 12, snowman: 0 });
    assert.deepEqual(state.supply.holly, { snowball: 12, snowman: 0 });
    assert.equal(state.turn, 'frost');
    assert.equal(legalMoves(state).length, 48); // a snowball on any square but the tree
  });
});

describe('jostling', () => {
  test('a placed piece pushes all eight neighbours one square straight away from it', () => {
    const before = fromDiagram([
      '. . . . . . .',
      '. . . . . . .',
      '. . x x x . .',
      '. . x . x . .',
      '. . x x x . .',
      '. . . . . . .',
      '. . . . . . .',
    ]);
    const { state, events } = place(before, 'd4');
    assert.deepEqual(toDiagram(state), [
      '. . . . . . .',
      '. x . x . x .',
      '. . . . . . .',
      '. x . o . x .',
      '. . . . . . .',
      '. x . x . x .',
      '. . . . . . .',
    ]);
    assert.equal(events.filter((e) => e.type === 'pushed').length, 8);
  });

  test('a piece whose way is blocked by another piece stays put: pushes never chain', () => {
    const before = fromDiagram([
      '. . . . . . .',
      '. . . . . . .',
      '. . . . . . .',
      '. . x x . . .',
      '. . . . . . .',
      '. . . . . . .',
      '. . . . . . .',
    ]);
    const { state, events } = place(before, 'b4');
    assert.equal(toDiagram(state)[3], '. o x x . . .');
    assert.equal(events.some((e) => e.type === 'pushed'), false);
  });

  test('the tree blocks pushes', () => {
    const before = fromDiagram([
      '. . . . . . .',
      '. . . . . . .',
      '. . . . . . .',
      '. . x ^ . . .',
      '. . . . . . .',
      '. . . . . . .',
      '. . . . . . .',
    ]);
    const { state } = place(before, 'b4');
    assert.equal(toDiagram(state)[3], '. o x ^ . . .');
  });

  test('a snowball cannot push a snowman, but still pushes snowballs', () => {
    const before = fromDiagram([
      '. . . . . . .',
      '. . . . . . .',
      '. . . . . . .',
      '. . X . . . .',
      '. . x . . . .',
      '. . . . . . .',
      '. . . . . . .',
    ]);
    const { state } = place(before, 'b4');
    assert.deepEqual(toDiagram(state).slice(3, 6), [
      '. o X . . . .',
      '. . . . . . .',
      '. . . x . . .',
    ]);
  });

  test('a snowman pushes snowmen and snowballs alike', () => {
    const before = fromDiagram(
      [
        '. . . . . . .',
        '. . . . . . .',
        '. . . . . . .',
        '. . X . . . .',
        '. . x . . . .',
        '. . . . . . .',
        '. . . . . . .',
      ],
      { built: { frost: 1 } },
    );
    assert.equal(before.supply.frost.snowman, 1);
    const { state } = place(before, 'b4', 'snowman');
    assert.deepEqual(toDiagram(state).slice(3, 6), [
      '. O . X . . .',
      '. . . . . . .',
      '. . . x . . .',
    ]);
  });

  test("pieces pushed off the board go back to their owner's supply, whoever pushed them", () => {
    const before = fromDiagram([
      '. . . . . . .',
      '. . . . . . .',
      '. . . . . . .',
      '. . . . . . .',
      '. . . . . . .',
      'o . . . . . .',
      'x . . . . . .',
    ]);
    assert.equal(before.supply.frost.snowball, 11);
    assert.equal(before.supply.holly.snowball, 11);
    const { state, events } = place(before, 'b2');
    assert.deepEqual(toDiagram(state).slice(5), ['. o . . . . .', '. . . . . . .']);
    assert.equal(state.supply.frost.snowball, 11); // placed one, got one back
    assert.equal(state.supply.holly.snowball, 12);
    assert.equal(events.filter((e) => e.type === 'fellOff').length, 2);
  });

  test('the input state is never modified', () => {
    const before = createGame();
    const snapshot = JSON.stringify(before);
    place(before, 'a1');
    assert.equal(JSON.stringify(before), snapshot);
  });
});
