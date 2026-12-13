import assert from 'node:assert/strict';
import { describe, test } from 'node:test';
import { WIN_SCORE, analyse, applyMove, formatMove, fromDiagram, legalMoves } from '../src/index.ts';
import type { Analysis } from '../src/index.ts';
import { place } from './helpers.ts';

const EMPTY = [
  '- - . . . - -',
  '- . . . . . -',
  '. . . . . . .',
  '. . . . . . .',
  '. . . . . . .',
  '- . . . . . -',
  '- - . . . - -',
];

function tree(rows: Record<number, string>): string[] {
  return EMPTY.map((row, i) => rows[i] ?? row);
}

describe('analysis', () => {
  test('finds a win this turn and plays it', () => {
    const state = fromDiagram(tree({ 3: '. . . . . . f', 6: '- - O O . - -' }), {
      supply: { frost: { snowball: 5, snowman: 1 } },
    });
    const result = analyse(state, { maxDepth: 3 });
    assert.deepEqual(result.win, { player: 'frost', turns: 1 });
    assert.equal(result.score, WIN_SCORE);
    assert.equal(result.depth, 1); // no need to look deeper
    assert.ok(result.best);
    const after = applyMove(state, result.best).state;
    assert.equal(after.phase.kind === 'over' && after.phase.winner, 'frost');
  });

  test("reports Holly's win with Holly's sign", () => {
    const state = fromDiagram(tree({ 2: '. . . . h . .', 3: '. . . f . . .', 6: '- - X X . - -' }), {
      turn: 'holly',
      supply: { holly: { snowball: 5, snowman: 1 } },
    });
    const result = analyse(state, { maxDepth: 2 });
    assert.deepEqual(result.win, { player: 'holly', turns: 1 });
    assert.equal(result.score, -WIN_SCORE);
    assert.equal(result.best && formatMove(result.best, 7), 'e1+');
  });

  test('scores from Frost\'s side whoever is to move', () => {
    const rows = tree({ 2: '. . f . . . .' });
    const frostToMove = analyse(fromDiagram(rows, { captured: { frost: 2 } }), { maxDepth: 2 });
    const hollyToMove = analyse(fromDiagram(rows, { captured: { frost: 2 }, turn: 'holly' }), { maxDepth: 2 });
    for (const result of [frostToMove, hollyToMove]) {
      assert.equal(result.win, null);
      // A captured bell is worth about 0.9, so two bells up is well over 1.5.
      assert.ok(result.score > 1.5, `score ${result.score} should show Frost two bells up`);
    }
  });

  test('reports a finished game without searching', () => {
    const state = place(fromDiagram(tree({ 3: '. . . . . . f', 6: '- - O O . - -' }), {
      supply: { frost: { snowball: 5, snowman: 1 } },
    }), 'e1', 'snowman').state;
    const result: Analysis = analyse(state);
    assert.deepEqual(result.win, { player: 'frost', turns: 0 });
    assert.equal(result.best, null);
    assert.deepEqual(result.line, []);
  });

  test('the best move is legal and starts the expected line', () => {
    const state = fromDiagram(tree({ 2: '. . f . x . .', 4: '. o . . h . .' }), { turn: 'frost' });
    const result = analyse(state, { maxDepth: 3 });
    assert.equal(result.depth, 3);
    assert.ok(result.best);
    assert.ok(legalMoves(state).some((m) => formatMove(m, 7) === formatMove(result.best!, 7)));
    let current = state;
    for (const move of result.line) current = applyMove(current, move).state; // the whole line replays
    assert.ok(result.line.length >= 3);
  });

  test('stops deepening when time runs out, but always finishes depth 1', () => {
    let clock = 0;
    const state = fromDiagram(tree({ 2: '. . f . x . .', 4: '. o . . h . .' }));
    const depths: number[] = [];
    const result = analyse(state, { maxDepth: 6, timeMs: 0, now: () => clock++, onDepth: (a) => depths.push(a.depth) });
    assert.equal(result.depth, 1);
    assert.deepEqual(depths, [1]);
  });

  test('reports each completed depth in order', () => {
    const state = fromDiagram(tree({ 2: '. . f . x . .', 4: '. o . . h . .' }));
    const depths: number[] = [];
    analyse(state, { maxDepth: 3, onDepth: (a) => depths.push(a.depth) });
    assert.deepEqual(depths, [1, 2, 3]);
  });
});
