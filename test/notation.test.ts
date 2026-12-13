import assert from 'node:assert/strict';
import { describe, test } from 'node:test';
import { createGame, formatMove, fromDiagram, parseMove, renderBoard, toDiagram } from '../src/index.ts';
import type { Move } from '../src/index.ts';

describe('notation', () => {
  const size = 7;

  test('moves round-trip through text', () => {
    for (const text of ['c3', 'c3+', 'g7', 'build a1-c1', 'build a1-c3', 'build e1-c3', 'gather d6']) {
      assert.equal(formatMove(parseMove(text, size), size), text);
    }
  });

  test('build rows can be written from either end', () => {
    assert.deepEqual(parseMove('build c1-a1', size), parseMove('build a1-c1', size));
    assert.deepEqual(parseMove('BUILD  a1 - c1', size), parseMove('build a1-c1', size));
  });

  test('parses squares as files a-g left to right and ranks 1-7 bottom to top', () => {
    const move = parseMove('b1+', size) as Extract<Move, { type: 'place' }>;
    assert.deepEqual(move, { type: 'place', kind: 'snowman', at: 1 });
    assert.deepEqual(parseMove('a2', size), { type: 'place', kind: 'snowball', at: 7 });
  });

  test('rejects nonsense', () => {
    for (const text of ['', 'c', 'zz9', 'build a1-b3', 'build a1-a1', 'gather']) {
      assert.throws(() => parseMove(text, size), (err) => err instanceof SyntaxError || err instanceof RangeError);
    }
    assert.throws(() => parseMove('h1', size), RangeError);
  });
});

describe('diagrams', () => {
  test('toDiagram and fromDiagram round-trip', () => {
    const rows = ['x . O . . . .', '. . . . . . .', '. . . . . . .', '. . . ^ . . .', '. . . . . . .', '. . . . . . X', 'o . . . . . .'];
    assert.deepEqual(toDiagram(fromDiagram(rows)), rows);
    assert.deepEqual(toDiagram(fromDiagram(rows.join('\n'))), rows);
  });

  test('rejects malformed diagrams', () => {
    assert.throws(() => fromDiagram(['. . .', '. .', '. . .']), RangeError);
    assert.throws(() => fromDiagram(['. . .', '. ? .', '. . .']), RangeError);
    assert.throws(() => fromDiagram(['. . .', '. constructor .', '. . .']), RangeError);
  });

  test('renderBoard labels files and ranks', () => {
    const text = renderBoard(createGame());
    assert.match(text, /^ {3}a b c d e f g$/m);
    assert.match(text, /^4 {2}\. \. \. \^ \. \. \. {2}4$/m);
  });
});
