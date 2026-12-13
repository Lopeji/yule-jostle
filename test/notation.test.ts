import assert from 'node:assert/strict';
import { describe, test } from 'node:test';
import { createGame, formatMove, fromDiagram, parseMove, renderBoard, toDiagram } from '../src/index.ts';

describe('notation', () => {
  const size = 7;

  test('moves round-trip through text', () => {
    for (const text of ['c3', 'c3+', 'g4', 'bell c4', 'build a3-c3', 'build c1-e3', 'build e1-c3', 'gather d6']) {
      assert.equal(formatMove(parseMove(text, size), size), text);
    }
  });

  test('build rows can be written from either end, and "hang" means "bell"', () => {
    assert.deepEqual(parseMove('build c3-a3', size), parseMove('build a3-c3', size));
    assert.deepEqual(parseMove('BUILD  a3 - c3', size), parseMove('build a3-c3', size));
    assert.deepEqual(parseMove('hang c4', size), parseMove('bell c4', size));
  });

  test('parses squares as files a-g left to right and ranks 1-7 bottom to top', () => {
    assert.deepEqual(parseMove('d1+', size), { type: 'place', kind: 'snowman', at: 3 });
    assert.deepEqual(parseMove('a3', size), { type: 'place', kind: 'snowball', at: 14 });
  });

  test('rejects nonsense', () => {
    for (const text of ['', 'c', 'zz9', 'build a1-b3', 'build a1-a1', 'gather', 'bell']) {
      assert.throws(() => parseMove(text, size), (err) => err instanceof SyntaxError || err instanceof RangeError);
    }
    assert.throws(() => parseMove('h1', size), RangeError);
  });
});

describe('diagrams', () => {
  const rows = [
    '- - x . O - -',
    '- . . . . . -',
    '. . h . . . .',
    '. . . . . . .',
    '. . . . f . .',
    '- . . . . X -',
    '- - o . . - -',
  ];

  test('toDiagram and fromDiagram round-trip', () => {
    assert.deepEqual(toDiagram(fromDiagram(rows)), rows);
    assert.deepEqual(toDiagram(fromDiagram(rows.join('\n'))), rows);
  });

  test('empty squares may be written as their level', () => {
    const withLevels = ['- - 4 4 4 - -', '- 3 3 3 3 3 -', '4 3 2 2 2 3 4', '4 3 2 1 2 3 4', '4 3 2 2 2 3 4', '- 3 3 3 3 3 -', '- - 4 4 4 - -'];
    assert.deepEqual(toDiagram(fromDiagram(withLevels)), toDiagram(createGame()));
  });

  test('rejects malformed diagrams', () => {
    const bad = (row: number, text: string) => rows.map((r, i) => (i === row ? text : r));
    assert.throws(() => fromDiagram(rows.slice(1)), RangeError);
    assert.throws(() => fromDiagram(bad(0, '- - x . O -')), RangeError);
    assert.throws(() => fromDiagram(bad(0, '. - x . O - -')), RangeError); // a1-style corner is off the tree
    assert.throws(() => fromDiagram(bad(3, '. . . - . . .')), RangeError);
    assert.throws(() => fromDiagram(bad(3, '. . . ? . . .')), RangeError);
    assert.throws(() => fromDiagram(bad(3, '. . . constructor . . .')), RangeError);
    assert.throws(() => fromDiagram(bad(3, '. f . . . . .')), RangeError); // two Frost bells
  });

  test('renderBoard leaves squares off the tree blank', () => {
    const text = renderBoard(createGame());
    assert.match(text, /^ {3}a b c d e f g$/m);
    assert.match(text, /^1 {6}\. \. \. {6}1$/m);
    assert.match(text, /^4 {2}\. \. \. \. \. \. \. {2}4$/m);
  });
});
