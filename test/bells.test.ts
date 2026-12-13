import assert from 'node:assert/strict';
import { describe, test } from 'node:test';
import { IllegalMoveError, createGame, fromDiagram, legalMoves, toDiagram } from '../src/index.ts';
import { assertInvariants, place, play, sq } from './helpers.ts';

describe('hanging bells', () => {
  test('a bell is hung on level 2, jostles nothing, and then the turn goes on', () => {
    const before = fromDiagram([
      '- - . . . - -',
      '- . . . . . -',
      '. . . . . . .',
      '. x . . . . .',
      '. . . . . . .',
      '- . . . . . -',
      '- - . . . - -',
    ]);
    assert.equal(before.phase.kind, 'hang');
    const { state, events } = play(before, 'bell c4');
    assert.equal(toDiagram(state)[3], '. x f . . . .');
    assert.deepEqual(events.map((e) => e.type), ['hung']);
    assert.equal(state.phase.kind, 'place');
    assert.equal(state.turn, 'frost');
    assert.equal(state.players.frost.bells, 2);
    assertInvariants(state);
  });

  test('bells go nowhere but level 2 while it has room, and never on the top square', () => {
    const start = createGame();
    assert.throws(() => play(start, 'bell d4'), IllegalMoveError);
    assert.throws(() => play(start, 'bell b4'), IllegalMoveError);
    assert.throws(() => play(start, 'bell a4'), IllegalMoveError);
    assert.throws(() => place(start, 'c4'), IllegalMoveError); // must hang first
  });

  test('if level 2 is full, the bell goes on the next level down', () => {
    const full = fromDiagram([
      '- - . . . - -',
      '- . . . . . -',
      '. . o x o . .',
      '. . x . x . .',
      '. . o x o . .',
      '- . . . . . -',
      '- - . . . - -',
    ]);
    assert.equal(full.phase.kind, 'hang');
    assert.equal(legalMoves(full).length, 16); // every square of level 3
    assert.ok(legalMoves(full).every((m) => m.type === 'hang' && m.at !== sq(full, 'd4')));
  });

  test('a player with a bell on the tree goes straight to placing', () => {
    const state = fromDiagram(['- - . . . - -', '- . . . . . -', '. . f . . . .', '. . . . . . .', '. . . . . . .', '- . . . . . -', '- - . . . - -']);
    assert.equal(state.phase.kind, 'place');
  });
});

describe('jostling bells', () => {
  test('bells can be pushed along their level or down a level', () => {
    const tree = [
      '- - . . . - -',
      '- . . . . . -',
      '. . h . . . .',
      '. . . . . . .',
      '. . f . . . .',
      '- . . . . . -',
      '- - . . . - -',
    ];
    const sideways = place(fromDiagram(tree), 'b5').state;
    assert.equal(toDiagram(sideways)[2], '. o . h . . .'); // c5 → d5, both level 2
    const down = place(fromDiagram(tree), 'd4').state;
    assert.equal(toDiagram(down)[1], '- h . . . . -'); // c5 → b6, level 2 → 3
    assertInvariants(down);
  });

  test('a bell is never pushed up a level', () => {
    const before = fromDiagram([
      '- - . . . - -',
      '- . . . . . -',
      '. h . . . . .',
      '. . . . . . .',
      '. . f . . . .',
      '- . . . . . -',
      '- - . . . - -',
    ]);
    const { state } = place(before, 'a5'); // b5 (level 3) would go to c5 (level 2)
    assert.equal(toDiagram(state)[2], 'o h . . . . .');
  });

  test("knocking the opponent's bell off the tree captures it; they hang another next turn", () => {
    const before = fromDiagram([
      '- - . . . - -',
      '- . . . . . -',
      '. . f . . . .',
      'h . . . . . .',
      '. . . . . . .',
      '- . . . . . -',
      '- - . . . - -',
    ]);
    const { state, events } = place(before, 'b4');
    assert.equal(state.players.frost.captured, 1);
    assert.equal(state.players.holly.bells, 2);
    assert.ok(events.some((e) => e.type === 'captured'));
    assert.equal(state.turn, 'holly');
    assert.equal(state.phase.kind, 'hang');
    assertInvariants(state);
  });

  test('knocking your own bell off just returns it to your hand', () => {
    const before = fromDiagram([
      '- - . . . - -',
      '- . . . . . -',
      '. . . . . . .',
      'f . . . . . .',
      '. . . . . . .',
      '- . . . . . -',
      '- - . . . - -',
    ]);
    const { state } = place(before, 'b4');
    assert.equal(state.players.frost.bells, 3);
    assert.equal(state.players.holly.captured, 0);
    assertInvariants(state);
  });

  test('a snowball pushed towards a bell is blocked', () => {
    const before = fromDiagram([
      '- - . . . - -',
      '- . . . . . -',
      '. x h . . . .',
      '. . . . . . .',
      '. . . . f . .',
      '- . . . . . -',
      '- - . . . - -',
    ]);
    const { state } = place(before, 'a5');
    assert.equal(toDiagram(state)[2], 'o x h . . . .');
  });

  test('a snowman pushed onto a bell scoops it: both leave, and an opposing bell is captured', () => {
    const tree = (bell: string) => [
      '- - . . . - -',
      '- . . . . . -',
      `. X ${bell} . . . .`,
      '. . . . . . .',
      `. . . . ${bell === 'f' ? 'h' : 'f'} . .`,
      '- . . . . . -',
      '- - . . . - -',
    ];
    const supply = { frost: { snowball: 7, snowman: 1 } };

    // Holly's snowman lands on Frost's bell: Holly captures it, even though Frost moved.
    const onFrost = place(fromDiagram(tree('f'), { supply }), 'a5', 'snowman');
    assert.equal(toDiagram(onFrost.state)[2], 'O . . . . . .');
    assert.equal(onFrost.state.players.holly.captured, 1);
    assert.equal(onFrost.state.players.holly.supply.snowman, 1);
    assert.ok(onFrost.events.some((e) => e.type === 'scooped' && e.captured));
    assertInvariants(onFrost.state);

    // Holly's snowman lands on Holly's own bell: it goes safely back to her hand.
    const onHolly = place(fromDiagram(tree('h'), { supply }), 'a5', 'snowman');
    assert.equal(onHolly.state.players.holly.captured, 0);
    assert.equal(onHolly.state.players.holly.bells, 3);
    assertInvariants(onHolly.state);
  });
});
