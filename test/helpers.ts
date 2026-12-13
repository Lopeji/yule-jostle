import assert from 'node:assert/strict';
import { PLAYERS, applyMove, bellOf, geometryFor, isPiece, opponent, parseMove, parseSquare } from '../src/index.ts';
import type { GameState, MoveResult, Placeable } from '../src/index.ts';

export function sq(state: GameState, name: string): number {
  return parseSquare(name, geometryFor(state.config).size);
}

export function place(state: GameState, square: string, kind: Placeable = 'snowball'): MoveResult {
  return applyMove(state, { type: 'place', kind, at: sq(state, square) });
}

/** Apply a move written in notation, e.g. "c3+", "bell c4", "build a1-c1", "gather c3". */
export function play(state: GameState, notation: string): MoveResult {
  return applyMove(state, parseMove(notation, geometryFor(state.config).size));
}

/** Facts that must hold in every reachable position. */
export function assertInvariants(state: GameState): void {
  const { config, board } = state;
  const { levels } = geometryFor(config);
  board.forEach((cell, i) => {
    if (isPiece(cell)) assert.ok(levels[i] > 0, 'a piece is off the tree');
  });
  for (const player of PLAYERS) {
    let pieces = 0;
    let bells = 0;
    board.forEach((cell, i) => {
      if (!isPiece(cell) || cell.owner !== player) return;
      if (cell.kind !== 'bell') pieces++;
      else {
        bells++;
        assert.ok(levels[i] >= config.bellLevel, 'a bell climbed above its level');
      }
    });
    const { supply } = state.players[player];
    assert.ok(supply.snowball >= 0 && supply.snowman >= 0, `${player}'s supply went negative`);
    assert.equal(pieces + supply.snowball + supply.snowman, config.pieces, `${player} doesn't have ${config.pieces} pieces in play`);
    assert.ok(bells <= 1, `${player} has two bells on the tree`);
    assert.equal(
      bells + state.players[player].bells + state.players[opponent(player)].captured,
      config.bells,
      `${player}'s bells don't add up`,
    );
  }
  if (state.phase.kind === 'place' && state.players[state.turn].bells > 0) {
    assert.ok(bellOf(board, state.turn) >= 0, `${state.turn} is placing without a bell on the tree`);
  }
}
