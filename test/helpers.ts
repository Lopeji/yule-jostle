import assert from 'node:assert/strict';
import { PLAYERS, applyMove, isPiece, parseMove, parseSquare } from '../src/index.ts';
import type { GameState, Kind, MoveResult } from '../src/index.ts';

export function sq(state: GameState, name: string): number {
  return parseSquare(name, state.config.size);
}

export function place(state: GameState, square: string, kind: Kind = 'snowball'): MoveResult {
  return applyMove(state, { type: 'place', kind, at: sq(state, square) });
}

/** Apply a move written in notation, e.g. "c3+", "build a1-c1", "gather c3". */
export function play(state: GameState, notation: string): MoveResult {
  return applyMove(state, parseMove(notation, state.config.size));
}

/** Piece counts that must hold in every reachable position. */
export function assertInvariants(state: GameState): void {
  const { config } = state;
  for (const player of PLAYERS) {
    let snowballs = 0;
    let snowmen = 0;
    for (const cell of state.board) {
      if (!isPiece(cell) || cell.owner !== player) continue;
      if (cell.kind === 'snowball') snowballs++;
      else snowmen++;
    }
    const supply = state.supply[player];
    assert.ok(supply.snowball >= 0 && supply.snowman >= 0, `${player} supply went negative`);
    assert.equal(
      snowballs + supply.snowball + config.lineLength * state.built[player],
      config.snowballs,
      `${player} snowballs are not conserved`,
    );
    assert.equal(snowmen + supply.snowman, state.built[player], `${player} snowmen don't match snowmen built`);
  }
  for (const tree of config.trees) assert.equal(state.board[sq(state, tree)], 'tree');
  assert.equal(state.board.filter((c) => c === 'tree').length, config.trees.length);
}
