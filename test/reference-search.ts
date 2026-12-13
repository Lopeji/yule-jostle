/**
 * Plain minimax over the reference engine, with nothing clever in it, so the
 * fast search in src/search.ts can be checked against it.
 */
import { applyMove, evaluate, legalMoves } from '../src/index.ts';
import type { GameState } from '../src/index.ts';

const WIN = 1_000_000;

/** Minimax score from Frost's side, `depth` turns deep (hanging and choosing don't use up depth). */
export function referenceScore(state: GameState, depth: number): number {
  const { phase } = state;
  if (phase.kind === 'over') return phase.winner === null ? 0 : phase.winner === 'frost' ? WIN + depth : -WIN - depth;
  if (depth <= 0) return evaluate(state, 'frost');
  const scores = legalMoves(state).map((move) => {
    const next = applyMove(state, move).state;
    const sameTurn = next.turn === state.turn && next.phase.kind !== 'over';
    return referenceScore(next, sameTurn ? depth : depth - 1);
  });
  if (scores.length === 0) return evaluate(state, 'frost');
  return state.turn === 'frost' ? Math.max(...scores) : Math.min(...scores);
}
