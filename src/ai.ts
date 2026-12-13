import { colOf, lineWindows, rowOf } from './board.ts';
import { applyMove, legalMoves, opponent } from './engine.ts';
import { mulberry32, pick, shuffle } from './rng.ts';
import type { Rng } from './rng.ts';
import type { GameState, Move, Player } from './types.ts';

/** Anything that picks a legal move for the player to move. */
export type Agent = (state: GameState) => Move;

const WIN = 1_000_000;

export function randomAgent(rng: Rng): Agent {
  return (state) => pick(legalMoves(state), rng);
}

export interface SearchOptions {
  /** Turns to look ahead (1 = greedy). Build and gather choices don't use up depth. */
  depth: number;
  /** Breaks ties between equally good moves. */
  rng?: Rng;
}

/** Minimax with alpha-beta pruning over the heuristic in `evaluate`. */
export function searchAgent({ depth, rng = mulberry32(0) }: SearchOptions): Agent {
  if (!Number.isInteger(depth) || depth < 1) throw new RangeError('Search depth must be a whole number ≥ 1');
  return (state) => {
    const me = state.turn;
    const moves = shuffle(legalMoves(state), rng);
    if (moves.length <= 1) return pick(moves, rng);
    let best = moves[0];
    let bestScore = -Infinity;
    for (const move of moves) {
      const next = applyMove(state, move).state;
      const score = search(next, depthAfter(state, next, depth), bestScore, Infinity, me);
      if (score > bestScore) {
        bestScore = score;
        best = move;
      }
    }
    return best;
  };
}

/** A build or gather choice continues the same turn, so it doesn't count against the depth. */
function depthAfter(before: GameState, after: GameState, depth: number): number {
  const sameTurn = after.turn === before.turn && (after.phase.kind === 'build' || after.phase.kind === 'gather');
  return sameTurn ? depth : depth - 1;
}

function search(state: GameState, depth: number, alpha: number, beta: number, me: Player): number {
  const { phase } = state;
  if (phase.kind === 'over') {
    if (phase.winner === null) return 0;
    // Prefer quick wins and slow losses.
    return phase.winner === me ? WIN + depth : -WIN - depth;
  }
  if (depth <= 0) return evaluate(state, me);

  const maximising = state.turn === me;
  let best = maximising ? -Infinity : Infinity;
  for (const move of legalMoves(state)) {
    const next = applyMove(state, move).state;
    const score = search(next, depthAfter(state, next, depth), alpha, beta, me);
    if (maximising) {
      best = Math.max(best, score);
      alpha = Math.max(alpha, score);
    } else {
      best = Math.min(best, score);
      beta = Math.min(beta, score);
    }
    if (beta <= alpha) break;
  }
  return best;
}

/** Heuristic score of a position from `me`'s point of view. Higher is better. */
export function evaluate(state: GameState, me: Player): number {
  const { phase } = state;
  if (phase.kind === 'over') return phase.winner === null ? 0 : phase.winner === me ? WIN : -WIN;

  const { board, config } = state;
  const { size, lineLength } = config;
  const opp = opponent(me);
  let score = 80 * (state.built[me] - state.built[opp]);

  for (const run of lineWindows(size, lineLength)) {
    let myBalls = 0;
    let myMen = 0;
    let oppBalls = 0;
    let oppMen = 0;
    let blocked = false;
    for (const i of run) {
      const cell = board[i];
      if (cell === null) continue;
      if (cell === 'tree') {
        blocked = true;
        break;
      }
      if (cell.owner === me) {
        if (cell.kind === 'snowball') myBalls++;
        else myMen++;
      } else if (cell.kind === 'snowball') oppBalls++;
      else oppMen++;
    }
    if (blocked) continue;
    if (oppBalls + oppMen === 0) score += rowValue(myBalls, myMen, lineLength);
    if (myBalls + myMen === 0) score -= rowValue(oppBalls, oppMen, lineLength);
  }

  // Pieces near the middle are harder to push off the board.
  const mid = (size - 1) / 2;
  board.forEach((cell, i) => {
    if (cell === null || cell === 'tree') return;
    const distance = Math.max(Math.abs(rowOf(i, size) - mid), Math.abs(colOf(i, size) - mid));
    const value = (cell.kind === 'snowman' ? 4 : 1) + (mid - distance) * 0.5;
    score += cell.owner === me ? value : -value;
  });
  return score;
}

function rowValue(balls: number, men: number, length: number): number {
  if (men === length) return 500; // a parade waiting for its owner's turn to end
  if (balls === length) return 40; // a build waiting for its owner's turn to end
  if (men === length - 1 && balls === 0) return 45; // one snowman short of a parade
  if (balls === length - 1 && men === 0) return 12; // one snowball short of a build
  return balls + 2 * men;
}

/** `random`, `greedy` or `minimax[:depth]` (default depth 2). */
export function agentFromSpec(spec: string, rng: Rng): Agent {
  const [name, arg] = spec.trim().toLowerCase().split(':');
  switch (name) {
    case 'random':
      return randomAgent(rng);
    case 'greedy':
      return searchAgent({ depth: 1, rng });
    case 'minimax':
      return searchAgent({ depth: arg === undefined ? 2 : Number(arg), rng });
    default:
      throw new RangeError(`Unknown player "${spec}". Use random, greedy or minimax[:depth].`);
  }
}
