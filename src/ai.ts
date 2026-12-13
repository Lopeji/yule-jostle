import { geometryFor, lineWindows } from './board.ts';
import { applyMove, legalMoves, opponent } from './engine.ts';
import { mulberry32, pick, shuffle } from './rng.ts';
import type { Rng } from './rng.ts';
import type { GameState, Move, Player } from './types.ts';

/** Anything that picks a legal move for the player to move. */
export type Agent = (state: GameState) => Move;

const WIN = 1_000_000;

/** The engine's verdict on a position, e.g. for an evaluation bar. */
export interface Analysis {
  /**
   * Advantage, positive for Frost: `evaluate` from Frost's side divided by 100, so a captured bell is about 1.5.
   * It averages the two deepest searches, because a search that ends on the mover's turn flatters the mover.
   */
  score: number;
  /** A forced win the search found: who wins, and in how many of that player's own turns. */
  win: { player: Player; turns: number } | null;
  /** The best move for the player to move; null when the game is over. */
  best: Move | null;
  /** The expected line of play, starting with `best`. */
  line: Move[];
  /** Turns searched ahead in the deepest completed search. */
  depth: number;
  /** Positions visited, across all depths. */
  nodes: number;
}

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

/** Hanging a bell or choosing a row continues the same turn, so it doesn't count against the depth. */
function depthAfter(before: GameState, after: GameState, depth: number): number {
  const sameTurn = after.turn === before.turn && after.phase.kind !== 'over';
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

export interface AnalyseOptions {
  /** Deepest search, in turns. Default 8. */
  maxDepth?: number;
  /** Stop searching deeper once this many milliseconds have passed; the last completed depth is reported. No limit by default. */
  timeMs?: number;
  /** Clock in milliseconds; defaults to `performance.now`. */
  now?: () => number;
  /** Called with the analysis so far after each completed depth. */
  onDepth?: (analysis: Analysis) => void;
}

/** When a forced win is found, `Analysis.score` is this, with the winner's sign. */
export const WIN_SCORE = 100;

const TIMEOUT = Symbol('timeout');

interface SearchContext {
  nodes: number;
  deadline: number;
  now: () => number;
}

interface Line {
  score: number;
  line: Move[];
}

/**
 * Search a position by iterative deepening, one more turn at a time, and
 * report the best line from the deepest search that finished. Scores are from
 * Frost's side whoever is to move. The search stops early on finding a forced
 * win, since a deeper search can't find a quicker one.
 */
export function analyse(state: GameState, options: AnalyseOptions = {}): Analysis {
  const { maxDepth = 8, timeMs = Infinity, now = () => performance.now(), onDepth } = options;
  if (!Number.isInteger(maxDepth) || maxDepth < 1) throw new RangeError('maxDepth must be a whole number ≥ 1');
  const start = now();
  const context: SearchContext = { nodes: 0, deadline: Infinity, now };

  let previous: Line | null = null;
  let best: Line = principalLine(state, 1, -Infinity, Infinity, context, []);
  let depth = 1;
  const report = (): Analysis => {
    const win = winOf(state, best);
    const score = previous && Math.abs(previous.score) < WIN / 2 ? (best.score + previous.score) / 2 : best.score;
    return {
      score: win ? (win.player === 'frost' ? WIN_SCORE : -WIN_SCORE) : score / 100,
      win,
      best: best.line[0] ?? null,
      line: best.line,
      depth,
      nodes: context.nodes,
    };
  };
  onDepth?.(report());
  // Depth 1 always finishes; the clock only cuts deeper searches short.
  context.deadline = start + timeMs;
  while (depth < maxDepth && Math.abs(best.score) < WIN / 2 && state.phase.kind !== 'over') {
    try {
      const deeper = principalLine(state, depth + 1, -Infinity, Infinity, context, best.line);
      previous = best;
      best = deeper;
      depth++;
    } catch (error) {
      if (error === TIMEOUT) break;
      throw error;
    }
    onDepth?.(report());
  }
  return report();
}

/** Minimax with alpha-beta from Frost's side, returning the line it expects. `hint` is tried first. */
function principalLine(state: GameState, depth: number, alpha: number, beta: number, context: SearchContext, hint: readonly Move[]): Line {
  context.nodes++;
  if ((context.nodes & 255) === 0 && context.now() > context.deadline) throw TIMEOUT;
  const { phase } = state;
  if (phase.kind === 'over') {
    if (phase.winner === null) return { score: 0, line: [] };
    // Prefer quick wins and slow losses.
    return { score: phase.winner === 'frost' ? WIN + depth : -WIN - depth, line: [] };
  }
  if (depth <= 0) return { score: evaluate(state, 'frost'), line: [] };

  const moves = legalMoves(state);
  if (moves.length === 0) return { score: evaluate(state, 'frost'), line: [] };
  const maximising = state.turn === 'frost';

  // Try the expected line first, then the most promising-looking moves, so alpha-beta cuts more.
  let children = moves.map((move) => ({ move, next: applyMove(state, move).state, guess: 0 }));
  if (depth >= 2) {
    for (const child of children) child.guess = evaluate(child.next, 'frost');
    children.sort((a, b) => (maximising ? b.guess - a.guess : a.guess - b.guess));
  }
  const first = hint.length > 0 ? children.findIndex((c) => sameMove(c.move, hint[0])) : -1;
  if (first > 0) children = [children[first], ...children.slice(0, first), ...children.slice(first + 1)];

  let best: Line = { score: maximising ? -Infinity : Infinity, line: [] };
  for (const [i, { move, next }] of children.entries()) {
    const child = principalLine(next, depthAfter(state, next, depth), alpha, beta, context, i === 0 && first >= 0 ? hint.slice(1) : []);
    if (maximising ? child.score > best.score : child.score < best.score) {
      best = { score: child.score, line: [move, ...child.line] };
    }
    if (maximising) alpha = Math.max(alpha, child.score);
    else beta = Math.min(beta, child.score);
    if (beta <= alpha) break;
  }
  return best;
}

/** If the line ends in a forced win, who wins and in how many of their own turns (counting the current one). */
function winOf(state: GameState, best: Line): Analysis['win'] {
  if (state.phase.kind === 'over') return state.phase.winner ? { player: state.phase.winner, turns: 0 } : null;
  if (Math.abs(best.score) < WIN / 2) return null;
  const player: Player = best.score > 0 ? 'frost' : 'holly';
  let turns = 0;
  let current = state;
  let previous: Player | null = null;
  for (const move of best.line) {
    if (current.turn === player && previous !== player) turns++;
    previous = current.turn;
    current = applyMove(current, move).state;
  }
  return { player, turns };
}

function sameMove(a: Move, b: Move): boolean {
  switch (a.type) {
    case 'hang':
    case 'gather':
      return b.type === a.type && b.at === a.at;
    case 'place':
      return b.type === 'place' && b.at === a.at && b.kind === a.kind;
    case 'build':
      return b.type === 'build' && b.line.length === a.line.length && b.line.every((sq, i) => sq === a.line[i]);
  }
}

/** Heuristic score of a position from `me`'s point of view. Higher is better. */
export function evaluate(state: GameState, me: Player): number {
  const { phase } = state;
  if (phase.kind === 'over') return phase.winner === null ? 0 : phase.winner === me ? WIN : -WIN;

  const { board, config } = state;
  const { lineLength, bellLevel } = config;
  const geometry = geometryFor(config);
  const opp = opponent(me);
  const mine = state.players[me];
  const theirs = state.players[opp];
  let score = 0;
  if (config.bells > 0) score += 150 * (mine.captured - theirs.captured);
  score += 40 * (mine.supply.snowman - theirs.supply.snowman);

  for (const run of lineWindows(geometry, lineLength)) {
    let myBalls = 0;
    let myMen = 0;
    let oppBalls = 0;
    let oppMen = 0;
    let blocked = false;
    for (const i of run) {
      const cell = board[i];
      if (cell === null) continue;
      if (cell.kind === 'bell') {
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

  // Pieces higher up the tree are harder to knock off. Bells that have slipped
  // below their level are closer to being captured.
  board.forEach((cell, i) => {
    if (cell === null) return;
    const height = geometry.maxLevel - geometry.levels[i];
    let value: number;
    if (cell.kind === 'bell') value = -10 * (geometry.levels[i] - bellLevel);
    else value = (cell.kind === 'snowman' ? 40 : 1) + height * 0.5;
    score += cell.owner === me ? value : -value;
  });
  return score;
}

function rowValue(balls: number, men: number, length: number): number {
  if (men === length) return 500; // a parade waiting for its owner's turn to end
  if (balls + men === length) return 40 * balls; // a build waiting for its owner's turn to end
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
