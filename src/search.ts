/**
 * Alpha-beta search over core.ts positions, scored from Frost's side.
 *
 * Depth counts whole turns: hanging a bell or choosing a row continues the
 * same turn and doesn't use up depth. On top of plain minimax it has
 * iterative deepening, a transposition table, and move ordering (the table's
 * move, killer moves, then a quick evaluation of each child), which change
 * how fast it finds the answer but not the answer itself at a given depth.
 */
import { CHOOSE, DEFAULT_WEIGHTS, OVER, evaluatePos, legalCodes, play } from './core.ts';
import type { Core, EvalWeights, Pos } from './core.ts';
import { mulberry32 } from './rng.ts';

/** Scores at or beyond this size mean someone wins by force. */
export const WIN = 1_000_000;
const TIMEOUT = Symbol('timeout');

export interface SearchSettings {
  /** Deepest search, in turns. */
  maxDepth: number;
  /**
   * Stop deepening once this many milliseconds have passed. Depth 1 always finishes, and no new depth
   * starts after half the time has gone, since each depth takes several times longer than the last.
   */
  timeMs?: number;
  now?: () => number;
  /** Use the transposition table (default true). Off, the search is plain minimax with ordering. */
  table?: boolean;
  /** Root moves in this order are tried first; ties go to the earlier move. */
  rootOrder?: readonly number[];
  /** Called after each completed depth. */
  onDepth?: (result: SearchResult) => void;
  /** Evaluation weights (default DEFAULT_WEIGHTS). */
  weights?: EvalWeights;
}

export interface SearchResult {
  /** Minimax score from Frost's side. ±(WIN + …) is a forced win. */
  score: number;
  /** Expected line of move codes, starting with the best move. May stop early where the table answered. */
  line: number[];
  /** Turns searched in the deepest completed iteration. */
  depth: number;
  nodes: number;
  /** For a forced win: how many turns end before it, counting the winning move as one. */
  turnsToWin: number;
}

// ---------------------------------------------------------------------------
// Hashing

interface Keys {
  pieces: Int32Array[]; // [0] high words, [1] low words; index cell * 7 + piece
  counters: Int32Array[]; // index counter * 64 + value
  turn: Int32Array;
  phase: Int32Array[]; // index phase
}

const keyCache = new Map<Core, Keys>();

function keysFor(core: Core): Keys {
  let keys = keyCache.get(core);
  if (keys) return keys;
  const rng = mulberry32(0x5eed);
  const words = (count: number) => Int32Array.from({ length: count }, () => (rng() * 2 ** 32) | 0);
  keys = {
    pieces: [words(core.n * 7), words(core.n * 7)],
    counters: [words(8 * 64), words(8 * 64)],
    turn: words(2),
    phase: [words(4), words(4)],
  };
  keyCache.set(core, keys);
  return keys;
}

/** Fills `out` with the position's two 32-bit hash words. */
function hash(core: Core, pos: Pos, keys: Keys, out: Int32Array): void {
  const { n } = core;
  const { cells } = pos;
  let hi = 0;
  let lo = 0;
  for (let s = 0; s < n; s++) {
    const c = cells[s];
    if (c !== 0) {
      hi ^= keys.pieces[0][s * 7 + c];
      lo ^= keys.pieces[1][s * 7 + c];
    }
  }
  for (let k = 0; k < 8; k++) {
    const v = cells[n + k] & 63;
    hi ^= keys.counters[0][k * 64 + v];
    lo ^= keys.counters[1][k * 64 + v];
  }
  if (pos.turn === 1) {
    hi ^= keys.turn[0];
    lo ^= keys.turn[1];
  }
  hi ^= keys.phase[0][pos.phase];
  lo ^= keys.phase[1][pos.phase];
  out[0] = hi;
  out[1] = lo;
}

// ---------------------------------------------------------------------------
// Transposition table. Entries from earlier searches are ignored, so every
// search starts from scratch and stays reproducible.

const TABLE_BITS = 18;
const TABLE_SIZE = 1 << TABLE_BITS;
const EXACT = 0;
const LOWER = 1;
const UPPER = 2;

interface Table {
  hi: Int32Array;
  lo: Int32Array;
  generation: Int32Array;
  depth: Int8Array;
  flag: Int8Array;
  score: Float64Array;
  move: Int16Array;
  current: number;
}

let sharedTable: Table | null = null;

function freshTable(): Table {
  if (!sharedTable) {
    sharedTable = {
      hi: new Int32Array(TABLE_SIZE),
      lo: new Int32Array(TABLE_SIZE),
      generation: new Int32Array(TABLE_SIZE),
      depth: new Int8Array(TABLE_SIZE),
      flag: new Int8Array(TABLE_SIZE),
      score: new Float64Array(TABLE_SIZE),
      move: new Int16Array(TABLE_SIZE),
      current: 0,
    };
  }
  sharedTable.current++;
  return sharedTable;
}

/** Forced-win scores depend on the depth left; store them relative to the node so they can be reused. */
function toTable(score: number, depth: number): number {
  return score > WIN / 2 ? score - depth : score < -WIN / 2 ? score + depth : score;
}

function fromTable(score: number, depth: number): number {
  return score > WIN / 2 ? score + depth : score < -WIN / 2 ? score - depth : score;
}

// ---------------------------------------------------------------------------

interface Context {
  core: Core;
  nodes: number;
  deadline: number;
  now: () => number;
  table: Table | null;
  keys: Keys;
  key: Int32Array;
  killers: Int32Array; // two per ply
  pv: number[][];
  weights: EvalWeights;
}

const MAX_PLY = 128;

export function searchPosition(core: Core, root: Pos, settings: SearchSettings): SearchResult {
  const { maxDepth, timeMs = Infinity, now = () => performance.now(), onDepth } = settings;
  if (!Number.isInteger(maxDepth) || maxDepth < 1) throw new RangeError('maxDepth must be a whole number ≥ 1');
  const start = now();
  const context: Context = {
    core,
    nodes: 0,
    deadline: Infinity,
    now,
    table: settings.table === false ? null : freshTable(),
    keys: keysFor(core),
    key: new Int32Array(2),
    killers: new Int32Array(MAX_PLY * 2).fill(-1),
    pv: Array.from({ length: MAX_PLY + 1 }, () => []),
    weights: settings.weights ?? DEFAULT_WEIGHTS,
  };

  const order = settings.rootOrder ? [...settings.rootOrder] : legalCodes(core, root);
  const result = (score: number, line: number[], depth: number): SearchResult => ({
    score,
    line,
    depth,
    nodes: context.nodes,
    turnsToWin: Math.abs(score) > WIN / 2 ? depth - (Math.abs(score) - WIN) : 0,
  });

  let best = rootSearch(context, root, 1, order);
  let report = result(best.score, best.line, 1);
  onDepth?.(report);
  context.deadline = start + timeMs;
  for (let depth = 2; depth <= maxDepth && Math.abs(best.score) < WIN / 2 && root.phase !== OVER; depth++) {
    // Try the previous best move first.
    if (now() - start > timeMs / 2) break;
    const first = best.line[0];
    const ordered = first === undefined ? order : [first, ...order.filter((m) => m !== first)];
    try {
      best = rootSearch(context, root, depth, ordered);
    } catch (error) {
      if (error === TIMEOUT) break;
      throw error;
    }
    report = result(best.score, best.line, depth);
    onDepth?.(report);
  }
  return report;
}

function rootSearch(context: Context, root: Pos, depth: number, order: readonly number[]): { score: number; line: number[] } {
  const { core } = context;
  context.nodes++;
  if (root.phase === OVER) return { score: terminal(root, depth), line: [] };
  const maximising = root.turn === 0;
  let alpha = -Infinity;
  let beta = Infinity;
  let bestScore = maximising ? -Infinity : Infinity;
  let line: number[] = [];
  for (const m of order) {
    const child = play(core, root, m);
    const score = search(context, child, depthAfter(root, child, depth), alpha, beta, 1);
    if (maximising ? score > bestScore : score < bestScore) {
      bestScore = score;
      line = [m, ...context.pv[1]];
    }
    if (maximising) alpha = Math.max(alpha, score);
    else beta = Math.min(beta, score);
  }
  return { score: bestScore, line };
}

/** Hanging a bell or choosing a row continues the same turn, so it doesn't use up depth. */
function depthAfter(before: Pos, after: Pos, depth: number): number {
  return after.turn === before.turn && after.phase !== OVER ? depth : depth - 1;
}

function terminal(pos: Pos, depth: number): number {
  // Prefer quick wins and slow losses.
  return pos.winner < 0 ? 0 : pos.winner === 0 ? WIN + depth : -WIN - depth;
}

function search(context: Context, pos: Pos, depth: number, alpha: number, beta: number, ply: number): number {
  context.nodes++;
  if ((context.nodes & 1023) === 0 && context.now() > context.deadline) throw TIMEOUT;
  const { core, table } = context;
  context.pv[ply] = [];
  if (pos.phase === OVER) return terminal(pos, depth);
  if (depth <= 0 || ply >= MAX_PLY) return evaluatePos(core, pos, 0, context.weights);

  // Transposition table.
  let slot = -1;
  let hi = 0;
  let lo = 0;
  let tableMove = -1;
  const alpha0 = alpha;
  const beta0 = beta;
  if (table) {
    hash(core, pos, context.keys, context.key);
    hi = context.key[0];
    lo = context.key[1];
    slot = lo & (TABLE_SIZE - 1);
    if (table.generation[slot] === table.current && table.hi[slot] === hi && table.lo[slot] === lo) {
      tableMove = table.move[slot];
      if (table.depth[slot] >= depth) {
        const score = fromTable(table.score[slot], depth);
        const flag = table.flag[slot];
        if (flag === EXACT) return score;
        if (flag === LOWER) alpha = Math.max(alpha, score);
        else beta = Math.min(beta, score);
        if (alpha >= beta) return score;
      }
    }
  }

  const maximising = pos.turn === 0;
  const moves = legalCodes(core, pos);
  if (moves.length === 0) return evaluatePos(core, pos, 0, context.weights);
  const children = moves.map((m) => play(core, pos, m));

  // Move ordering: the table's move, then killers, then the most promising-looking children.
  const keys = new Float64Array(moves.length);
  const k1 = context.killers[ply * 2];
  const k2 = context.killers[ply * 2 + 1];
  const sign = maximising ? 1 : -1;
  const guess = depth >= 2 || pos.phase === CHOOSE;
  for (let i = 0; i < moves.length; i++) {
    const m = moves[i];
    let key = guess ? sign * evaluatePos(core, children[i], 0, context.weights) : 0;
    if (m === tableMove) key += 1e12;
    else if (m === k1) key += 1e11;
    else if (m === k2) key += 1e10;
    keys[i] = key;
  }
  const order = Array.from(moves.keys()).sort((a, b) => keys[b] - keys[a]);

  let bestScore = maximising ? -Infinity : Infinity;
  let bestMove = -1;
  for (const i of order) {
    const child = children[i];
    const score = search(context, child, depthAfter(pos, child, depth), alpha, beta, ply + 1);
    if (maximising ? score > bestScore : score < bestScore) {
      bestScore = score;
      bestMove = moves[i];
      context.pv[ply] = [moves[i], ...context.pv[ply + 1]];
    }
    if (maximising) alpha = Math.max(alpha, score);
    else beta = Math.min(beta, score);
    if (beta <= alpha) {
      if (moves[i] !== k1) {
        context.killers[ply * 2 + 1] = k1;
        context.killers[ply * 2] = moves[i];
      }
      break;
    }
  }

  if (table && slot >= 0) {
    table.generation[slot] = table.current;
    table.hi[slot] = hi;
    table.lo[slot] = lo;
    table.depth[slot] = depth;
    table.flag[slot] = bestScore <= alpha0 ? UPPER : bestScore >= beta0 ? LOWER : EXACT;
    table.score[slot] = toTable(bestScore, depth);
    table.move[slot] = bestMove;
  }
  return bestScore;
}
