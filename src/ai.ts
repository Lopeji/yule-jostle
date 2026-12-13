import { coreFor, decodeMove, evaluatePos, fromState, legalCodes } from './core.ts';
import { legalMoves } from './engine.ts';
import { mulberry32, pick, shuffle } from './rng.ts';
import type { Rng } from './rng.ts';
import { WIN, searchPosition } from './search.ts';
import type { SearchResult } from './search.ts';
import type { EvalWeights } from './core.ts';
import type { GameState, Move, Player } from './types.ts';

/** Anything that picks a legal move for the player to move. */
export type Agent = (state: GameState) => Move;

/** The engine's verdict on a position, e.g. for an evaluation bar. */
export interface Analysis {
  /**
   * Advantage, positive for Frost: `evaluate` from Frost's side divided by 100, so a captured bell is about 0.9.
   * It averages the two deepest searches, because a search that ends on the mover's turn flatters the mover.
   */
  score: number;
  /** A forced win the search found: who wins, and in how many of that player's own turns. */
  win: { player: Player; turns: number } | null;
  /** The best move for the player to move; null when the game is over. */
  best: Move | null;
  /** The expected line of play, starting with `best`. It can stop short of the end. */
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
  /** Also stop deepening after this many milliseconds (default: no limit). */
  timeMs?: number;
  /** Breaks ties between equally good moves. */
  rng?: Rng;
  /** Evaluation weights (default DEFAULT_WEIGHTS). */
  weights?: EvalWeights;
}

/** Alpha-beta search over the heuristic in `evaluate`, `depth` turns ahead or until time runs out. */
export function searchAgent({ depth, timeMs, rng = mulberry32(0), weights }: SearchOptions): Agent {
  if (!Number.isInteger(depth) || depth < 1) throw new RangeError('Search depth must be a whole number ≥ 1');
  return (state) => {
    const core = coreFor(state.config);
    const pos = fromState(core, state);
    const moves = shuffle(legalCodes(core, pos), rng);
    if (moves.length <= 1) return decodeMove(core, pick(moves, rng));
    const result = searchPosition(core, pos, { maxDepth: depth, timeMs, rootOrder: moves, weights });
    return decodeMove(core, result.line[0] ?? moves[0]);
  };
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

/**
 * Search a position by iterative deepening, one more turn at a time, and
 * report the best line from the deepest search that finished. Scores are from
 * Frost's side whoever is to move. The search stops early on finding a forced
 * win, since a deeper search can't find a quicker one.
 */
export function analyse(state: GameState, options: AnalyseOptions = {}): Analysis {
  const { maxDepth = 8, timeMs, now, onDepth } = options;
  if (state.phase.kind === 'over') {
    const { winner } = state.phase;
    return {
      score: winner === null ? 0 : winner === 'frost' ? WIN_SCORE : -WIN_SCORE,
      win: winner === null ? null : { player: winner, turns: 0 },
      best: null,
      line: [],
      depth: 0,
      nodes: 0,
    };
  }
  const core = coreFor(state.config);
  const byDepth: SearchResult[] = [];
  const report = (result: SearchResult): Analysis => {
    const win = winOf(state, result);
    const previous = byDepth[result.depth - 2];
    const score = previous && Math.abs(previous.score) < WIN / 2 ? (result.score + previous.score) / 2 : result.score;
    return {
      score: win ? (win.player === 'frost' ? WIN_SCORE : -WIN_SCORE) : score / 100,
      win,
      best: result.line.length > 0 ? decodeMove(core, result.line[0]) : null,
      line: result.line.map((m) => decodeMove(core, m)),
      depth: result.depth,
      nodes: result.nodes,
    };
  };
  const final = searchPosition(core, fromState(core, state), {
    maxDepth,
    timeMs,
    now,
    onDepth: (result) => {
      byDepth[result.depth - 1] = result;
      onDepth?.(report(result));
    },
  });
  return report(final);
}

/** If the score is a forced win: who wins and in how many of their own turns (counting the current one). */
function winOf(state: GameState, result: SearchResult): Analysis['win'] {
  if (Math.abs(result.score) < WIN / 2) return null;
  const player: Player = result.score > 0 ? 'frost' : 'holly';
  // `turnsToWin` counts the winning move itself as one; the rest are turns that end on the way.
  const turnsEnding = result.turnsToWin - 1;
  const turns = player === state.turn ? Math.floor(turnsEnding / 2) + 1 : Math.ceil(turnsEnding / 2);
  return { player, turns };
}

/** Heuristic score of a position from `me`'s point of view. Higher is better. */
export function evaluate(state: GameState, me: Player): number {
  const core = coreFor(state.config);
  return evaluatePos(core, fromState(core, state), me === 'frost' ? 0 : 1);
}

/** `random`, `greedy`, `minimax[:depth]` (default depth 2), or `timed[:ms]` (deepen until the time is up, default 1000 ms). */
export function agentFromSpec(spec: string, rng: Rng, weights?: EvalWeights): Agent {
  const [name, arg] = spec.trim().toLowerCase().split(':');
  switch (name) {
    case 'random':
      return randomAgent(rng);
    case 'greedy':
      return searchAgent({ depth: 1, rng, weights });
    case 'minimax':
      return searchAgent({ depth: arg === undefined ? 2 : Number(arg), rng, weights });
    case 'timed': {
      const timeMs = arg === undefined ? 1000 : Number(arg);
      if (!(timeMs > 0)) throw new RangeError(`"${spec}": the time must be a number of milliseconds`);
      return searchAgent({ depth: 30, timeMs, rng, weights });
    }
    default:
      throw new RangeError(`Unknown player "${spec}". Use random, greedy, minimax[:depth] or timed[:ms].`);
  }
}
