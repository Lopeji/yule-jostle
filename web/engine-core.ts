/**
 * What the engine worker does, without any worker or DOM globals: the worker
 * (web/engine-worker.ts) and the main-thread fallback in web/engine-client.ts
 * both call `handleRequest`, and tests call it directly.
 */
import { analyse, legalMoves, mulberry32, pick, searchAgent } from '../src/index.ts';
import type { Analysis, GameState, Move, Rng } from '../src/index.ts';
import { networkMove, networkView } from '../src/net.ts';
import type { Network } from '../src/net.ts';
import type { Coaching, Level } from './contracts.ts';

/** Main thread → worker. */
export type EngineRequest =
  | { readonly type: 'analyse'; readonly id: number; readonly state: GameState; readonly timeMs: number }
  | { readonly type: 'coach'; readonly id: number; readonly state: GameState; readonly timeMs: number }
  /** `seed` seeds the random tie-breaks (and easy's blunders), so each request is reproducible. */
  | { readonly type: 'bestMove'; readonly id: number; readonly state: GameState; readonly level: Level; readonly seed: number };

/** Worker → main thread: the answer to request `id`. */
export type EngineResponse =
  | { readonly type: 'analysis'; readonly id: number; readonly analysis: Analysis }
  | { readonly type: 'coaching'; readonly id: number; readonly coaching: Coaching }
  | { readonly type: 'move'; readonly id: number; readonly move: Move }
  | { readonly type: 'error'; readonly id: number; readonly message: string };

/** Everything the worker posts: `ready` once its script has loaded, then one response per request. */
export type WorkerMessage = { readonly type: 'ready' } | EngineResponse;

/** Default thinking time for the eval bar. */
export const ANALYSIS_TIME_MS = 2000;
/** The eval bar searches at most this many turns ahead. */
export const ANALYSIS_MAX_DEPTH = 12;
/** How often the easy computer plays a random move instead of its best one-turn move. */
export const EASY_RANDOM_CHANCE = 0.25;
/** How long the hard computer may think. It searches deeper until half of this has passed. */
export const HARD_TIME_MS = 2500;
const HARD_DEPTH = 12;
/** How long the master computer may think, and the most simulations it spends. */
export const MASTER_TIME_MS = 3000;
export const MASTER_SIMULATIONS = 128;
/** The coach thinks for at most this many simulations (and for the time the page gives it). */
export const COACH_SIMULATIONS = 128;

/** The trained network for the master level, once the worker has loaded it (web/engine-worker.ts). */
let network: Network | null = null;

export function setNetwork(net: Network | null): void {
  network = net;
}

/** Analyse a position for the eval bar, searching deeper until `timeMs` runs out. */
export function analysePosition(state: GameState, timeMs: number = ANALYSIS_TIME_MS): Analysis {
  return analyse(state, { maxDepth: ANALYSIS_MAX_DEPTH, timeMs });
}

/** What the coach makes of a position. Throws where the network isn't loaded, or the game is over. */
export function coachPosition(state: GameState, timeMs: number = ANALYSIS_TIME_MS): Coaching {
  if (state.phase.kind === 'over') throw new RangeError('The game is over: there is nothing to coach');
  if (!network) throw new RangeError('The coach needs the trained network, which is not loaded here');
  return networkView(network, state, { simulations: COACH_SIMULATIONS, timeMs });
}

/**
 * The computer's move at `level`. Throws if the game is over. `timeMs` (for
 * tests) replaces hard's and master's thinking time. Without the network, or
 * for rules it wasn't trained on, master plays as hard.
 */
export function chooseMove(state: GameState, level: Level, rng: Rng, timeMs?: number): Move {
  const moves = legalMoves(state);
  if (moves.length === 0) throw new RangeError('The game is over: there is no move to make');
  if (moves.length === 1) return moves[0];
  switch (level) {
    case 'easy':
      return rng() < EASY_RANDOM_CHANCE ? pick(moves, rng) : searchAgent({ depth: 1, rng })(state);
    case 'medium':
      return searchAgent({ depth: 2, rng })(state);
    case 'hard':
      return searchAgent({ depth: HARD_DEPTH, timeMs: timeMs ?? HARD_TIME_MS, rng })(state);
    case 'master':
      if (network?.supports(state.config)) {
        return networkMove(network, state, { simulations: MASTER_SIMULATIONS, timeMs: timeMs ?? MASTER_TIME_MS });
      }
      return searchAgent({ depth: HARD_DEPTH, timeMs: timeMs ?? HARD_TIME_MS, rng })(state);
    default:
      throw new RangeError(`Unknown level "${String(level)}"`);
  }
}

/** Answer one request. Never throws: a failure comes back as an `error` response. */
export function handleRequest(request: EngineRequest): EngineResponse {
  const id = request?.id ?? -1;
  try {
    switch (request.type) {
      case 'analyse':
        return { type: 'analysis', id, analysis: analysePosition(request.state, request.timeMs) };
      case 'coach':
        return { type: 'coaching', id, coaching: coachPosition(request.state, request.timeMs) };
      case 'bestMove':
        return { type: 'move', id, move: chooseMove(request.state, request.level, mulberry32(request.seed)) };
      default:
        throw new RangeError(`Unknown request "${String((request as { type?: unknown }).type)}"`);
    }
  } catch (error) {
    return { type: 'error', id, message: error instanceof Error ? error.message : String(error) };
  }
}
