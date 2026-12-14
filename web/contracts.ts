/**
 * The seams between the parts of the browser game, so they can be written
 * separately:
 *
 *   web/engine-client.ts  export function createEngine(): EngineClient
 *   web/evalbar.ts        export function createEvalBar(container: HTMLElement): EvalBar
 *   web/engine-worker.ts  the Web Worker that runs the search
 *   web/app.ts            the page: board, controls, game flow
 */
import type { Analysis, GameState, Move, Player } from '../src/index.ts';
import type { NetView } from '../src/net.ts';

export type { Analysis };

/** The coach: what the trained network makes of a position (see networkView in src/net.ts). */
export type Coaching = NetView;

/** Computer strength. Master plays the trained network (src/net.ts). */
export type Level = 'easy' | 'medium' | 'hard' | 'master';

export interface EngineClient {
  /**
   * Analyse a position for the eval bar, searching deeper until `timeMs` runs
   * out. Each call supersedes the previous one: a superseded call resolves to
   * null. Runs off the main thread, so the page stays responsive.
   */
  analyse(state: GameState, options?: { timeMs?: number }): Promise<Analysis | null>;
  /**
   * Ask the coach (the trained network) about a position, searching for about
   * `timeMs`. Shares the analysis worker: a coach request and an analysis
   * supersede each other, and a superseded call resolves to null. Rejects
   * where the network isn't available.
   */
  coach(state: GameState, options?: { timeMs?: number }): Promise<Coaching | null>;
  /** Pick the computer's move. Separate from analysis, so the two never wait on each other. */
  bestMove(state: GameState, level: Level): Promise<Move>;
  /** Stop all work, e.g. when a new game starts. Pending calls resolve to null / reject. */
  cancel(): void;
}

export interface EvalBar {
  /** Show an analysis; null shows a neutral, waiting state. */
  update(analysis: Analysis | null): void;
  /** Show the coach's chances in place of the search's score. */
  coach(coaching: Coaching): void;
  /** Whose side of the bar is at the bottom: the human's. Default 'frost'. */
  setOrientation(bottom: Player): void;
}

/** The worker's injected source; see scripts/web.ts. */
declare global {
  const __WORKER_SOURCE__: string;
}
