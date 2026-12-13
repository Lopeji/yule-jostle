import { applyMove, createGame } from './engine.ts';
import type { Agent } from './ai.ts';
import type { Config, GameState, Move, MoveResult, Player } from './types.ts';

export interface MatchOptions {
  config?: Partial<Config>;
  firstPlayer?: Player;
  /** Called after every move. */
  onMove?: (move: Move, result: MoveResult, before: GameState) => void;
}

export interface MatchRecord {
  state: GameState;
  moves: Move[];
}

/**
 * Play a whole game between two agents. Games end by the turn limit at the
 * latest, so don't set turnLimit to 0 here unless your agents can finish.
 */
export function playMatch(agents: Record<Player, Agent>, options: MatchOptions = {}): MatchRecord {
  let state = createGame(options.config, options.firstPlayer);
  const moves: Move[] = [];
  while (state.phase.kind !== 'over') {
    const move = agents[state.turn](state);
    const result = applyMove(state, move);
    options.onMove?.(move, result, state);
    moves.push(move);
    state = result.state;
  }
  return { state, moves };
}
